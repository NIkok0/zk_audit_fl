mod circuit;
mod cnn;
mod gpu;
mod r1cs;

use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{anyhow, ensure, Context as _, Result};
use bincode::Options;
use clap::{Parser, Subcommand};
use libspartan::{InputsAssignment, SNARKGens, VarsAssignment, SNARK};
use merlin::Transcript;
use serde::{de::DeserializeOwned, Serialize};

use crate::circuit::{
    build, build_with_witness, prepare, Context, Statement, TrainingInput, Witness, PIXELS, SCHEMA,
};
use crate::cnn::PARAMETERS;
use crate::r1cs::{bytes, SparseR1cs, MODULUS};

const MAX_JSON: u64 = 256 * 1024;
const MAX_PROOF: u64 = 4 * 1024 * 1024;

#[derive(Parser)]
#[command(about = "Spartan proof for one quantized CNN training step")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write a synthetic sample and model with fresh private commitment openings.
    Fixture { directory: PathBuf },
    /// Add private random openings to a supplied sample and model.
    Witness {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Compute the public commitments; optionally write private logits, gradients and updated model.
    Prepare {
        #[arg(long)]
        context: PathBuf,
        #[arg(long)]
        witness: PathBuf,
        #[arg(long)]
        statement: PathBuf,
        #[arg(long)]
        private_trace: Option<PathBuf>,
    },
    /// Prove the supplied public statement from its private witness.
    Prove {
        #[arg(long)]
        statement: PathBuf,
        #[arg(long)]
        witness: PathBuf,
        #[arg(long)]
        proof: PathBuf,
        #[arg(long, value_enum, default_value_t = gpu::Backend::Auto)]
        backend: gpu::Backend,
    },
    /// Verify a proof against a public statement obtained from a trusted source.
    Verify {
        #[arg(long)]
        statement: PathBuf,
        #[arg(long)]
        proof: PathBuf,
    },
    /// Print circuit size and optionally export its public sparse R1CS matrices.
    R1cs {
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    ensure!(
        data.len() as u64 <= limit,
        "{} exceeds size limit",
        path.display()
    );
    Ok(data)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&read(path, MAX_JSON)?)
        .with_context(|| format!("decode {}", path.display()))
}

fn write(path: &Path, data: &[u8], private: bool) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    file.write_all(data)
        .with_context(|| format!("write {}", path.display()))
}

fn write_json(path: &Path, value: &impl Serialize, private: bool) -> Result<()> {
    let data = serde_json::to_vec_pretty(value)?;
    write(path, &data, private)
}

fn fixture(directory: &Path) -> Result<()> {
    fs::create_dir_all(directory)?;
    let context = Context {
        round_id: 1,
        client_id: 7,
        sample_id: 42,
        learning_rate_q4: 2,
    };
    let witness = Witness::new(TrainingInput {
        pixels_q4: (0..PIXELS).map(|i| ((i * 3 + i / 8) % 17) as u8).collect(),
        label: 3,
        model_before_q4: (0..PARAMETERS)
            .map(|i| ((i * 7 + 5) % 11) as i16 - 3)
            .collect(),
    })?;
    write_json(&directory.join("context.json"), &context, false)?;
    write_json(&directory.join("witness.json"), &witness, true)
}

fn transcript(public: &[[u8; 32]]) -> Transcript {
    let mut transcript = Transcript::new(b"zk-audit-spartan.cnn-step.v1");
    for scalar in public {
        transcript.append_message(b"public-input", scalar);
    }
    transcript
}

fn generators(r1cs: &SparseR1cs) -> SNARKGens {
    SNARKGens::new(
        r1cs.constraints,
        r1cs.private_variables,
        r1cs.public_inputs,
        r1cs.max_nonzero(),
    )
}

fn decode_public(statement: &Statement) -> Result<(Vec<[u8; 32]>, InputsAssignment)> {
    let public: Vec<_> = statement.public_inputs()?.iter().map(bytes).collect();
    let input =
        InputsAssignment::new(&public).map_err(|e| anyhow!("invalid public inputs: {e:?}"))?;
    Ok((public, input))
}

fn proof_format() -> impl Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .with_limit(MAX_PROOF)
}

fn prove(
    statement: &Statement,
    witness: &Witness,
    path: &Path,
    backend: gpu::Backend,
) -> Result<()> {
    gpu::initialize(backend)?;
    let start = Instant::now();
    let (public, input) = decode_public(statement)?;
    let built = build_with_witness(statement, witness)?;
    ensure!(
        public == built.assigned_public,
        "public assignment mismatch"
    );
    let instance = built.matrices.instance()?;
    let vars =
        VarsAssignment::new(&built.witness).map_err(|e| anyhow!("invalid witness: {e:?}"))?;
    ensure!(
        instance
            .is_sat(&vars, &input)
            .map_err(|e| anyhow!("check R1CS: {e:?}"))?,
        "converted R1CS is unsatisfied"
    );
    let gens = generators(&built.matrices);
    let (commitment, decommitment) = SNARK::encode(&instance, &gens);
    let proof = SNARK::prove(
        &instance,
        &commitment,
        &decommitment,
        vars,
        &input,
        &gens,
        &mut transcript(&public),
    );
    gpu::finish(backend)?;
    let serialized = proof_format().serialize(&proof)?;
    write(path, &serialized, false)?;
    println!(
        "PROVED {} bytes in {:.3}s",
        serialized.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn verify(statement: &Statement, path: &Path) -> Result<()> {
    let start = Instant::now();
    let (public, input) = decode_public(statement)?;
    let encoded = read(path, MAX_PROOF)?;
    let proof: SNARK = proof_format()
        .deserialize(&encoded)
        .context("invalid proof encoding")?;

    // Rebuild and commit to the fixed circuit. The proof file cannot select the R1CS.
    let built = build()?;
    let instance = built.matrices.instance()?;
    let gens = generators(&built.matrices);
    let (commitment, _) = SNARK::encode(&instance, &gens);
    // Spartan contains assertions in verification. Treat malformed proofs that
    // trigger one the same way as proofs for which Spartan returns an error.
    let status = catch_unwind(AssertUnwindSafe(|| {
        proof.verify(&commitment, &input, &mut transcript(&public), &gens)
    }));
    ensure!(matches!(status, Ok(Ok(()))), "Spartan rejected the proof");
    println!("VERIFIED in {:.3}s", start.elapsed().as_secs_f64());
    Ok(())
}

#[derive(Serialize)]
struct R1csExport {
    schema: &'static str,
    scalar_modulus: &'static str,
    public_input_order: [&'static str; 7],
    matrices: SparseR1cs,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Fixture { directory } => fixture(&directory),
        Command::Witness { input, output } => {
            write_json(&output, &Witness::new(read_json(&input)?)?, true)
        }
        Command::Prepare {
            context,
            witness,
            statement,
            private_trace,
        } => {
            let (public, trace) = prepare(&read_json(&context)?, &read_json(&witness)?)?;
            write_json(&statement, &public, false)?;
            if let Some(trace_path) = private_trace {
                write_json(&trace_path, &trace, true)?;
            }
            Ok(())
        }
        Command::Prove {
            statement,
            witness,
            proof,
            backend,
        } => prove(
            &read_json(&statement)?,
            &read_json(&witness)?,
            &proof,
            backend,
        ),
        Command::Verify { statement, proof } => verify(&read_json(&statement)?, &proof),
        Command::R1cs { output } => {
            let matrices = build()?.matrices;
            println!(
                "{} constraints, {} private variables, {} public inputs, {} maximum nonzero coefficients per matrix",
                matrices.constraints, matrices.private_variables, matrices.public_inputs, matrices.max_nonzero(),
            );
            if let Some(path) = output {
                let export = R1csExport {
                    schema: SCHEMA,
                    scalar_modulus: MODULUS,
                    public_input_order: [
                        "sample_commitment",
                        "before_commitment",
                        "after_commitment",
                        "learning_rate_q4",
                        "round_id",
                        "client_id",
                        "sample_id",
                    ],
                    matrices,
                };
                let file = OpenOptions::new().write(true).create_new(true).open(path)?;
                serde_json::to_writer(std::io::BufWriter::new(file), &export)?;
            }
            Ok(())
        }
    }
}
