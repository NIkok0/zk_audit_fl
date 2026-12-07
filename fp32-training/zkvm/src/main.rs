mod aggregate;
mod checkpoint;
mod epoch;

use std::{env, fs, path::Path, time::Instant};

use anyhow::{anyhow, ensure, Context as _, Result};
use risc0_zkvm::{
    compute_image_id, default_executor, default_prover, ExecutorEnv, ProverOpts, Receipt,
};
use serde::{de::DeserializeOwned, Serialize};
use sha2::{Digest, Sha256};
use zk_audit_fp32::membership::{register, run_member, MemberJob, MemberStatement};
use zk_audit_fp32::{run, Job, Statement};

fn hash(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn output(path: &str, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    Ok(())
}

fn load_job(path: &str) -> Result<Job> {
    let bytes = fs::read(path)?;
    Ok(bincode::deserialize(&bytes)?)
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let data = fs::read(path)?;
    ensure!(
        data.len() == 4 * zk_audit_fp32::PARAMETERS,
        "invalid model/optimizer tensor byte length"
    );
    Ok(data
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

fn create_job(folder: &Path, job_path: &str) -> Result<()> {
    let mut context: zk_audit_fp32::Context =
        serde_json::from_slice(&fs::read(folder.join("context.json"))?)?;
    let samples: Vec<zk_audit_fp32::Sample> =
        serde_json::from_slice(&fs::read(folder.join("samples.json"))?)?;
    let parent_buffer = folder.join("momentum.f32");
    let state = zk_audit_fp32::State {
        parameters: read_f32(&folder.join("parameters.f32"))?,
        momentum: if parent_buffer.exists() {
            Some(read_f32(&parent_buffer)?)
        } else {
            None
        },
    };
    context.parent = hash(&zk_audit_fp32::state_bytes(&state));
    context.batch = hash(&zk_audit_fp32::batch_bytes(&samples));
    output(
        job_path,
        &bincode::serialize(&Job {
            context,
            state,
            samples,
        })?,
    )
}

fn pack_member(job: &str, dataset: &str, version: &str, member_path: &str) -> Result<()> {
    let training = load_job(job)?;
    let samples: Vec<zk_audit_fp32::Sample> = serde_json::from_slice(&fs::read(dataset)?)?;
    let (enrollment, proofs) = register(
        training.context.client_id,
        hash(version.as_bytes()),
        &samples,
        hash,
    )
    .map_err(|e| anyhow!(e))?;
    let paths = training
        .samples
        .iter()
        .map(|sample| {
            let i = samples
                .iter()
                .position(|registered| registered.index == sample.index)
                .context("batch sample is not registered")?;
            Ok(proofs[i].clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let member = MemberJob {
        training,
        enrollment,
        paths,
    };
    output(member_path, &bincode::serialize(&member)?)
}

fn load_member(path: &str) -> Result<MemberJob> {
    Ok(bincode::deserialize(&fs::read(path)?)?)
}

fn native(job_path: &str, folder: &Path) -> Result<()> {
    let (statement, state, trace) = run(load_job(job_path)?, hash).map_err(|e| anyhow!(e))?;
    fs::create_dir_all(folder)?;
    output(
        folder.join("statement.json").to_str().unwrap(),
        &serde_json::to_vec_pretty(&statement)?,
    )?;
    let write_values = |name: &str, values: &[f32]| {
        let data: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        output(folder.join(name).to_str().unwrap(), &data)
    };
    write_values("parameters.f32", &state.parameters)?;
    if let Some(values) = state.momentum {
        write_values("momentum.f32", &values)?;
    }
    write_values("gradients.f32", &trace.gradients)?;
    write_values("logits.f32", &trace.logits)
}

fn zkvm<T: Serialize, S: std::fmt::Debug + Eq + Serialize + DeserializeOwned>(
    mode: &str,
    program: &str,
    input: &T,
    expected: &S,
    artifact: &str,
    po2: u32,
) -> Result<()> {
    ensure!(
        env::var_os("RISC0_DEV_MODE").is_none(),
        "unset RISC0_DEV_MODE"
    );
    let elf = program;
    let bytes = fs::read(elf)?;
    let image = compute_image_id(&bytes)?;
    let env = ExecutorEnv::builder()
        .segment_limit_po2(po2)
        .write(input)?
        .build()?;
    let start = Instant::now();
    if mode == "execute" {
        let result = default_executor().execute(env, &bytes)?;
        let actual: S = result.journal.decode()?;
        ensure!(&actual == expected, "guest and native statement differ");
        output(artifact, &serde_json::to_vec_pretty(&actual)?)?;
        println!(
            "EXECUTED image={image} segments={} user_cycles={} elapsed={:.3}s",
            result.segments.len(),
            result.segments.iter().map(|s| s.cycles as u64).sum::<u64>(),
            start.elapsed().as_secs_f64()
        );
    } else {
        let opts = ProverOpts::composite();
        let result = default_prover().prove_with_opts(env, &bytes, &opts)?;
        verify_receipt(&result.receipt, image, expected)?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(artifact)?;
        bincode::serialize_into(&mut file, &result.receipt)?;
        let size = file.metadata()?.len();
        println!(
            "PROVED image={image} bytes={} stats={:?} elapsed={:.3}s",
            size,
            result.stats,
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn verify_receipt<S: Eq + DeserializeOwned>(
    receipt: &Receipt,
    image: risc0_zkvm::sha::Digest,
    expected: &S,
) -> Result<()> {
    ensure!(
        !matches!(&receipt.inner, risc0_zkvm::InnerReceipt::Fake(_)),
        "fake receipt"
    );
    receipt.verify(image)?;
    let actual: S = receipt.journal.decode()?;
    ensure!(&actual == expected, "public batch statement mismatch");
    Ok(())
}

fn image_id(image: &str) -> Result<risc0_zkvm::sha::Digest> {
    ensure!(image.len() == 64 && image.is_ascii(), "invalid image ID");
    let mut image_bytes = [0; 32];
    for (i, byte) in image_bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&image[i * 2..i * 2 + 2], 16)?;
    }
    Ok(risc0_zkvm::sha::Digest::from_bytes(image_bytes))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["program", elf, path] => {
            let code = fs::read(elf)?;
            let program = risc0_binfmt::ProgramBinary::new(&code, risc0_zkos_v1compat::V1COMPAT_ELF);
            output(path, &program.encode())
        }
        ["pack-fedavg", input, out] => aggregate::pack(input, out),
        ["fedavg-statement", job, out, model] => aggregate::statement(job, out, model),
        [mode @ ("fedavg-execute" | "fedavg-prove"), program, job, out, po2] => {
            let bytes = fs::read(job)?;
            let input: zk_audit_fp32::fedavg::Job = bincode::deserialize(&bytes)?;
            let expected = aggregate::expected(bincode::deserialize(&bytes)?)?;
            zkvm(mode.strip_prefix("fedavg-").unwrap(), program, &input, &expected, out, po2.parse()?)
        }
        ["pack", folder, job] => create_job(Path::new(folder), job),
        ["pack-member", job, dataset, version, out] => pack_member(job, dataset, version, out),
        ["member-statement", job, out] => {
            let expected = run_member(load_member(job)?, hash).map_err(|e| anyhow!(e))?.0;
            output(out, &serde_json::to_vec_pretty(&expected)?)
        }
        [mode @ ("member-execute" | "member-prove"), program, job, out, po2] => {
            let input = load_member(job)?;
            let expected = run_member(load_member(job)?, hash).map_err(|e| anyhow!(e))?.0;
            zkvm(mode.strip_prefix("member-").unwrap(), program, &input, &expected, out, po2.parse()?)
        }
        ["native", job, folder] => native(job, Path::new(folder)),
        [mode @ ("execute" | "prove"), elf, job, output, po2] => {
            let input = load_job(job)?;
            let expected = run(load_job(job)?, hash).map_err(|e| anyhow!(e))?.0;
            zkvm(mode, elf, &input, &expected, output, po2.parse().context("invalid segment po2")?)
        }
        [mode @ ("checkpoint" | "member-checkpoint" | "fedavg-checkpoint"), elf, job, work, po2, rest @ ..]
            if rest.len() <= 1 =>
        {
            let stop_after = rest.first().map(|limit| limit.parse()).transpose()?;
            if *mode == "checkpoint" {
                checkpoint::prove(elf, job, Path::new(work), po2.parse()?, stop_after, |job| {
                    Ok(run(job, hash).map_err(|e| anyhow!(e))?.0)
                })
            } else if *mode == "member-checkpoint" {
                checkpoint::prove(elf, job, Path::new(work), po2.parse()?, stop_after, |job| {
                    Ok(run_member(job, hash).map_err(|e| anyhow!(e))?.0)
                })
            } else {
                checkpoint::prove(elf, job, Path::new(work), po2.parse()?, stop_after, aggregate::expected)
            }
        }
        [mode @ ("verify" | "member-verify" | "fedavg-verify"), image, statement, proof] => {
            ensure!(env::var_os("RISC0_DEV_MODE").is_none(), "unset RISC0_DEV_MODE");
            let payload = fs::read(statement)?;
            let receipt = bincode::deserialize_from(std::io::BufReader::new(fs::File::open(proof)?))?;
            let start = Instant::now();
            let image = image_id(image)?;
            if *mode == "verify" {
                verify_receipt(&receipt, image, &serde_json::from_slice::<Statement>(&payload)?)?;
            } else if *mode == "member-verify" {
                verify_receipt(&receipt, image, &serde_json::from_slice::<MemberStatement>(&payload)?)?;
            } else {
                verify_receipt(&receipt, image, &serde_json::from_slice::<zk_audit_fp32::fedavg::Statement>(&payload)?)?;
            }
            println!("VERIFIED in {:.3}s", start.elapsed().as_secs_f64());
            Ok(())
        }
        ["verify-epoch", image, plan, submission, out] => {
            ensure!(env::var_os("RISC0_DEV_MODE").is_none(), "unset RISC0_DEV_MODE");
            output(out, &epoch::verify(image_id(image)?, plan, submission)?)
        }
        _ => Err(anyhow!(
            "commands: program ELF PROGRAM | pack INPUT_DIR JOB | native JOB OUTPUT_DIR | pack-member JOB REGISTERED_SAMPLES VERSION OUT | member-statement JOB OUT | member-execute PROGRAM MEMBER_JOB STATEMENT PO2 | member-checkpoint PROGRAM MEMBER_JOB WORKDIR PO2 [NEW_SEGMENT_LIMIT] | member-prove PROGRAM MEMBER_JOB RECEIPT PO2 | member-verify IMAGE_ID STATEMENT RECEIPT | execute ELF JOB STATEMENT PO2 | prove ELF JOB RECEIPT PO2 | checkpoint ELF JOB WORKDIR PO2 [NEW_SEGMENT_LIMIT] | verify IMAGE_ID STATEMENT RECEIPT | verify-epoch MEMBER_IMAGE_ID PLAN SUBMISSION OUT | pack-fedavg INPUT OUT | fedavg-statement JOB STATEMENT MODEL | fedavg-execute PROGRAM JOB STATEMENT PO2 | fedavg-checkpoint PROGRAM JOB WORKDIR PO2 [NEW_SEGMENT_LIMIT] | fedavg-prove PROGRAM JOB RECEIPT PO2 | fedavg-verify IMAGE_ID STATEMENT RECEIPT"
        )),
    }
}
