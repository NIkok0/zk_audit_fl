use std::{
    env, fs,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

use anyhow::{anyhow, ensure, Context as _, Result};
use risc0_zkvm::{
    sha::{Digest, Digestible},
    ApiClient, Asset, AssetRequest, CompositeReceipt, ExitCode, InnerAssumptionReceipt,
    InnerReceipt, Receipt, SegmentReceipt, VerifierContext,
};

use crate::{hash, verify_receipt};
use serde::{de::DeserializeOwned, Serialize};

fn r0vm() -> Result<ApiClient> {
    let path = env::var_os("RISC0_SERVER_PATH").context("set RISC0_SERVER_PATH to r0vm")?;
    ApiClient::new_sub_process(path)
}

fn atomic(path: &Path, write: impl FnOnce(&mut BufWriter<fs::File>) -> Result<()>) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut file = BufWriter::new(fs::File::create(&tmp)?);
    write(&mut file)?;
    file.flush()?;
    fs::rename(tmp, path)?;
    Ok(())
}

fn prove_segment(
    prover: &ApiClient,
    path: &Path,
    verifier: &VerifierContext,
) -> Result<SegmentReceipt> {
    let opts = risc0_zkvm::ProverOpts::composite();
    #[cfg(feature = "cuda")]
    if env::var("RISC0_PROVER").as_deref() == Ok("local") {
        let handle = fs::File::open(path)?;
        let segment: risc0_zkvm::Segment = bincode::deserialize_from(BufReader::new(handle))?;
        return risc0_zkvm::get_prover_server(&opts)?.prove_segment(verifier, &segment);
    }
    let _ = verifier;
    prover.prove_segment(&opts, Asset::Path(path.to_path_buf()), AssetRequest::Inline)
}

pub fn prove<T, S>(
    elf: &str,
    job_path: &str,
    work: &Path,
    po2: u32,
    stop_after: Option<usize>,
    expected_statement: impl FnOnce(T) -> Result<S>,
) -> Result<()>
where
    T: Serialize + DeserializeOwned,
    S: Eq + DeserializeOwned,
{
    ensure!(
        env::var_os("RISC0_DEV_MODE").is_none(),
        "unset RISC0_DEV_MODE"
    );
    let start = Instant::now();
    let job_bytes = fs::read(job_path)?;
    let expected = expected_statement(bincode::deserialize(&job_bytes)?)?;
    let bytes = fs::read(elf)?;
    let image = risc0_zkvm::compute_image_id(&bytes)?;
    let work = fs::canonicalize(work)?;
    // Linux releases the lock on process exit, including interruption.
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(work.join("checkpoint.lock"))?;
    lock.try_lock()
        .context("another prover is using this checkpoint directory")?;
    let capture = work.join("capture.json");
    let trace = work.join("segments");
    let journal = work.join("journal.bin");
    let receipts = work.join("receipts");
    let binding = serde_json::json!({
        "image_id": image.to_string(), "job_sha256": hash(&job_bytes), "segment_po2": po2,
        "program_sha256": hash(&bytes),
    });
    let segment_names: Vec<String> = if capture.exists() {
        let captured: serde_json::Value = serde_json::from_slice(&fs::read(&capture)?)?;
        ensure!(
            captured["binding"] == binding,
            "checkpoint inputs do not match"
        );
        serde_json::from_value(captured["segments"].clone())?
    } else {
        if trace.exists() {
            ensure!(
                !receipts.exists(),
                "incomplete capture with existing receipts"
            );
            fs::remove_dir_all(&trace)?;
        }
        fs::create_dir(&trace)?;
        let job: T = bincode::deserialize(&job_bytes)?;
        let mut builder = risc0_zkvm::ExecutorEnv::builder();
        let exec = builder.segment_limit_po2(po2).write(&job)?.build()?;
        let mut segments = Vec::new();
        let session = r0vm()?.execute(
            &exec,
            Asset::Inline(bytes.into()),
            AssetRequest::Path(trace.clone()),
            |_, asset| {
                let Asset::Path(path) = asset else {
                    return Err(anyhow!("expected segment file"));
                };
                ensure!(
                    path.parent() == Some(trace.as_path()),
                    "segment escaped trace directory"
                );
                segments.push(path.file_name().unwrap().to_string_lossy().to_string());
                Ok(())
            },
        )?;
        ensure!(
            session.exit_code == ExitCode::Halted(0),
            "guest did not halt normally"
        );
        ensure!(
            session.journal.decode::<S>()? == expected,
            "native and guest statements differ"
        );
        atomic(&journal, |file| Ok(file.write_all(&session.journal.bytes)?))?;
        let captured = serde_json::json!({
            "binding": binding, "segments": segments, "cycles": session.cycles(),
            "journal_sha256": hash(&session.journal.bytes),
        });
        atomic(&capture, |file| {
            Ok(serde_json::to_writer_pretty(file, &captured)?)
        })?;
        println!(
            "CAPTURED {} segments in {:.2}s",
            segments.len(),
            start.elapsed().as_secs_f64()
        );
        segments
    };
    ensure!(!segment_names.is_empty(), "empty execution");
    fs::create_dir_all(&receipts)?;
    let prover = r0vm()?;
    let verifier = VerifierContext::default();
    let mut proved = Vec::with_capacity(segment_names.len());
    let mut parent = image;
    let mut new_count = 0;
    for (index, name) in segment_names.iter().enumerate() {
        let now = Instant::now();
        ensure!(
            Path::new(name).components().count() == 1,
            "invalid segment name"
        );
        let checkpoint = receipts.join(format!("{index:06}.bin"));
        let reused = checkpoint.exists();
        if !reused && stop_after.is_some_and(|limit| new_count == limit) {
            println!(
                "CHECKPOINTED {}/{} segments",
                proved.len(),
                segment_names.len()
            );
            return Ok(());
        }
        let receipt: SegmentReceipt = if reused {
            bincode::deserialize_from(BufReader::new(fs::File::open(&checkpoint)?))?
        } else {
            prove_segment(&prover, &trace.join(name), &verifier)?
        };
        receipt.verify_integrity_with_context(&verifier)?;
        ensure!(
            receipt.index as usize == index && receipt.claim.pre.digest() == parent,
            "invalid continuation at segment {index}"
        );
        parent = receipt.claim.post.digest();
        if !reused {
            atomic(&checkpoint, |file| {
                Ok(bincode::serialize_into(file, &receipt)?)
            })?;
            new_count += 1;
        }
        println!(
            "{} {}/{} {:.2}s",
            if reused { "REUSED" } else { "PROVED" },
            index + 1,
            segment_names.len(),
            now.elapsed().as_secs_f64()
        );
        proved.push(receipt);
    }

    // RISC Zero 3.0.3 exposes serialization but no CompositeReceipt constructor.
    // These are the SDK's public fields in their locked serialization layout.
    let parameters: Digest = verifier
        .composite_verifier_parameters()
        .context("missing composite verifier parameters")?
        .digest();
    let layout = (proved, Vec::<InnerAssumptionReceipt>::new(), parameters);
    let composite: CompositeReceipt = bincode::deserialize(&bincode::serialize(&layout)?)?;
    let receipt = Receipt::new(InnerReceipt::Composite(composite), fs::read(journal)?);
    verify_receipt(&receipt, image, &expected)?;
    let path = work.join("receipt.bin");
    atomic(&path, |file| Ok(bincode::serialize_into(file, &receipt)?))?;
    println!(
        "COMPLETE_VERIFIED image={image} bytes={} elapsed={:.2}s",
        fs::metadata(path)?.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
