use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use serde_json::Value;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "zk-audit-spartan-test-{}-{:016x}",
            std::process::id(),
            rand::random::<u64>()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(directory: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_zk-audit-spartan"))
        .current_dir(directory)
        .args(args)
        .output()
        .unwrap()
}

fn success(directory: &Path, args: &[&str]) {
    let output = run(directory, args);
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn rejected(directory: &Path, args: &[&str], message: &str) {
    let output = run(directory, args);
    assert!(!output.status.success(), "{args:?} was accepted");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(message),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

// Running Spartan itself is intentionally confined to the optimized test build.
#[test]
#[cfg_attr(debug_assertions, ignore = "run with cargo test --release")]
fn real_proof_verifies_and_rejects_mutations() {
    let scratch = Scratch::new();
    let d = &scratch.0;
    success(d, &["fixture", "."]);
    success(
        d,
        &[
            "prepare",
            "--context",
            "context.json",
            "--witness",
            "witness.json",
            "--statement",
            "statement.json",
        ],
    );
    success(
        d,
        &[
            "prove",
            "--statement",
            "statement.json",
            "--witness",
            "witness.json",
            "--proof",
            "proof.bin",
        ],
    );
    success(
        d,
        &[
            "verify",
            "--statement",
            "statement.json",
            "--proof",
            "proof.bin",
        ],
    );

    let statement: Value =
        serde_json::from_slice(&fs::read(d.join("statement.json")).unwrap()).unwrap();
    let mut changed = statement.clone();
    changed["after_commitment"] = statement["before_commitment"].clone();
    fs::write(
        d.join("altered-commitment.json"),
        serde_json::to_vec(&changed).unwrap(),
    )
    .unwrap();
    rejected(
        d,
        &[
            "verify",
            "--statement",
            "altered-commitment.json",
            "--proof",
            "proof.bin",
        ],
        "Spartan rejected the proof",
    );

    let mut changed = statement.clone();
    changed["context"]["round_id"] = Value::from(2);
    fs::write(
        d.join("altered-round.json"),
        serde_json::to_vec(&changed).unwrap(),
    )
    .unwrap();
    rejected(
        d,
        &[
            "verify",
            "--statement",
            "altered-round.json",
            "--proof",
            "proof.bin",
        ],
        "Spartan rejected the proof",
    );

    let mut proof = fs::read(d.join("proof.bin")).unwrap();
    let midpoint = proof.len() / 2;
    proof[midpoint] ^= 1;
    fs::write(d.join("altered.bin"), &proof).unwrap();
    let output = run(
        d,
        &[
            "verify",
            "--statement",
            "statement.json",
            "--proof",
            "altered.bin",
        ],
    );
    assert!(!output.status.success(), "altered proof was accepted");

    proof.pop();
    fs::write(d.join("short.bin"), &proof).unwrap();
    rejected(
        d,
        &[
            "verify",
            "--statement",
            "statement.json",
            "--proof",
            "short.bin",
        ],
        "invalid proof encoding",
    );
}
