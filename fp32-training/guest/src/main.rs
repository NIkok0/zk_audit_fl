#![no_main]
risc0_zkvm::guest::entry!(main);

use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};

fn main() {
    let job = env::read();
    let (statement, _, _) = zk_audit_fp32::run(job, |bytes| {
        Impl::hash_bytes(bytes).as_bytes().try_into().unwrap()
    })
    .expect("valid batch and bound parent state");
    env::commit(&statement);
}
