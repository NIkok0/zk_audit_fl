#![no_main]
risc0_zkvm::guest::entry!(main);

use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};

fn main() {
    let (statement, _, _) = zk_audit_fp32::membership::run_member(env::read(), |bytes| {
        Impl::hash_bytes(bytes).as_bytes().try_into().unwrap()
    })
    .expect("valid registered batch");
    env::commit(&statement);
}
