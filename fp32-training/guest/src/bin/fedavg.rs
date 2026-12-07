#![no_main]
risc0_zkvm::guest::entry!(main);

use risc0_zkvm::{
    guest::env,
    sha::{Impl, Sha256},
};

fn main() {
    let (statement, _) = zk_audit_fp32::fedavg::run(env::read(), |bytes| {
        Impl::hash_bytes(bytes).as_bytes().try_into().unwrap()
    })
    .expect("valid accepted models");
    env::commit(&statement);
}
