use std::{fs, path::PathBuf};

use anyhow::{anyhow, Result};
use serde::Deserialize;
use zk_audit_fp32::fedavg::{run, ClientModel, Job, Statement};

use crate::{hash, output, read_f32};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    run_id: [u8; 32],
    round_id: u64,
    base: PathBuf,
    clients: Vec<Client>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Client {
    client_id: u64,
    sample_count: u32,
    final_model: PathBuf,
}

pub fn pack(path: &str, path_out: &str) -> Result<()> {
    let input: Input = serde_json::from_slice(&fs::read(path)?)?;
    let clients = input
        .clients
        .into_iter()
        .map(|c| {
            Ok(ClientModel {
                client_id: c.client_id,
                sample_count: c.sample_count,
                parameters: read_f32(&c.final_model)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let job = Job {
        run_id: input.run_id,
        round_id: input.round_id,
        base: read_f32(&input.base)?,
        clients,
    };
    output(path_out, &bincode::serialize(&job)?)
}

pub fn statement(path: &str, path_out: &str, model_out: &str) -> Result<()> {
    let (claim, model) =
        run(bincode::deserialize(&fs::read(path)?)?, hash).map_err(|e| anyhow!(e))?;
    output(path_out, &serde_json::to_vec_pretty(&claim)?)?;
    let bytes: Vec<_> = model.iter().flat_map(|v| v.to_le_bytes()).collect();
    output(model_out, &bytes)
}

pub fn expected(job: Job) -> Result<Statement> {
    Ok(run(job, hash).map_err(|e| anyhow!(e))?.0)
}
