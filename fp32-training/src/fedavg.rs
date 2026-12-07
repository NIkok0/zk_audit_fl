use serde::{Deserialize, Serialize};

use crate::{model_bytes, PARAMETERS};

#[derive(Serialize, Deserialize)]
pub struct ClientModel {
    pub client_id: u64,
    pub sample_count: u32,
    pub parameters: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
pub struct Job {
    pub run_id: [u8; 32],
    pub round_id: u64,
    pub base: Vec<f32>,
    pub clients: Vec<ClientModel>,
}

#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Statement {
    pub run_id: [u8; 32],
    pub round_id: u64,
    pub base_digest: [u8; 32],
    pub accepted_digest: [u8; 32],
    pub result_digest: [u8; 32],
}

fn valid(model: &[f32]) -> bool {
    model.len() == PARAMETERS && model.iter().all(|v| v.is_finite())
}

pub fn run(
    job: Job,
    hash: impl Fn(&[u8]) -> [u8; 32],
) -> Result<(Statement, Vec<f32>), &'static str> {
    if !valid(&job.base)
        || job
            .clients
            .iter()
            .any(|c| !valid(&c.parameters) || c.sample_count == 0)
    {
        return Err("invalid FedAvg model or sample count");
    }
    if job
        .clients
        .windows(2)
        .any(|p| p[0].client_id >= p[1].client_id)
    {
        return Err("accepted clients must be unique and sorted by client ID");
    }
    let count: u64 = job.clients.iter().map(|c| u64::from(c.sample_count)).sum();
    // This bound keeps integer weights and their sum exactly representable in FP32.
    if count > 1 << 24 {
        return Err("sample count exceeds exact FP32 integer range");
    }
    let mut list = b"zk-audit-fl/fedavg/accepted/v1".to_vec();
    list.extend_from_slice(&(job.clients.len() as u64).to_le_bytes());
    let mut mean = vec![0.0; PARAMETERS];
    for client in &job.clients {
        list.extend_from_slice(&client.client_id.to_le_bytes());
        list.extend_from_slice(&client.sample_count.to_le_bytes());
        list.extend_from_slice(&hash(&model_bytes(&client.parameters)));
        let weight = client.sample_count as f32 / count as f32;
        for ((accumulator, base), local) in mean.iter_mut().zip(&job.base).zip(&client.parameters) {
            let delta = *local - *base;
            *accumulator += delta * weight;
        }
    }
    let result = if job.clients.is_empty() {
        job.base.clone()
    } else {
        job.base
            .iter()
            .zip(mean)
            .map(|(base, delta)| base + delta)
            .collect()
    };
    if !valid(&result) {
        return Err("FedAvg produced a nonfinite model");
    }
    Ok((
        Statement {
            run_id: job.run_id,
            round_id: job.round_id,
            base_digest: hash(&model_bytes(&job.base)),
            accepted_digest: hash(&list),
            result_digest: hash(&model_bytes(&result)),
        },
        result,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hash(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    #[test]
    fn weighted_delta_and_empty_round() {
        let base = vec![2.0; PARAMETERS];
        let clients = vec![
            ClientModel {
                client_id: 1,
                sample_count: 2,
                parameters: vec![4.0; PARAMETERS],
            },
            ClientModel {
                client_id: 3,
                sample_count: 6,
                parameters: vec![0.0; PARAMETERS],
            },
        ];
        let (_, updated) = run(
            Job {
                run_id: [0; 32],
                round_id: 1,
                base: base.clone(),
                clients,
            },
            hash,
        )
        .unwrap();
        assert_eq!(updated, vec![1.0; PARAMETERS]);
        let (statement, unchanged) = run(
            Job {
                run_id: [0; 32],
                round_id: 1,
                base: base.clone(),
                clients: vec![],
            },
            hash,
        )
        .unwrap();
        assert_eq!(unchanged, base);
        assert_eq!(statement.base_digest, statement.result_digest);
    }
}
