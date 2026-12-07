use std::{fs, io::BufReader, path::PathBuf};

use anyhow::{ensure, Context as _, Result};
use risc0_zkvm::Receipt;
use serde::{Deserialize, Serialize};
use zk_audit_fp32::{
    context_bytes,
    membership::{schedule_batch_digest, Enrollment, MemberStatement},
    Context, MAX_BATCH, PARAMETERS,
};

use crate::{hash, read_f32, verify_receipt};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    run_id: [u8; 32],
    round_id: u64,
    enrollment: Enrollment,
    initial_state: [u8; 32],
    learning_rate_bits: u32,
    momentum_bits: u32,
    weight_decay_bits: u32,
    batch_size: usize,
    epochs: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Submission {
    receipts: Vec<PathBuf>,
    final_model: PathBuf,
}

#[derive(Serialize)]
struct Verified {
    round_id: u64,
    client_id: u64,
    sample_count: u32,
    epochs: usize,
    batches: usize,
    final_model_digest: [u8; 32],
}

fn batches(plan: &Plan) -> Result<Vec<&[u32]>> {
    ensure!(
        (1..=MAX_BATCH).contains(&plan.batch_size),
        "invalid batch size"
    );
    let count = plan.enrollment.sample_count as usize;
    ensure!(
        count > 0 && !plan.epochs.is_empty(),
        "training plan is empty"
    );
    let mut batches = Vec::new();
    for epoch in &plan.epochs {
        ensure!(
            epoch.len() == count,
            "epoch does not cover the whole registration"
        );
        let mut visited = vec![false; count];
        for &slot in epoch {
            let item = visited
                .get_mut(slot as usize)
                .context("scheduled slot out of range")?;
            ensure!(!*item, "duplicate scheduled slot");
            *item = true;
        }
        batches.extend(epoch.chunks(plan.batch_size));
    }
    Ok(batches)
}

fn check_batch(
    plan: &Plan,
    index: usize,
    slots: &[u32],
    parent: [u8; 32],
    member: &MemberStatement,
) -> Result<()> {
    ensure!(
        member.enrollment == plan.enrollment,
        "membership enrollment mismatch"
    );
    let context = Context {
        run_id: plan.run_id,
        round_id: plan.round_id,
        client_id: plan.enrollment.client_id,
        batch_index: index as u64,
        parent,
        batch: member.training.batch,
        learning_rate_bits: plan.learning_rate_bits,
        momentum_bits: plan.momentum_bits,
        weight_decay_bits: plan.weight_decay_bits,
    };
    ensure!(
        member.training.parent == parent
            && member.training.context_digest == hash(&context_bytes(&context))
            && member.training.sample_count as usize == slots.len()
            && member.schedule_batch_digest
                == schedule_batch_digest(&context, &plan.enrollment, slots, &hash),
        "batch context, schedule or predecessor mismatch at position {index}"
    );
    Ok(())
}

pub fn verify(image: risc0_zkvm::sha::Digest, plan: &str, submission: &str) -> Result<Vec<u8>> {
    let plan: Plan = serde_json::from_slice(&fs::read(plan)?)?;
    let submission: Submission = serde_json::from_slice(&fs::read(submission)?)?;
    let schedule = batches(&plan)?;
    ensure!(
        submission.receipts.len() == schedule.len(),
        "wrong number of batch receipts"
    );
    let mut parent = plan.initial_state;
    let mut model_digest = [0; 32];
    for (index, (file, slots)) in submission.receipts.iter().zip(&schedule).enumerate() {
        let receipt: Receipt = bincode::deserialize_from(BufReader::new(fs::File::open(file)?))?;
        let member: MemberStatement = receipt.journal.decode()?;
        check_batch(&plan, index, slots, parent, &member)?;
        verify_receipt(&receipt, image, &member)?;
        parent = member.training.result;
        model_digest = member.result_model;
    }
    let final_model = read_f32(&submission.final_model)?;
    ensure!(
        final_model.len() == PARAMETERS
            && final_model.iter().all(|v| v.is_finite())
            && hash(&zk_audit_fp32::model_bytes(&final_model)) == model_digest,
        "final model does not open the receipt"
    );
    Ok(serde_json::to_vec_pretty(&Verified {
        round_id: plan.round_id,
        client_id: plan.enrollment.client_id,
        sample_count: plan.enrollment.sample_count,
        epochs: plan.epochs.len(),
        batches: schedule.len(),
        final_model_digest: model_digest,
    })?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zk_audit_fp32::Statement;

    fn plan() -> Plan {
        Plan {
            run_id: [7; 32],
            round_id: 8,
            enrollment: Enrollment {
                client_id: 9,
                version: [1; 32],
                root: [2; 32],
                sample_count: 3,
            },
            initial_state: [3; 32],
            learning_rate_bits: 0.01_f32.to_bits(),
            momentum_bits: 0.9_f32.to_bits(),
            weight_decay_bits: 0.001_f32.to_bits(),
            batch_size: 2,
            epochs: vec![vec![2, 0, 1]],
        }
    }

    #[test]
    fn exact_epoch_coverage_including_short_batch() {
        let mut p = plan();
        assert_eq!(batches(&p).unwrap(), [&[2, 0][..], &[1][..]]);
        p.epochs[0] = vec![2, 0, 0];
        assert!(batches(&p).is_err());
        p.epochs[0] = vec![2, 0];
        assert!(batches(&p).is_err());
    }

    #[test]
    fn checks_order_parent_round_and_enrollment() {
        let p = plan();
        let context = Context {
            run_id: p.run_id,
            round_id: p.round_id,
            client_id: p.enrollment.client_id,
            batch_index: 0,
            parent: p.initial_state,
            batch: [4; 32],
            learning_rate_bits: p.learning_rate_bits,
            momentum_bits: p.momentum_bits,
            weight_decay_bits: p.weight_decay_bits,
        };
        let mut m = MemberStatement {
            training: Statement {
                context_digest: hash(&context_bytes(&context)),
                parent: p.initial_state,
                batch: context.batch,
                result: [5; 32],
                loss_bits: 0,
                sample_count: 2,
            },
            enrollment: p.enrollment.clone(),
            schedule_batch_digest: schedule_batch_digest(&context, &p.enrollment, &[2, 0], &hash),
            result_model: [6; 32],
        };
        assert!(check_batch(&p, 0, &[2, 0], p.initial_state, &m).is_ok());
        assert!(check_batch(&p, 0, &[0, 2], p.initial_state, &m).is_err());
        assert!(check_batch(&p, 0, &[2, 0], [1; 32], &m).is_err());
        assert!(check_batch(&p, 1, &[2, 0], p.initial_state, &m).is_err());
        m.enrollment.root[0] ^= 1;
        assert!(check_batch(&p, 0, &[2, 0], p.initial_state, &m).is_err());
    }
}
