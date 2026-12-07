use serde::{Deserialize, Serialize};

use crate::{context_bytes, run, Job, Sample, State, Statement, Trace, CLASSES, PIXELS};

type Digest = [u8; 32];

const LEAF: &[u8] = b"zk-audit-fl/mnist-dataset/leaf/v1";
const NODE: &[u8] = b"zk-audit-fl/mnist-dataset/node/v1";
const EMPTY: &[u8] = b"zk-audit-fl/mnist-dataset/padding/v1";
const EPOCH_BATCH: &[u8] = b"zk-audit-fl/mnist-dataset/scheduled-batch/v1";
const MAX_DATASET: usize = 1 << 20;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Enrollment {
    pub client_id: u64,
    pub version: [u8; 32],
    pub root: Digest,
    pub sample_count: u32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Path {
    pub slot: u32,
    pub siblings: Vec<Digest>,
}

#[derive(Serialize, Deserialize)]
pub struct MemberJob {
    pub training: Job,
    pub enrollment: Enrollment,
    pub paths: Vec<Path>,
}

#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MemberStatement {
    pub training: Statement,
    pub enrollment: Enrollment,
    pub schedule_batch_digest: Digest,
    pub result_model: Digest,
}

fn leaf(
    client_id: u64,
    version: &Digest,
    slot: u32,
    sample: &Sample,
    hash: &impl Fn(&[u8]) -> Digest,
) -> Digest {
    let mut bytes = LEAF.to_vec();
    bytes.extend_from_slice(&client_id.to_le_bytes());
    bytes.extend_from_slice(version);
    bytes.extend_from_slice(&slot.to_le_bytes());
    bytes.extend_from_slice(&sample.index.to_le_bytes());
    bytes.push(sample.label);
    bytes.extend_from_slice(&sample.pixels);
    hash(&bytes)
}

fn node(left: &Digest, right: &Digest, hash: &impl Fn(&[u8]) -> Digest) -> Digest {
    let mut bytes = NODE.to_vec();
    bytes.extend_from_slice(left);
    bytes.extend_from_slice(right);
    hash(&bytes)
}

pub fn register(
    client_id: u64,
    version: Digest,
    samples: &[Sample],
    hash: impl Fn(&[u8]) -> Digest,
) -> Result<(Enrollment, Vec<Path>), &'static str> {
    if !(1..=MAX_DATASET).contains(&samples.len())
        || samples
            .iter()
            .any(|s| s.pixels.len() != PIXELS || usize::from(s.label) >= CLASSES)
    {
        return Err("invalid registration samples");
    }
    let mut indices = std::collections::BTreeSet::new();
    if samples.iter().any(|s| !indices.insert(s.index)) {
        return Err("duplicate registration sample index");
    }
    let width = samples.len().next_power_of_two();
    let mut leaves: Vec<_> = samples
        .iter()
        .enumerate()
        .map(|(i, s)| leaf(client_id, &version, i as u32, s, &hash))
        .collect();
    leaves.resize(width, hash(EMPTY));
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        let next = levels
            .last()
            .unwrap()
            .chunks_exact(2)
            .map(|pair| node(&pair[0], &pair[1], &hash))
            .collect();
        levels.push(next);
    }
    let root = levels.last().unwrap()[0];
    let paths = (0..samples.len())
        .map(|slot| {
            let siblings = levels[..levels.len() - 1]
                .iter()
                .enumerate()
                .map(|(depth, level)| level[(slot >> depth) ^ 1])
                .collect();
            Path {
                slot: slot as u32,
                siblings,
            }
        })
        .collect();
    Ok((
        Enrollment {
            client_id,
            version,
            root,
            sample_count: samples.len() as u32,
        },
        paths,
    ))
}

pub fn verify(
    enrollment: &Enrollment,
    sample: &Sample,
    path: &Path,
    hash: &impl Fn(&[u8]) -> Digest,
) -> bool {
    let count = enrollment.sample_count as usize;
    if !(1..=MAX_DATASET).contains(&count)
        || path.slot >= enrollment.sample_count
        || path.siblings.len() != count.next_power_of_two().trailing_zeros() as usize
        || sample.pixels.len() != PIXELS
        || usize::from(sample.label) >= CLASSES
    {
        return false;
    }
    let mut current = leaf(
        enrollment.client_id,
        &enrollment.version,
        path.slot,
        sample,
        hash,
    );
    for (depth, sibling) in path.siblings.iter().enumerate() {
        current = if (path.slot >> depth) & 1 == 0 {
            node(&current, sibling, hash)
        } else {
            node(sibling, &current, hash)
        };
    }
    current == enrollment.root
}

/// Binds the ordered registered slots to this training context and registration.
pub fn schedule_batch_digest(
    context: &crate::Context,
    enrollment: &Enrollment,
    slots: &[u32],
    hash: &impl Fn(&[u8]) -> Digest,
) -> Digest {
    let mut bytes = EPOCH_BATCH.to_vec();
    bytes.extend_from_slice(&hash(&context_bytes(context)));
    bytes.extend_from_slice(&enrollment.version);
    bytes.extend_from_slice(&enrollment.root);
    bytes.extend_from_slice(&enrollment.sample_count.to_le_bytes());
    bytes.extend_from_slice(&(slots.len() as u32).to_le_bytes());
    for slot in slots {
        bytes.extend_from_slice(&slot.to_le_bytes());
    }
    hash(&bytes)
}

pub fn run_member(
    job: MemberJob,
    hash: impl Fn(&[u8]) -> Digest,
) -> Result<(MemberStatement, State, Trace), &'static str> {
    if job.training.context.client_id != job.enrollment.client_id
        || job.training.samples.len() != job.paths.len()
    {
        return Err("registration client or path count mismatch");
    }
    let mut seen = std::collections::BTreeSet::new();
    for (sample, path) in job.training.samples.iter().zip(&job.paths) {
        if !seen.insert(path.slot) || !verify(&job.enrollment, sample, path, &hash) {
            return Err("duplicate slot or invalid dataset membership");
        }
    }
    let slots: Vec<_> = job.paths.iter().map(|path| path.slot).collect();
    let schedule_batch_digest =
        schedule_batch_digest(&job.training.context, &job.enrollment, &slots, &hash);
    let (training, state, trace) = run(job.training, &hash)?;
    let result_model = hash(&crate::model_bytes(&state.parameters));
    Ok((
        MemberStatement {
            training,
            enrollment: job.enrollment,
            schedule_batch_digest,
            result_model,
        },
        state,
        trace,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn sha(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    #[test]
    fn rejects_changed_image_label_client_version_and_path() {
        let mut samples: Vec<_> = (0..3)
            .map(|i| Sample {
                index: u64::from(i),
                pixels: vec![i; PIXELS],
                label: i,
            })
            .collect();
        let (enrollment, paths) = register(12, [7; 32], &samples, sha).unwrap();
        for (sample, path) in samples.iter().zip(&paths) {
            assert!(verify(&enrollment, sample, path, &sha));
        }
        let mut other = enrollment.clone();
        other.client_id += 1;
        assert!(!verify(&other, &samples[1], &paths[1], &sha));
        other = enrollment.clone();
        other.version[0] ^= 1;
        assert!(!verify(&other, &samples[1], &paths[1], &sha));
        assert!(!verify(&enrollment, &samples[1], &paths[0], &sha));
        let mut padding = paths[2].clone();
        padding.slot = 3;
        assert!(!verify(&enrollment, &samples[2], &padding, &sha));

        samples[1].pixels[0] ^= 1;
        assert!(!verify(&enrollment, &samples[1], &paths[1], &sha));
        samples[1].pixels[0] ^= 1;
        samples[1].label ^= 1;
        assert!(!verify(&enrollment, &samples[1], &paths[1], &sha));
    }
}
