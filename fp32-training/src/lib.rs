use serde::{Deserialize, Serialize};

mod cnn;
pub mod fedavg;
pub mod membership;

pub const PARAMETERS: usize = 206_922;
pub const PIXELS: usize = 28 * 28;
pub const CLASSES: usize = 10;
pub const MAX_BATCH: usize = 128;
pub const STEP_SCHEMA: &[u8] = b"zk-audit-fl/fp32-mnist-cnn/batch-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Context {
    pub run_id: [u8; 32],
    pub round_id: u64,
    pub client_id: u64,
    pub batch_index: u64,
    pub parent: [u8; 32],
    pub batch: [u8; 32],
    pub learning_rate_bits: u32,
    pub momentum_bits: u32,
    pub weight_decay_bits: u32,
}

#[derive(Serialize, Deserialize)]
pub struct Sample {
    pub index: u64,
    pub pixels: Vec<u8>,
    pub label: u8,
}

#[derive(Serialize, Deserialize)]
pub struct State {
    pub parameters: Vec<f32>,
    pub momentum: Option<Vec<f32>>,
}

#[derive(Serialize, Deserialize)]
pub struct Job {
    pub context: Context,
    pub state: State,
    pub samples: Vec<Sample>,
}

#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Statement {
    pub context_digest: [u8; 32],
    pub parent: [u8; 32],
    pub batch: [u8; 32],
    pub result: [u8; 32],
    pub loss_bits: u32,
    pub sample_count: u32,
}

pub struct Trace {
    pub logits: Vec<f32>,
    pub gradients: Vec<f32>,
}

fn finite(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite())
}

pub fn model_bytes(parameters: &[f32]) -> Vec<u8> {
    let mut data = b"zk-audit-fl/fp32-model/v1".to_vec();
    data.reserve(4 * parameters.len());
    for parameter in parameters {
        data.extend_from_slice(&parameter.to_le_bytes());
    }
    data
}

pub fn state_bytes(state: &State) -> Vec<u8> {
    let mut data = Vec::with_capacity(64 + 8 * PARAMETERS);
    data.extend_from_slice(b"zk-audit-fl/fp32-state/v1");
    data.push(u8::from(state.momentum.is_some()));
    for value in state
        .parameters
        .iter()
        .chain(state.momentum.iter().flatten())
    {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data
}

pub fn batch_bytes(samples: &[Sample]) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(b"zk-audit-fl/mnist-batch/v1");
    data.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.index.to_le_bytes());
        data.push(sample.label);
        data.extend_from_slice(&sample.pixels);
    }
    data
}

pub fn context_bytes(context: &Context) -> Vec<u8> {
    let mut data = STEP_SCHEMA.to_vec();
    data.extend_from_slice(&context.run_id);
    for value in [context.round_id, context.client_id, context.batch_index] {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data.extend_from_slice(&context.parent);
    data.extend_from_slice(&context.batch);
    for value in [
        context.learning_rate_bits,
        context.momentum_bits,
        context.weight_decay_bits,
    ] {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data
}

fn validate(job: &Job) -> Result<(), &'static str> {
    let c = &job.context;
    let lr = f32::from_bits(c.learning_rate_bits);
    let momentum = f32::from_bits(c.momentum_bits);
    let decay = f32::from_bits(c.weight_decay_bits);
    if !(lr.is_finite()
        && lr > 0.0
        && (0.0..1.0).contains(&momentum)
        && decay.is_finite()
        && decay >= 0.0)
    {
        return Err("invalid optimizer hyperparameters");
    }
    if job.state.parameters.len() != PARAMETERS || !finite(&job.state.parameters) {
        return Err("invalid model parameters");
    }
    if job
        .state
        .momentum
        .as_ref()
        .is_some_and(|m| m.len() != PARAMETERS || !finite(m))
        || (job.state.momentum.is_some() != (c.batch_index > 0 && momentum != 0.0))
    {
        return Err("invalid momentum state for this batch index");
    }
    if !(1..=MAX_BATCH).contains(&job.samples.len())
        || job
            .samples
            .iter()
            .any(|s| s.pixels.len() != PIXELS || usize::from(s.label) >= CLASSES)
    {
        return Err("invalid MNIST batch");
    }
    Ok(())
}

pub fn run(
    job: Job,
    hash: impl Fn(&[u8]) -> [u8; 32],
) -> Result<(Statement, State, Trace), &'static str> {
    validate(&job)?;
    let context = job.context;
    let parent = hash(&state_bytes(&job.state));
    let batch = hash(&batch_bytes(&job.samples));
    if parent != context.parent || batch != context.batch {
        return Err("batch or parent commitment mismatch");
    }
    let batch_size = job.samples.len();
    let count = batch_size as f32;
    let mut gradients = vec![0.0; PARAMETERS];
    let mut logits = Vec::with_capacity(batch_size * CLASSES);
    let mut loss = 0.0;
    let mut state = job.state;
    for sample in &job.samples {
        let (sample_logits, sample_loss) =
            cnn::accumulate(&state.parameters, sample, count, &mut gradients);
        logits.extend(sample_logits);
        loss += sample_loss;
    }
    loss /= count;
    if !loss.is_finite() || !finite(&logits) || !finite(&gradients) {
        return Err("non-finite forward or backward result");
    }
    let lr = f32::from_bits(context.learning_rate_bits);
    let mu = f32::from_bits(context.momentum_bits);
    let wd = f32::from_bits(context.weight_decay_bits);
    let mut next_buffer = (mu != 0.0).then(|| Vec::with_capacity(PARAMETERS));
    for (j, parameter) in state.parameters.iter_mut().enumerate() {
        let mut direction = gradients[j];
        if wd != 0.0 {
            direction += wd * *parameter;
        }
        if let Some(buffer) = &mut next_buffer {
            if let Some(previous) = &state.momentum {
                direction += mu * previous[j];
            }
            buffer.push(direction);
        }
        *parameter -= lr * direction;
    }
    state.momentum = next_buffer;
    if !finite(&state.parameters) || state.momentum.as_ref().is_some_and(|m| !finite(m)) {
        return Err("non-finite optimizer state");
    }
    let statement = Statement {
        context_digest: hash(&context_bytes(&context)),
        parent,
        batch,
        result: hash(&state_bytes(&state)),
        loss_bits: loss.to_bits(),
        sample_count: batch_size as u32,
    };
    Ok((statement, state, Trace { logits, gradients }))
}
