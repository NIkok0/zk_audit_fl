use std::sync::OnceLock;

use anyhow::{ensure, Result};
use ark_crypto_primitives::{
    crh::{
        poseidon::{
            constraints::{CRHGadget, CRHParametersVar},
            CRH,
        },
        CRHScheme, CRHSchemeGadget,
    },
    sponge::poseidon::{find_poseidon_ark_and_mds, PoseidonConfig},
};
use ark_ff::{PrimeField, UniformRand};
use ark_r1cs_std::{alloc::AllocVar, boolean::Boolean, eq::EqGadget};
use ark_relations::r1cs::{ConstraintSystem, SynthesisMode};
use rand::rngs::OsRng;
use serde::{Deserialize, Serialize};

use crate::{
    cnn::{step, CLASSES, IMAGE_SIDE, PARAMETERS},
    r1cs::{bytes, scalar, Cs, Int, Scalar, SparseR1cs, Synth, Wire, PARAM_BITS, SCALE},
};

pub const SCHEMA: &str = "zk-audit-spartan.cnn-step.v1";
const MODEL_DOMAIN: u64 = 1;
const SAMPLE_DOMAIN: u64 = 2;
const VALUES_PER_FIELD: usize = 15; // 15 * 16 bits fit injectively in the scalar field.
pub const PIXELS: usize = IMAGE_SIDE * IMAGE_SIDE;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub round_id: u64,
    pub client_id: u64,
    pub sample_id: u64,
    pub learning_rate_q4: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingInput {
    pub pixels_q4: Vec<u8>,
    pub label: u8,
    pub model_before_q4: Vec<i16>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Witness {
    pub pixels_q4: Vec<u8>,
    pub label: u8,
    pub model_before_q4: Vec<i16>,
    pub sample_blind: String,
    pub before_blind: String,
    pub after_blind: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statement {
    pub schema: String,
    pub context: Context,
    pub sample_commitment: String,
    pub before_commitment: String,
    pub after_commitment: String,
}

#[derive(Serialize)]
pub struct Trace {
    pub logits_q4: Vec<i128>,
    pub gradient_q4: Vec<i128>,
    pub model_after_q4: Vec<i16>,
}

#[derive(Clone)]
struct Openings {
    sample: Scalar,
    before: Scalar,
    after: Scalar,
}

pub struct Built {
    pub matrices: SparseR1cs,
    pub witness: Vec<[u8; 32]>,
    pub assigned_public: Vec<[u8; 32]>,
}

fn poseidon() -> &'static PoseidonConfig<Scalar> {
    static CONFIG: OnceLock<PoseidonConfig<Scalar>> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let (ark, mds) =
            find_poseidon_ark_and_mds::<Scalar>(Scalar::MODULUS_BIT_SIZE.into(), 2, 8, 57, 0);
        PoseidonConfig::new(8, 57, 5, mds, ark, 2, 1)
    })
}

pub fn to_hex(value: &Scalar) -> String {
    bytes(value).iter().map(|b| format!("{b:02x}")).collect()
}

fn from_hex(text: &str) -> Result<Scalar> {
    ensure!(
        text.len() == 64
            && text
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "expected a canonical lowercase 32-byte little-endian scalar"
    );
    let mut encoded = [0_u8; 32];
    for (i, b) in encoded.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)?;
    }
    let value = Scalar::from_le_bytes_mod_order(&encoded);
    ensure!(bytes(&value) == encoded, "non-canonical scalar");
    Ok(value)
}

impl Context {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=SCALE as u8).contains(&self.learning_rate_q4),
            "learning_rate_q4 must be in 1..=16"
        );
        Ok(())
    }
}

impl Witness {
    pub fn new(input: TrainingInput) -> Result<Self> {
        let mut rng = OsRng;
        let witness = Self {
            pixels_q4: input.pixels_q4,
            label: input.label,
            model_before_q4: input.model_before_q4,
            sample_blind: to_hex(&Scalar::rand(&mut rng)),
            before_blind: to_hex(&Scalar::rand(&mut rng)),
            after_blind: to_hex(&Scalar::rand(&mut rng)),
        };
        witness.validate()?;
        Ok(witness)
    }

    fn validate(&self) -> Result<Openings> {
        ensure!(self.pixels_q4.len() == PIXELS, "expected {PIXELS} pixels");
        ensure!(
            self.pixels_q4.iter().all(|&p| p <= SCALE as u8),
            "pixels must be in 0..=16"
        );
        ensure!(usize::from(self.label) < CLASSES, "label out of range");
        ensure!(
            self.model_before_q4.len() == PARAMETERS,
            "expected {PARAMETERS} parameters"
        );
        Ok(Openings {
            sample: from_hex(&self.sample_blind)?,
            before: from_hex(&self.before_blind)?,
            after: from_hex(&self.after_blind)?,
        })
    }
}

impl Statement {
    pub fn public_inputs(&self) -> Result<Vec<Scalar>> {
        ensure!(self.schema == SCHEMA, "unknown circuit schema");
        self.context.validate()?;
        Ok(vec![
            from_hex(&self.sample_commitment)?,
            from_hex(&self.before_commitment)?,
            from_hex(&self.after_commitment)?,
            scalar(self.context.learning_rate_q4.into()),
            Scalar::from(self.context.round_id),
            Scalar::from(self.context.client_id),
            Scalar::from(self.context.sample_id),
        ])
    }
}

fn commitment_native(domain: u64, blind: Scalar, prefix: &[Scalar], integers: &[i16]) -> Scalar {
    let mut input = vec![Scalar::from(domain), blind];
    input.extend_from_slice(prefix);
    input.extend(integers.chunks(VALUES_PER_FIELD).map(|chunk| {
        chunk.iter().rev().fold(Scalar::from(0_u64), |acc, &value| {
            acc * Scalar::from(1_u64 << PARAM_BITS)
                + Scalar::from((i32::from(value) + (1 << (PARAM_BITS - 1))) as u64)
        })
    }));
    CRH::<Scalar>::evaluate(poseidon(), input).expect("fixed-length Poseidon input")
}

fn commitment_gadget(
    domain: u64,
    blind: &Wire,
    prefix: &[Wire],
    integers: &[Vec<Boolean<Scalar>>],
) -> Synth<Wire> {
    let mut input = vec![Wire::Constant(Scalar::from(domain)), blind.clone()];
    input.extend_from_slice(prefix);
    for chunk in integers.chunks(VALUES_PER_FIELD) {
        let bits: Vec<_> = chunk.iter().flatten().cloned().collect();
        input.push(Boolean::le_bits_to_fp(&bits)?);
    }
    CRHGadget::<Scalar>::evaluate(
        &CRHParametersVar {
            parameters: poseidon().clone(),
        },
        &input,
    )
}

pub fn prepare(context: &Context, witness: &Witness) -> Result<(Statement, Trace)> {
    context.validate()?;
    let blind = witness.validate()?;
    // Use the same integer operations without synthesizing constraints.
    let cs = Cs::None;
    let image: Vec<_> = witness
        .pixels_q4
        .iter()
        .map(|&v| Int::constant(v.into()))
        .collect();
    let labels: Vec<_> = (0..CLASSES)
        .map(|i| Int::constant(i128::from(i == usize::from(witness.label))))
        .collect();
    let before: Vec<_> = witness
        .model_before_q4
        .iter()
        .map(|&v| Int::constant(v.into()))
        .collect();
    let result = step(
        &cs,
        &image,
        &labels,
        &before,
        &Int::constant(context.learning_rate_q4.into()),
    )
    .map_err(|e| anyhow::anyhow!("CNN step does not fit circuit numeric bounds: {e}"))?;
    let after = result
        .updated
        .iter()
        .map(|v| i16::try_from(v.value))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| anyhow::anyhow!("updated parameter does not fit signed i16"))?;
    let sample: Vec<i16> = witness
        .pixels_q4
        .iter()
        .copied()
        .map(i16::from)
        .chain(std::iter::once(i16::from(witness.label)))
        .collect();
    let statement = Statement {
        schema: SCHEMA.into(),
        context: context.clone(),
        sample_commitment: to_hex(&commitment_native(
            SAMPLE_DOMAIN,
            blind.sample,
            &[
                Scalar::from(context.client_id),
                Scalar::from(context.sample_id),
            ],
            &sample,
        )),
        before_commitment: to_hex(&commitment_native(
            MODEL_DOMAIN,
            blind.before,
            &[],
            &witness.model_before_q4,
        )),
        after_commitment: to_hex(&commitment_native(MODEL_DOMAIN, blind.after, &[], &after)),
    };
    let trace = Trace {
        logits_q4: result.logits.iter().map(|v| v.value).collect(),
        gradient_q4: result.gradient.iter().map(|v| v.value).collect(),
        model_after_q4: after,
    };
    Ok((statement, trace))
}

fn synthesize(
    cs: &Cs,
    public: &[Scalar],
    context: &Context,
    witness: &Witness,
    blind: &Openings,
) -> Synth<()> {
    let sample_digest = Wire::new_input(cs.clone(), || Ok(public[0]))?;
    let before_digest = Wire::new_input(cs.clone(), || Ok(public[1]))?;
    let after_digest = Wire::new_input(cs.clone(), || Ok(public[2]))?;
    let lr = Int::input(cs, context.learning_rate_q4.into())?;
    // Round is bound by the proof transcript. Client and sample IDs also enter the commitment.
    let _round = Wire::new_input(cs.clone(), || Ok(public[4]))?;
    let client = Wire::new_input(cs.clone(), || Ok(public[5]))?;
    let sample = Wire::new_input(cs.clone(), || Ok(public[6]))?;
    lr.sub(&Int::constant(1)).unsigned(cs, 4)?;

    let image: Vec<_> = witness
        .pixels_q4
        .iter()
        .map(|&p| Int::witness(cs, p.into()))
        .collect::<Synth<_>>()?;
    for pixel in &image {
        pixel.unsigned(cs, 5)?;
        Int::constant(SCALE).sub(pixel).unsigned(cs, 5)?;
    }
    let label = Int::witness(cs, witness.label.into())?;
    let label_flags: Vec<_> = (0..CLASSES)
        .map(|i| {
            let is_label =
                Boolean::new_witness(cs.clone(), || Ok(usize::from(witness.label) == i))?;
            Ok(Int {
                wire: Boolean::le_bits_to_fp(&[is_label])?,
                value: i128::from(usize::from(witness.label) == i),
            })
        })
        .collect::<Synth<_>>()?;
    label_flags
        .iter()
        .fold(Wire::Constant(scalar(0)), |s, bit| s + &bit.wire)
        .enforce_equal(&Wire::Constant(scalar(1)))?;
    let index = label_flags
        .iter()
        .enumerate()
        .fold(Wire::Constant(scalar(0)), |s, (i, bit)| {
            s + &bit.wire * Scalar::from(i as u64)
        });
    index.enforce_equal(&label.wire)?;

    let parameters: Vec<_> = witness
        .model_before_q4
        .iter()
        .map(|&p| Int::witness(cs, p.into()))
        .collect::<Synth<_>>()?;
    let sample_bits = image
        .iter()
        .chain(std::iter::once(&label))
        .map(|x| x.signed(cs, PARAM_BITS))
        .collect::<Synth<Vec<_>>>()?;
    let before_bits = parameters
        .iter()
        .map(|x| x.signed(cs, PARAM_BITS))
        .collect::<Synth<Vec<_>>>()?;
    let result = step(cs, &image, &label_flags, &parameters, &lr)?;
    let after_bits = result
        .updated
        .iter()
        .map(|x| x.signed(cs, PARAM_BITS))
        .collect::<Synth<Vec<_>>>()?;

    let sample_blind = Wire::new_witness(cs.clone(), || Ok(blind.sample))?;
    let before_blind = Wire::new_witness(cs.clone(), || Ok(blind.before))?;
    let after_blind = Wire::new_witness(cs.clone(), || Ok(blind.after))?;
    commitment_gadget(
        SAMPLE_DOMAIN,
        &sample_blind,
        &[client, sample],
        &sample_bits,
    )?
    .enforce_equal(&sample_digest)?;
    commitment_gadget(MODEL_DOMAIN, &before_blind, &[], &before_bits)?
        .enforce_equal(&before_digest)?;
    commitment_gadget(MODEL_DOMAIN, &after_blind, &[], &after_bits)?.enforce_equal(&after_digest)
}

pub fn build() -> Result<Built> {
    let cs = ConstraintSystem::new_ref();
    cs.set_mode(SynthesisMode::Setup);
    let dummy = Witness {
        pixels_q4: vec![0; PIXELS],
        label: 0,
        model_before_q4: vec![0; PARAMETERS],
        sample_blind: String::new(),
        before_blind: String::new(),
        after_blind: String::new(),
    };
    let context = Context {
        round_id: 0,
        client_id: 0,
        sample_id: 0,
        learning_rate_q4: 1,
    };
    let blind = Openings {
        sample: scalar(0),
        before: scalar(0),
        after: scalar(0),
    };
    synthesize(&cs, &[scalar(0); 7], &context, &dummy, &blind)?;
    finish(cs)
}

pub fn build_with_witness(statement: &Statement, witness: &Witness) -> Result<Built> {
    let cs = ConstraintSystem::new_ref();
    synthesize(
        &cs,
        &statement.public_inputs()?,
        &statement.context,
        witness,
        &witness.validate()?,
    )?;
    ensure!(
        cs.is_satisfied()?,
        "CNN witness does not satisfy the public statement or numeric bounds"
    );
    finish(cs)
}

fn finish(cs: Cs) -> Result<Built> {
    cs.finalize();
    let matrices = SparseR1cs::from_ark(cs.to_matrices().expect("matrices are enabled"));
    let cs = cs.borrow().expect("constraint system exists");
    Ok(Built {
        matrices,
        witness: cs.witness_assignment.iter().map(bytes).collect(),
        assigned_public: cs.instance_assignment.iter().skip(1).map(bytes).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_matches_live_inputs_and_rejects_a_changed_witness() {
        let context = Context {
            round_id: 17,
            client_id: 2,
            sample_id: 42,
            learning_rate_q4: 8,
        };
        let mut witness = Witness {
            pixels_q4: vec![3; PIXELS],
            label: 9,
            model_before_q4: vec![1; PARAMETERS],
            sample_blind: to_hex(&scalar(11)),
            before_blind: to_hex(&scalar(21)),
            after_blind: to_hex(&scalar(31)),
        };
        let (statement, trace) = prepare(&context, &witness).unwrap();
        assert_eq!(trace.model_after_q4.len(), PARAMETERS);
        let setup = build().unwrap();
        let assigned = build_with_witness(&statement, &witness).unwrap();
        assert!(setup.matrices == assigned.matrices);
        witness.pixels_q4[0] += 1;
        assert!(build_with_witness(&statement, &witness).is_err());
    }
}
