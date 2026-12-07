use anyhow::{anyhow, Result};
use ark_ff::{BigInteger, Fp256, MontBackend, MontConfig, PrimeField};
use ark_r1cs_std::{
    alloc::AllocVar, boolean::Boolean, eq::EqGadget, fields::fp::FpVar, select::CondSelectGadget,
};
use ark_relations::r1cs::{ConstraintMatrices, ConstraintSystemRef, Matrix, SynthesisError};
use libspartan::Instance;
use serde::Serialize;

pub const MODULUS: &str =
    "7237005577332262213973186563042994240857116359379907606001950938285454250989";

#[derive(MontConfig)]
#[modulus = "7237005577332262213973186563042994240857116359379907606001950938285454250989"]
#[generator = "2"]
pub struct ScalarConfig;

pub type Scalar = Fp256<MontBackend<ScalarConfig, 4>>;
pub type Wire = FpVar<Scalar>;
pub type Cs = ConstraintSystemRef<Scalar>;
pub type Synth<T> = std::result::Result<T, SynthesisError>;
pub const SCALE: i128 = 16;
pub const PARAM_BITS: usize = 16;
const INTERMEDIATE_BITS: usize = 40;

pub fn scalar(value: i128) -> Scalar {
    let magnitude = Scalar::from(value.unsigned_abs());
    if value < 0 {
        -magnitude
    } else {
        magnitude
    }
}

pub fn bytes(value: &Scalar) -> [u8; 32] {
    value.into_bigint().to_bytes_le().try_into().unwrap()
}

#[derive(Clone)]
pub struct Int {
    pub wire: Wire,
    pub value: i128,
}

impl Int {
    pub fn constant(value: i128) -> Self {
        Self {
            wire: Wire::Constant(scalar(value)),
            value,
        }
    }

    pub fn witness(cs: &Cs, value: i128) -> Synth<Self> {
        if cs.is_none() {
            return Ok(Self::constant(value));
        }
        Ok(Self {
            wire: Wire::new_witness(cs.clone(), || Ok(scalar(value)))?,
            value,
        })
    }

    pub fn input(cs: &Cs, value: i128) -> Synth<Self> {
        Ok(Self {
            wire: Wire::new_input(cs.clone(), || Ok(scalar(value)))?,
            value,
        })
    }

    pub fn add(&self, rhs: &Self) -> Self {
        Self {
            wire: &self.wire + &rhs.wire,
            value: self.value + rhs.value,
        }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        Self {
            wire: &self.wire - &rhs.wire,
            value: self.value - rhs.value,
        }
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        Self {
            wire: &self.wire * &rhs.wire,
            value: self.value * rhs.value,
        }
    }

    pub fn unsigned(&self, cs: &Cs, bits: usize) -> Synth<Vec<Boolean<Scalar>>> {
        if cs.is_none() && !(0..(1 << bits)).contains(&self.value) {
            return Err(SynthesisError::Unsatisfiable);
        }
        let bits = (0..bits)
            .map(|i| {
                let bit = (self.value >> i) & 1 == 1;
                if cs.is_none() {
                    Ok(Boolean::constant(bit))
                } else {
                    Boolean::new_witness(cs.clone(), || Ok(bit))
                }
            })
            .collect::<Synth<Vec<_>>>()?;
        Boolean::le_bits_to_fp(&bits)?.enforce_equal(&self.wire)?;
        Ok(bits)
    }

    // Return bits of v + 2^(n-1), giving a unique signed representation.
    pub fn signed(&self, cs: &Cs, bits: usize) -> Synth<Vec<Boolean<Scalar>>> {
        self.add(&Self::constant(1 << (bits - 1)))
            .unsigned(cs, bits)
    }

    pub fn rescale(&self, cs: &Cs) -> Synth<Self> {
        let quotient = Self::witness(cs, self.value.div_euclid(SCALE))?;
        let remainder = Self::witness(cs, self.value.rem_euclid(SCALE))?;
        quotient.signed(cs, INTERMEDIATE_BITS)?;
        remainder.unsigned(cs, 4)?;
        let rebuilt = &quotient.wire * scalar(SCALE) + remainder.wire;
        rebuilt.enforce_equal(&self.wire)?;
        Ok(quotient)
    }

    pub fn gt(&self, cs: &Cs, rhs: &Self) -> Synth<Boolean<Scalar>> {
        let difference = self.sub(rhs).sub(&Self::constant(1));
        let bits = difference.signed(cs, INTERMEDIATE_BITS + 2)?;
        Ok(bits[INTERMEDIATE_BITS + 1].clone())
    }

    pub fn select(flag: &Boolean<Scalar>, flag_value: bool, yes: &Self, no: &Self) -> Synth<Self> {
        Ok(Self {
            wire: Wire::conditionally_select(flag, &yes.wire, &no.wire)?,
            value: if flag_value { yes.value } else { no.value },
        })
    }
}

pub fn sum(terms: impl IntoIterator<Item = Int>) -> Int {
    terms
        .into_iter()
        .fold(Int::constant(0), |acc, term| acc.add(&term))
}

#[derive(Serialize, Eq, PartialEq)]
pub struct SparseR1cs {
    pub constraints: usize,
    pub private_variables: usize,
    pub public_inputs: usize,
    // Column order is [private variables, constant 1, public inputs].
    pub a: Vec<Entry>,
    pub b: Vec<Entry>,
    pub c: Vec<Entry>,
}

type Entry = (usize, usize, [u8; 32]);

impl SparseR1cs {
    pub fn from_ark(m: ConstraintMatrices<Scalar>) -> Self {
        let remap = |matrix: Matrix<Scalar>| {
            matrix
                .into_iter()
                .enumerate()
                .flat_map(|(row, values)| {
                    values.into_iter().map(move |(coefficient, col)| {
                        let col = if col < m.num_instance_variables {
                            m.num_witness_variables + col
                        } else {
                            col - m.num_instance_variables
                        };
                        (row, col, bytes(&coefficient))
                    })
                })
                .collect()
        };
        Self {
            constraints: m.num_constraints,
            private_variables: m.num_witness_variables,
            public_inputs: m.num_instance_variables - 1,
            a: remap(m.a),
            b: remap(m.b),
            c: remap(m.c),
        }
    }

    pub fn instance(&self) -> Result<Instance> {
        Instance::new(
            self.constraints,
            self.private_variables,
            self.public_inputs,
            &self.a,
            &self.b,
            &self.c,
        )
        .map_err(|e| anyhow!("Spartan R1CS conversion failed: {e:?}"))
    }

    pub fn max_nonzero(&self) -> usize {
        self.a.len().max(self.b.len()).max(self.c.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_relations::r1cs::ConstraintSystem;

    #[test]
    fn signed_division_rounds_toward_negative_infinity() {
        let cs = ConstraintSystem::new_ref();
        let quotient = Int::witness(&cs, -17).unwrap().rescale(&cs).unwrap();
        assert_eq!(quotient.value, -2);
        assert!(cs.is_satisfied().unwrap());
    }
}
