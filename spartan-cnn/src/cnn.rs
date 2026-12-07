use ark_r1cs_std::boolean::Boolean;

use crate::r1cs::{sum, Cs, Int, Scalar, Synth, SCALE};

pub const IMAGE_SIDE: usize = 8;
pub const CLASSES: usize = 10;
const FILTER: usize = 3;
const CHANNELS: usize = 2;
const HIDDEN: usize = 4;
const FLAT: usize = CHANNELS * (IMAGE_SIDE / 4) * (IMAGE_SIDE / 4);
pub const PARAMETERS: usize = (FILTER * FILTER + 1) * CHANNELS
    + (CHANNELS * FILTER * FILTER + 1) * CHANNELS
    + (FLAT + 1) * HIDDEN
    + (HIDDEN + 1) * CLASSES;

struct Gate {
    bit: Boolean<Scalar>,
    active: bool,
}

impl Gate {
    fn greater(cs: &Cs, a: &Int, b: &Int) -> Synth<Self> {
        Ok(Self {
            bit: a.gt(cs, b)?,
            active: a.value > b.value,
        })
    }

    fn select(&self, yes: &Int, no: &Int) -> Synth<Int> {
        Int::select(&self.bit, self.active, yes, no)
    }

    fn backward(&self, delta: &Int) -> Synth<Int> {
        self.select(delta, &Int::constant(0))
    }
}

struct Layer<'a> {
    weights: &'a [Int],
    bias: &'a [Int],
    // Every output uses these (input index, weight index) pairs.
    connections: Vec<Vec<(usize, usize)>>,
    outputs_per_channel: usize,
}

impl<'a> Layer<'a> {
    fn convolution(parameters: &'a [Int], side: usize, in_channels: usize) -> Self {
        let (weights, bias) = parameters.split_at(CHANNELS * in_channels * FILTER * FILTER);
        let mut connections = Vec::with_capacity(CHANNELS * side * side);
        for out in 0..CHANNELS {
            for y in 0..side {
                for x in 0..side {
                    let mut pairs = Vec::new();
                    for channel in 0..in_channels {
                        for ky in 0..FILTER {
                            for kx in 0..FILTER {
                                let iy = (y + ky).wrapping_sub(1);
                                let ix = (x + kx).wrapping_sub(1);
                                if iy < side && ix < side {
                                    let input = (channel * side + iy) * side + ix;
                                    let weight =
                                        ((out * in_channels + channel) * FILTER + ky) * FILTER + kx;
                                    pairs.push((input, weight));
                                }
                            }
                        }
                    }
                    connections.push(pairs);
                }
            }
        }
        Self {
            weights,
            bias,
            connections,
            outputs_per_channel: side * side,
        }
    }

    fn dense(parameters: &'a [Int], inputs: usize, outputs: usize) -> Self {
        let (weights, bias) = parameters.split_at(inputs * outputs);
        let connections = (0..outputs)
            .map(|out| (0..inputs).map(|i| (i, out * inputs + i)).collect())
            .collect();
        Self {
            weights,
            bias,
            connections,
            outputs_per_channel: 1,
        }
    }

    fn forward(&self, cs: &Cs, input: &[Int]) -> Synth<Vec<Int>> {
        self.connections
            .iter()
            .enumerate()
            .map(|(out, pairs)| {
                let raw = sum(pairs.iter().map(|&(i, w)| input[i].mul(&self.weights[w])));
                Ok(raw
                    .rescale(cs)?
                    .add(&self.bias[out / self.outputs_per_channel]))
            })
            .collect()
    }

    fn backward(
        &self,
        cs: &Cs,
        input: &[Int],
        delta: &[Int],
        differentiate_input: bool,
    ) -> Synth<(Vec<Int>, Vec<Int>)> {
        let mut dw = vec![Int::constant(0); self.weights.len()];
        let mut db = vec![Int::constant(0); self.bias.len()];
        let mut dx = vec![Int::constant(0); if differentiate_input { input.len() } else { 0 }];
        for (out, (pairs, d)) in self.connections.iter().zip(delta).enumerate() {
            let channel = out / self.outputs_per_channel;
            db[channel] = db[channel].add(d);
            for &(i, w) in pairs {
                dw[w] = dw[w].add(&input[i].mul(d));
                if differentiate_input {
                    dx[i] = dx[i].add(&self.weights[w].mul(d));
                }
            }
        }
        let mut gradient = dw
            .iter()
            .map(|v| v.rescale(cs))
            .collect::<Synth<Vec<_>>>()?;
        gradient.extend(db);
        let dx = dx
            .iter()
            .map(|v| v.rescale(cs))
            .collect::<Synth<Vec<_>>>()?;
        Ok((gradient, dx))
    }
}

fn relu(cs: &Cs, input: &[Int]) -> Synth<(Vec<Int>, Vec<Gate>)> {
    let zero = Int::constant(0);
    input
        .iter()
        .map(|x| {
            let gate = Gate::greater(cs, x, &zero)?;
            Ok((gate.select(x, &zero)?, gate))
        })
        .collect::<Synth<Vec<_>>>()
        .map(|pairs| pairs.into_iter().unzip())
}

// The winner is the first element in row-major order on ties.
struct PoolWindow {
    indices: [usize; 4],
    first: Gate,
    second: Gate,
    lower: Gate,
}

fn max_pool(cs: &Cs, input: &[Int], side: usize) -> Synth<(Vec<Int>, Vec<PoolWindow>)> {
    let mut values = Vec::new();
    let mut windows = Vec::new();
    for channel in 0..CHANNELS {
        for y in (0..side).step_by(2) {
            for x in (0..side).step_by(2) {
                let i = (channel * side + y) * side + x;
                let indices = [i, i + 1, i + side, i + side + 1];
                let [a, b, c, d] = indices.map(|j| &input[j]);
                let first = Gate::greater(cs, b, a)?;
                let second = Gate::greater(cs, d, c)?;
                let upper_value = first.select(b, a)?;
                let lower_value = second.select(d, c)?;
                let lower = Gate::greater(cs, &lower_value, &upper_value)?;
                values.push(lower.select(&lower_value, &upper_value)?);
                windows.push(PoolWindow {
                    indices,
                    first,
                    second,
                    lower,
                });
            }
        }
    }
    Ok((values, windows))
}

fn unpool(windows: &[PoolWindow], delta: &[Int]) -> Synth<Vec<Int>> {
    let mut result = vec![Int::constant(0); windows.len() * 4];
    for (window, value) in windows.iter().zip(delta) {
        let lower = window.lower.backward(value)?;
        let upper = value.sub(&lower);
        let b = window.first.backward(&upper)?;
        let d = window.second.backward(&lower)?;
        let [ai, bi, ci, di] = window.indices;
        result[ai] = upper.sub(&b);
        result[bi] = b;
        result[ci] = lower.sub(&d);
        result[di] = d;
    }
    Ok(result)
}

fn relu_backward(gates: &[Gate], delta: &[Int]) -> Synth<Vec<Int>> {
    gates
        .iter()
        .zip(delta)
        .map(|(g, d)| g.backward(d))
        .collect()
}

pub struct Step {
    pub logits: Vec<Int>,
    pub gradient: Vec<Int>,
    pub updated: Vec<Int>,
}

// All trainable weights and biases participate in forward propagation and SGD.
pub fn step(cs: &Cs, image: &[Int], y: &[Int], parameters: &[Int], lr: &Int) -> Synth<Step> {
    let (p1, rest) = parameters.split_at((FILTER * FILTER + 1) * CHANNELS);
    let (p2, rest) = rest.split_at((CHANNELS * FILTER * FILTER + 1) * CHANNELS);
    let (p3, p4) = rest.split_at((FLAT + 1) * HIDDEN);
    let conv1 = Layer::convolution(p1, IMAGE_SIDE, 1);
    let conv2 = Layer::convolution(p2, IMAGE_SIDE / 2, CHANNELS);
    let dense1 = Layer::dense(p3, FLAT, HIDDEN);
    let dense2 = Layer::dense(p4, HIDDEN, CLASSES);

    let (a1, r1) = relu(cs, &conv1.forward(cs, image)?)?;
    let (m1, pool1) = max_pool(cs, &a1, IMAGE_SIDE)?;
    let (a2, r2) = relu(cs, &conv2.forward(cs, &m1)?)?;
    let (m2, pool2) = max_pool(cs, &a2, IMAGE_SIDE / 2)?;
    let (a3, r3) = relu(cs, &dense1.forward(cs, &m2)?)?;
    let logits = dense2.forward(cs, &a3)?;
    let scale = Int::constant(SCALE);
    let residual: Vec<_> = logits
        .iter()
        .zip(y)
        .map(|(p, t)| p.sub(&t.mul(&scale)))
        .collect();

    let (g4, d3) = dense2.backward(cs, &a3, &residual, true)?;
    let (g3, d2) = dense1.backward(cs, &m2, &relu_backward(&r3, &d3)?, true)?;
    let (g2, d1) = conv2.backward(cs, &m1, &relu_backward(&r2, &unpool(&pool2, &d2)?)?, true)?;
    let (g1, _) = conv1.backward(
        cs,
        image,
        &relu_backward(&r1, &unpool(&pool1, &d1)?)?,
        false,
    )?;

    let gradient: Vec<_> = [g1, g2, g3, g4].into_iter().flatten().collect();
    let updated = parameters
        .iter()
        .zip(&gradient)
        .map(|(p, g)| Ok(p.sub(&lr.mul(g).rescale(cs)?)))
        .collect::<Synth<_>>()?;
    Ok(Step {
        logits,
        gradient,
        updated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_relations::r1cs::ConstraintSystem;

    #[test]
    fn hand_calculated_forward_backward_and_update() {
        let cs = ConstraintSystem::new_ref();
        let conv2_start = (FILTER * FILTER + 1) * CHANNELS;
        let dense1_start = conv2_start + (CHANNELS * FILTER * FILTER + 1) * CHANNELS;
        let dense2_start = dense1_start + (FLAT + 1) * HIDDEN;
        let active_weights = [4, conv2_start + 4, dense1_start, dense2_start];
        let image = (0..IMAGE_SIDE * IMAGE_SIDE)
            .map(|i| Int::witness(&cs, if i == 0 { SCALE } else { 0 }).unwrap())
            .collect::<Vec<_>>();
        let labels = (0..CLASSES)
            .map(|i| Int::witness(&cs, i128::from(i == 1)).unwrap())
            .collect::<Vec<_>>();
        let parameters = (0..PARAMETERS)
            .map(|i| {
                Int::witness(
                    &cs,
                    if active_weights.contains(&i) {
                        SCALE
                    } else {
                        0
                    },
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let lr = Int::input(&cs, 4).unwrap();
        let result = step(&cs, &image, &labels, &parameters, &lr).unwrap();

        let mut logits = vec![0; CLASSES];
        logits[0] = SCALE;
        let mut gradient = vec![0; PARAMETERS];
        for index in active_weights {
            gradient[index] = SCALE;
        }
        for index in [
            CHANNELS * FILTER * FILTER,
            conv2_start + CHANNELS * CHANNELS * FILTER * FILTER,
            dense1_start + FLAT * HIDDEN,
            dense2_start + HIDDEN * CLASSES,
        ] {
            gradient[index] = SCALE;
        }
        gradient[dense2_start + HIDDEN] = -SCALE;
        gradient[dense2_start + HIDDEN * CLASSES + 1] = -SCALE;

        assert_eq!(
            result.logits.iter().map(|x| x.value).collect::<Vec<_>>(),
            logits
        );
        assert_eq!(
            result.gradient.iter().map(|x| x.value).collect::<Vec<_>>(),
            gradient
        );
        for ((before, after), gradient) in parameters.iter().zip(result.updated).zip(gradient) {
            assert_eq!(after.value, before.value - gradient / 4);
        }
        assert!(cs.is_satisfied().unwrap());
    }

    #[test]
    fn max_pool_routes_ties_to_first_position() {
        let cs = ConstraintSystem::new_ref();
        let input: Vec<_> = [2, 2, 1, 2, -1, -2, -3, -4]
            .into_iter()
            .map(|x| Int::witness(&cs, x).unwrap())
            .collect();
        let (pooled, choices) = max_pool(&cs, &input, 2).unwrap();
        let dx = unpool(&choices, &[Int::constant(5), Int::constant(9)]).unwrap();
        assert_eq!(pooled.iter().map(|x| x.value).collect::<Vec<_>>(), [2, -1]);
        assert_eq!(
            dx.iter().map(|x| x.value).collect::<Vec<_>>(),
            [5, 0, 0, 0, 9, 0, 0, 0]
        );
        assert!(cs.is_satisfied().unwrap());
    }
}
