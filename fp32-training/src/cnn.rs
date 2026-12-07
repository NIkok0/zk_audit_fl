use crate::{Sample, CLASSES, PIXELS};

// Ordered scalar kernels adapted from the archived full CNN zkVM guest.
// Tensor storage uses PyTorch's contiguous parameter order.
// Keep the explicit loop order and bounds used by the frozen guest.
#[allow(clippy::manual_range_contains, clippy::needless_range_loop)]
pub fn accumulate(
    p: &[f32],
    sample: &Sample,
    batch_size: f32,
    grad: &mut [f32],
) -> ([f32; CLASSES], f32) {
    let label = usize::from(sample.label);
    let x: Vec<_> = sample
        .pixels
        .iter()
        .map(|&value| (f32::from(value) / 255.0 - 0.1307) / 0.3081)
        .collect();
    debug_assert_eq!(x.len(), PIXELS);
    let mut z1 = vec![0.0f32; 16 * 28 * 28];
    let mut a1 = vec![0.0f32; 16 * 28 * 28];
    for oc in 0..16 {
        for r in 0..28 {
            for c in 0..28 {
                let mut v = 0.0f32;
                for kr in 0..3 {
                    for kc in 0..3 {
                        let ir = r as i32 + kr as i32 - 1;
                        let ic = c as i32 + kc as i32 - 1;
                        if ir >= 0 && ir < 28 && ic >= 0 && ic < 28 {
                            v += x[ir as usize * 28 + ic as usize] * p[oc * 9 + kr * 3 + kc];
                        }
                    }
                }
                let j = oc * 784 + r * 28 + c;
                z1[j] = v + p[144 + oc];
                a1[j] = if z1[j] > 0.0 { z1[j] } else { 0.0 };
            }
        }
    }
    let mut pool1 = vec![0.0f32; 16 * 14 * 14];
    let mut idx1 = vec![0usize; 16 * 14 * 14];
    for oc in 0..16 {
        for r in 0..14 {
            for c in 0..14 {
                let k = oc * 196 + r * 14 + c;
                let base = oc * 784 + 2 * r * 28 + 2 * c;
                let mut best = base;
                for off in [1usize, 28, 29] {
                    if a1[base + off] > a1[best] {
                        best = base + off;
                    }
                }
                pool1[k] = a1[best];
                idx1[k] = best;
            }
        }
    }
    let mut z2 = vec![0.0f32; 32 * 14 * 14];
    let mut a2 = vec![0.0f32; 32 * 14 * 14];
    for oc in 0..32 {
        for r in 0..14 {
            for c in 0..14 {
                let mut v = 0.0f32;
                for ic in 0..16 {
                    for kr in 0..3 {
                        for kc in 0..3 {
                            let ir = r as i32 + kr as i32 - 1;
                            let jc = c as i32 + kc as i32 - 1;
                            if ir >= 0 && ir < 14 && jc >= 0 && jc < 14 {
                                v += pool1[ic * 196 + ir as usize * 14 + jc as usize]
                                    * p[160 + oc * 144 + ic * 9 + kr * 3 + kc];
                            }
                        }
                    }
                }
                let j = oc * 196 + r * 14 + c;
                z2[j] = v + p[4768 + oc];
                a2[j] = if z2[j] > 0.0 { z2[j] } else { 0.0 };
            }
        }
    }
    let mut pool2 = vec![0.0f32; 32 * 7 * 7];
    let mut idx2 = vec![0usize; 32 * 7 * 7];
    for oc in 0..32 {
        for r in 0..7 {
            for c in 0..7 {
                let k = oc * 49 + r * 7 + c;
                let base = oc * 196 + 2 * r * 14 + 2 * c;
                let mut best = base;
                for off in [1usize, 14, 15] {
                    if a2[base + off] > a2[best] {
                        best = base + off;
                    }
                }
                pool2[k] = a2[best];
                idx2[k] = best;
            }
        }
    }
    let mut z3 = vec![0.0f32; 128];
    let mut a3 = vec![0.0f32; 128];
    for o in 0..128 {
        let mut v = 0.0f32;
        for j in 0..1568 {
            v += pool2[j] * p[4800 + o * 1568 + j];
        }
        z3[o] = v + p[205504 + o];
        a3[o] = if z3[o] > 0.0 { z3[o] } else { 0.0 };
    }
    let mut logits = [0.0f32; 10];
    for o in 0..10 {
        let mut v = 0.0f32;
        for j in 0..128 {
            v += a3[j] * p[205632 + o * 128 + j];
        }
        logits[o] = v + p[206912 + o];
    }
    let mut max = logits[0];
    for j in 1..10 {
        if logits[j] > max {
            max = logits[j];
        }
    }
    let mut e = [0.0f32; 10];
    let mut den = 0.0f32;
    for j in 0..10 {
        e[j] = libm::expf(logits[j] - max);
        den += e[j];
    }
    let loss = libm::logf(den) + (max - logits[label]);
    let mut dz = [0.0f32; 10];
    for j in 0..10 {
        dz[j] = e[j] / den;
    }
    dz[label] -= 1.0f32;
    for value in &mut dz {
        *value /= batch_size;
    }
    let mut dz3 = vec![0.0f32; 128];
    for o in 0..10 {
        for j in 0..128 {
            grad[205632 + o * 128 + j] += dz[o] * a3[j];
            dz3[j] += dz[o] * p[205632 + o * 128 + j];
        }
        grad[206912 + o] += dz[o];
    }
    for j in 0..128 {
        if z3[j] <= 0.0 {
            dz3[j] = 0.0;
        }
    }
    let mut dp2 = vec![0.0f32; 1568];
    for o in 0..128 {
        for j in 0..1568 {
            grad[4800 + o * 1568 + j] += dz3[o] * pool2[j];
            dp2[j] += dz3[o] * p[4800 + o * 1568 + j];
        }
        grad[205504 + o] += dz3[o];
    }
    let mut dz2 = vec![0.0f32; 32 * 196];
    for j in 0..1568 {
        let selected = idx2[j];
        if z2[selected] > 0.0 {
            dz2[selected] += dp2[j];
        }
    }
    let mut dp1 = vec![0.0f32; 16 * 196];
    for oc in 0..32 {
        for r in 0..14 {
            for c in 0..14 {
                let d = dz2[oc * 196 + r * 14 + c];
                grad[4768 + oc] += d;
                for ic in 0..16 {
                    for kr in 0..3 {
                        for kc in 0..3 {
                            let ir = r as i32 + kr as i32 - 1;
                            let jc = c as i32 + kc as i32 - 1;
                            if ir >= 0 && ir < 14 && jc >= 0 && jc < 14 {
                                let pi = ic * 196 + ir as usize * 14 + jc as usize;
                                let wi = 160 + oc * 144 + ic * 9 + kr * 3 + kc;
                                grad[wi] += d * pool1[pi];
                                dp1[pi] += d * p[wi];
                            }
                        }
                    }
                }
            }
        }
    }
    let mut dz1 = vec![0.0f32; 16 * 784];
    for j in 0..16 * 196 {
        let selected = idx1[j];
        if z1[selected] > 0.0 {
            dz1[selected] += dp1[j];
        }
    }
    for oc in 0..16 {
        for r in 0..28 {
            for c in 0..28 {
                let d = dz1[oc * 784 + r * 28 + c];
                grad[144 + oc] += d;
                for kr in 0..3 {
                    for kc in 0..3 {
                        let ir = r as i32 + kr as i32 - 1;
                        let jc = c as i32 + kc as i32 - 1;
                        if ir >= 0 && ir < 28 && jc >= 0 && jc < 28 {
                            grad[oc * 9 + kr * 3 + kc] += d * x[ir as usize * 28 + jc as usize];
                        }
                    }
                }
            }
        }
    }
    (logits, loss)
}
