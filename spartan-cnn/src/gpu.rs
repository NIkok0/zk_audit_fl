use std::{
    env,
    ffi::{c_int, c_uint},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use anyhow::{anyhow, ensure, Context, Result};
use ark_ff::{
    batch_inversion, AdditiveGroup, BigInteger, Field, Fp256, MontBackend, MontConfig, PrimeField,
};
use clap::ValueEnum;
use curve25519_dalek::{
    constants::RISTRETTO_BASEPOINT_POINT,
    ristretto::{CompressedRistretto, RistrettoPoint},
    scalar::Scalar,
    traits::{Identity, IsIdentity, VartimeMultiscalarMul},
};
use libloading::Library;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    Auto,
    Cuda,
    Cpu,
}

#[derive(MontConfig)]
#[modulus = "57896044618658097711785492504343953926634992332820282019728792003956564819949"]
#[generator = "2"]
struct BaseConfig;

type F = Fp256<MontBackend<BaseConfig, 4>>;

struct Curve {
    d: F,
    a_over_three: F,
    sqrt_b: F,
    inv_sqrt_a_minus_d: F,
}

fn curve() -> &'static Curve {
    static CURVE: OnceLock<Curve> = OnceLock::new();
    CURVE.get_or_init(|| {
        let d = -F::from(121665_u64) / F::from(121666_u64);
        Curve {
            d,
            a_over_three: F::from(486662_u64) / F::from(3_u64),
            sqrt_b: (-F::from(486664_u64)).sqrt().unwrap(),
            inv_sqrt_a_minus_d: (-F::ONE - d).sqrt().unwrap().inverse().unwrap(),
        }
    })
}

fn bytes(value: &F) -> [u8; 32] {
    value.into_bigint().to_bytes_le().try_into().unwrap()
}

fn negative(value: &F) -> bool {
    value.into_bigint().is_odd()
}

fn abs(value: F) -> F {
    if negative(&value) {
        -value
    } else {
        value
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Coordinates {
    x: [u8; 32],
    y: [u8; 32],
}

type CudaMsm = unsafe extern "C" fn(
    *mut Coordinates,
    *const Coordinates,
    *const [u8; 32],
    c_uint,
    c_uint,
) -> c_int;

struct Cuda {
    _module: Library,
    msm: CudaMsm,
}

impl Cuda {
    fn load(path: &Path) -> Result<Self> {
        let module = unsafe { Library::new(path) }
            .with_context(|| format!("load CUDA plugin {}", path.display()))?;
        let msm = unsafe { *module.get::<CudaMsm>(b"spartan_cuda_batch_msm\0")? };
        Ok(Self {
            _module: module,
            msm,
        })
    }

    fn run(&self, points: &[Coordinates], scalars: &[Scalar]) -> Result<Vec<RistrettoPoint>> {
        ensure!(
            !points.is_empty() && scalars.len().is_multiple_of(points.len()),
            "MSM length mismatch"
        );
        let coefficients: Vec<_> = scalars.iter().map(Scalar::to_bytes).collect();
        let rows = scalars.len() / points.len();
        let mut output = vec![Coordinates::default(); rows];
        let error = unsafe {
            (self.msm)(
                &mut output[0],
                points.as_ptr(),
                coefficients.as_ptr(),
                points.len().try_into()?,
                rows.try_into()?,
            )
        };
        ensure!(error == 0, "CUDA MSM error {error}");
        output
            .into_iter()
            .map(|point| {
                to_ristretto(point).context("CUDA returned invalid Curve25519 coordinates")
            })
            .collect()
    }
}

// RFC 9496 decoding gives an Edwards representative of the Ristretto class.
// Map that representative via Montgomery to the short Weierstrass model.
fn to_weierstrass(points: &[RistrettoPoint]) -> Option<Vec<Coordinates>> {
    let c = curve();
    let mut numerators = Vec::with_capacity(points.len());
    let mut denominators = Vec::with_capacity(points.len());
    for point in points {
        if point.is_identity() {
            numerators.push((F::ZERO, F::ZERO));
            denominators.push(F::ZERO);
            continue;
        }
        let s = F::from_le_bytes_mod_order(point.compress().as_bytes());
        let ss = s.square();
        let u1 = F::ONE - ss;
        let u2 = F::ONE + ss;
        let v = -c.d * u1.square() - u2.square();
        let inverse_sqrt = (v * u2.square()).sqrt()?.inverse()?;
        let dx = inverse_sqrt * u2;
        let x = abs(s.double() * dx);
        let y = u1 * inverse_sqrt * dx * v;
        numerators.push((x, y));
        denominators.push(x * (F::ONE - y));
    }
    batch_inversion(&mut denominators);
    numerators
        .into_iter()
        .zip(denominators)
        .map(|((x, y), inverse)| {
            if inverse == F::ZERO {
                return (x == F::ZERO && y == F::ZERO).then_some(Coordinates::default());
            }
            let common = (F::ONE + y) * inverse;
            Some(Coordinates {
                x: bytes(&(common * x + c.a_over_three)),
                y: bytes(&(common * c.sqrt_b)),
            })
        })
        .collect()
}

fn to_ristretto(point: Coordinates) -> Option<RistrettoPoint> {
    let c = curve();
    let x = F::from_le_bytes_mod_order(&point.x);
    let y = F::from_le_bytes_mod_order(&point.y);
    if bytes(&x) != point.x || bytes(&y) != point.y {
        return None;
    }
    if x == F::ZERO && y == F::ZERO {
        return Some(RistrettoPoint::identity());
    }
    let u = x - c.a_over_three;
    if y == F::ZERO && u == F::ZERO {
        // The order-two representative is the Ristretto identity.
        return Some(RistrettoPoint::identity());
    }
    let x = u * c.sqrt_b * y.inverse()?;
    let y = (u - F::ONE) * (u + F::ONE).inverse()?;
    if y.square() - x.square() != F::ONE + c.d * x.square() * y.square() {
        return None;
    }
    let t = x * y;
    let u1 = (F::ONE + y) * (F::ONE - y);
    let u2 = t;
    let product = u1 * u2.square();
    if product == F::ZERO {
        return Some(RistrettoPoint::identity());
    }
    let inverse_sqrt = product.sqrt()?.inverse()?;
    let d1 = inverse_sqrt * u1;
    let d2 = inverse_sqrt * u2;
    let z_inv = d1 * d2 * t;
    let sqrt_m1 = abs((-F::ONE).sqrt().unwrap());
    let (x, mut y, denominator) = if negative(&(t * z_inv)) {
        (y * sqrt_m1, x * sqrt_m1, d1 * abs(c.inv_sqrt_a_minus_d))
    } else {
        (x, y, d2)
    };
    if negative(&(x * z_inv)) {
        y = -y;
    }
    CompressedRistretto(bytes(&abs(denominator * (F::ONE - y)))).decompress()
}

struct Accelerator {
    cuda: Cuda,
    calls: usize,
    terms: usize,
    error: Option<String>,
}

static ACCELERATOR: OnceLock<Mutex<Accelerator>> = OnceLock::new();

fn accelerate(scalars: &[Scalar], points: &[RistrettoPoint]) -> Option<Vec<RistrettoPoint>> {
    let mut state = ACCELERATOR.get()?.lock().ok()?;
    if state.error.is_some() {
        return None;
    }
    let result = (|| -> Result<_> {
        let points = to_weierstrass(points).context("Ristretto conversion failed")?;
        state.cuda.run(&points, scalars)
    })();
    match result {
        Ok(value) => {
            state.calls += 1;
            state.terms += scalars.len();
            Some(value)
        }
        Err(error) => {
            state.error = Some(format!("{error:#}"));
            None
        }
    }
}

fn probe(cuda: &Cuda) -> Result<()> {
    let mut points: Vec<_> = (0_u64..128)
        .map(|i| Scalar::from(i) * RISTRETTO_BASEPOINT_POINT)
        .collect();
    points[3] = -points[4];
    let mut scalars = vec![Scalar::ZERO; 3 * points.len()];
    scalars[1] = -Scalar::ONE;
    scalars[points.len() + 3] = Scalar::ONE;
    scalars[points.len() + 4] = Scalar::ONE;
    for (i, scalar) in scalars[2 * points.len()..].iter_mut().enumerate() {
        let mut wide = [0; 64];
        wide[..32].copy_from_slice(points[i].compress().as_bytes());
        wide[32..].fill(i as u8);
        *scalar = Scalar::from_bytes_mod_order_wide(&wide);
    }
    let coords = to_weierstrass(&points).context("Ristretto probe conversion failed")?;
    let actual = cuda.run(&coords, &scalars)?;
    let expected: Vec<_> = scalars
        .chunks_exact(points.len())
        .map(|row| RistrettoPoint::vartime_multiscalar_mul(row, &points))
        .collect();
    ensure!(actual == expected, "CUDA MSM failed CPU equivalence check");
    Ok(())
}

fn default_library() -> Result<PathBuf> {
    let exe = env::current_exe()?;
    let target = exe
        .ancestors()
        .nth(2)
        .context("cannot locate build directory")?;
    Ok(target.join("cuda-msm/libspartan_cuda.so"))
}

pub fn initialize(backend: Backend) -> Result<()> {
    if backend == Backend::Cpu {
        return Ok(());
    }
    let path = env::var_os("SPARTAN_CUDA_LIBRARY")
        .map(PathBuf::from)
        .map_or_else(default_library, Ok)?;
    if !path.is_file() && backend == Backend::Auto {
        eprintln!("Spartan prover backend: CPU (CUDA plugin unavailable)");
        return Ok(());
    }
    let result = Cuda::load(&path).and_then(|cuda| {
        probe(&cuda)?;
        Ok(cuda)
    });
    match result {
        Ok(cuda) => {
            ACCELERATOR
                .set(Mutex::new(Accelerator {
                    cuda,
                    calls: 0,
                    terms: 0,
                    error: None,
                }))
                .map_err(|_| anyhow!("CUDA backend already initialized"))?;
            ensure!(
                libspartan::install_batch_msm_backend(accelerate),
                "Spartan MSM backend already installed"
            );
            Ok(())
        }
        Err(error) if backend == Backend::Auto => {
            eprintln!("Spartan prover backend: CPU (CUDA unavailable: {error:#})");
            Ok(())
        }
        Err(error) => Err(error),
    }
}

pub fn finish(backend: Backend) -> Result<()> {
    if let Some(state) = ACCELERATOR.get() {
        let state = state
            .lock()
            .map_err(|_| anyhow!("CUDA backend lock poisoned"))?;
        if let Some(error) = &state.error {
            ensure!(backend != Backend::Cuda, "{error}");
            eprintln!("Spartan reverted to CPU: {error}");
        }
        if state.calls > 0 {
            eprintln!(
                "Spartan prover backend: CUDA MSM ({} calls, {} terms)",
                state.calls, state.terms
            );
        }
        ensure!(
            backend != Backend::Cuda || state.calls > 0,
            "proof performed no CUDA MSM work"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_conversion_preserves_ristretto_encodings() {
        let mut points = vec![RistrettoPoint::identity(), RISTRETTO_BASEPOINT_POINT];
        for i in 0..100 {
            points.push(RistrettoPoint::from_uniform_bytes(&[i; 64]));
        }
        let converted = to_weierstrass(&points).unwrap();
        for (point, coordinates) in points.into_iter().zip(converted) {
            assert_eq!(to_ristretto(coordinates), Some(point));
        }
    }
}
