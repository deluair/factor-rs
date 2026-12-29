//! Zero-dependency deterministic pseudo-random number generation.
//!
//! Implements `SplitMix64` seeding and `Xoshiro256**` (Blackman & Vigna 2021)
//! with exact $2^{128}$ jump support so parallel bootstrap workers spawned via
//! `std::thread::scope` draw provably disjoint, thread-schedule-independent
//! random streams.

use crate::error::{FactorError, Result};

/// SplitMix64 generator used to expand a single `u64` seed into full
/// `Xoshiro256**` state without weak-seed correlation.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new `SplitMix64` generator from a 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate the next 64-bit pseudo-random unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Deterministic `Xoshiro256**` pseudo-random number generator with
/// cached Box-Muller Gaussian generation and jumpable parallel streams.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    /// Initialize a new `Xoshiro256**` stream from a 64-bit seed via `SplitMix64`.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generate the next 64-bit unsigned integer using `Xoshiro256**`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Advance the generator state by $2^{128}$ steps, returning a cloned
    /// independent child stream suitable for parallel worker threads.
    pub fn fork_jump(&mut self) -> Self {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];

        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;

        for jump_word in JUMP {
            for b in 0..64 {
                if (jump_word & (1u64 << b)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }

        self.s = [s0, s1, s2, s3];
        self.spare_normal = None;
        self.clone()
    }

    /// Draw a uniform `f64` in $[0, 1)$ using the top 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Draw a uniform integer in `0..upper` using rejection sampling to avoid modulo bias.
    pub fn gen_range_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(FactorError::invalid_parameter(
                "upper",
                "0",
                "upper bound must be strictly positive",
            ));
        }
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let v = self.next_u64();
            if v >= threshold {
                return Ok((v % bound) as usize);
            }
        }
    }

    /// Draw a standard normal variate $\mathcal{N}(0, 1)$ via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = self.next_f64().max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(radius * theta.sin());
        radius * theta.cos()
    }

    /// Draw a Rademacher variate in $\{-1.0, +1.0\}$ with equal probability.
    pub fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// Draw a Mammen (1993) two-point wild-bootstrap multiplier with mean 0,
    /// variance 1, and skewness 1.
    pub fn next_mammen(&mut self) -> f64 {
        let sqrt5 = 5.0_f64.sqrt();
        let p = (sqrt5 + 1.0) / (2.0 * sqrt5);
        if self.next_f64() < p {
            (1.0 - sqrt5) / 2.0
        } else {
            (1.0 + sqrt5) / 2.0
        }
    }

    /// Draw a Gamma($\alpha, 1$) variate using Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "shape",
                format!("{shape}"),
                "Gamma shape parameter must be finite and strictly positive",
            ));
        }
        if shape < 1.0 {
            let g = self.next_gamma(shape + 1.0)?;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            return Ok(g * u.powf(1.0 / shape));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(d * v);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return Ok(d * v);
            }
        }
    }

    /// Draw a Student-$t$ variate with `df > 0` degrees of freedom.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "df",
                format!("{df}"),
                "Student-t degrees of freedom must be finite and strictly positive",
            ));
        }
        let z = self.next_normal();
        let chi2 = (2.0 * self.next_gamma(0.5 * df)?).max(f64::MIN_POSITIVE);
        Ok(z / (chi2 / df).sqrt())
    }

    /// Draw a Beta($\alpha, \beta$) variate via ratio of independent Gamma variates.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
            return Err(FactorError::invalid_parameter(
                "alpha,beta",
                format!("({alpha}, {beta})"),
                "Beta shape parameters must be finite and strictly positive",
            ));
        }
        let x = self.next_gamma(alpha)?;
        let y = self.next_gamma(beta)?;
        let denom = x + y;
        if denom == 0.0 {
            Ok(0.5)
        } else {
            Ok(x / denom)
        }
    }

    /// Draw a Dirichlet($\alpha_1, \dots, \alpha_k$) probability vector on the simplex.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                "Rng::next_dirichlet",
            ));
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut sum = 0.0;
        for (idx, &a) in alphas.iter().enumerate() {
            if !a.is_finite() || a <= 0.0 {
                return Err(FactorError::invalid_parameter(
                    format!("alphas[{idx}]"),
                    format!("{a}"),
                    "Dirichlet concentration parameters must be finite and strictly positive",
                ));
            }
            let g = self.next_gamma(a)?;
            draws.push(g);
            sum += g;
        }
        if sum == 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            draws.fill(uniform);
        } else {
            for x in &mut draws {
                *x /= sum;
            }
        }
        Ok(draws)
    }
}
