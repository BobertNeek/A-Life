//! 2083 detached direct own-feedback adapter. No controller or host admission.
//! Frozen2076 remains the seven-context/stride kernel. This adds its missing
//! direct-e pullback, never an inverse of a saturated tanh.
//! Numerical forward support is finite-intermediate: (stride-dot)/stride must
//! itself be finite before gain multiplication. A compensating tiny/zero gain
//! does not rescue an overflowing ratio. This is not a signed-weight permission
//! restriction; all five finite signed parameters remain mutable.
use super::own_event_kernel as core;
pub const IDENTITY: &str = "direct-own-feedback2083-f64-v1";
pub type Error = &'static str;
#[derive(Clone, Debug)]
pub struct Tape {
    inner: core::Tape,
    state: core::State,
    event: core::Event,
    parameters: [f64; 5],
    dot: f64,
    ratio: f64,
    signed_error: f64,
    error: f64,
}
impl Tape {
    pub fn own_output(&self) -> &core::Output {
        self.inner.output()
    }
    pub fn error(&self) -> f64 {
        self.error
    }
    pub fn signed_error(&self) -> f64 {
        self.signed_error
    }
    pub fn calibrated_moving(&self) -> bool {
        self.inner.output().calibrated
    }
    pub fn historical_parameters(&self) -> [f64; 5] {
        self.parameters
    }
    pub fn historical_state(&self) -> core::State {
        self.state
    }
    pub fn historical_event(&self) -> core::Event {
        self.event
    }
}
fn finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err("nonfinite direct-feedback arithmetic")
    }
}
pub fn forward(
    state: core::State,
    event: core::Event,
    parameters: [f64; 5],
) -> Result<Tape, Error> {
    let inner = core::forward(state, event, parameters)?;
    let mut t = Tape {
        inner,
        state,
        event,
        parameters,
        dot: 0.,
        ratio: 0.,
        signed_error: 0.,
        error: 0.,
    };
    // Off, Stop, first observation, or an uncalibrated stationary event must not
    // divide by stride or inspect unused event numerics.
    if t.inner.output().calibrated {
        t.dot = finite(
            event.vectors[3][0] * event.vectors[0][0] + event.vectors[3][1] * event.vectors[0][1],
        )?;
        t.ratio = finite(finite(state.stride - t.dot)? / state.stride)?;
        t.signed_error = finite(parameters[4] * t.ratio)?;
        t.error = if t.signed_error > 0. {
            t.signed_error
        } else {
            0.
        };
    }
    Ok(t)
}
// Positive finite input into [1,2)*2^exponent. Handles subnormals exactly.
fn frexp_positive(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent == 0 {
        let (m, e) = frexp_positive(x * 18014398509481984.);
        return (m, e - 54);
    }
    (
        f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52)),
        exponent - 1023,
    )
}
/// Stable factor product/quotient for active pullbacks: zero adjoints are handled
/// before this call. No overflowing s*s or gain*dot prefix is evaluated.
fn scaled_ratio(numerators: &[f64], denominators: &[f64]) -> Result<f64, Error> {
    for x in numerators.iter().chain(denominators) {
        finite(*x)?;
    }
    if denominators.contains(&0.) {
        return Err("zero pullback denominator");
    }
    if numerators.contains(&0.) {
        return Ok(0.);
    }
    let mut sign = 1.;
    let mut mantissa = 1.;
    let mut exponent = 0i32;
    for x in numerators {
        if x.is_sign_negative() {
            sign = -sign;
        }
        let (m, e) = frexp_positive(x.abs());
        mantissa *= m;
        exponent += e;
        if mantissa >= 2. {
            mantissa *= 0.5;
            exponent += 1;
        }
    }
    for x in denominators {
        if x.is_sign_negative() {
            sign = -sign;
        }
        let (m, e) = frexp_positive(x.abs());
        mantissa /= m;
        exponent -= e;
        if mantissa < 1. {
            mantissa *= 2.;
            exponent -= 1;
        }
    }
    if exponent > 1023 {
        return Err("direct-feedback adjoint overflow");
    }
    if exponent < -1075 {
        return Ok(sign * 0.);
    }
    let result = if exponent >= -1022 {
        mantissa * 2f64.powi(exponent)
    } else {
        (mantissa * 2f64.powi(exponent + 1022)) * f64::MIN_POSITIVE
    };
    finite(sign * result)
}
fn add(dst: &mut f64, x: f64) -> Result<(), Error> {
    *dst = finite(*dst + x)?;
    Ok(())
}
/// Seeds ALL original outputs plus direct e. Caller must use the historical
/// parameter values; current updated model values do not retag old feedback.
/// Positive-part derivative is exactly zero on inactive branch and the kink.
/// All validation is transactional: no state/model/tape mutation occurs.
pub fn backward(
    t: &Tape,
    historical_parameters: [f64; 5],
    context: [f64; 7],
    next_stride: f64,
    error_adjoint: f64,
) -> Result<core::Gradients, Error> {
    finite(error_adjoint)?;
    let mut g = core::backward(&t.inner, historical_parameters, context, next_stride)?;
    if error_adjoint == 0. || !t.inner.output().calibrated || t.signed_error <= 0. {
        return Ok(g);
    }
    let s = t.state.stride;
    let gain = t.parameters[4];
    add(
        &mut g.state,
        scaled_ratio(&[error_adjoint, gain, t.dot], &[s, s])?,
    )?;
    add(
        &mut g.parameters[4],
        scaled_ratio(&[error_adjoint, t.ratio], &[])?,
    )?;
    for j in 0..2 {
        add(
            &mut g.inputs[3][j],
            scaled_ratio(&[-error_adjoint, gain, t.event.vectors[0][j]], &[s])?,
        )?;
        add(
            &mut g.inputs[0][j],
            scaled_ratio(&[-error_adjoint, gain, t.event.vectors[3][j]], &[s])?,
        )?;
    }
    Ok(g)
}
