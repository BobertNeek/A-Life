//! Detached CPU own-command evidence, not present perception or goal value.
//!
//! The caller supplies historical nominal and measured unit directions in a
//! common frame, plus measured displacement. This module does not authenticate
//! an actuator, collect observations, advance a World, or install a policy.
//! Event ordering validates caller-supplied references, not their provenance.
//! Five finite signed parameters remain independently mutable and trainable.
//!
//! The f64 numerical contract and standalone bit payloads retain their original
//! identities. They are not production organism checkpoint schemas. No existing
//! profile, recurrent weight, optimizer, or runtime feature changes here.
#[path = "own_event_kernel.rs"]
mod own_event_kernel;
#[path = "own_feedback_kernel.rs"]
mod own_feedback_kernel;

pub use own_event_kernel::{Adam, Event, Gradients, Model, Output, State};
pub use own_feedback_kernel::{backward, forward, Error, Tape};
pub const OWN_EVENT_IDENTITY: &str = own_event_kernel::IDENTITY;
pub const DIRECT_FEEDBACK_IDENTITY: &str = own_feedback_kernel::IDENTITY;

/// Exact selected expensive operations on a *successful detached forward*.
/// This is not a FLOP total, elapsed-time measure, ATP tariff or host admission.
/// Validation, copying, scalar arithmetic, backward and Adam work are not priced.
/// Counts include geometry-validation hypots and sigmoid evaluation even when
/// first-capture stride assignment does not use its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardOperations {
    pub hypot: u8,
    pub tanh: u8,
    pub sigmoid: u8,
    pub direct_shortfall: bool,
}

impl Tape {
    pub fn forward_operations(&self) -> ForwardOperations {
        let e = self.historical_event();
        if !self.own_output().processed {
            return ForwardOperations {
                hypot: 0,
                tanh: 0,
                sigmoid: 0,
                direct_shortfall: false,
            };
        }
        ForwardOperations {
            // Four angular unit checks, optional translation unit check,
            // measured displacement magnitude and stride normalization.
            hypot: 6 + u8::from(e.moving),
            tanh: 7,
            sigmoid: u8::from(e.moving && e.vectors[3] != [0.; 2]),
            direct_shortfall: self.calibrated_moving(),
        }
    }
}
