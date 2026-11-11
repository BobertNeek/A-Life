//! Authored N2048 experimental weight-space surgery builders (Bold v1 and Bold v2).
//!
//! Preserves all static sign contracts and never reads or mutates a saved life.
//!
//! Key surgical upgrades in `build_bold_v2` over `build_bold_v1`:
//! 1. **Hunger-gated differential contact readout on `Ingest` (`lane 18`)**:
//!    In `whole_care` / `bold_v1`, `Ingest` only had nonzero `ActionCandidate`
//!    weights on `lane 15` (`chemical[0]`: `+12` signal `1824`, `-75` reference `1839`)
//!    and `lane 2` (`distance`: `-6` signal `1824`, `+37.5` reference `1839`).
//!    When food is chemically neutral (`chemical[0] == 0.0`), `lane 15` is `0.0`,
//!    so increasing hunger (`d(a_1824) > 0`) acted only through `-6.0 * distance`,
//!    *lowering* the `Ingest` logit and leaving `Ingest` at `0.0` at contact!
//!    Adding `+8.0` on signal `1824` and `-42.0` on reference `1839` for
//!    `(Ingest, lane 18)` cancels near `0` when sated (`a_1824 ≈ -0.849`,
//!    `a_1839 ≈ -0.170` => `+0.34`), rises to `+3.9..+9.1` when hungry at contact,
//!    and still rejects bitter food (`chemical[0] = -0.85`).
//! 2. **Hunger-gated physical object affordance on `Approach` (`lanes 6..=14`)**:
//!    Gives `Approach` hunger signal motor `1776` `+0.8` and reference motor `1791`
//!    `-0.4` across non-contact physical object features (`lanes 6..=14`), so hungry
//!    creatures approach visible neutral-chemistry objects (or distant objects under
//!    `GroundedTerrainVisionV1`) without inverting `lane 2` (`distance`).
//! 3. **Full multi-family `MemoryContext` readouts (`lanes 24..28` & `lanes 32..35`)**:
//!    Wires both `target_latent` (`lanes 24, 25, 26, 28`) and `family_value`
//!    (`lanes 32..=35`, which filters `Ingest` recall by `PhysicalContactKind::Consumed`)
//!    across `Ingest`, `Approach`, `Avoid`, and `Contact`.

use alife_core::*;
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const INGEST_SIGNAL_MOTOR: u32 = 1824;
pub const INGEST_REFERENCE_MOTOR: u32 = 1839;
pub const APPROACH_HUNGER_SIGNAL_MOTOR: u32 = 1776;
pub const APPROACH_FATIGUE_SIGNAL_MOTOR: u32 = 1779;
pub const APPROACH_REFERENCE_MOTOR: u32 = 1791;
pub const NONCONTACT_PHYSICAL_OBJECT_LANES: [u16; 9] = [6, 7, 8, 9, 10, 11, 12, 13, 14];

/// Reconstructs the authored `whole-care-bold-v1` weight vector from `whole_care` v6.
pub fn build_bold_v1(p: &BrainPhenotype, whole_care_v6: &[f32]) -> Result<(Vec<f32>, Vec<Value>)> {
    if whole_care_v6.len() != p.synapses().len()
        || p.foundation_abi()
            .n2048_experimental_graph()
            .is_none()
    {
        return Err("bold_v1 requires the explicit experimental N2048 graph".into());
    }
    let mut w = whole_care_v6.to_vec();
    let mut edits = Vec::new();
    let mut change = |i: usize, after: f32, reason: &str| -> Result<()> {
        let before = *w.get(i).ok_or("weight index out of range")?;
        if !after.is_finite() {
            return Err("nonfinite authored weight".into());
        }
        w[i] = after;
        edits.push(json!({"index": i, "before": before, "after": after, "reason": reason}));
        Ok(())
    };

    for (i, expected) in [(25968usize, 4.0f32), (25983, 20.0)] {
        let s = &p.synapses()[i];
        if whole_care_v6[i] != expected
            || !matches!(
                s.kind(),
                CompiledSynapseKind::Decoder(c)
                    if c.head() == DecoderHeadKind::ActionCandidate
                        && c.family() == CandidateActionFamily::Approach
                        && c.input_lane() == 15
            )
        {
            return Err("Approach taste coordinate mismatch".into());
        }
        change(i, expected * 0.70, "approach-taste")?;
    }

    for (i, expected) in [(26927usize, 30.0f32), (27135, -60.0)] {
        let s = &p.synapses()[i];
        if whole_care_v6[i] != expected
            || !matches!(
                s.kind(),
                CompiledSynapseKind::Decoder(c)
                    if c.head() == DecoderHeadKind::ActionCandidate
                        && c.family() == CandidateActionFamily::Ingest
            )
        {
            return Err("Ingest reference coordinate mismatch".into());
        }
        change(i, expected * 1.25, "ingest-reference")?;
    }

    let fatigue = &p.synapses()[9697];
    if whole_care_v6[9697] != 0.0
        || fatigue.kind() != CompiledSynapseKind::Recurrent
        || fatigue.route_index() != 5
        || fatigue.source() != 899
        || fatigue.target() != APPROACH_FATIGUE_SIGNAL_MOTOR
    {
        return Err("fatigue route mismatch".into());
    }
    change(9697, 4.0, "fatigue-approach-relay")?;

    let mut fatigue_rows = 0usize;
    for (i, s) in p.synapses().iter().enumerate() {
        if matches!(
            s.kind(),
            CompiledSynapseKind::Decoder(c)
                if c.head() == DecoderHeadKind::ActionCandidate
                    && c.family() == CandidateActionFamily::Approach
                    && matches!(c.input_lane(), 6..=14 | 18)
        ) && [APPROACH_FATIGUE_SIGNAL_MOTOR, APPROACH_REFERENCE_MOTOR].contains(&s.source())
        {
            let delta = if s.source() == APPROACH_FATIGUE_SIGNAL_MOTOR {
                -0.4
            } else {
                0.4
            };
            if s.source() == APPROACH_FATIGUE_SIGNAL_MOTOR && whole_care_v6[i] != 0.0 {
                return Err("fatigue signal row already used".into());
            }
            change(i, whole_care_v6[i] + delta, "fatigue-approach-readout")?;
            fatigue_rows += 1;
        }
    }
    if fatigue_rows != 20 {
        return Err("fatigue readout row count mismatch".into());
    }

    for (lane, gain, reason) in [
        (24u16, -2.0f32, "remembered-hunger-relief"),
        (26, -4.0, "remembered-pain"),
        (28, 2.0, "remembered-brain-atp"),
    ] {
        set_memory_lane_total_gain(
            p,
            &mut w,
            &mut edits,
            CandidateActionFamily::Ingest,
            lane,
            gain,
            reason,
        )?;
    }

    Ok((w, edits))
}

/// Builds `whole-care-bold-v2`: adds hunger-gated contact ingestion (`lane 18`),
/// hunger-gated non-contact physical approach affordance (`lanes 6..=14`), and
/// full multi-family `MemoryContext` readouts (`target_latent` + `family_value`).
pub fn build_bold_v2(p: &BrainPhenotype, whole_care_v6: &[f32]) -> Result<(Vec<f32>, Vec<Value>)> {
    let (mut w, mut edits) = build_bold_v1(p, whole_care_v6)?;

    // 1. Differential hunger-gated contact readout on Ingest (lane 18).
    // Signal motor 1824 (+8.0) vs Reference motor 1839 (-42.0):
    // - Sated (a_1824 ≈ -0.8486, a_1839 ≈ -0.1697): +8.0 * (-0.8486) - 42.0 * (-0.1697) ≈ +0.34
    // - Hungry (a_1824 rises toward -0.35..+0.25): contact boost rises to +4.3..+9.1
    // - Bitter food (lane 15 = -0.85) still receives -6.2..-10.8 from lane 15 and is rejected.
    let mut ingest_contact_rows = 0usize;
    for (i, s) in p.synapses().iter().enumerate() {
        let CompiledSynapseKind::Decoder(c) = s.kind() else {
            continue;
        };
        if c.head() == DecoderHeadKind::ActionCandidate
            && c.family() == CandidateActionFamily::Ingest
            && c.input_lane() == 18
        {
            if s.source() == INGEST_SIGNAL_MOTOR {
                let before = w[i];
                w[i] = 8.0;
                edits.push(json!({
                    "index": i,
                    "before": before,
                    "after": w[i],
                    "reason": "ingest-contact-hunger-signal"
                }));
                ingest_contact_rows += 1;
            } else if s.source() == INGEST_REFERENCE_MOTOR {
                let before = w[i];
                w[i] = -42.0;
                edits.push(json!({
                    "index": i,
                    "before": before,
                    "after": w[i],
                    "reason": "ingest-contact-reference"
                }));
                ingest_contact_rows += 1;
            }
        }
    }
    if ingest_contact_rows != 2 {
        return Err("expected exactly 2 Ingest lane-18 contact decoder rows".into());
    }

    // 2. Hunger-gated non-contact physical object affordance on Approach (lanes 6..=14).
    // Keeps lane 2 (distance) strictly negative while allowing hungry organisms to
    // approach visible neutral-chemistry food (or distant objects in GroundedTerrainVisionV1).
    let mut approach_physical_rows = 0usize;
    for (i, s) in p.synapses().iter().enumerate() {
        let CompiledSynapseKind::Decoder(c) = s.kind() else {
            continue;
        };
        if c.head() == DecoderHeadKind::ActionCandidate
            && c.family() == CandidateActionFamily::Approach
            && NONCONTACT_PHYSICAL_OBJECT_LANES.contains(&c.input_lane())
        {
            if s.source() == APPROACH_HUNGER_SIGNAL_MOTOR {
                let before = w[i];
                w[i] += 0.8;
                edits.push(json!({
                    "index": i,
                    "before": before,
                    "after": w[i],
                    "reason": "approach-physical-hunger-signal"
                }));
                approach_physical_rows += 1;
            } else if s.source() == APPROACH_REFERENCE_MOTOR {
                let before = w[i];
                w[i] -= 0.4;
                edits.push(json!({
                    "index": i,
                    "before": before,
                    "after": w[i],
                    "reason": "approach-physical-reference-balance"
                }));
                approach_physical_rows += 1;
            }
        }
    }
    if approach_physical_rows != 18 {
        return Err("expected 18 Approach physical affordance rows across lanes 6..=14".into());
    }

    // 3. Multi-family MemoryContext readouts across both target_latent (lanes 24..28)
    // and Consumed-filtered / outcome-filtered family_value (lanes 32..35).
    for (family, lane, gain, reason) in [
        // Ingest: add threat (25) and Consumed-filtered family_value (32..=35)
        (CandidateActionFamily::Ingest, 25u16, -2.0f32, "ingest-remembered-threat"),
        (CandidateActionFamily::Ingest, 32, 3.0, "ingest-family-valence"),
        (CandidateActionFamily::Ingest, 33, 1.0, "ingest-family-success"),
        (CandidateActionFamily::Ingest, 34, -6.0, "ingest-family-danger"),
        (CandidateActionFamily::Ingest, 35, 3.0, "ingest-family-energy-delta"),
        // Approach: steer toward nourishing cues and away from painful/blocked objects before contact
        (CandidateActionFamily::Approach, 24, -1.5, "approach-remembered-hunger-relief"),
        (CandidateActionFamily::Approach, 25, -2.0, "approach-remembered-threat"),
        (CandidateActionFamily::Approach, 26, -3.5, "approach-remembered-pain"),
        (CandidateActionFamily::Approach, 28, 1.5, "approach-remembered-brain-atp"),
        (CandidateActionFamily::Approach, 32, 2.0, "approach-family-valence"),
        (CandidateActionFamily::Approach, 33, 2.0, "approach-family-success"),
        (CandidateActionFamily::Approach, 34, -4.5, "approach-family-danger"),
        (CandidateActionFamily::Approach, 35, 2.0, "approach-family-energy-delta"),
        // Contact: mirror Approach memory sensitivity for manipulation/touch
        (CandidateActionFamily::Contact, 24, -1.5, "contact-remembered-hunger-relief"),
        (CandidateActionFamily::Contact, 25, -2.0, "contact-remembered-threat"),
        (CandidateActionFamily::Contact, 26, -3.5, "contact-remembered-pain"),
        (CandidateActionFamily::Contact, 28, 1.5, "contact-remembered-brain-atp"),
        (CandidateActionFamily::Contact, 32, 2.0, "contact-family-valence"),
        (CandidateActionFamily::Contact, 33, 1.5, "contact-family-success"),
        (CandidateActionFamily::Contact, 34, -4.5, "contact-family-danger"),
        (CandidateActionFamily::Contact, 35, 2.0, "contact-family-energy-delta"),
        // Avoid: positive excitation from remembered threat, pain, and danger
        (CandidateActionFamily::Avoid, 25, 2.5, "avoid-remembered-threat"),
        (CandidateActionFamily::Avoid, 26, 4.0, "avoid-remembered-pain"),
        (CandidateActionFamily::Avoid, 32, -2.0, "avoid-family-valence"),
        (CandidateActionFamily::Avoid, 34, 5.0, "avoid-family-danger"),
    ] {
        set_memory_lane_total_gain(p, &mut w, &mut edits, family, lane, gain, reason)?;
    }

    Ok((w, edits))
}

fn set_memory_lane_total_gain(
    p: &BrainPhenotype,
    w: &mut [f32],
    edits: &mut Vec<Value>,
    family: CandidateActionFamily,
    lane: u16,
    total_gain: f32,
    reason: &str,
) -> Result<()> {
    let ids = p
        .synapses()
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            matches!(
                s.kind(),
                CompiledSynapseKind::Decoder(c)
                    if c.head() == DecoderHeadKind::MemoryContext
                        && c.family() == family
                        && c.input_lane() == lane
            )
            .then_some(i)
        })
        .collect::<Vec<_>>();
    let expected_count = if lane < 28 { 48 } else { 40 };
    if ids.len() != expected_count {
        return Err(format!(
            "memory lane {lane} for {family:?}: expected {expected_count} synapses, found {}",
            ids.len()
        )
        .into());
    }
    let per_weight = total_gain / ids.len() as f32;
    for i in ids {
        let before = w[i];
        w[i] = per_weight;
        edits.push(json!({
            "index": i,
            "before": before,
            "after": per_weight,
            "reason": reason
        }));
    }
    Ok(())
}
