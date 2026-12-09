//! Passive lesson diagnostics from existing CPU-side action and outcome records.

use alife_core::{DecisionSnapshot, MotorCommandBundle, PerceptionFrame, PostActionOutcome};
use alife_gpu_backend::GpuTrainingRolloutReceipt;

/// The representative is retained for older readers; actual concurrent motor
/// commands come from the sealed patch's bounded (at most six-channel) bundle.
/// Global grip and joint success do not identify a candidate's owner or success.
/// Decision, bundle, and outcome must come from the same already-sealed patch.
/// Receipt identity is copied, never reconstructed from the legacy frame tick.
pub(super) fn serialize_step(
    frame: &PerceptionFrame,
    behavior: &GpuTrainingRolloutReceipt,
    decision: &DecisionSnapshot,
    selected_bundle: Option<&MotorCommandBundle>,
    outcome: &PostActionOutcome,
    lesson_target_held_before_decision: Option<bool>,
) -> serde_json::Value {
    let chosen = frame
        .candidates()
        .get(behavior.representative_index as usize);
    let neural_evidence = decision.neural_evidence().ok();
    let mut trace = serde_json::json!({
        "tick": frame.tick().raw(),
        "lesson_target_held_before_decision": lesson_target_held_before_decision,
        "global_grip_before_decision": frame.sensory().channels.tactile_contact[2],
        "position": frame.body().pose.translation,
        "gaze_rotation": frame.body().pose.rotation,
        "terrain_ranges": frame.sensory().channels.visual_affordance,
        "heard_tokens": frame.sensory().language_context.heard_tokens,
        "vocalized_token": frame.sensory().language_context.vocalized_token,
        "semantic_context": frame.sensory().semantic_context,
        "chosen_action": chosen.map(|candidate| candidate.action_id.raw()),
        "chosen_target": chosen.and_then(|candidate| candidate.target.entity),
        "chosen_family": chosen.map(|candidate| candidate.family),
        "object_slots": frame.grounded_object_slots(),
        "selected_commands": selected_bundle.map(|bundle| bundle.channels.iter().map(|command| serde_json::json!({
            "channel": command.channel,
            "primitive": command.primitive.raw(),
            "target": command.target,
        })).collect::<Vec<_>>()),
        "representative_mask": behavior.representative_mask,
        "motor_masks": behavior.motor_masks,
        "motor_indices": behavior.motor_indices,
        "sampling": behavior.sampling,
        "candidates": frame.candidates().iter().enumerate().map(|(index, candidate)| serde_json::json!({
            "index": candidate.candidate_index,
            "action": candidate.action_id.raw(),
            "family": candidate.family,
            "target": candidate.target.entity,
            "observation": candidate.observation,
            "target_position": candidate.target.position,
            "logit": behavior.logits[index],
        })).collect::<Vec<_>>(),
        "success": outcome.success,
        "frustration_delta": outcome.frustration_delta.raw(),
        "prediction_error": outcome.prediction_error.raw(),
        "physical": outcome.physical,
        "channel_outcomes": outcome.joint.as_ref().map(|joint| &joint.channel_outcomes),
        "experienced_valence": outcome.experienced_valence(),
        "physiology": outcome.measured_physiology.map(|transition| serde_json::json!({
            "before_energy": transition.before.body.energy,
            "after_energy": transition.after.body.energy,
            "before_hunger": transition.before.homeostasis.drives.hunger,
            "after_hunger": transition.after.homeostasis.drives.hunger,
            "before_health": transition.before.body.health,
            "after_health": transition.after.body.health,
            "before_injury": transition.before.body.injury,
            "after_injury": transition.after.body.injury,
            "before_pain": transition.before.homeostasis.drives.pain,
            "after_pain": transition.after.homeostasis.drives.pain,
            "before_brain_atp": transition.before.homeostasis.drives.brain_atp,
            "after_brain_atp": transition.after.homeostasis.drives.brain_atp,
            "before_fatigue": transition.before.homeostasis.drives.fatigue,
            "after_fatigue": transition.after.homeostasis.drives.fatigue,
        })),
    });
    trace["organism_id"] = serde_json::json!(decision.organism_id.raw());
    trace["sequence_id"] = serde_json::json!(decision.sequence_id.raw());
    trace["decision_tick"] = serde_json::json!(decision.decision_tick.raw());
    trace["outcome_tick"] = serde_json::json!(outcome.outcome_tick.raw());
    trace["frame_digest"] =
        serde_json::json!(neural_evidence.map(|evidence| evidence.frame_digest));
    trace["dispatch_generation"] =
        serde_json::json!(neural_evidence.map(|evidence| evidence.dispatch_generation));
    trace["behavior"] = serde_json::json!(behavior.behavior);
    trace
}
