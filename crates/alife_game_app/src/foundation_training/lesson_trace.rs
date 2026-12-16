//! Passive lesson diagnostics from existing CPU-side action and outcome records.
use alife_core::{DecisionSnapshot, MotorCommandBundle, PerceptionFrame, PostActionOutcome};
use alife_gpu_backend::GpuTrainingRolloutReceipt;
use serde_json::{json, Value};

pub(super) fn serialize_step(
    frame: &PerceptionFrame,
    behavior: &GpuTrainingRolloutReceipt,
    decision: &DecisionSnapshot,
    selected_bundle: Option<&MotorCommandBundle>,
    outcome: &PostActionOutcome,
    lesson_target_held_before_decision: Option<bool>,
) -> Value {
    let chosen = frame.candidates().get(behavior.representative_index as usize);
    let neural = decision.neural_evidence().ok();
    let sensory = frame.sensory();
    let mut trace = json!({
        "tick": frame.tick().raw(),
        "lesson_target_held_before_decision": lesson_target_held_before_decision,
        "global_grip_before_decision": sensory.channels.tactile_contact[2],
        "position": frame.body().pose.translation,
        "gaze_rotation": frame.body().pose.rotation,
        "terrain_ranges": sensory.channels.visual_affordance,
        "heard_tokens": sensory.language_context.heard_tokens,
        "vocalized_token": sensory.language_context.vocalized_token,
        "semantic_context": sensory.semantic_context,
        "chosen_action": chosen.map(|c| c.action_id.raw()),
        "chosen_target": chosen.and_then(|c| c.target.entity),
        "chosen_family": chosen.map(|c| c.family),
        "object_slots": frame.grounded_object_slots(),
        "selected_commands": selected_bundle.map(|b| b.channels.iter().map(|c| json!({
            "channel": c.channel, "primitive": c.primitive.raw(), "target": c.target,
        })).collect::<Vec<_>>()),
        "representative_mask": behavior.representative_mask,
        "motor_masks": behavior.motor_masks,
        "motor_indices": behavior.motor_indices,
        "sampling": behavior.sampling,
        "candidates": frame.candidates().iter().enumerate().map(|(i, c)| json!({
            "index": c.candidate_index, "action": c.action_id.raw(), "family": c.family,
            "target": c.target.entity, "observation": c.observation,
            "target_position": c.target.position, "logit": behavior.logits[i],
        })).collect::<Vec<_>>(),
        "success": outcome.success,
        "frustration_delta": outcome.frustration_delta.raw(),
        "prediction_error": outcome.prediction_error.raw(),
        "physical": outcome.physical,
        "channel_outcomes": outcome.joint.as_ref().map(|j| &j.channel_outcomes),
        "experienced_valence": outcome.experienced_valence(),
        "physiology": outcome.measured_physiology.map(|t| json!({
            "before_energy": t.before.body.energy, "after_energy": t.after.body.energy,
            "before_hunger": t.before.homeostasis.drives.hunger, "after_hunger": t.after.homeostasis.drives.hunger,
            "before_health": t.before.body.health, "after_health": t.after.body.health,
            "before_injury": t.before.body.injury, "after_injury": t.after.body.injury,
            "before_pain": t.before.homeostasis.drives.pain, "after_pain": t.after.homeostasis.drives.pain,
            "before_brain_atp": t.before.homeostasis.drives.brain_atp, "after_brain_atp": t.after.homeostasis.drives.brain_atp,
            "before_fatigue": t.before.homeostasis.drives.fatigue, "after_fatigue": t.after.homeostasis.drives.fatigue,
        })),
    });
    trace["organism_id"] = json!(decision.organism_id.raw());
    trace["sequence_id"] = json!(decision.sequence_id.raw());
    trace["decision_tick"] = json!(decision.decision_tick.raw());
    trace["outcome_tick"] = json!(outcome.outcome_tick.raw());
    trace["frame_digest"] = json!(neural.map(|e| e.frame_digest));
    trace["dispatch_generation"] = json!(neural.map(|e| e.dispatch_generation));
    trace["behavior"] = json!(behavior.behavior);
    trace
}
