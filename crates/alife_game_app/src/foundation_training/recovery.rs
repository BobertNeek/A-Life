//! Recovery acceptance from sealed execution and ordinary body consequences.
use alife_core::{ActionKind, ExperiencePatch, MotorChannel, PhysicalContactKind, WorldEntityId};

pub(super) fn lesson_completed<'a>(
    food: WorldEntityId,
    patches: impl IntoIterator<Item = &'a ExperiencePatch>,
) -> bool {
    let mut patches = patches.into_iter().peekable();
    let Some(first) = patches.peek() else {
        return false;
    };
    let initial = first.pre_action().homeostasis().drives.fatigue;
    if initial < 0.12 {
        return false;
    }
    let target = initial - 0.02;
    let (mut recovered, mut fed_after_recovery, mut final_fatigue) = (false, false, None);
    for patch in patches {
        let outcome = patch.outcome();
        if super::teacher_outcome_blocked(outcome) {
            return false;
        }
        let phys = outcome.measured_physiology;
        final_fatigue = phys.map(|t| t.after.homeostasis.drives.fatigue);
        if rest_executed(patch) {
            recovered |= phys.is_some_and(|t| {
                let (before, after) = (t.before.homeostasis.drives.fatigue, t.after.homeostasis.drives.fatigue);
                after < before && after <= target
            });
        } else if recovered
            && phys.is_some_and(|t| !t.after.body.sleeping)
            && super::selected_eat_consumed(&patch.decision().selected_action, patch.selected_bundle(), outcome, food)
        {
            fed_after_recovery = true;
        }
    }
    fed_after_recovery && final_fatigue.is_some_and(|f| f <= target)
}

fn rest_executed(patch: &ExperiencePatch) -> bool {
    let outcome = patch.outcome();
    if !outcome.success {
        return false;
    }
    let rest_id = ActionKind::Rest.canonical_id();
    if let Some(bundle) = patch.selected_bundle() {
        bundle.channels.iter().any(|cmd| {
            cmd.channel == MotorChannel::Posture
                && cmd.primitive == rest_id
                && outcome.joint.as_ref().is_some_and(|j| {
                    j.channel_outcomes.iter().any(|ch| {
                        ch.channel == MotorChannel::Posture
                            && ch.physical.contact != PhysicalContactKind::Blocked
                            && ch.execution_evidence.is_none_or(|e| e.succeeded)
                    })
                })
        })
    } else {
        let a = &patch.decision().selected_action;
        a.kind == ActionKind::Rest && a.action_id == rest_id && !super::teacher_outcome_blocked(outcome)
    }
}
