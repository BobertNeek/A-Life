//! Recovery acceptance from sealed execution and ordinary body consequences.
use alife_core::{ActionKind, ExperiencePatch, MotorChannel, WorldEntityId};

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
    let mut recovered = false;
    let mut fed_after_recovery = false;
    let mut final_fatigue = None;
    for patch in patches {
        let outcome = patch.outcome();
        if super::teacher_outcome_blocked(outcome) {
            return false;
        }
        let physiology = outcome.measured_physiology;
        final_fatigue = physiology.map(|t| t.after.homeostasis.drives.fatigue);
        if rest_executed(patch) {
            // Interruptions and concurrent channels are allowed, but Rest must
            // actually reduce fatigue and reach the original recovery threshold.
            recovered |= physiology.is_some_and(|t| {
                t.after.homeostasis.drives.fatigue < t.before.homeostasis.drives.fatigue
                    && t.after.homeostasis.drives.fatigue <= target
            });
        } else if recovered
            && physiology.is_some_and(|t| !t.after.body.sleeping)
            && super::selected_eat_consumed(
                &patch.decision().selected_action,
                patch.selected_bundle(),
                outcome,
                food,
            )
        {
            // A simultaneous Eat+Rest meal alone is not waking re-engagement.
            fed_after_recovery = true;
        }
    }
    fed_after_recovery && final_fatigue.is_some_and(|fatigue| fatigue <= target)
}

fn rest_executed(patch: &ExperiencePatch) -> bool {
    let outcome = patch.outcome();
    if !outcome.success {
        return false;
    }
    if let Some(bundle) = patch.selected_bundle() {
        bundle.channels.iter().any(|command| {
            command.channel == MotorChannel::Posture
                && command.primitive == ActionKind::Rest.canonical_id()
                && outcome.joint.as_ref().is_some_and(|joint| {
                    joint.channel_outcomes.iter().any(|channel| {
                        channel.channel == MotorChannel::Posture
                            && channel.physical.contact != alife_core::PhysicalContactKind::Blocked
                    })
                })
        })
    } else {
        let action = &patch.decision().selected_action;
        action.kind == ActionKind::Rest
            && action.action_id == ActionKind::Rest.canonical_id()
            && !super::teacher_outcome_blocked(outcome)
    }
}
