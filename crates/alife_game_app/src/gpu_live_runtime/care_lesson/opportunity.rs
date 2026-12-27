//! Passive opportunity audit after the living learner has acted. The only
//! source of possible targets is that tick's sealed EAT candidate list.
use alife_core::{
    channel_command_for_action, ActionCandidate, MotorChannel, MotorCommandBundle, PhysicalContactKind, WorldEntityId,
};
use alife_world::{HeadlessActionIds, HeadlessMotorChannelReceipt, HeadlessMotorTransactionError, HeadlessWorld};
use serde_json::{json, Value};

use super::{bite, LiveBrainTickSummary, Runtime, LEARNER};

#[derive(Default)]
pub(super) struct FoodAvailability {
    stationary: Vec<u64>,
    available: Vec<u64>,
}

impl FoodAvailability {
    pub(super) fn measure<const N: usize>(
        before: &HeadlessWorld,
        offered: [WorldEntityId; N],
        candidates: &[ActionCandidate],
        bundle: &MotorCommandBundle,
        actual: &[HeadlessMotorChannelReceipt],
    ) -> Self {
        // The stationary check runs EAT alone, without the learner's step
        // or turn. Both checks start from the same pre-action world.
        let still = MotorCommandBundle::new(LEARNER, bundle.sequence_id, bundle.tick, Vec::new()).unwrap();
        Self {
            stationary: executable_targets(before, offered, candidates, &still, &[]),
            available: executable_targets(before, offered, candidates, bundle, actual),
        }
    }

    pub(super) fn record(self, step: &mut Value) {
        step["stationary_food_ids"] = json!(self.stationary);
        step["available_food_ids"] = json!(self.available);
    }
}

pub(super) fn food_availability<const N: usize>(
    before: &HeadlessWorld,
    rt: &Runtime,
    row: &LiveBrainTickSummary,
    offered: [WorldEntityId; N],
) -> FoodAvailability {
    assert_eq!(before.tick(), row.world_tick_before);
    if !row.patch_sealed {
        return FoodAvailability::default();
    }
    let patch = rt.latest_sealed_patch_for(LEARNER).unwrap();
    let bundle = patch.selected_bundle().unwrap();
    let actual = row.motor_execution.as_ref().unwrap();
    assert_eq!(bundle.channels, actual.requested_channels);
    assert_eq!(bundle.tick, before.tick());
    assert_eq!(bundle.organism_id, LEARNER);
    let ids = FoodAvailability::measure(
        before,
        offered,
        patch.pre_action().perception().candidates(),
        bundle,
        &actual.channel_receipts,
    );
    // The assigned alternative for an actual attempt must reproduce the
    // measured bite (or failure), including when a sibling channel failed.
    for command in &bundle.channels {
        if command.primitive == HeadlessActionIds::EAT {
            if let Some(id) = command.target.and_then(|t| t.entity).filter(|id| offered.contains(id)) {
                assert_eq!(ids.available.contains(&id.raw()), bite(row) == Some(id));
            }
        }
    }
    ids
}

fn before_manipulation(channel: MotorChannel) -> bool {
    matches!(channel, MotorChannel::Locomotion | MotorChannel::Orientation)
}

pub(super) fn executable_targets<const N: usize>(
    before: &HeadlessWorld,
    offered: [WorldEntityId; N],
    candidates: &[ActionCandidate],
    bundle: &MotorCommandBundle,
    actual: &[HeadlessMotorChannelReceipt],
) -> Vec<u64> {
    let Some(actor) = before.organism_registry().get(LEARNER).filter(|r| r.lifecycle().is_alive()) else {
        return Vec::new();
    };
    let mut available = Vec::new();
    for id in offered {
        let Some(target) =
            candidates.iter().find(|c| c.action_id == HeadlessActionIds::EAT && c.target.entity == Some(id))
        else {
            continue;
        };
        // Locomotion and orientation precede manipulation in the world. Replay
        // the original requests, not their already embodiment-adjusted receipts.
        // Later vocal/posture channels have no bearing on reach or grasp.
        let mut channels: Vec<_> = bundle.channels.iter().filter(|c| before_manipulation(c.channel)).cloned().collect();
        let command = target.to_command(LEARNER, target.sensor_confidence).unwrap();
        channels.push(channel_command_for_action(MotorChannel::Manipulation, &command).unwrap());
        let attempt = MotorCommandBundle::new(LEARNER, bundle.sequence_id, bundle.tick, channels).unwrap();
        // Each alternative gets the same untouched pre-action world. Ordinary
        // registered execution validates the body, possession, clearance,
        // safe release of other objects and the exact first bite. Bitter food
        // is edible, so a safe-food supervision predicate would be incorrect.
        let receipt = match before.clone().apply_registered_motor_bundle(&attempt, actor.world_entity_id()) {
            Ok(receipt) => receipt,
            Err(HeadlessMotorTransactionError::UnsupportedChannel(MotorChannel::Manipulation)) => continue,
            Err(error) => panic!("could not verify physical EAT opportunity: {error:?}"),
        };
        for prior in receipt.channel_receipts.iter().filter(|r| before_manipulation(r.command.channel)) {
            let measured = actual.iter().find(|r| r.command.channel == prior.command.channel).unwrap();
            assert_eq!(prior.physical, measured.physical, "movement diverged before EAT");
        }
        if receipt.joint.channel_outcomes.iter().any(|ch| {
            ch.physical.contact == PhysicalContactKind::Consumed
                && ch.physical.target_entity == Some(id)
                && ch.execution_evidence.is_some_and(|e| {
                    e.succeeded && e.primitive == HeadlessActionIds::EAT && e.command_target == Some(id)
                })
        }) {
            available.push(id.raw());
        }
    }
    available
}
