//! Offline acquisition evidence and separately reported curriculum credit.
use crate::FoundationTrainingStep;
use alife_core::{
    ChannelCommand, MotorChannel, MotorCommandBundle, OrganismId, PhysicalActionOutcome, PhysicalContactKind, Validate,
    Vec3f, WorldEntityId,
};
use alife_world::{HeadlessActionIds as Id, HeadlessWorld};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const GRAB_FOOD_CURRICULUM_VERSION: u16 = 1;
pub const GRAB_FOOD_ACQUISITION_REWARD: f32 = 0.25;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationGrabFoodSetup {
    pub target: WorldEntityId,
    pub organism: OrganismId,
    pub setup_tick: u64,
    pub initial_energy: f32,
    pub initial_hunger: f32,
    pub initial_health: f32,
    pub initial_sleeping: bool,
    pub initial_owner: Option<OrganismId>,
    pub initial_consumed: bool,
    pub sampling_seed: u64,
    pub sampling_attempts: u32,
    pub realized_body_position: Vec3f,
    pub realized_body_yaw: f32,
    pub food_position: Vec3f,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationGrabAcquisition {
    pub row: usize,
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub sequence_id: u64,
    pub decision_tick: u64,
    pub outcome_tick: u64,
    pub owner_before: Option<OrganismId>,
    pub owner_after: Option<OrganismId>,
    pub consumed_after: bool,
    pub selected_command: ChannelCommand,
    pub physical: PhysicalActionOutcome,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationCurriculumRewardRow {
    pub row: usize,
    pub physiological_reward: f32,
    pub curriculum_reward: f32,
    pub combined_reward: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FoodOwnership {
    owner: Option<OrganismId>,
    consumed: bool,
}

pub(crate) fn food_ownership(world: &HeadlessWorld, target: WorldEntityId) -> Option<FoodOwnership> {
    world.entity(target).map(|f| FoodOwnership { owner: f.carried_by, consumed: f.consumed })
}

#[derive(Debug, Default)]
pub(crate) struct GrabRewardGate {
    first_acquisition_row: Option<usize>,
}

impl GrabRewardGate {
    pub(crate) fn observe(&mut self, row: usize) {
        self.first_acquisition_row.get_or_insert(row);
    }

    pub(crate) fn reward(&self, row: usize, train_rows: usize) -> f32 {
        if row < train_rows && self.first_acquisition_row == Some(row) {
            GRAB_FOOD_ACQUISITION_REWARD
        } else {
            0.0
        }
    }
}

pub(crate) fn selected_grab_command(bundle: &MotorCommandBundle, target: WorldEntityId) -> Option<&ChannelCommand> {
    bundle.channels.iter().find(|c| {
        c.channel == MotorChannel::Manipulation
            && c.primitive == Id::GRAB
            && c.target.and_then(|t| t.entity) == Some(target)
    })
}

pub(crate) fn observe_grab_acquisition(
    setup: &FoundationGrabFoodSetup,
    before: Option<FoodOwnership>,
    world: &HeadlessWorld,
    step: &FoundationTrainingStep,
    row: usize,
) -> Result<Option<FoundationGrabAcquisition>> {
    let after = food_ownership(world, setup.target);
    let unheld = Some(FoodOwnership { owner: None, consumed: false });
    let held = Some(FoodOwnership { owner: Some(setup.organism), consumed: false });
    if before != unheld || after != held || step.behavior.on_policy_log_probability().is_err() {
        return Ok(None);
    }
    let (p, f, b) = (&step.patch, &step.frame, &step.behavior);
    p.validate_contract()?;
    let ev = p.decision().neural_evidence()?;
    let digest = f.frame_digest();
    if f.organism_id() != setup.organism
        || p.header().organism_id != setup.organism
        || b.organism_id != setup.organism.raw()
        || b.tick != f.tick().raw()
        || b.frame_digest != digest
        || p.pre_action().perception().frame_digest() != digest
        || ev.frame_digest != digest
        || ev.dispatch_generation != b.dispatch_generation
        || p.outcome().outcome_tick != world.tick()
        || f.tick().raw() < setup.setup_tick
    {
        return Err("Grab acquisition has inconsistent sealed learner identity/timing".into());
    }
    let Some(cmd) = p.selected_bundle().and_then(|b| selected_grab_command(b, setup.target)) else {
        return Ok(None);
    };
    let Some(cand) = f.candidates().get(b.motor_indices[2] as usize) else {
        return Ok(None);
    };
    if cand.action_id != cmd.primitive || cand.target.entity != Some(setup.target) {
        return Err("Grab acquisition differs from sampled GPU manipulation action".into());
    }
    let Some(physical) = p.outcome().joint.as_ref().and_then(|j| {
        j.channel_outcomes.iter().find_map(|o| {
            (o.channel == MotorChannel::Manipulation
                && o.physical.contact == PhysicalContactKind::Touch
                && o.physical.target_entity == Some(setup.target))
            .then_some(o.physical)
        })
    }) else {
        return Ok(None);
    };
    Ok(Some(FoundationGrabAcquisition {
        row,
        organism: setup.organism,
        target: setup.target,
        sequence_id: p.header().sequence_id.raw(),
        decision_tick: f.tick().raw(),
        outcome_tick: p.outcome().outcome_tick.raw(),
        owner_before: None,
        owner_after: Some(setup.organism),
        consumed_after: false,
        selected_command: cmd.clone(),
        physical,
    }))
}

pub(crate) fn curriculum_reward_row(
    row: usize,
    physiological_reward: f32,
    curriculum_reward: f32,
) -> Result<FoundationCurriculumRewardRow> {
    if !physiological_reward.is_finite()
        || !curriculum_reward.is_finite()
        || !(0.0..=GRAB_FOOD_ACQUISITION_REWARD).contains(&curriculum_reward)
    {
        return Err("invalid Grab curriculum reward components".into());
    }
    Ok(FoundationCurriculumRewardRow {
        row,
        physiological_reward,
        curriculum_reward,
        combined_reward: physiological_reward + curriculum_reward,
    })
}
