//! Offline simulator rehearsal accounting. No observations, actions or rewards
//! are synthesized here; a host must execute each scheduled attempt.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RehearsalSource {
    Fresh,
    Success,
    DifficultFailure,
    Holdout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SceneVariation {
    Original,
    FoodLeft,
    FoodRight,
    FoodFarther,
    ObstacleLeft,
    ObstacleRight,
}
impl SceneVariation {
    pub fn for_attempt(attempt: usize) -> Self {
        [
            Self::FoodLeft,
            Self::FoodRight,
            Self::FoodFarther,
            Self::ObstacleLeft,
            Self::ObstacleRight,
        ][attempt % 5]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RehearsalLineage {
    pub rollout: u64,
    pub parent_rollout: Option<u64>,
    pub parent_snapshot: Option<u64>,
    pub world_seed: u64,
    pub sampling_seed: u64,
    pub policy_version: u64,
    pub foundation_digest: [u8; 32],
    pub source: RehearsalSource,
    pub variation: SceneVariation,
    /// A new stochastic rollout does not establish historical scene freshness.
    pub historically_fresh: bool,
}
impl RehearsalLineage {
    pub fn validate(&self) -> Result<(), &'static str> {
        let retry = matches!(
            self.source,
            RehearsalSource::Success | RehearsalSource::DifficultFailure
        );
        if self.world_seed == 0
            || self.sampling_seed == 0
            || self.foundation_digest == [0; 32]
            || retry != self.parent_snapshot.is_some()
            || retry != self.parent_rollout.is_some()
            || self
                .parent_rollout
                .is_some_and(|parent| parent >= self.rollout)
            || (retry && self.historically_fresh)
            || (!retry && self.variation != SceneVariation::Original)
        {
            return Err("inconsistent simulator rehearsal lineage");
        }
        Ok(())
    }
    pub fn require_policy(&self, version: u64, digest: [u8; 32]) -> Result<(), &'static str> {
        self.validate()?;
        if self.policy_version != version || self.foundation_digest != digest {
            return Err("snapshot policy changed; recollect with the current policy");
        }
        Ok(())
    }
}

/// Bounded stratified FIFO. One slot per (root scene, variation) avoids a common
/// easy scene crowding out other successful examples. Failures have a separate pool.
#[derive(Debug)]
pub struct DiverseRehearsalPool<T> {
    capacity: usize,
    entries: Vec<((u64, SceneVariation), T)>,
    cursor: usize,
}
impl<T> DiverseRehearsalPool<T> {
    pub fn new(capacity: usize) -> Result<Self, &'static str> {
        if !(1..=32).contains(&capacity) {
            return Err("pool capacity must be in 1..=32");
        }
        Ok(Self {
            capacity,
            entries: Vec::new(),
            cursor: 0,
        })
    }
    pub fn retain(&mut self, seed: u64, variation: SceneVariation, snapshot: T) {
        let key = (seed, variation);
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.0 == key) {
            entry.1 = snapshot;
        } else {
            if self.entries.len() == self.capacity {
                self.entries.remove(0);
            }
            self.entries.push((key, snapshot));
        }
    }
    pub fn next_example(&mut self) -> Option<&T> {
        if self.entries.is_empty() {
            return None;
        }
        let index = self.cursor % self.entries.len();
        self.cursor = self.cursor.wrapping_add(1);
        Some(&self.entries[index].1)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A guaranteed fresh-scene reservation and a difficult-failure reservation.
/// Empty pools fall back to fresh scenes; pool availability never blocks work.
pub fn rehearsal_source(attempt: usize, control_fresh: bool) -> RehearsalSource {
    if control_fresh || attempt.is_multiple_of(4) {
        RehearsalSource::Fresh
    } else if attempt % 4 == 3 {
        RehearsalSource::DifficultFailure
    } else {
        RehearsalSource::Success
    }
}

/// Train and holdout seeds are disjoint within the run. This is deliberately
/// weaker than historically unseen admission, which needs the campaign ledger.
pub fn validate_scene_partition(train: &[u64], holdout: &[u64]) -> Result<(), &'static str> {
    let seen: BTreeSet<_> = train.iter().copied().collect();
    let held: BTreeSet<_> = holdout.iter().copied().collect();
    if train.is_empty()
        || holdout.is_empty()
        || seen.len() != train.len()
        || held.len() != holdout.len()
        || seen.contains(&0)
        || held.contains(&0)
        || !seen.is_disjoint(&held)
    {
        return Err("training and holdout scenes must be unique and disjoint");
    }
    Ok(())
}

/// No burn-in or bootstrap row receives an actor/value loss. A branch is one
/// independent sequence; callers may not join its GAE tail to another attempt.
pub fn rehearsal_loss_range(
    ticks: usize,
    burn_in: usize,
    terminal: bool,
) -> Result<std::ops::Range<usize>, &'static str> {
    let end = ticks
        .checked_sub(usize::from(!terminal))
        .ok_or("missing bootstrap")?;
    if ticks > crate::MAX_TRAINING_SEQUENCE_TICKS || burn_in >= end {
        return Err("attempt needs burn-in, train rows and a real bootstrap or terminal boundary");
    }
    Ok(burn_in..end)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppliedSceneVariation {
    pub variation: SceneVariation,
    pub target: alife_core::WorldEntityId,
    pub food_before: alife_core::Vec3f,
    pub food_after: alife_core::Vec3f,
    pub obstacle: Option<alife_core::WorldEntityId>,
}

/// Branch the *complete* authoritative world. The original is immutable even if
/// validation fails. Only scenery changes: organism biology, identities, hands,
/// tracking, ecology, speech and clocks are inherited through HeadlessWorld::clone.
/// Neural/private-host checkpoint restoration remains the caller's responsibility.
pub fn perturb_rehearsal_world(
    world: &alife_world::HeadlessWorld,
    organism: alife_core::OrganismId,
    target: alife_core::WorldEntityId,
    variation: SceneVariation,
) -> Result<(alife_world::HeadlessWorld, AppliedSceneVariation), &'static str> {
    use alife_core::Vec3f;
    use alife_world::WorldObjectKind;
    let food = world.entity(target).ok_or("missing food target")?;
    let record = world
        .organism_registry()
        .get(organism)
        .ok_or("missing organism biology")?;
    let agent = world
        .entity(record.world_entity_id())
        .ok_or("missing learner")?;
    record
        .validate_contract()
        .map_err(|_| "invalid organism state")?;
    if !record.lifecycle().is_alive()
        || food.kind != WorldObjectKind::Food
        || food.consumed
        || food.carried_by.is_some()
        || world.player_held_object() == Some(target)
    {
        return Err("variation requires a live learner and unconsumed unheld food");
    }
    let dx = food.position.x - agent.position.x;
    let dz = food.position.z - agent.position.z;
    let norm = dx.hypot(dz);
    if !norm.is_finite() || norm < 0.1 {
        return Err("food direction is too short to vary safely");
    }
    let forward = (dx / norm, dz / norm);
    let side = (-forward.1, forward.0);
    let mut next = world.clone();
    let mut after = food.position;
    let mut obstacle = None;
    match variation {
        SceneVariation::Original => {}
        SceneVariation::FoodLeft | SceneVariation::FoodRight | SceneVariation::FoodFarther => {
            let (lateral, farther) = match variation {
                SceneVariation::FoodLeft => (agent.radius + food.radius + 0.35, 0.0),
                SceneVariation::FoodRight => (-(agent.radius + food.radius + 0.35), 0.0),
                _ => (0.0, 1.5),
            };
            after = Vec3f::new(
                after.x + lateral * side.0 + farther * forward.0,
                after.y,
                after.z + lateral * side.1 + farther * forward.1,
            );
            validate_placement(world, target, after, food.radius)?;
            next.editor_move_object(target, after)
                .map_err(|_| "food move rejected")?;
            after = next.entity(target).ok_or("food disappeared")?.position;
            let mut physical = food.grounded_physical;
            physical.velocity = Vec3f::ZERO;
            next.set_grounded_physical_properties(target, physical)
                .map_err(|_| "food geometry rejected")?;
        }
        SceneVariation::ObstacleLeft | SceneVariation::ObstacleRight => {
            let sign = if variation == SceneVariation::ObstacleLeft {
                1.0
            } else {
                -1.0
            };
            let position = Vec3f::new(
                agent.position.x + dx * 0.5 + side.0 * sign * (agent.radius + 0.5),
                agent.position.y,
                agent.position.z + dz * 0.5 + side.1 * sign * (agent.radius + 0.5),
            );
            validate_placement(world, target, position, 0.25)?;
            // Also exclude the target: an obstacle may not enclose the food.
            if (position.x - food.position.x).hypot(position.z - food.position.z)
                <= 0.25 + food.radius + 0.05
            {
                return Err("obstacle overlaps food");
            }
            let label = format!(
                "rehearsal-obstacle-{}-{}",
                world.tick().raw(),
                world.object_count()
            );
            obstacle = Some(
                next.editor_spawn_object(alife_world::WorldEditorSpawnSpec {
                    label,
                    kind: WorldObjectKind::Obstacle,
                    organism_id: None,
                    position,
                    nutrition: 0.0,
                    hazard_pain: 0.0,
                    radius: 0.25,
                    token_id: None,
                })
                .map_err(|_| "obstacle spawn rejected")?,
            );
        }
    }
    Ok((
        next,
        AppliedSceneVariation {
            variation,
            target,
            food_before: food.position,
            food_after: after,
            obstacle,
        },
    ))
}

fn validate_placement(
    world: &alife_world::HeadlessWorld,
    ignored: alife_core::WorldEntityId,
    position: alife_core::Vec3f,
    radius: f32,
) -> Result<(), &'static str> {
    use alife_world::WorldObjectKind;
    position.validate().map_err(|_| "nonfinite position")?;
    if !radius.is_finite() || radius <= 0.0 || position.x.abs() > 512.0 || position.z.abs() > 512.0
    {
        return Err("placement outside rehearsal bounds");
    }
    if let Some(terrain) = world.terrain() {
        for (x, z) in [
            (position.x, position.z),
            (position.x - radius, position.z),
            (position.x + radius, position.z),
            (position.x, position.z - radius),
            (position.x, position.z + radius),
        ] {
            if !terrain.walkable(x, z) {
                return Err("placement intersects terrain or its boundary");
            }
        }
    }
    for object in world.object_snapshots() {
        if object.id != ignored
            && !object.consumed
            && matches!(
                object.kind,
                WorldObjectKind::Agent | WorldObjectKind::Obstacle | WorldObjectKind::Hazard
            )
            && (position.x - object.position.x).hypot(position.z - object.position.z)
                <= radius + object.radius + 0.05
        {
            return Err("placement intersects body or solid scenery");
        }
    }
    Ok(())
}

/// Timing for an action followed by possibly later canonical terminal biology.
/// The terminal tail is discounted from the action outcome, while GAE sees the
/// complete decision-to-death interval, matching ordinary collection semantics.
pub fn terminal_credit_timing(
    decision: u64,
    outcome: u64,
    terminal: u64,
    half_life: f32,
) -> Result<(f32, f32), &'static str> {
    if outcome <= decision || terminal < outcome || !half_life.is_finite() || half_life <= 0.0 {
        return Err("invalid terminal credit timing");
    }
    let elapsed = (terminal - decision) as f32 / 20.0;
    let gap_seconds = (terminal - outcome) as f64 / 20.0;
    let discount = (-std::f64::consts::LN_2 * gap_seconds / f64::from(half_life)).exp() as f32;
    Ok((elapsed, discount))
}
