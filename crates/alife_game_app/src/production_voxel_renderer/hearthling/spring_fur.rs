//! Tiered distance budget over the shared `norn_fur` secondary-motion plugin.
//!
//! Only the closest visible LOD0 creatures within close-up range simulate live
//! spring physics. Distant or paused scenes stay at `simulate = false`, where
//! `norn_fur` early-exits before calling `TransformHelper`.
use super::*;
use bevy::app::AnimationSystems;

pub(super) use norn_fur::NornFur;

const MAX_ACTIVE_SIMULATED_CREATURES: usize = 3;
const SIMULATE_RANGE_M: f32 = 8.5;

pub(super) fn install(app: &mut App) {
    app.add_plugins(norn_fur::NornFurPlugin).add_systems(
        PostUpdate,
        budget_active_locks
            .after(AnimationSystems)
            .before(norn_fur::NornFurSystems),
    );
}

fn select_nearest_candidates(
    candidates: impl Iterator<Item = (f32, Entity)>,
) -> [Option<Entity>; MAX_ACTIVE_SIMULATED_CREATURES] {
    let limit = SIMULATE_RANGE_M * SIMULATE_RANGE_M;
    let mut best = [(limit, Entity::PLACEHOLDER); MAX_ACTIVE_SIMULATED_CREATURES];
    for candidate in candidates.filter(|(d2, _)| *d2 < limit) {
        let index = best.partition_point(|other| *other <= candidate);
        if index < MAX_ACTIVE_SIMULATED_CREATURES {
            best[index..].rotate_right(1);
            best[index] = candidate;
        }
    }
    best.map(|(d2, entity)| (d2 < limit).then_some(entity))
}

fn budget_active_locks(
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    roots: Query<&Transform, With<HearthlingVisual>>,
    mut scenes: Query<(Entity, &ChildOf, &HearthlingModel, &mut NornFur)>,
) {
    let paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
    let Some(camera) = cameras.iter().next() else {
        return;
    };
    if paused {
        for (_, _, _, mut fur) in &mut scenes {
            if fur.simulate {
                fur.simulate = false;
            }
        }
        return;
    }
    let eye = island::viewing_eye(
        camera.0,
        camera.1,
        terrain.as_ref().map(|t| t.0.surface().as_ref()),
    );
    let forward = *camera.0.forward();
    let active =
        select_nearest_candidates(scenes.iter().filter_map(|(entity, parent, model, _)| {
            if model.lod() != 0 {
                return None;
            }
            let pose = roots.get(parent.parent()).ok()?;
            let offset = pose.translation - eye;
            (offset.dot(forward) >= -0.75).then(|| (offset.length_squared(), entity))
        }));
    for (entity, _, model, mut fur) in &mut scenes {
        let want = model.lod() == 0 && active.contains(&Some(entity));
        if fur.simulate != want {
            fur.simulate = want;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_selects_at_most_three_closest_creatures_within_close_range() {
        let mut world = World::new();
        let entities =
            [3.0_f32, 12.0, 5.5, 2.0, 7.0, 4.0].map(|d| (d * d, world.spawn_empty().id()));
        let selected = select_nearest_candidates(entities.into_iter());
        assert_eq!(
            selected,
            [
                Some(entities[3].1),
                Some(entities[0].1),
                Some(entities[5].1)
            ]
        );
    }
}
