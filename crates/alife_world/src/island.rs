//! Island terrain data shared by sampling and movement.
use crate::{LocomotionLimits, TerrainData, WorldTerrain};
use std::sync::OnceLock;

static TERRAIN: OnceLock<WorldTerrain> = OnceLock::new();
static TERRAIN_V2: OnceLock<WorldTerrain> = OnceLock::new();

pub const NURSERY_CENTER: alife_core::Vec3f = alife_core::Vec3f::new(95.0, 10.0, 185.0);
pub(crate) const ISLAND_V2_DIGEST: u64 = 10209319968907438224;

pub(crate) fn cached_island_terrain() -> Option<&'static WorldTerrain> {
    TERRAIN.get()
}

pub(crate) fn island_v2_terrain_ref() -> &'static WorldTerrain {
    TERRAIN_V2.get_or_init(|| decode(include_bytes!("../assets/island-v2.bin")))
}

pub fn island_terrain() -> WorldTerrain {
    TERRAIN.get_or_init(|| decode(include_bytes!("../assets/island-v1.bin"))).clone()
}

pub fn island_v2_terrain() -> WorldTerrain {
    island_v2_terrain_ref().clone()
}

fn decode(bytes: &[u8]) -> WorldTerrain {
    assert_eq!(&bytes[..8], b"HLAND001");
    let u32_at = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
    let f32_at = |i| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    let width = u32_at(8);
    let depth = u32_at(12);
    let count = u32_at(28);
    assert_eq!(bytes.len(), 32 + width * depth * 4 + count * 24);
    WorldTerrain::new(
        TerrainData {
            width,
            depth,
            origin_x: f32_at(16),
            origin_z: f32_at(20),
            spacing: f32_at(24),
            heights: (0..width * depth).map(|i| f32_at(32 + i * 4)).collect(),
            obstacles: (0..count)
                .map(|i| std::array::from_fn(|j| f32_at(32 + width * depth * 4 + i * 24 + j * 4)))
                .collect(),
            water_level: Some(0.0),
        },
        LocomotionLimits::default(),
    )
    .expect("validated island bake")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HeadlessScenarioBuilder;
    use alife_core::{OrganismId, Vec3f};

    #[test]
    fn cold_island_resume_shares_only_the_exact_bake_and_preserves_body_limits() {
        // Construct a save without priming the new-game cache. Run this filter
        // alone in a fresh process to exercise Continue as the first action.
        let baked = decode(include_bytes!("../assets/island-v2.bin"));
        let binding = Some(baked.binding());
        assert_eq!(baked.binding().digest, ISLAND_V2_DIGEST);
        let mut state = baked.state();
        state.locomotion.body_radius = 0.375;
        let restored = WorldTerrain::restore(binding, Some(&state)).unwrap().unwrap();
        assert!(std::sync::Arc::ptr_eq(restored.surface(), island_v2_terrain().surface()));
        assert_eq!(restored.limits(), state.locomotion);

        state.locomotion.body_radius = -1.0;
        assert!(WorldTerrain::restore(binding, Some(&state)).is_err());
        state.locomotion = baked.limits();
        state.data.water_level = Some(-0.0);
        assert!(WorldTerrain::restore(binding, Some(&state)).is_err());
        state.data.water_level = Some(0.0);
        state.data.obstacles.push([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        assert!(WorldTerrain::restore(binding, Some(&state)).is_err());
        state.data.obstacles.pop();
        let last = state.data.heights.last_mut().unwrap();
        *last = f32::from_bits(last.to_bits() ^ 1);
        assert!(WorldTerrain::restore(binding, Some(&state)).is_err());

        // An actual edit with its own valid binding still takes the ordinary path.
        let edited = WorldTerrain::new(state.data.clone(), state.locomotion).unwrap();
        let other = WorldTerrain::restore(Some(edited.binding()), Some(&state)).unwrap().unwrap();
        assert_eq!(other.state(), state);
        assert!(!std::sync::Arc::ptr_eq(other.surface(), restored.surface()));
    }

    #[test]
    fn island_new_game_and_restore_keep_the_selected_geometry() {
        let terrain = island_terrain();
        let surface = terrain.surface();
        assert_eq!((surface.width, surface.depth), (321, 385));
        assert!(surface.height(-500.0, -600.0).unwrap() < -5.0);
        assert!(surface.height(28.0, -275.0).unwrap() > 200.0);
        assert!(terrain.walkable(80.0, 250.0));
        assert_eq!(terrain.binding().version, 2);
        let mut world =
            HeadlessScenarioBuilder::new(93026).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
        world.enable_terrain_for_new_game(terrain.clone(), Vec3f::new(80.0, 0.0, 250.0)).unwrap();
        let object = world.entity(world.entity_id("walker").unwrap()).unwrap();
        assert_eq!(object.position.y, surface.height(object.position.x, object.position.z).unwrap());
        let restored = WorldTerrain::restore(Some(terrain.binding()), Some(&terrain.state())).unwrap().unwrap();
        assert_eq!(restored.binding(), terrain.binding());
        assert_eq!(restored.surface().height(28.0, -275.0), surface.height(28.0, -275.0));
    }
}
