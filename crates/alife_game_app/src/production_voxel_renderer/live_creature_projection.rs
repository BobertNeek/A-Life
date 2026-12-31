//! Live authoritative creature projection into Bevy transforms and selection indexes.
use super::*;
use alife_core::Validate;

pub(crate) fn project_live_world_to_creature_roots(world: &mut World) {
    if !world.contains_resource::<PresentationFrames>() {
        return;
    }
    world.resource_scope(|world, frame: bevy::prelude::Mut<PresentationFrames>| {
        if !frame.is_changed() {
            return;
        }
        world.resource_scope(|world, mut scene: bevy::prelude::Mut<VoxelScene>| {
            project_roots(world, &frame.current, &mut scene);
        });
        spawn_newborns(world, &frame.current);
    });
}

fn project_roots(world: &mut World, frame: &LiveBrainPresentationFrame, scene: &mut VoxelScene) {
    let highlands = world.contains_resource::<creature_grounding::SelectedTerrain>();
    scene.creature_refs_by_tile.clear();
    let mut rendered_count = 0_usize;
    let mut roots =
        world.query::<(&CreatureAssemblyRoot, &mut VoxelCreatureMarker, &mut CreatureVisualMarker, &mut Transform)>();
    for (root, mut creature, mut visual, mut transform) in roots.iter_mut(world) {
        let mut projected = *transform;
        let Some(object) =
            project_authoritative_creature_root_transform(root.stable_id, root.organism_id, &mut projected, frame)
        else {
            continue;
        };
        let tile = VoxelTileCoord::new(object.position.x.floor() as i32, object.position.z.floor() as i32);
        let surface_height = if highlands {
            object.position.y
        } else {
            scene.tile_heights.get(&tile).copied().unwrap_or(visual.surface_height)
        };
        projected.translation.y = grounded_root_height(
            surface_height,
            0.04,
            visual.local_bounds,
            visual.base_scale.to_array(),
            bevy::math::Mat3::IDENTITY.to_cols_array(),
        );
        transform.set_if_neq(projected);
        if creature.tile != tile {
            creature.tile = tile;
        }
        if visual.tile != tile {
            visual.tile = tile;
        }
        if visual.surface_height != surface_height {
            visual.surface_height = surface_height;
        }
        if visual.base_translation != projected.translation {
            visual.base_translation = projected.translation;
        }
        if visual.body_yaw != object.body_yaw {
            visual.body_yaw = object.body_yaw;
        }
        if visual.head_yaw != object.head_yaw {
            visual.head_yaw = object.head_yaw;
        }

        if let Some(row) = frame.organism(root.stable_id) {
            let homeostasis = &row.biochemistry.homeostasis;
            if homeostasis.validate_contract().is_ok() {
                let action = row.motor.as_ref().and_then(|m| m.action_kind);
                let expr = crate::creature_expression_state(row.sleep_phase, homeostasis);
                let anim = crate::creature_animation_state(row.sleep_phase, homeostasis, action);
                if visual.expression != expr {
                    visual.expression = expr;
                }
                if visual.animation != anim {
                    visual.animation = anim;
                }
            }
        }
        let chunk = VoxelChunkCoord::for_tile(16, tile);
        scene.creature_refs_by_tile.insert(
            tile,
            StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(root.stable_id),
                chunk,
                tile: Some(tile),
            },
        );
        rendered_count = rendered_count.saturating_add(1);
    }
    scene.creature_render_count = rendered_count;
}

fn spawn_newborns(world: &mut World, frame: &LiveBrainPresentationFrame) {
    let Some(context) = world.get_resource::<CreatureSpawnContext>() else { return };
    let scene = world.resource::<VoxelScene>();
    let slots = usize::from(context.settings.max_visible_creatures).saturating_sub(scene.creature_render_count);
    if slots == 0 {
        return;
    }
    let Some(entity_map) = world.get_resource::<BevyEntityMap>() else { return };
    let Some(runtime) = world.get_non_send::<BrainRuntime>() else { return };
    let tile_heights = &scene.tile_heights;
    let mut newborns = Vec::new();
    for row in frame.organisms() {
        let Some(object) = frame.object(row.world_entity_id) else { continue };
        if object.kind != WorldObjectKind::Agent || object.organism_id != Some(row.organism_id) {
            continue;
        }
        if let Some(entity) = entity_map.bevy_entity(object.id) {
            let root = world.get::<CreatureAssemblyRoot>(entity);
            let visual = world.get::<CreatureVisualMarker>(entity);
            if root.is_some_and(|r| r.stable_id == object.id && r.organism_id == row.organism_id)
                && visual.is_some_and(|v| v.stable_id == object.id && v.organism_id == row.organism_id)
            {
                continue;
            }
        }
        let Some(appearance) = runtime.runtime.creature_appearance(row.organism_id, row.genome.id, row.world_entity_id)
        else {
            continue;
        };
        let tile = VoxelTileCoord::new(object.position.x.floor() as i32, object.position.z.floor() as i32);
        let chunk = if tile_heights.contains_key(&tile) {
            VoxelChunkCoord::for_tile(16, tile)
        } else {
            VoxelChunkCoord::new(0, 0)
        };
        if let Some(rec) = live_creature_visual_record(frame, appearance, object, tile, chunk) {
            newborns.push(rec);
            if newborns.len() == slots {
                break;
            }
        }
    }
    if newborns.is_empty() {
        return;
    }
    let Ok(prepared) = prepare_creature_batch(&newborns, tile_heights, context) else { return };
    let added = spawn_prepared_creature_batch(world, prepared);
    let added_count = added.rendered_creature_count;
    #[cfg(feature = "production-voxel-frontend")]
    for n in newborns.iter().take(added_count) {
        let id = n.visual.organism_id;
        let just_born = world.get_non_send::<BrainRuntime>().is_some_and(|r| {
            let w = r.runtime.world();
            w.island_dressing_state().is_some()
                && w.organism_registry().get(id).is_some_and(|o| {
                    o.birth_tick() != Tick::ZERO && w.tick().raw().saturating_sub(o.birth_tick().raw()) < 20
                })
        });
        if just_born {
            if let Some(root) = world.resource::<BevyEntityMap>().bevy_entity(n.visual.stable_id) {
                hearthling::ferracotta::birth::start(world, root);
            }
        }
    }
    if let Some(mut s) = world.get_resource_mut::<CreatureScene>() {
        append_creature_scene_resource(&mut s, added);
    }
    if let Some(mut s) = world.get_resource_mut::<VoxelScene>() {
        s.creature_render_count = s.creature_render_count.saturating_add(added_count);
        for n in newborns.into_iter().take(added_count) {
            s.creature_refs_by_tile.insert(n.tile, n.stable_ref);
        }
    }
}
