//! Live authoritative creature projection into Bevy transforms and selection indexes.
use super::*;
use alife_core::Validate;

pub(super) fn project_live_world_to_fvr04_creature_roots(world: &mut World) {
    if !world.contains_resource::<LiveBrainPresentationFrameResource>() {
        return;
    }
    world.resource_scope(|world, frame: bevy::prelude::Mut<LiveBrainPresentationFrameResource>| {
        if !frame.is_changed() {
            return;
        }
        world.resource_scope(|world, mut scene: bevy::prelude::Mut<Fvr03ProductionVoxelSceneResource>| {
            project_roots(world, &frame.current, &mut scene);
        });
        #[cfg(feature = "gpu-runtime")]
        spawn_newborns(world, &frame.current);
    });
}

fn project_roots(world: &mut World, frame: &LiveBrainPresentationFrame, scene: &mut Fvr03ProductionVoxelSceneResource) {
    let highlands = world.contains_resource::<creature_grounding::SelectedTerrain>();
    scene.creature_refs_by_tile.clear();
    scene.selection_positions_by_raw_id.clear();
    let mut rendered_count = 0_usize;
    let mut roots = world.query::<(
        &ProductionCreatureAssemblyRoot,
        &mut Fvr03ProductionVoxelCreatureMarker,
        &mut Fvr04ProductionCreatureVisualMarker,
        &mut Transform,
    )>();
    for (root, mut creature, mut visual, mut transform) in roots.iter_mut(world) {
        let mut projected = *transform;
        let Some(object) =
            project_authoritative_creature_root_transform(root.stable_id, root.organism_id, &mut projected, frame)
        else {
            continue;
        };
        let tile = VoxelTileCoord::new(object.position.x.floor() as i32, object.position.z.floor() as i32);
        let summary = scene.tile_summaries_by_tile.get(&tile);
        let surface_height =
            if highlands { object.position.y } else { summary.map_or(visual.surface_height, |s| s.height_units) };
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
        let chunk = summary.map_or_else(|| VoxelChunkCoord::for_tile(16, tile), |s| s.chunk);
        scene.creature_refs_by_tile.insert(
            tile,
            StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(root.stable_id),
                chunk,
                tile: Some(tile),
            },
        );
        scene.selection_positions_by_raw_id.insert(root.stable_id.raw(), projected.translation);
        rendered_count = rendered_count.saturating_add(1);
    }
    scene.creature_render_count = rendered_count;
    scene.creature_root_count = rendered_count;
}

#[cfg(feature = "gpu-runtime")]
fn spawn_newborns(world: &mut World, frame: &LiveBrainPresentationFrame) {
    let Some(context) = world.get_resource::<Fvr04CreatureSpawnContext>() else { return };
    let scene = world.resource::<Fvr03ProductionVoxelSceneResource>();
    let slots = usize::from(context.settings.max_visible_creatures).saturating_sub(scene.creature_render_count);
    if slots == 0 {
        return;
    }
    let Some(entity_map) = world.get_resource::<BevyEntityMap>() else { return };
    let Some(runtime) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() else { return };
    let tile_summaries = &scene.tile_summaries_by_tile;
    let mut newborns = Vec::new();
    for row in frame.organisms() {
        let Some(object) = frame.object(row.world_entity_id) else { continue };
        if object.kind != WorldObjectKind::Agent || object.organism_id != Some(row.organism_id) {
            continue;
        }
        if let Some(entity) = entity_map.bevy_entity(object.id) {
            let root = world.get::<ProductionCreatureAssemblyRoot>(entity);
            let visual = world.get::<Fvr04ProductionCreatureVisualMarker>(entity);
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
        let chunk = tile_summaries.get(&tile).map_or_else(|| VoxelChunkCoord::new(0, 0), |s| s.chunk);
        if let Some(rec) = fvr04_live_creature_visual_record(frame, appearance, object, tile, chunk) {
            newborns.push(rec);
            if newborns.len() == slots {
                break;
            }
        }
    }
    if newborns.is_empty() {
        return;
    }
    let Ok(prepared) = prepare_fvr04_creature_batch(&newborns, tile_summaries, context) else { return };
    let added = spawn_fvr04_prepared_creature_batch(world, prepared);
    let added_count = added.rendered_creature_count;
    #[cfg(feature = "production-voxel-frontend")]
    for n in newborns.iter().take(added_count) {
        let id = n.visual.organism_id;
        let just_born = world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_some_and(|r| {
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
    if let Some(mut s) = world.get_resource_mut::<Fvr04ProductionCreatureSceneResource>() {
        append_fvr04_creature_scene_resource(&mut s, added);
    }
    if let Some(mut s) = world.get_resource_mut::<Fvr03ProductionVoxelSceneResource>() {
        s.creature_render_count = s.creature_render_count.saturating_add(added_count);
        s.creature_root_count = s.creature_root_count.saturating_add(added_count);
        for n in newborns.into_iter().take(added_count) {
            s.creature_refs_by_tile.insert(n.tile, n.stable_ref);
            s.selection_positions_by_raw_id
                .insert(n.visual.stable_id.raw(), Vec3::new(n.tile.x as f32 + 0.5, 1.52, n.tile.z as f32 + 0.5));
        }
    }
}
