//! A ground-specific Hand tool and the world-owned stages that it reveals.
use super::*;
#[cfg(feature = "gpu-runtime")]
mod court;
#[cfg(feature = "gpu-runtime")]
pub(super) mod fx;
#[cfg(feature = "gpu-runtime")]
mod planter;
#[cfg(feature = "gpu-runtime")]
mod wick_pot;
#[cfg(feature = "gpu-runtime")]
use alife_world::orchard::{OrchardGesture, OrchardReceipt, OrchardStage};
use bevy::{a11y::AccessibilityNode, prelude::*};
#[cfg(feature = "gpu-runtime")]
pub(super) use wick_pot::{WickPot, WickReturn};

#[derive(Component)]
pub(super) struct GardenTool;
#[derive(Component)]
struct ToolIcon;
#[derive(Component)]
struct ToolTip;
#[derive(Resource)]
struct Signs {
    icons: [Handle<Image>; 6],
    #[cfg(feature = "gpu-runtime")]
    bed: Option<(VoxelTileCoord, OrchardGesture)>,
    // Watch can mean waiting for a seed, a watered pear or a blocked harvest.
    #[cfg(feature = "gpu-runtime")]
    watch: Option<OrchardStage>,
    // A brief state change cue when Visit Bed leaves the hand on nearby soil.
    #[cfg(feature = "gpu-runtime")]
    nearby: Option<(VoxelTileCoord, f64)>,
}

#[cfg(feature = "gpu-runtime")]
fn publish_bed(world: &mut World, bed: Option<(VoxelTileCoord, OrchardGesture)>, watch: Option<OrchardStage>) {
    let Some(signs) = world.get_resource::<Signs>() else { return };
    if signs.bed == bed && signs.watch == watch && signs.nearby.is_none() {
        return;
    }
    let hover = world.get_resource::<Fvr03ProductionVoxelSelectionResource>().and_then(|s| soil_tile(s.hovered));
    let now = world.get_resource::<Time<Real>>().map_or(0., Time::elapsed_secs_f64);
    let nearby = match (signs.bed, bed, hover) {
        // Only a new action on the same plant gets a short announcement.
        // Never extend it on a repeated frame, and dismiss it if the hand leaves.
        (Some((old, was)), Some((tile, step @ (OrchardGesture::Water | OrchardGesture::Pick))), Some(at))
            if old == tile
                && was != step
                && was != OrchardGesture::Sow
                && at != tile
                && at.x.abs_diff(tile.x) <= 1
                && at.z.abs_diff(tile.z) <= 1
                && !world
                    .get_non_send::<ProductionGpuBrainRuntimeResource>()
                    .is_some_and(|r| r.runtime.world().ecology().orchard_beds.iter().any(|other| other.tile == at)) =>
        {
            Some((at, now + 6.0))
        }
        (old, new, Some(at)) if old == new => signs.nearby.filter(|&(anchor, until)| anchor == at && now < until),
        _ => None,
    };
    if signs.bed != bed || signs.watch != watch || signs.nearby != nearby {
        let mut signs = world.resource_mut::<Signs>();
        signs.bed = bed;
        signs.watch = watch;
        signs.nearby = nearby;
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn bed_hint(world: &World) -> Option<&'static str> {
    // Match the published tool, including while the worker owns the world.
    let signs = world.get_resource::<Signs>()?;
    let (tile, _) = signs.bed?;
    let selection = world.get_resource::<Fvr03ProductionVoxelSelectionResource>()?;
    let at = soil_tile(selection.hovered)?;
    if soil_tile(selection.selected)? != tile
        || (at != tile
            && !signs.nearby.is_some_and(|(anchor, until)| {
                anchor == at && world.get_resource::<Time<Real>>().is_some_and(|time| time.elapsed_secs_f64() < until)
            }))
    {
        return None;
    }
    bed_prompt(world, tile, BedCue::Hover)
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
pub(super) enum BedCue {
    Hover,
    Visit,
    Tended(OrchardReceipt),
}

// A brief result for the bed the player just tended or visited can stay
// visible as the pointer moves. Only the live toolbar can advance that cue.
#[cfg(feature = "gpu-runtime")]
pub(super) fn bed_prompt(world: &World, tile: VoxelTileCoord, cue: BedCue) -> Option<&'static str> {
    let signs = world.get_resource::<Signs>()?;
    let (target, gesture) = signs.bed?;
    let selected = world.get_resource::<Fvr03ProductionVoxelSelectionResource>()?.selected;
    if tile != target || soil_tile(selected)? != tile {
        return None;
    }
    let paused = world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.settings.paused);
    let recent = !matches!(cue, BedCue::Hover);
    match gesture {
        OrchardGesture::Water => Some("The pear has sprouted. Click the water drop on the toolbar."),
        OrchardGesture::Pick => {
            Some("Hold the ripe pear to pick it. Click the pear on the toolbar to set it beside the bed.")
        }
        OrchardGesture::Sow => recent.then_some("Click the sprout beside the satchel to plant a pear here."),
        OrchardGesture::Watch => match signs.watch? {
            OrchardStage::Ripe => Some("Ripe. Clear space beside the bed for the pear."),
            _ if !paused && !recent => None,
            OrchardStage::Seed if !matches!(cue, BedCue::Tended(OrchardReceipt::Sown)) => Some(if paused {
                "Resume to let the pear sprout."
            } else {
                "Watch for a sprout, then click the water drop on the toolbar."
            }),
            OrchardStage::Seed => Some(if paused {
                "Pear planted. Resume to let it sprout."
            } else {
                "Pear planted. Click the water drop once it sprouts."
            }),
            _ if matches!(cue, BedCue::Tended(OrchardReceipt::Sown)) => Some(if paused {
                "Rain watered your new pear. Resume to let it ripen."
            } else {
                "Pear planted. Rain watered it."
            }),
            _ => Some(if paused {
                "Watered. Resume to let the pear ripen."
            } else {
                "Watered. Hold the pear to pick it when it ripens."
            }),
        },
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn soil_tile(s: Option<StableVoxelObjectRef>) -> Option<VoxelTileCoord> {
    s.filter(|r| r.kind == StableVoxelRefKind::Tile && r.is_stable())?.tile
}

#[cfg(feature = "gpu-runtime")]
#[derive(bevy::ecs::system::SystemParam)]
pub(super) struct BedPicker<'w, 's> {
    beds: Query<'w, 's, (&'static plants::GardenScene, &'static Transform, &'static InheritedVisibility)>,
    obstacles: Query<'w, 's, (), With<PortraitObstacle>>,
    rays: Option<bevy::picking::mesh_picking::ray_cast::MeshRayCast<'w, 's>>,
}

#[cfg(feature = "gpu-runtime")]
impl BedPicker<'_, '_> {
    pub(super) fn target(
        &mut self,
        ray: &bevy::shape::Ray3d,
        ground: Vec3,
        original: StableVoxelObjectRef,
    ) -> StableVoxelObjectRef {
        use bevy::picking::mesh_picking::ray_cast::{MeshRayCastSettings, RayCastVisibility};
        use bevy::shape::{Aabb3d, RayCast3d};

        let Some(tile) = soil_tile(Some(original)) else { return original };
        // GardenScene is a unit-scale root. Its pose includes authored offsets, slope and turn.
        // Match the outer rails and board heights in planter::frame_mesh.
        let frame = Aabb3d::from_min_max(Vec3::new(-1.09, -0.085, -0.75), Vec3::new(1.09, 0.25, 0.75));
        // A shallow ray can go over both rails and through the ripe pear.
        // Use the same bed-local origin as the model and include its stalk.
        let pear = Aabb3d::from_min_max(
            plants::PEAR_BASE + Vec3::new(-0.16, 0., -0.16),
            plants::PEAR_BASE + Vec3::new(0.16, 0.40, 0.16),
        );
        let limit = ray.origin.distance(ground);
        let hit = self
            .beds
            .iter()
            .filter(|(_, _, visible)| visible.get())
            .filter_map(|(bed, pose, _)| {
                let local = pose.rotation.inverse();
                let cast = RayCast3d::new(local * (ray.origin - pose.translation), local * ray.direction, limit);
                let rail = cast.aabb_intersection_at(&frame);
                let fruit = (bed.1 == alife_world::orchard::OrchardStage::Ripe)
                    .then(|| cast.aabb_intersection_at(&pear))
                    .flatten();
                rail.into_iter().chain(fruit).min_by(f32::total_cmp).map(|depth| (depth, bed.0))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let Some((depth, bed)) = hit.filter(|(_, bed)| *bed != tile) else { return original };

        // Only a new bed hit needs a sightline check against rendered scenery.
        if let Some(rays) = self.rays.as_mut().filter(|_| !self.obstacles.is_empty()) {
            let obstacle = |e| self.obstacles.contains(e);
            let settings = MeshRayCastSettings::default()
                .with_visibility(RayCastVisibility::Visible)
                .with_filter(&obstacle)
                .always_early_exit();
            if rays.cast_ray(*ray, &settings).first().is_some_and(|(_, hit)| hit.distance < depth) {
                return original;
            }
        }
        selected_soil(bed)
    }
}

#[cfg(all(test, feature = "gpu-runtime"))]
#[test]
fn next_garden_step_matches_the_tool_for_the_selected_bed_under_the_hand() {
    let mut world = World::new();
    let soil = VoxelTileCoord::new(93, 179);
    let here = Some(selected_soil(soil));
    let away = Some(selected_soil(VoxelTileCoord::new(94, 179)));
    world.insert_resource(Signs {
        icons: default(),
        bed: Some((soil, OrchardGesture::Water)),
        watch: None,
        nearby: None,
    });
    world.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: here, selected: here });
    assert!(bed_hint(&world).unwrap().contains("water drop"));
    world.resource_mut::<Signs>().bed = Some((soil, OrchardGesture::Watch));
    assert_eq!(bed_hint(&world), None);
    world.resource_mut::<Signs>().bed = Some((soil, OrchardGesture::Pick));
    assert!(bed_hint(&world).unwrap().contains("pick it"));
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = away;
    assert_eq!(bed_hint(&world), None);
    world.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: here, selected: away });
    assert_eq!(bed_hint(&world), None);
}

#[cfg(all(test, feature = "gpu-runtime"))]
#[test]
fn planting_and_visits_follow_the_visible_tool_through_pause_rain_and_harvest() {
    let mut w = World::new();
    let tile = VoxelTileCoord::new(4, 4);
    let planted = BedCue::Tended(OrchardReceipt::Sown);
    let here = Some(selected_soil(tile));
    let mut ux = care_dock::tests::ux();
    ux.settings.paused = true;
    w.insert_resource(ux);
    w.insert_resource(Signs { icons: default(), bed: None, watch: None, nearby: None });
    w.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: None, selected: here });
    let prompt = |w: &World, cue| bed_prompt(w, tile, cue).unwrap();

    publish_bed(&mut w, Some((tile, OrchardGesture::Sow)), None);
    assert!(prompt(&w, BedCue::Visit).contains("plant a pear here"));
    publish_bed(&mut w, Some((tile, OrchardGesture::Watch)), Some(OrchardStage::Seed));
    assert!(prompt(&w, planted).starts_with("Pear planted. Resume"));
    assert!(prompt(&w, BedCue::Visit).contains("Resume to let the pear sprout"));
    assert_eq!(bed_hint(&w), None, "hovering away must not pin a bed hint");
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = here;
    assert!(bed_hint(&w).unwrap().contains("Resume"));
    w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = false;
    assert!(prompt(&w, planted).ends_with("once it sprouts."));
    assert_eq!(bed_hint(&w), None);
    publish_bed(&mut w, Some((tile, OrchardGesture::Water)), None);
    assert!(prompt(&w, planted).contains("Click the water drop on the toolbar"));
    w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
    publish_bed(&mut w, Some((tile, OrchardGesture::Watch)), Some(OrchardStage::Bud));
    assert!(prompt(&w, planted).starts_with("Rain watered"));
    assert!(prompt(&w, BedCue::Tended(OrchardReceipt::Watered)).starts_with("Watered. Resume"));
    publish_bed(&mut w, Some((tile, OrchardGesture::Watch)), Some(OrchardStage::Ripe));
    assert!(prompt(&w, BedCue::Visit).contains("Clear space"));
    publish_bed(&mut w, Some((tile, OrchardGesture::Pick)), None);
    assert!(prompt(&w, BedCue::Tended(OrchardReceipt::Watered)).contains("Hold the ripe pear"));
    w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = None;
    assert_eq!(bed_prompt(&w, tile, planted), None);
}

#[cfg(all(test, feature = "gpu-runtime"))]
#[test]
fn garden_announces_a_new_action_once_with_the_hand_parked_below_the_bed() {
    use OrchardGesture::{Pick, Watch, Water};
    let mut world = World::new();
    world.insert_resource(Time::<Real>::default());
    let tile = VoxelTileCoord::new(100, 182);
    let seed = Some(selected_soil(tile));
    let rail = Some(selected_soil(VoxelTileCoord::new(100, 183)));
    world.insert_resource(Signs { icons: default(), bed: None, watch: None, nearby: None });
    world.insert_resource(Fvr03ProductionVoxelSelectionResource { hovered: rail, selected: seed });
    let publish = |w: &mut World, step| publish_bed(w, Some((tile, step)), None);
    publish(&mut world, Watch);
    assert_eq!(bed_hint(&world), None);
    publish(&mut world, Water);
    assert!(bed_hint(&world).unwrap().contains("water drop"));
    world.resource_mut::<Time<Real>>().advance_by(std::time::Duration::from_secs(5));
    publish(&mut world, Water);
    world.resource_mut::<Time<Real>>().advance_by(std::time::Duration::from_secs(2));
    // The worker may own the simulation now. No further publish is needed to expire.
    assert_eq!(bed_hint(&world), None);
    publish(&mut world, Water);
    assert_eq!(bed_hint(&world), None);
    publish(&mut world, Watch);
    publish(&mut world, Pick);
    assert!(bed_hint(&world).unwrap().contains("pick it"));
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = None;
    publish(&mut world, Pick);
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = rail;
    publish(&mut world, Pick);
    assert_eq!(bed_hint(&world), None);
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered = seed;
    assert!(bed_hint(&world).unwrap().contains("pick it"));
    world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().hovered =
        Some(selected_soil(VoxelTileCoord::new(100, 184)));
    publish(&mut world, Watch);
    publish(&mut world, Pick);
    assert_eq!(bed_hint(&world), None);
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn starting_soil(
    world: &alife_world::HeadlessWorld,
    selected: Option<StableVoxelObjectRef>,
) -> Option<VoxelTileCoord> {
    let center = soil_tile(selected).or_else(|| {
        let pos = selected
            .and_then(|s| s.stable_id)
            .and_then(|id| world.entity(id))
            .or_else(|| world.organism_registry().iter().find_map(|r| world.entity(r.world_entity_id())))?
            .position;
        Some(VoxelTileCoord::new(
            pos.x.floor() as i32,
            if world.terrain().is_some() { pos.z } else { pos.y }.floor() as i32,
        ))
    })?;
    // Prefer the familiar diagonal sites, then search out past buildings
    // so a keyboard user can start on a clear tile even beside the hearth.
    let near = [(1, 1), (-1, 1), (1, -1), (-1, -1), (2, 0), (0, 2), (-2, 0), (0, -2)];
    let rings = (1..=6i32).flat_map(|r| (-r..r).flat_map(move |d| [(d, -r), (r, d), (-d, r), (-r, -d)]));
    near.into_iter()
        .chain(rings.filter(|p| !near.contains(p)))
        .map(|(x, z)| VoxelTileCoord::new(center.x.saturating_add(x), center.z.saturating_add(z)))
        .find(|t| world.orchard_gesture(*t) == Some(OrchardGesture::Sow))
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn marker_tile(
    world: &alife_world::HeadlessWorld,
    pointer: bool,
    hovered: Option<StableVoxelObjectRef>,
    cursor: Option<VoxelTileCoord>,
) -> Option<VoxelTileCoord> {
    let tile = if pointer { soil_tile(hovered) } else { cursor }?;
    world.orchard_gesture(tile).map(|_| tile)
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn selected_soil(tile: VoxelTileCoord) -> StableVoxelObjectRef {
    StableVoxelObjectRef {
        kind: StableVoxelRefKind::Tile,
        stable_id: None,
        chunk: VoxelChunkCoord::for_tile(16, tile),
        tile: Some(tile),
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy)]
pub(super) enum Plan {
    Choose,
    Full,
    Return(VoxelTileCoord),
    Soil(VoxelTileCoord, OrchardGesture),
    Offer(WorldEntityId),
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn plan(world: &alife_world::HeadlessWorld, selected: Option<StableVoxelObjectRef>) -> Plan {
    if let Some(c) = soil_tile(selected).and_then(|t| world.orchard_court().filter(|c| c.reserves(t))) {
        return Plan::Return(c.bed);
    }
    if let Some(tile) = soil_tile(selected) {
        // A click on unsuitable ground is still a choice of location.
        // Leave the camera there and let the player correct the aim.
        return match world.orchard_gesture(tile) {
            Some(gesture) => Plan::Soil(tile, gesture),
            None if world.ecology().orchard_beds.len() >= alife_world::orchard::MAX_ORCHARD_BEDS => Plan::Full,
            None => Plan::Choose,
        };
    }
    if let Some(id) = selected.filter(|s| s.kind == StableVoxelRefKind::Creature).and_then(|s| s.stable_id) {
        if world.orchard_offering(id).is_some() {
            return Plan::Offer(id);
        }
    }
    world
        .ecology()
        .orchard_beds
        .iter()
        .max_by_key(|b| (b.cycle_started.raw(), b.tile))
        .map_or(Plan::Choose, |b| Plan::Return(b.tile))
}

#[cfg(feature = "gpu-runtime")]
fn gesture_art(g: OrchardGesture) -> (usize, &'static str) {
    match g {
        OrchardGesture::Sow => (0, "Plant a lantern pear here"),
        OrchardGesture::Water => (1, "Water these roots"),
        OrchardGesture::Watch => (2, "Check on this plant"),
        OrchardGesture::Pick => (3, "Pick a ripe lantern pear"),
    }
}

pub(super) fn spawn_tool(world: &mut World, parent: Entity) {
    let handles = ["sow", "water", "watch", "pick", "offer", "return"].map(|key| care_dock::relief(world, key));
    let (root, icon) = care_dock::spawn_accessory(
        world,
        parent,
        care_dock::Accessory::Garden,
        handles[0].clone(),
        "Tend the selected soil",
    );
    let tip = hud_skin::tooltip(world, root, "Tend the selected soil", false);
    world.entity_mut(tip).insert(ToolTip);
    world.entity_mut(root).insert(GardenTool);
    world.entity_mut(icon).insert(ToolIcon);
    world.insert_resource(Signs {
        icons: handles,
        #[cfg(feature = "gpu-runtime")]
        bed: None,
        #[cfg(feature = "gpu-runtime")]
        watch: None,
        #[cfg(feature = "gpu-runtime")]
        nearby: None,
    });
}

pub(super) fn sync_tool(world: &mut World, selected: Option<StableVoxelObjectRef>, debug: bool) {
    #[cfg(feature = "gpu-runtime")]
    let armed = world.resource::<care_dock::State>().garden_armed;
    #[cfg(feature = "gpu-runtime")]
    let (mut bed, mut watch) = (None, None);
    #[cfg(feature = "gpu-runtime")]
    let art = {
        let blocked = debug
            || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
            || world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|s| s.blocks_world_shortcuts());
        if blocked {
            None
        } else if let Some(r) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() {
            Some(if armed {
                (0, "Cancel soil selection")
            } else {
                match plan(r.runtime.world(), selected) {
                    Plan::Soil(tile, g) => {
                        bed = Some((tile, g));
                        if g == OrchardGesture::Watch {
                            let live = r.runtime.world();
                            watch = live
                                .ecology()
                                .orchard_beds
                                .iter()
                                .find(|b| b.tile == tile)
                                .map(|b| b.stage(live.tick()));
                        }
                        gesture_art(g)
                    }
                    Plan::Offer(_) => (4, "Offer the nearest picked pear"),
                    Plan::Return(_) => (5, "Return to your pear garden"),
                    Plan::Choose => (0, "Choose open soil for a lantern pear"),
                    Plan::Full => (0, "Garden full. Tend an existing bed."),
                }
            })
        } else if world.contains_resource::<crate::bevy_shell::LastCommittedIslandClimate>() {
            // Keep the last published tool while the simulation owns the live world.
            return;
        } else {
            None
        }
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let art: Option<(usize, &str)> = {
        let _ = (selected, debug);
        None
    };
    #[cfg(feature = "gpu-runtime")]
    publish_bed(world, bed, watch);
    if let Some((slot, label)) = art {
        for mut tip in world.query_filtered::<&mut Text, With<ToolTip>>().iter_mut(world) {
            ui_kit::set_text_if_changed(&mut tip, label);
        }
        let img = world.resource::<Signs>().icons[slot].clone();
        for mut icon in world.query_filtered::<&mut ImageNode, With<ToolIcon>>().iter_mut(world) {
            if icon.image != img {
                icon.image = img.clone();
            }
        }
    }
    for mut a in world.query_filtered::<&mut AccessibilityNode, With<GardenTool>>().iter_mut(world) {
        if debug {
            a.set_hidden();
        } else {
            a.clear_hidden();
        }
        if let Some((_, label)) = art {
            if a.label() != Some(label) {
                a.set_label(label);
            }
            a.clear_disabled();
        } else {
            a.set_label("Garden tool unavailable.");
            a.set_disabled();
        }
    }
}

// The toolbar and a long press on ripe fruit must point Find at the
// same harvest, even if the hand cannot lift the newly dropped pear.
#[cfg(feature = "gpu-runtime")]
pub(super) fn show_tending(
    dock: &mut care_dock::State,
    live: &alife_world::HeadlessWorld,
    tile: VoxelTileCoord,
    receipt: OrchardReceipt,
) {
    dock.garden_effect = Some((tile, receipt));
    if let OrchardReceipt::Picked(id) = receipt {
        dock.pear_picked(live, tile, id);
    } else {
        dock.bed_notice(tile, BedCue::Tended(receipt));
    }
}

#[cfg(feature = "gpu-runtime")]
pub(super) struct DriveInput<'a> {
    pub(super) keyboard: &'a ButtonInput<KeyCode>,
    pub(super) hand_ground: Option<Vec3>,
}

#[cfg(feature = "gpu-runtime")]
#[allow(clippy::too_many_arguments)]
pub(super) fn drive_with_shortcut(
    DriveInput { keyboard, hand_ground }: DriveInput<'_>,
    shortcut: bool,
    selection: &mut Fvr03ProductionVoxelSelectionResource,
    follow: &mut Fvr04ProductionCreatureFollowResource,
    dock: &mut care_dock::State,
    mut runtime: Option<&mut crate::GpuLiveBrainRuntime>,
    frame: &mut LiveBrainPresentationFrameResource,
    ux: &mut Fvr05ProductionUxStateResource,
) {
    let pointer_tool = dock.take_garden();
    if wick_pot::drive(keyboard, hand_ground, shortcut, pointer_tool, selection, follow, dock, runtime.as_deref_mut()) {
        return;
    }
    let tool = pointer_tool || shortcut;
    let ground = dock.garden_ground_click;
    let mut commit_marker = false;
    if dock.garden_armed {
        let dx = i32::from(keyboard.just_pressed(KeyCode::ArrowRight))
            - i32::from(keyboard.just_pressed(KeyCode::ArrowLeft));
        let dz =
            i32::from(keyboard.just_pressed(KeyCode::ArrowDown)) - i32::from(keyboard.just_pressed(KeyCode::ArrowUp));
        if let Some(t) = dock.garden_cursor.filter(|_| dx != 0 || dz != 0) {
            dock.garden_pointer = false;
            let next = VoxelTileCoord::new(t.x + dx, t.z + dz);
            if runtime.as_ref().is_some_and(|r| r.world().orchard_gesture(next).is_some()) {
                dock.garden_cursor = Some(next);
            }
        }
        // An armed click is handled on press, before an ordinary terrain
        // selection would settle on release. Never plant on the last selection.
        if !pointer_tool && (ground || shortcut) {
            let Some(live) = runtime.as_deref().map(|r| r.world()) else { return };
            let Some(tile) = marker_tile(live, ground || dock.garden_pointer, selection.hovered, dock.garden_cursor)
            else {
                return;
            };
            selection.selected = Some(selected_soil(tile));
            commit_marker = true;
        }
    }
    if let Some(runtime) = runtime.filter(|_| tool || ground) {
        // A resident can walk away or get closer to another pear between the
        // offer hint and the toolbar press. Don't reinterpret that press.
        if dock.stale_pear_offer(runtime.world(), selection.selected) {
            dock.garden_note("Pear not moved. Check the garden again.");
            return;
        }
        let (was_armed, p) = (dock.garden_armed, plan(runtime.world(), selection.selected));
        if !was_armed && matches!(p, Plan::Full) {
            dock.garden_note("Garden full. Open Garden in the menu to visit a bed.");
            return;
        }
        let soil = if let Plan::Soil(t, _) = p { Some(t) } else { None };
        if let (true, false, Plan::Offer(recipient)) = (tool, dock.garden_armed, p) {
            let Some(tile) = care_dock::harvest_tile(runtime.world(), recipient) else {
                dock.garden_note("Pear not moved. Try again when the creature is on open ground.");
                ux.last_error = Some("No clear place for this offering".into());
                return;
            };
            match runtime.offer_orchard_fruit(recipient, tile) {
                Ok(pear) => {
                    frame.refresh_world_objects(runtime.world());
                    dock.observe_selection(selection.selected);
                    dock.pear_offered_to(pear, recipient, runtime.world(), &frame.current);
                    ux.last_error = None;
                }
                Err(e) => {
                    dock.garden_note("Couldn’t offer the fruit. Check the bed and try again.");
                    ux.last_error = Some(e.to_string());
                }
            }
        } else if let (true, false, Plan::Return(tile)) = (tool, dock.garden_armed, p) {
            selection.selected = Some(selected_soil(tile));
            dock.bed_notice(tile, BedCue::Visit);
            follow.enabled = false;
            dock.hand_focus = Some(care_dock::HandFocus::bed(tile));
        } else if let Some(tile) = aim(&mut dock.garden_armed, tool && !commit_marker, commit_marker, soil) {
            match runtime.tend_player_orchard(tile) {
                Ok(receipt) => {
                    show_tending(dock, runtime.world(), tile, receipt);
                    if receipt == alife_world::orchard::OrchardReceipt::Watching {
                        wick_pot::observe_watch(dock, runtime.world(), tile);
                    }
                    if matches!(
                        receipt,
                        alife_world::orchard::OrchardReceipt::Sown | alife_world::orchard::OrchardReceipt::Watching
                    ) {
                        follow.enabled = false;
                        dock.hand_focus = Some(care_dock::HandFocus::bed(tile));
                    }
                    frame.refresh_world_objects(runtime.world());
                    ux.last_error = None;
                }
                Err(e) => {
                    dock.garden_note("Couldn’t tend this spot. Try an open patch of soil.");
                    ux.last_error = Some(e.to_string());
                }
            }
        }
        if !was_armed && dock.garden_armed {
            dock.garden_pointer = false;
            dock.garden_cursor = starting_soil(runtime.world(), selection.selected);
        }
        if !dock.garden_armed {
            dock.garden_cursor = None;
        }
    }
}

pub(super) fn ordinary_hand(dock: Option<Res<care_dock::State>>) -> bool {
    dock.is_none_or(|d| !d.garden_armed && !d.garden_ground_click)
}

#[cfg(feature = "gpu-runtime")]
pub(super) fn aim(armed: &mut bool, tool: bool, confirm: bool, tile: Option<VoxelTileCoord>) -> Option<VoxelTileCoord> {
    if tool {
        if *armed {
            *armed = false;
            return None;
        }
        if tile.is_some() {
            return tile;
        }
        *armed = true;
    } else if *armed && confirm && tile.is_some() {
        *armed = false;
        return tile;
    }
    None
}

#[cfg(feature = "gpu-runtime")]
mod plants {
    use super::*;
    use alife_world::orchard::OrchardStage;
    #[derive(Component)]
    pub(in crate::production_voxel_renderer) struct Plant(VoxelTileCoord, OrchardStage);
    #[derive(Component)]
    pub(in crate::production_voxel_renderer) struct GardenScene(pub(super) VoxelTileCoord, pub(super) OrchardStage);
    // Local soil level, between the two front runners. This is one fruit
    // still on the vine, not a loose object until the world seals a harvest.
    pub(super) const PEAR_BASE: Vec3 = Vec3::new(0., 0.19, -0.16);
    #[derive(Component)]
    pub(in crate::production_voxel_renderer) struct CropScene(OrchardStage);
    impl CropScene {
        fn visibility(&self, c: OrchardStage) -> Visibility {
            if self.0 == c {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            }
        }
    }
    #[derive(Default)]
    pub(in crate::production_voxel_renderer) struct AssetsCache(
        Option<([Handle<Mesh>; 4], Handle<StandardMaterial>)>,
        court::Art,
    );

    #[allow(clippy::too_many_arguments)]
    pub(in crate::production_voxel_renderer) fn sync(
        mut commands: Commands,
        runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
        server: Option<Res<AssetServer>>,
        mut materials: Option<ResMut<Assets<StandardMaterial>>>,
        surface: Option<Res<creature_grounding::RenderedTerrainSurface>>,
        dock: Option<Res<care_dock::State>>,
        mut cache: Local<AssetsCache>,
        mut pot_cache: Local<wick_pot::PotArt>,
        live_seat: court::PreviewInput,
        mut pots: Query<(Entity, &wick_pot::WickPiece, &mut Transform), Without<Plant>>,
        gardens: Query<(Entity, &mut GardenScene, &Children)>,
        mut crops: Query<(&CropScene, &mut Visibility)>,
        mut rims: court::Rims<'_, '_>,
        mut query: Query<(Entity, &mut Plant, &mut Mesh3d, &mut Transform), Without<wick_pot::WickPiece>>,
    ) {
        let live = runtime.as_ref().map(|r| r.runtime.world());
        if let (Some(w), Some(server), Some(surface)) = (live, server.as_deref(), surface.as_deref()) {
            if w.island_climate().is_some() {
                sync_natural(&mut commands, w, server, surface, gardens, &mut crops);
                return;
            }
        }
        wick_pot::sync(
            live,
            dock.as_deref(),
            server.as_deref(),
            materials.as_deref_mut(),
            &mut pot_cache,
            &mut commands,
            &mut pots,
        );
        let settled = live.and_then(alife_world::HeadlessWorld::orchard_court);
        let ghost = live
            .zip(surface.as_deref())
            .and_then(|(w, t)| live_seat.ghost(w, dock.as_ref().map(Res::clone), t, settled));
        court::sync(
            settled,
            ghost,
            server.as_deref(),
            materials.as_deref_mut(),
            &mut cache.1,
            &mut commands,
            &mut rims,
        );
        let beds = live.map_or(&[][..], |w| w.ecology().orchard_beds.as_slice());
        if beds.is_empty() {
            for (id, ..) in &query {
                commands.entity(id).despawn();
            }
            return;
        }
        let (Some(w), Some(server), Some(mut materials), Some(surface)) = (live, server, materials, surface) else {
            return;
        };
        let (shapes, material) = cache.0.get_or_insert_with(|| {
            (
                ["seed", "bud", "bloom", "ripe"].map(|n| {
                    server.load(
                        bevy::gltf::GltfAssetLabel::Primitive { mesh: 0, primitive: 0 }
                            .from_asset(format!("care/orchard/{n}.glb")),
                    )
                }),
                materials.add(StandardMaterial { perceptual_roughness: 0.64, metallic: 0.06, ..default() }),
            )
        });
        let model = |s| {
            shapes[match s {
                OrchardStage::Seed => 0,
                OrchardStage::Bud => 1,
                OrchardStage::Bloom => 2,
                OrchardStage::Ripe => 3,
            }]
            .clone()
        };
        let pose = |t: VoxelTileCoord| {
            let (x, z) = (t.x as f32 + 0.5, t.z as f32 + 0.5);
            Transform::from_xyz(x, surface.height(Vec3::new(x, 0., z)).unwrap_or(0.) + 0.016, z).with_rotation(
                Quat::from_rotation_y((t.x as f32 * 1.7 + t.z as f32 * 0.39).rem_euclid(std::f32::consts::TAU)),
            )
        };
        let mut present = std::collections::BTreeSet::new();
        for (id, mut plant, mut mesh, mut tf) in &mut query {
            let Ok(i) = beds.binary_search_by_key(&plant.0, |b| b.tile) else {
                commands.entity(id).despawn();
                continue;
            };
            present.insert(plant.0);
            let st = beds[i].stage(w.tick());
            if plant.1 != st {
                plant.1 = st;
                mesh.0 = model(st);
            }
            tf.set_if_neq(pose(plant.0));
        }
        for b in beds.iter().filter(|b| !present.contains(&b.tile)) {
            let st = b.stage(w.tick());
            commands.spawn((
                Name::new("Lantern pear"),
                Plant(b.tile, st),
                groundlight::ContactArea::new(0.46),
                Mesh3d(model(st)),
                MeshMaterial3d(material.clone()),
                pose(b.tile),
                bevy::picking::Pickable::IGNORE,
            ));
        }
    }

    #[test]
    fn raised_bed_edges_pick_the_planted_tile_only_inside_the_projected_frame() {
        use bevy::camera::{CameraProjection, ComputedCameraValues, RenderTargetInfo};
        use bevy::ecs::system::SystemState;

        // 09-ripe, 1920x1080. Reconstruct the settled Garden view on the Island 2 heightfield.
        let terrain = alife_world::island_v2_terrain();
        let mut surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
        surface.set_surface(Some(terrain.surface().clone()));
        let tile = VoxelTileCoord::new(93, 179);
        let at = Vec3::new(93.5, 0., 179.5);
        let center = at.with_y(surface.height(at).unwrap());
        let mut bed = planter::seat(center, |p| surface.height(p));
        bed.rotate_local_y(std::f32::consts::PI);
        let pose = GlobalTransform::from(
            Transform::from_xyz(93.85238, 15.863876, 185.37297).looking_at(center + Vec3::Y * 0.435, Vec3::Y),
        );
        let lens = PerspectiveProjection { fov: 0.68, aspect_ratio: 16. / 9., near: 0.08, far: 2600., ..default() };
        let camera = Camera {
            computed: ComputedCameraValues {
                target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1920, 1080), scale_factor: 1. }),
                clip_from_view: lens.get_clip_from_view(),
                ..default()
            },
            ..default()
        };
        let live =
            alife_world::HeadlessScenarioBuilder::new(17).agent("away", OrganismId(1), Vec3f::ZERO).build().unwrap();
        let frame = LiveBrainPresentationFrameResource::from_authoritative_world(&live).unwrap();
        let mut world = World::new();
        world.spawn((GardenScene(tile, OrchardStage::Ripe), bed, InheritedVisibility::VISIBLE));
        let mut state = SystemState::<BedPicker>::new(&mut world);
        let mut picker = state.get_mut(&mut world).unwrap();
        for (x, y, tx, tz, inside) in [
            (960., 540., 93, 179, true),  // original center
            (800., 510., 92, 178, true),  // left soil
            (832., 615., 92, 179, true),  // left runner
            (1076., 627., 94, 179, true), // right runner
            (1000., 507., 93, 178, true), // rear flowers
            (943., 690., 93, 180, true),  // front rail
            (720., 555., 92, 179, false),
            (1185., 595., 94, 179, false),
            (950., 735., 93, 180, false),
            (830., 455., 92, 178, false),
        ] {
            let cursor = Vec2::new(x, y);
            let ray = camera.viewport_to_world(&pose, cursor).unwrap();
            let (ground, raw) =
                sample_fvr03_world_pointer(&ray, None, Some(&terrain), Some(&frame.current), &surface, || None)
                    .unwrap();
            assert_eq!(raw, selected_soil(VoxelTileCoord::new(tx, tz)), "{cursor:?}");
            let expected = if inside { selected_soil(tile) } else { raw };
            assert_eq!(picker.target(&ray, ground, raw), expected, "{cursor:?}");
        }
    }

    #[test]
    fn low_orbit_hits_the_ripe_pear_above_the_rail_until_picked() {
        use bevy::{ecs::system::SystemState, shape::Ray3d};
        let mut world = World::new();
        let tile = VoxelTileCoord::new(15, 7);
        let other = selected_soil(VoxelTileCoord::new(15, 11));
        let bed =
            Transform::from_xyz(15.5, 2., 7.5).with_rotation(Quat::from_rotation_y(2.7) * Quat::from_rotation_x(0.11));
        let root = world.spawn((GardenScene(tile, OrchardStage::Ripe), bed, InheritedVisibility::VISIBLE)).id();
        let mut state = SystemState::<BedPicker>::new(&mut world);
        let center = bed.transform_point(PEAR_BASE + Vec3::Y * 0.21);
        let dz = bed.rotation * Vec3::Z;
        let mut look = |w: &mut World, at: Vec3, distance: f32| {
            let ray = Ray3d::new(at + dz * 4., Dir3::new(-dz).unwrap());
            state.get_mut(w).unwrap().target(&ray, ray.get_point(distance), other)
        };
        assert_eq!(look(&mut world, center, 8.), selected_soil(tile));
        assert_eq!(look(&mut world, center, 2.), other);
        assert_eq!(look(&mut world, center + bed.rotation * Vec3::X * 0.26, 8.), other);
        world.get_mut::<GardenScene>(root).unwrap().1 = OrchardStage::Seed;
        assert_eq!(look(&mut world, center, 8.), other);
    }

    #[test]
    fn frame_pick_respects_visible_objects_and_terrain_in_front_of_it() {
        use bevy::{ecs::system::SystemState, shape::Ray3d};

        let mut app = App::new();
        app.add_plugins(MinimalPlugins).init_resource::<Assets<Mesh>>();
        let world = app.world_mut();
        let tile = VoxelTileCoord::new(15, 7);
        let bed = Transform::from_xyz(15.75, 2., 7.25);
        world.spawn((GardenScene(tile, OrchardStage::Bud), bed, InheritedVisibility::VISIBLE));
        let mut state = SystemState::<BedPicker>::new(world);
        let mut picker = state.get_mut(world).unwrap();
        let ground = Vec3::new(16.7, 2., 7.25);
        let ray = Ray3d::new(ground + Vec3::Y * 5., Dir3::NEG_Y);
        let raw = selected_soil(VoxelTileCoord::new(16, 7));
        assert_eq!(picker.target(&ray, ground, raw), selected_soil(tile));
        assert_eq!(picker.target(&ray, ground + Vec3::Y, raw), raw);
        for kind in [StableVoxelRefKind::Creature, StableVoxelRefKind::Resource] {
            let body = StableVoxelObjectRef { kind, stable_id: Some(WorldEntityId(1)), ..raw };
            assert_eq!(picker.target(&ray, ground, body), body);
        }

        let post = world.resource_mut::<Assets<Mesh>>().add(Cuboid::new(1., 1., 1.));
        world.spawn((
            PortraitObstacle,
            Mesh3d(post),
            GlobalTransform::from_translation(ground + Vec3::Y * 2.),
            bevy::camera::primitives::Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5)),
            ViewVisibility::default(),
            InheritedVisibility::VISIBLE,
        ));
        assert_eq!(state.get_mut(world).unwrap().target(&ray, ground, raw), raw);
    }

    fn sync_natural(
        commands: &mut Commands,
        world: &alife_world::HeadlessWorld,
        server: &AssetServer,
        surface: &creature_grounding::RenderedTerrainSurface,
        mut gardens: Query<(Entity, &mut GardenScene, &Children)>,
        crops: &mut Query<(&CropScene, &mut Visibility)>,
    ) {
        let scene = |a: &str| {
            server.load(bevy::gltf::GltfAssetLabel::Scene(0).from_asset(format!("landscape/island-v2/props/{a}.glb")))
        };
        let mut beds: BTreeMap<_, _> =
            world.ecology().orchard_beds.iter().map(|b| (b.tile, b.stage(world.tick()))).collect();
        for (entity, mut g, children) in &mut gardens {
            let Some(st) = beds.remove(&g.0) else {
                commands.entity(entity).despawn();
                continue;
            };
            if g.1 != st {
                g.1 = st;
                for c in children {
                    if let Ok((crop, mut vis)) = crops.get_mut(*c) {
                        vis.set_if_neq(crop.visibility(st));
                    }
                }
            }
        }
        if beds.is_empty() {
            return;
        }
        commands.init_resource::<planter::Frame>();
        let stages = [
            (OrchardStage::Seed, scene("crop_seed")),
            (OrchardStage::Bud, scene("crop_sprout")),
            (OrchardStage::Bloom, scene("crop_bloom")),
            (OrchardStage::Ripe, scene("crop_ripe")),
        ];
        let pear = scene("lantern_pear");
        for (tile, stage) in beds {
            let authored = alife_world::island_dressing::island_dressing().iter().find(|r| {
                r.kind == "garden_bed_wood"
                    && r.position[0].floor() as i32 == tile.x
                    && r.position[2].floor() as i32 == tile.z
            });
            let pos = authored.map_or_else(
                || {
                    let at = Vec3::new(tile.x as f32 + 0.5, 0., tile.z as f32 + 0.5);
                    at.with_y(surface.height(at).unwrap_or(0.))
                },
                |r| Vec3::from_array(r.position),
            );
            let bias = (tile.x as f32 * 1.77 + tile.z as f32 * 2.45).sin();
            let mut bed = planter::seat(pos, |at| surface.height(at));
            if bias < 0.0 {
                bed.rotate_local_y(std::f32::consts::PI);
            }
            commands
                .spawn((
                    GardenScene(tile, stage),
                    super::super::island::RaisedBed,
                    WorldAssetRoot(scene("garden_bed_wood")),
                    bed,
                    Fvr04ProductionRuntimeSceneRoot,
                ))
                .observe(planter::fit_rails)
                .with_children(|parent| {
                    for (x, z, yaw, sp, h) in [
                        (-0.58, -0.125 + bias * 0.03, -0.62 + bias * 0.1, 0.62, 0.74),
                        (0.0, 0.125 - bias * 0.035, 3.18 - bias * 0.15, 0.75, 0.90),
                        (0.58, -0.10 - bias * 0.04, 0.55 + bias * 0.16, 0.65, 0.77),
                    ] {
                        let pose = Transform::from_xyz(x, 0.19, z)
                            .with_rotation(Quat::from_rotation_y(yaw))
                            .with_scale(Vec3::new(sp, h, sp));
                        for (kind, handle) in &stages {
                            let c = CropScene(*kind);
                            let mut crop = parent.spawn((c.visibility(stage), c, WorldAssetRoot(handle.clone()), pose));
                            if *kind == OrchardStage::Ripe {
                                crop.observe(planter::pear_vines);
                            }
                        }
                    }
                    // Keep the pear separate from the three vine roots. This
                    // leaves the orchard soil and vine dressing off its leaf.
                    let fruit = CropScene(OrchardStage::Ripe);
                    parent
                        .spawn((
                            fruit.visibility(stage),
                            fruit,
                            Transform::from_translation(PEAR_BASE).with_rotation(Quat::from_rotation_y(0.54 * bias)),
                        ))
                        .with_child(WorldAssetRoot(pear.clone()));
                });
        }
    }
}
#[cfg(feature = "gpu-runtime")]
pub(super) use plants::sync as sync_plants;
