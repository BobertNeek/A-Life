//! An explicit camera command. Station entry still belongs to the island picker.
use super::*;
use crate::production_voxel_renderer::hearthling::ferracotta::kiln::StudioDraft;
use alife_world::{Piece, Village};
use bevy::camera::ScalingMode;

const FOV: f32 = 0.68;

struct View {
    pose: Transform,
    span: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Station {
    Studio,
    Kiln,
}

#[derive(Component)]
struct Tools;
#[derive(Component)]
struct Hint;

const INSTRUCTION: &str = "Find a building, then click it to open it.";
const RETRY: &str = "Island view unavailable. Try again in a moment.";

pub(super) fn spawn(world: &mut World, panel: Entity) {
    let tools = world
        .spawn((
            Tools,
            Node { display: Display::None, flex_direction: FlexDirection::Column, row_gap: px(5.), ..default() },
            Visibility::Hidden,
            ChildOf(panel),
        ))
        .id();
    let row = world.spawn((Node { column_gap: px(6.), ..default() }, ChildOf(tools))).id();
    for (station, label) in [(Station::Studio, "Find Studio"), (Station::Kiln, "Find Kiln")] {
        guide::button(world, row, Control::FindStation(station), label, label);
    }
    let row = world
        .spawn((
            DraftRow,
            Node { display: Display::None, column_gap: px(6.), ..default() },
            Visibility::Hidden,
            ChildOf(tools),
        ))
        .id();
    let caption = guide::button(world, row, Control::FindDraft, "Find draft", "Find draft");
    world.entity_mut(caption).insert(DraftLabel);
    guide::button(world, row, Control::NextDraft, "Next draft", "Next draft");
    let mut status = skin::label(Role::Status, INSTRUCTION);
    status.set_live(accesskit::Live::Polite);
    world.spawn((
        Hint,
        Text::new(INSTRUCTION),
        TextFont::from_font_size(14.),
        TextColor(skin::AMBER),
        status,
        FocusPolicy::Pass,
        Pickable::IGNORE,
        ChildOf(tools),
    ));
}

#[derive(Component)]
struct DraftRow;
#[derive(Component)]
struct DraftLabel;

pub(super) fn draft_count(world: &mut World) -> usize {
    world.query::<&StudioDraft>().single(world).ok().and_then(StudioDraft::choice).map_or(0, |(_, count, _)| count)
}

fn sync_drafts(world: &mut World, visible: bool) {
    let choice = visible
        .then(|| {
            world.query::<&StudioDraft>().single(world).ok().and_then(StudioDraft::choice).map(|(i, count, name)| {
                let label = if count == 1 { "Find draft".to_owned() } else { format!("Find draft {i}/{count}") };
                (label, format!("Find draft {i} of {count}, {name}"), count)
            })
        })
        .flatten();
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<DraftRow>>().iter_mut(world) {
        set_display_if_changed(&mut node, if choice.is_some() { Display::Flex } else { Display::None });
        vis.set_if_neq(if choice.is_some() { Visibility::Inherited } else { Visibility::Hidden });
    }
    let Some((label, description, count)) = choice else { return };
    for mut text in world.query_filtered::<&mut Text, With<DraftLabel>>().iter_mut(world) {
        set_text_if_changed(&mut text, &label);
    }
    for (control, mut node, mut a11y) in world.query::<(&Control, &mut Node, &mut AccessibilityNode)>().iter_mut(world)
    {
        match control {
            Control::FindDraft if a11y.label() != Some(description.as_str()) => a11y.set_label(description.as_str()),
            Control::NextDraft => {
                set_display_if_changed(&mut node, if count > 1 { Display::Flex } else { Display::None });
            }
            _ => {}
        }
    }
}

pub(super) fn next_draft(world: &mut World) {
    let Ok(mut drafts) = world.query::<&mut StudioDraft>().single_mut(world) else { return };
    if drafts.choice().is_none_or(|(_, count, _)| count <= 1) {
        return;
    }
    drafts.browse_next();
    let Some((i, count, name)) = drafts.choice() else { return };
    let label = format!("Draft {i} of {count} · {name:.24}");
    hint(world, &label);
}

// Like Find Studio, this only moves the camera. A plain click on the
// building opens the chosen draft. Dropping a clay ball still edits that ball.
pub(super) fn find_draft(world: &mut World) {
    let Some((i, _, _)) = world.query::<&StudioDraft>().single(world).ok().and_then(StudioDraft::choice) else {
        return hint(world, "No draft in this session.");
    };
    let (id, view) = match locate(world, Station::Studio) {
        Ok(found) => found,
        Err(message) => return hint(world, message),
    };
    if !world.run_system_cached_with(frame, view).unwrap_or(false) {
        return hint(world, RETRY);
    }
    let Ok(mut draft) = world.query::<&mut StudioDraft>().single_mut(world) else { return };
    draft.select(id);
    world.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
    world
        .resource_mut::<care_dock::State>()
        .garden_note(format!("Click the Studio to edit draft {i}. Drop a ball to edit it instead."));
}

pub(super) fn sync(world: &mut World, visible: bool) {
    sync_drafts(world, visible);
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<Tools>>().iter_mut(world) {
        set_display_if_changed(&mut node, if visible { Display::Flex } else { Display::None });
        vis.set_if_neq(if visible { Visibility::Inherited } else { Visibility::Hidden });
    }
    for (mut text, mut a11y) in
        world.query_filtered::<(&mut Text, &mut AccessibilityNode), With<Hint>>().iter_mut(world)
    {
        if !visible && set_text_if_changed(&mut text, INSTRUCTION) {
            a11y.set_label(INSTRUCTION);
        }
        if visible == a11y.is_hidden() {
            if visible {
                a11y.clear_hidden();
            } else {
                a11y.set_hidden();
            }
        }
    }
}

fn hint(world: &mut World, message: &str) {
    for (mut text, mut a11y) in
        world.query_filtered::<(&mut Text, &mut AccessibilityNode), With<Hint>>().iter_mut(world)
    {
        if set_text_if_changed(&mut text, message) {
            a11y.set_label(message);
        }
    }
}

impl Station {
    fn nearest(self, village: &Village, from: Vec2) -> Result<(u64, &Piece), &'static str> {
        let (kind, missing, forming) = match self {
            Self::Studio => {
                ("studio", "No Studio. Click Shaper to build one.", "Studio under construction. Resume or open Shaper.")
            }
            Self::Kiln => (
                "egg_incubator_cradle",
                "No Kiln. Click Shaper to build one.",
                "Kiln under construction. Resume or open Shaper.",
            ),
        };
        let mut reason = missing;
        let mut found = None;
        let mut best = f32::INFINITY;
        for (&id, p) in &village.pieces {
            if p.kind != kind {
                continue;
            }
            if village.progress(id) >= 1. {
                let distance = p.distance(from.x, from.y);
                if distance < best {
                    best = distance;
                    found = Some((id, p));
                }
            } else {
                reason = forming;
            }
        }
        found.ok_or(reason)
    }

    fn view(self, p: &Piece, ground: f32, aspect: f32) -> View {
        // The starting pavilion stands between the two entrances. See the
        // Studio past the corner post and look under the beam at the Kiln.
        let (height, offset) = match self {
            Self::Studio => (1.4, Vec3::new(7., 4.6, 4.3)),
            Self::Kiln => (0.7, Vec3::new(0.12, 1., 3.65)),
        };
        let center = Vec3::new(p.x, ground + height * p.scale, p.z);
        let eye = center + Quat::from_rotation_y(p.yaw) * offset * (p.scale / aspect.clamp(0.25, 1.));
        View {
            pose: Transform::from_translation(eye).looking_at(center, Vec3::Y),
            span: 2. * eye.distance(center) * (FOV * 0.5).tan(),
        }
    }
}

// Find the nearest face in the building's own coordinates. When the front
// step is occupied, a new ball may be beside or behind the Studio instead.
fn ball_view(studio: &Piece, center: Vec3) -> Option<View> {
    let turn = Quat::from_rotation_y(studio.yaw);
    let local = (turn.inverse() * (center - Vec3::new(studio.x, center.y, studio.z))).xz();
    let half = Vec2::from_array(studio.extent());
    let normal = (local - local.clamp(-half, half)).try_normalize()?;
    let outside = turn * Vec3::new(normal.x, 0., normal.y);
    let eye = center + outside * 3.85 + Vec3::Y * 2.7;
    Some(View {
        pose: Transform::from_translation(eye).looking_at(center, Vec3::Y),
        span: 2. * eye.distance(center) * (FOV * 0.5).tan(),
    })
}

pub(in crate::production_voxel_renderer) fn show_studio_ball(
    commands: &mut Commands,
    scene: &alife_world::HeadlessWorld,
    studio: u64,
    ball: WorldEntityId,
) {
    let village = scene.village_snapshot();
    let Some(piece) = village.pieces.get(&studio).filter(|p| p.kind == "studio") else { return };
    let Some(body) = scene.entity(ball) else { return };
    let p = body.position;
    let Some(view) = ball_view(piece, Vec3::new(p.x, p.y + body.radius, p.z)) else { return };
    commands.queue(move |world: &mut World| {
        let _ = world.run_system_cached_with(frame, view);
    });
}

fn locate(world: &mut World, station: Station) -> Result<(u64, View), &'static str> {
    if world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some() || h.leading.is_some()) {
        return Err("Free your hand before finding a building.");
    }
    if world.resource::<Fvr05ProductionUxStateResource>().pending_food_move.is_some() {
        return Err("Finish moving food first.");
    }
    if world.get_resource::<care_dock::State>().is_some_and(|d| d.garden_armed || !d.camera_keys_allowed()) {
        return Err("Press Esc to put the current tool away first.");
    }
    let (pose, cam) = world
        .query_filtered::<(&Transform, &Camera), With<Fvr03ProductionVoxelCamera>>()
        .single(world)
        .map_err(|_| RETRY)?;
    let size = cam.logical_viewport_size().unwrap_or(Vec2::ONE);
    // This click requires a full Update. Never cache a village or replay an
    // old request after a camera input if the tick worker owns the runtime.
    let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().ok_or(RETRY)?.runtime.world();
    let village = live.island_dressing_state().and_then(|d| d.village.as_deref()).ok_or(RETRY)?;
    let surface = live.terrain().ok_or(RETRY)?.surface();
    let (id, p) = station.nearest(village, island::focus_on_surface(pose, surface).xz())?;
    let ground = surface.bed_height(p.x, p.z).ok_or(RETRY)?;
    Ok((id, station.view(p, ground, size.x / size.y.max(1.))))
}

// One cut, including in reduced motion. Leave projection mode and selection
// alone, and yield immediately to the next camera gesture.
fn frame(
    In(view): In<View>,
    mut travel: camera_navigation::CameraTravel,
    mut follow: ResMut<Fvr04ProductionCreatureFollowResource>,
    mut camera: Query<(&mut Transform, &mut Projection), With<Fvr03ProductionVoxelCamera>>,
) -> bool {
    let Ok((mut pose, mut projection)) = camera.single_mut() else { return false };
    match &mut *projection {
        Projection::Perspective(lens) => lens.fov = FOV,
        Projection::Orthographic(lens) => {
            let ScalingMode::FixedVertical { viewport_height } = lens.scaling_mode else { return false };
            lens.scale = view.span.max(camera_navigation::ENCOUNTER_HEIGHT) / viewport_height;
        }
        _ => return false,
    }
    travel.interrupt();
    follow.enabled = false;
    *pose = view.pose;
    true
}

pub(in crate::production_voxel_renderer) fn kiln_available(world: &mut World) -> Result<(), &'static str> {
    locate(world, Station::Kiln).map(|_| ())
}

pub(in crate::production_voxel_renderer) fn frame_station(
    world: &mut World,
    station: Station,
) -> Result<(), &'static str> {
    let (_, view) = locate(world, station)?;
    world.run_system_cached_with(frame, view).unwrap_or(false).then_some(()).ok_or(RETRY)
}

pub(super) fn find(world: &mut World, station: Station) {
    if let Err(message) = frame_station(world, station) {
        return hint(world, message);
    }
    world.resource_mut::<Fvr05ProductionUxStateResource>().show_help = false;
    world.resource_mut::<care_dock::State>().garden_note(match station {
        Station::Studio => "Click the Studio to open it.",
        Station::Kiln => "Click the Kiln to open it.",
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn studio(x: f32) -> Piece {
        Piece { kind: "studio".into(), x, z: 12., yaw: 0., scale: 1., born: 0 }
    }

    #[test]
    fn nearest_finished_station_tracks_moves_removal_and_construction() {
        let mut village = Village::default();
        let from = Vec2::new(15., 12.);
        let find = |v: &Village| Station::Studio.nearest(v, from).map(|(_, p)| p.x);
        village.pieces.insert(1, Piece { kind: "egg_incubator_cradle".into(), ..studio(15.) });
        assert!(find(&village).unwrap_err().contains("Shaper"));
        assert_eq!(Station::Kiln.nearest(&village, from).unwrap().1.x, 15.);
        village.forming.insert(1, 0.9);
        let kiln = Station::Kiln.nearest(&village, from).unwrap_err();
        assert!(kiln.contains("construction") && kiln.contains("Shaper") && kiln.contains("Resume"));
        village.pieces.remove(&1);
        village.forming.remove(&1);
        assert!(Station::Kiln.nearest(&village, from).unwrap_err().contains("No Kiln"));
        village.pieces.insert(2, studio(20.));
        village.forming.insert(2, 0.99);
        let message = find(&village).unwrap_err();
        assert!(message.contains("construction") && message.contains("Shaper") && message.contains("Resume"));
        village.pieces.insert(3, studio(40.));
        village.pieces.insert(4, studio(32.));
        assert_eq!(find(&village), Ok(32.));
        village.pieces.get_mut(&4).unwrap().x = 60.;
        assert_eq!(find(&village), Ok(40.));
        village.forming.remove(&2);
        assert_eq!(find(&village), Ok(20.));
        village.pieces.remove(&2);
        assert_eq!(find(&village), Ok(40.));
    }

    #[test]
    fn studio_ball_is_framed_from_its_own_side_of_every_wall() {
        for yaw in [0., 0.45, std::f32::consts::FRAC_PI_2] {
            let studio = Piece { yaw, ..studio(97.07) };
            let [w, d] = studio.extent();
            let center = Vec3::new(studio.x, 10.54, studio.z);
            let turn = Quat::from_rotation_y(yaw);
            for side in [Vec3::X * w, Vec3::NEG_X * w, Vec3::Z * d, Vec3::NEG_Z * d] {
                let normal = turn * side.normalize();
                let at = center + turn * side + normal * 0.46;
                let view = ball_view(&studio, at).unwrap();
                assert!((view.pose.translation - at).dot(normal) > 3.);
                assert!(view.pose.forward().dot((at - view.pose.translation).normalize()) > 0.999);
                assert!((3.0..3.6).contains(&view.span));
            }
            assert!(ball_view(&studio, center).is_none());
        }
    }

    #[test]
    fn kiln_sightline_clears_the_pavilion_beam() {
        let p = Piece { kind: "egg_incubator_cradle".into(), ..studio(0.) };
        let view = Station::Kiln.view(&p, 0., 16. / 9.);
        let forward = view.pose.forward();
        // The front beam extends to 3.53 m beyond the Kiln, with its
        // underside about 2.85 m above the floor. Check the far top edge
        // even in parallel projection, where all rays have the same slope.
        assert!(forward.z < 0.);
        assert!(1.43 + (3.53 + p.radius()) * forward.y / forward.z < 2.8);
        assert!(view.pose.translation.y < 2.);
        assert!((2.5..3.2).contains(&view.span));
    }

    #[test]
    fn station_view_scales_and_turns_with_the_building_and_interrupts_travel() {
        let mut world = World::new();
        let id = WorldEntityId(9);
        world.insert_resource(Fvr04ProductionCreatureFollowResource { enabled: true, target_stable_id: Some(id) });
        let focus = care_dock::HandFocus::bed(VoxelTileCoord::new(3, 4));
        let mut dock = care_dock::State::default();
        dock.hand_focus = Some(focus);
        dock.framing = Some((focus, 0.2));
        world.insert_resource(dock);
        let camera = world
            .spawn((
                Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::OrthographicIsometric },
                Transform::default(),
                Projection::Orthographic(OrthographicProjection {
                    scaling_mode: ScalingMode::FixedVertical { viewport_height: 100. },
                    ..OrthographicProjection::default_3d()
                }),
            ))
            .id();
        let p = Piece { yaw: std::f32::consts::FRAC_PI_2, scale: 1.5, ..studio(30.) };
        let view = Station::Studio.view(&p, 8., 1.6);
        let center = Vec3::new(30., 8. + 1.4 * p.scale, 12.);
        let offset = view.pose.translation - center;
        assert!(offset.distance(Vec3::new(4.3, 4.6, -7.) * p.scale) < 1e-4);
        assert!(view.pose.forward().dot(-offset.normalize()) > 0.9999);
        let span = view.span;
        assert!(Station::Studio.view(&p, 8., 0.6).span > span);
        assert!(world.run_system_cached_with(frame, view).unwrap());
        assert!((island::view_height(world.get::<Projection>(camera).unwrap()) - span).abs() < 1e-4);
        let follow = world.resource::<Fvr04ProductionCreatureFollowResource>();
        assert!(!follow.enabled && follow.target_stable_id == Some(id));
        let dock = world.resource::<care_dock::State>();
        assert!(dock.hand_focus.is_none() && dock.framing.is_none());
    }

    #[test]
    fn accessible_find_requires_island_page_and_never_queues_a_stale_camera_move() {
        let mut app = care_dock::tests::layout_app(Vec2::new(800., 600.));
        let w = app.world_mut();
        super::super::spawn(w);
        w.init_resource::<Messages<ActionRequest>>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.resource_mut::<Fvr05ProductionUxStateResource>().show_help = true;
        let target = w
            .query::<(Entity, &Control)>()
            .iter(w)
            .find(|(_, c)| **c == Control::FindStation(Station::Kiln))
            .unwrap()
            .0;
        // Simulate a delayed accessibility event with stale inherited visibility.
        w.entity_mut(target).insert(InheritedVisibility::VISIBLE);
        let click = |w: &mut World| {
            w.write_message(ActionRequest(accesskit::ActionRequest {
                action: AccessibleAction::Click,
                target_tree: accesskit::TreeId::ROOT,
                target_node: accesskit::NodeId(target.to_bits()),
                data: None,
            }));
            collect_input(w);
        };
        let mut hint = w.query_filtered::<&AccessibilityNode, With<Hint>>();
        click(w);
        assert_eq!(hint.single(w).unwrap().label(), Some(INSTRUCTION));
        w.resource_mut::<HudInput>().page = guide::Page::Island;
        w.spawn((Camera3d::default(), Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit }));
        click(w);
        assert_eq!(hint.single(w).unwrap().label(), Some(RETRY));
        assert!(w.resource::<Fvr05ProductionUxStateResource>().show_help);
        let input = w.resource::<HudInput>();
        assert!(input.pointer && input.action.is_none() && input.deferred_panel.is_none());
    }
}
