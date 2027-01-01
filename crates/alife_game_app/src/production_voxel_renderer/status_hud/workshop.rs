//! An explicit camera command. Station entry still belongs to the island picker.
use super::*;
use crate::production_voxel_renderer::hearthling::ferracotta::kiln::StudioDraft;
use crate::production_voxel_renderer::ui_kit::set_display_shown;
use alife_world::{Piece, Village};
use bevy::camera::ScalingMode;

const FOV: f32 = 0.68;
const INSTRUCTION: &str = "Find a building, then click it to open it.";
const RETRY: &str = "Island view unavailable. Try again in a moment.";

struct View {
    pose: Transform,
    span: f32,
}
impl View {
    fn looking(eye: Vec3, center: Vec3) -> Self {
        Self {
            pose: Transform::from_translation(eye).looking_at(center, Vec3::Y),
            span: 2. * eye.distance(center) * (FOV * 0.5).tan(),
        }
    }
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
#[derive(Component)]
struct DraftRow;
#[derive(Component)]
struct DraftLabel;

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
        set_shown(&mut node, &mut vis, choice.is_some());
    }
    let Some((label, description, count)) = choice else { return };
    set_text::<DraftLabel>(world, &label);
    for (control, mut node, mut a11y) in world.query::<(&Control, &mut Node, &mut AccessibilityNode)>().iter_mut(world)
    {
        match control {
            Control::FindDraft if a11y.label() != Some(description.as_str()) => a11y.set_label(description.as_str()),
            Control::NextDraft => set_display_shown(&mut node, count > 1),
            _ => {}
        }
    }
}

pub(super) fn next_draft(world: &mut World) {
    let msg = {
        let Ok(mut drafts) = world.query::<&mut StudioDraft>().single_mut(world) else { return };
        if drafts.choice().is_none_or(|(_, count, _)| count <= 1) {
            return;
        }
        drafts.browse_next();
        let Some((i, count, name)) = drafts.choice() else { return };
        format!("Draft {i} of {count} · {name:.24}")
    };
    hint(world, &msg);
}

pub(super) fn find_draft(world: &mut World) {
    let Some((i, _, _)) = world.query::<&StudioDraft>().single(world).ok().and_then(StudioDraft::choice) else {
        return hint(world, "No draft on this island.");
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
    world.resource_mut::<PlayState>().show_help = false;
    world
        .resource_mut::<care_dock::State>()
        .garden_note(format!("Click the Studio to edit draft {i}. Drop a ball to edit it instead."));
}

pub(super) fn sync(world: &mut World, visible: bool) {
    sync_drafts(world, visible);
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<Tools>>().iter_mut(world) {
        set_shown(&mut node, &mut vis, visible);
    }
    for (mut text, mut a11y) in
        world.query_filtered::<(&mut Text, &mut AccessibilityNode), With<Hint>>().iter_mut(world)
    {
        if !visible && set_text_if_changed(&mut text, INSTRUCTION) {
            a11y.set_label(INSTRUCTION);
        }
        set_a11y_hidden(&mut a11y, !visible);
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
        let (mut reason, mut found, mut best) = (missing, None, f32::INFINITY);
        for (&id, p) in &village.pieces {
            if p.kind != kind {
                continue;
            }
            if village.progress(id) >= 1. {
                let d = p.distance(from.x, from.y);
                if d < best {
                    (best, found) = (d, Some((id, p)));
                }
            } else {
                reason = forming;
            }
        }
        found.ok_or(reason)
    }

    fn view(self, p: &Piece, ground: f32, aspect: f32) -> View {
        let (height, offset) = match self {
            Self::Studio => (1.4, Vec3::new(7., 4.6, 4.3)),
            Self::Kiln => (0.7, Vec3::new(0.12, 1., 3.65)),
        };
        let center = Vec3::new(p.x, ground + height * p.scale, p.z);
        View::looking(center + Quat::from_rotation_y(p.yaw) * offset * (p.scale / aspect.clamp(0.25, 1.)), center)
    }
}

fn ball_view(studio: &Piece, center: Vec3) -> Option<View> {
    let turn = Quat::from_rotation_y(studio.yaw);
    let local = (turn.inverse() * (center - Vec3::new(studio.x, center.y, studio.z))).xz();
    let half = Vec2::from_array(studio.extent());
    let normal = (local - local.clamp(-half, half)).try_normalize()?;
    let outside = turn * Vec3::new(normal.x, 0., normal.y);
    Some(View::looking(center + outside * 3.85 + Vec3::Y * 2.7, center))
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
    let center = Vec3::new(p.x, p.y + body.radius, p.z);
    let Some(view) = ball_view(piece, center) else { return };
    commands.queue(move |world: &mut World| {
        // Keep a player-composed shot if the ball is already in easy reach.
        if let Ok((camera, pose)) =
            world.query_filtered::<(&Camera, &GlobalTransform), With<VoxelCamera>>().single(world)
        {
            if let (Some(size), Ok(p)) = (camera.logical_viewport_size(), camera.world_to_viewport(pose, center)) {
                let uv = p / size;
                if uv.cmpgt(Vec2::splat(0.12)).all()
                    && uv.cmplt(Vec2::splat(0.88)).all()
                    && pose.translation().distance(center) < 23.
                {
                    return;
                }
            }
        }
        let _ = world.run_system_cached_with(frame, view);
    });
}

fn locate(world: &mut World, station: Station) -> Result<(u64, View), &'static str> {
    if world.get_resource::<god_hand::HandInteraction>().is_some_and(|h| h.held.is_some() || h.leading.is_some()) {
        return Err("Free your hand before finding a building.");
    }
    alife_core::bail_if!(world.resource::<PlayState>().pending_food_move.is_some(), "Finish moving food first.");
    if world.get_resource::<care_dock::State>().is_some_and(|d| d.garden_armed || !d.camera_keys_allowed()) {
        return Err("Press Esc to put the current tool away first.");
    }
    let (pose, cam) =
        world.query_filtered::<(&Transform, &Camera), With<VoxelCamera>>().single(world).map_err(|_| RETRY)?;
    let size = cam.logical_viewport_size().unwrap_or(Vec2::ONE);
    let live = world.get_non_send::<BrainRuntime>().ok_or(RETRY)?.runtime.world();
    live.island_dressing_state().ok_or(RETRY)?;
    let village = live.village_snapshot();
    let surface = live.terrain().ok_or(RETRY)?.surface();
    let (id, p) = station.nearest(&village, island::focus_on_surface(pose, surface).xz())?;
    let ground = surface.bed_height(p.x, p.z).ok_or(RETRY)?;
    Ok((id, station.view(p, ground, size.x / size.y.max(1.))))
}

fn frame(
    In(view): In<View>,
    mut travel: camera_navigation::CameraTravel,
    mut follow: ResMut<CreatureFollow>,
    mut camera: Query<(&mut Transform, &mut Projection), With<VoxelCamera>>,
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
    world.resource_mut::<PlayState>().show_help = false;
    world.resource_mut::<care_dock::State>().garden_note(match station {
        Station::Studio => "Click the Studio to open it.",
        Station::Kiln => "Click the Kiln to open it.",
    });
}
