//! The Studio edits a disposable copy. Only a loaded kiln can fire a ball.
use super::*;
use alife_core::Tick;
use alife_world::{HeadlessWorld, Piece};
use bevy_ferracotta::{StudioOutcome, StudioSession, StudioTemplate};
mod furnace;

#[derive(Resource, Default)]
pub(in crate::production_voxel_renderer) struct Kiln {
    request: Option<(u64, Option<WorldEntityId>)>,
    pub(in crate::production_voxel_renderer) pending_pick: Option<Ray3d>,
    editing: Option<(Option<WorldEntityId>, bool)>,
    studio_piece: u64,
    draft: Option<Box<CreatureBlueprint>>,
    screen: Option<furnace::Screen>,
    // Closing the turntable never cancels an accepted birth.
    fired_at: Option<Tick>,
}

const KILN: &str = "egg_incubator_cradle";
fn station(piece: &Piece) -> bool {
    matches!(piece.kind.as_str(), KILN | "studio")
}

fn available(w: &HeadlessWorld, id: WorldEntityId) -> bool {
    w.player_held_object() != Some(id) && w.entity(id).is_some_and(|o| o.carried_by.is_none() && !o.consumed)
}
fn nearest_station(w: &HeadlessWorld, id: WorldEntityId) -> Option<u64> {
    let pos = w.entity(id)?.position;
    let v = w.village_snapshot();
    v.pieces
        .iter()
        .filter(|(i, p)| station(p) && v.progress(**i) >= 1. && p.distance(pos.x, pos.z) <= 0.8)
        .min_by(|(_, a), (_, b)| a.distance(pos.x, pos.z).total_cmp(&b.distance(pos.x, pos.z)))
        .map(|(&i, _)| i)
}

// Intersect the ray against the local box, including the roof, instead of
// using the ground under the cursor (often several metres behind the wall).
fn hit(p: &Piece, ground: f32, ray: Ray3d) -> Option<f32> {
    let [x, z] = p.extent();
    let height = if p.kind == KILN { 1.43 } else { 3.37 } * p.scale;
    let rot = Quat::from_rotation_y(-p.yaw);
    let origin = rot * (ray.origin - Vec3::new(p.x, ground + height * 0.5, p.z));
    let dir = rot * *ray.direction;
    let half = Vec3::new(x, height * 0.5, z);
    let (mut near, mut far) = (0f32, 4000f32);
    for i in 0..3 {
        if dir[i].abs() < 1e-6 {
            if origin[i].abs() > half[i] {
                return None;
            }
        } else {
            let a = (-half[i] - origin[i]) / dir[i];
            let b = (half[i] - origin[i]) / dir[i];
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
    }
    (near <= far).then_some(near)
}

impl Kiln {
    pub(in crate::production_voxel_renderer) fn active(&self) -> bool {
        self.screen.is_some() || self.editing.is_some()
    }
    pub(in crate::production_voxel_renderer) fn pick(&mut self, w: &HeadlessWorld, ray: Ray3d) -> bool {
        let Some(terrain) = w.terrain() else { return false };
        let v = w.village_snapshot();
        let Some((i, t)) = v
            .pieces
            .iter()
            .filter(|(i, p)| station(p) && v.progress(**i) >= 1.)
            .filter_map(|(&i, p)| Some((i, hit(p, terrain.surface().bed_height(p.x, p.z)?, ray)?)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return false;
        };
        let dir = *ray.direction;
        if terrain
            .surface()
            .ray_hit(Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z), Vec3f::new(dir.x, dir.y, dir.z), t.max(0.01))
            .is_some()
        {
            return false;
        }
        self.request = Some((i, None));
        true
    }
    pub(in crate::production_voxel_renderer) fn drop_ball(&mut self, w: &HeadlessWorld, id: WorldEntityId) {
        if w.island_dressing_state().is_some_and(|s| s.eggs.contains_key(&id.raw())) {
            if let Some(i) = nearest_station(w, id) {
                self.request = Some((i, Some(id)));
            }
        }
    }
    fn begin(&mut self, id: Option<WorldEntityId>, pause: bool, schedule: &mut ProductionGpuBrainTickScheduleResource) {
        self.editing = Some((id, pause && !schedule.is_paused()));
        if pause {
            schedule.pause_for_menu();
        }
    }
    fn end(&mut self, schedule: &mut ProductionGpuBrainTickScheduleResource) {
        if self.editing.take().is_some_and(|(_, resume)| resume) && schedule.is_paused() {
            schedule.toggle_playback();
        }
    }
}

pub(super) fn install(app: &mut App) {
    crate::production_voxel_renderer::shaper::install(app);
    let mut template = StudioTemplate::default();
    template.rules.initial_form = Some(Form::Baby);
    template.rules.alternate_accept =
        Some(("Create ball".into(), "Make a new clay ball at this Studio. Keep the original unchanged.".into()));
    template.install_with_cards(app).expect("embedded Ferracotta Studio");
    app.init_resource::<Kiln>()
        .configure_sets(
            Update,
            ProductionVoxelPresentationSet::Input
                .run_if(|s: Res<StudioSession>, k: Res<Kiln>| !s.is_open() && !k.active()),
        )
        .add_systems(Update, (finish, seed).chain().before(ProductionVoxelPresentationSet::Input))
        .add_systems(
            Update,
            (furnace::publish_birth, furnace::operate, open)
                .chain()
                .after(ProductionVoxelPresentationSet::Input)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
        );
    furnace::install(app);
}
fn seed(library: Res<Wardrobe>, runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>) {
    let Some(mut r) = runtime else { return };
    if r.runtime.world().island_dressing_state().is_some_and(|s| s.clay_forms.is_empty()) {
        r.runtime.seed_clay_forms(&library.0.iter().map(|family| family.adult.clone()).collect::<Vec<_>>());
    }
}

// Loading physically moves the ball even if the player subsequently cancels
// the edit. Publish that move independently of time and of the Studio outcome.
fn load_ball(
    runtime: &mut crate::GpuLiveBrainRuntime,
    frame: Option<&mut LiveBrainPresentationFrameResource>,
    id: WorldEntityId,
    piece: u64,
) -> bool {
    if !runtime.load_station_ball(id, piece) {
        return false;
    }
    if let Some(frame) = frame {
        frame.refresh_world_objects(runtime.world());
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn open(
    mut commands: Commands,
    mut kiln: ResMut<Kiln>,
    mut studio: ResMut<StudioSession>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    library: Res<Wardrobe>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
) {
    let (Some(mut r), Some(mut schedule), Some(mut ux)) = (runtime, schedule, ux) else { return };
    if kiln.active() || studio.is_open() {
        return;
    }
    let w = r.runtime.world();
    if let Some(ray) = kiln.pending_pick.take() {
        if kiln.request.is_none() && w.player_held_object().is_none() {
            kiln.pick(w, ray);
        }
    }
    let Some((piece, dropped)) = kiln.request.take() else { return };
    let v = w.village_snapshot();
    let Some(p) = v.pieces.get(&piece).filter(|p| station(p) && v.progress(piece) >= 1.) else {
        shaper::notice::show(&mut commands, "Station unavailable");
        return;
    };
    let Some(s) = w.island_dressing_state() else { return };
    if dropped.is_some_and(|id| !s.eggs.contains_key(&id.raw()) || !available(w, id)) {
        shaper::notice::show(&mut commands, "Clay ball unavailable");
        return;
    }
    let id = dropped.or_else(|| {
        s.eggs.keys().copied().map(WorldEntityId).find(|&id| available(w, id) && nearest_station(w, id) == Some(piece))
    });
    if p.kind == KILN {
        let loaded = dropped.filter(|&b| load_ball(&mut r.runtime, frame.as_deref_mut(), b, piece));
        let mut screen = furnace::Screen::new(piece, loaded);
        screen.selected = id;
        if dropped.is_some() && loaded.is_none() {
            screen.message = "Could not load this ball";
        }
        kiln.screen = Some(screen);
        return;
    }
    let design = if let Some(id) = id {
        let Some(egg) = s.eggs.get(&id.raw()) else { return };
        let bp = egg.form.as_ref().unwrap_or(&library.0[0].adult).as_ref().clone();
        if !load_ball(&mut r.runtime, frame.as_deref_mut(), id, piece) {
            shaper::notice::show(&mut commands, "Could not load this ball at the Studio");
            return;
        }
        bp
    } else {
        kiln.draft.as_deref().unwrap_or(&library.0[0].adult).clone()
    };
    if let Err(e) = studio.edit(design) {
        ux.last_error = Some(e);
        shaper::notice::show(&mut commands, "Could not open the Studio");
        if id.is_some() {
            r.runtime.reserve_clay_ball(None);
        }
        return;
    }
    kiln.studio_piece = piece;
    kiln.begin(id, settings.is_none_or(|s| s.applied.gameplay.pause_in_studio), &mut schedule);
    ux.settings.paused = schedule.is_paused();
}

fn finish(
    mut commands: Commands,
    mut kiln: ResMut<Kiln>,
    mut studio: ResMut<StudioSession>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
) {
    let (Some((id, _)), Some(mut r), Some(mut schedule), Some(mut ux)) = (kiln.editing, runtime, schedule, ux) else {
        return;
    };
    let Some(result) = studio.take_result() else { return };
    let reserved =
        id.filter(|&ball| r.runtime.world().island_dressing_state().is_some_and(|s| s.editing_ball == Some(ball)));
    let mut message = None;
    if let StudioOutcome::Accepted(form) = result {
        if let Some(ball) = reserved {
            // The station can disappear while the player edits an active island.
            // Keep the editable family if the world declines the replacement.
            match r.runtime.accept_clay_form(ball, (*form).clone()) {
                Ok(()) => {
                    ux.last_error = None;
                    status_hud::show_studio_ball(&mut commands, r.runtime.world(), kiln.studio_piece, ball);
                    message = Some("Clay ball updated");
                }
                Err(e) => {
                    kiln.draft = Some(form);
                    ux.last_error = Some(e.to_string());
                    message = Some("Ball unchanged. Studio draft kept for this session.");
                }
            }
        } else {
            kiln.draft = Some(form);
            message = Some(if id.is_some() {
                "Ball unavailable. Studio draft kept for this session."
            } else {
                "Draft kept for this session. Export a card in Studio to keep a copy."
            });
        }
    } else if let StudioOutcome::AcceptedAlternate(form) = result {
        // Copying an existing design makes an independent ball. It must not
        // also overwrite the ball the player brought to the Studio.
        let form = Arc::<CreatureBlueprint>::from(form);
        match r.runtime.create_studio_ball(kiln.studio_piece, form.clone()) {
            Ok(ball) => {
                status_hud::show_studio_ball(&mut commands, r.runtime.world(), kiln.studio_piece, ball);
                message = Some("Clay ball created. Choose Load ball at the Kiln.");
                ux.last_error = None;
            }
            Err(e) => {
                message = Some("Could not place a ball. Studio draft kept for this session.");
                ux.last_error = Some(e.to_string());
            }
        }
        kiln.draft = Some(Box::new(Arc::unwrap_or_clone(form)));
    }
    if reserved.is_some() {
        r.runtime.reserve_clay_ball(None);
    }
    if let Some(message) = message {
        if let Some(frame) = frame.as_deref_mut() {
            frame.refresh_world_objects(r.runtime.world());
        }
        shaper::notice::show(&mut commands, message);
        ux.last_action = message.into();
    }
    kiln.end(&mut schedule);
    ux.settings.paused = schedule.is_paused();
}

#[test]
fn studio_only_resumes_a_world_it_paused() {
    for paused in [false, true] {
        for preference in [false, true] {
            let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
            if paused {
                schedule.pause_for_menu();
            }
            let mut kiln = Kiln::default();
            kiln.begin(Some(WorldEntityId(7)), preference, &mut schedule);
            assert_eq!(schedule.is_paused(), paused || preference);
            kiln.end(&mut schedule);
            assert_eq!(schedule.is_paused(), paused);
            assert!(kiln.editing.is_none());
        }
    }
}

#[test]
fn rotated_studio_and_exterior_kiln_have_independent_targets() {
    let p = Piece { kind: "studio".into(), x: 0., z: 0., yaw: std::f32::consts::FRAC_PI_2, scale: 1., born: 0 };
    let k = Piece { kind: KILN.into(), x: 2.37, ..p.clone() };
    for (x, studio) in [(0., true), (2.37, false)] {
        let ray = Ray3d::new(Vec3::new(x, 8., 0.), Dir3::NEG_Y);
        assert_eq!(hit(&p, 0., ray).is_some(), studio);
        assert_eq!(hit(&k, 0., ray).is_some(), !studio);
    }
}
