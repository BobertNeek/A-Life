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
    // Match the exact accepted edit even if another island reuses the ball number.
    last_studio: Option<(WorldEntityId, std::sync::Weak<CreatureBlueprint>)>,
    screen: Option<furnace::Screen>,
    // Closing the turntable never cancels an accepted birth.
    fired: Option<furnace::FiredBall>,
    // The player may leave the turntable before the new rig has appeared.
    arrival: Option<furnace::Arrival>,
}

// A kept draft or a recovery copy from a Studio that could not place a ball.
struct KeptForm {
    form: Box<CreatureBlueprint>,
    reopen_at: Option<u64>,
    // A successful creation already has another editable copy in the world.
    backup: bool,
}

impl KeptForm {
    fn after_create(form: Arc<CreatureBlueprint>, piece: u64, created: Option<WorldEntityId>) -> Self {
        Self {
            form: Box::new(Arc::unwrap_or_clone(form)),
            reopen_at: created.is_none().then_some(piece),
            backup: created.is_some(),
        }
    }

    fn first(self) -> StudioDraft {
        StudioDraft { forms: vec![*self.form], active: 0, browsing: 0, reopen_at: self.reopen_at, backup: self.backup }
    }

    fn store(
        self,
        commands: &mut Commands,
        current: Option<&mut StudioDraft>,
        editing_draft: bool,
    ) -> Vec<Arc<CreatureBlueprint>> {
        if let Some(slot) = current {
            slot.keep(self, editing_draft);
            slot.saved_forms()
        } else {
            let draft = self.first();
            let forms = draft.saved_forms();
            commands.spawn((Fvr04ProductionRuntimeSceneRoot, draft));
            forms
        }
    }
}

// The shelf belongs to the island. Cursor and station selection are transient.
#[derive(Component)]
pub(in crate::production_voxel_renderer) struct StudioDraft {
    forms: Vec<CreatureBlueprint>,
    active: usize,
    browsing: usize,
    reopen_at: Option<u64>,
    backup: bool,
}

impl StudioDraft {
    fn saved_forms(&self) -> Vec<Arc<CreatureBlueprint>> {
        if self.backup {
            return Vec::new();
        }
        self.forms.iter().cloned().map(Arc::new).collect()
    }

    fn form(&self) -> &CreatureBlueprint {
        &self.forms[self.active]
    }

    fn keep(&mut self, edit: KeptForm, editing_draft: bool) {
        if self.backup || (editing_draft && self.forms.len() == 1) {
            *self = edit.first();
            return;
        }
        if edit.backup {
            // A physical copy can stand in for the draft it came from,
            // but never for a separate design the player was keeping.
            if editing_draft {
                self.forms.remove(self.active);
                self.active = self.active.min(self.forms.len() - 1);
            }
        } else if editing_draft {
            self.forms[self.active] = *edit.form;
        } else if let Some(index) = self.forms.iter().position(|f| f == edit.form.as_ref()) {
            // Retrying the same blocked copy keeps its draft number.
            self.active = index;
        } else {
            self.active = self.forms.len();
            self.forms.push(*edit.form);
        }
        self.browsing = self.active;
        self.reopen_at = edit.reopen_at;
    }

    pub(in crate::production_voxel_renderer) fn choice(&self) -> Option<(usize, usize, &str)> {
        (!self.backup).then(|| (self.browsing + 1, self.forms.len(), self.forms[self.browsing].name.as_str()))
    }

    pub(in crate::production_voxel_renderer) fn browse_next(&mut self) {
        self.browsing = (self.browsing + 1) % self.forms.len();
    }

    pub(in crate::production_voxel_renderer) fn select(&mut self, piece: u64) {
        self.active = self.browsing;
        self.reopen_at = Some(piece);
    }
}

const KILN: &str = "egg_incubator_cradle";
pub(in crate::production_voxel_renderer) fn station(piece: &Piece) -> bool {
    matches!(piece.kind.as_str(), KILN | "studio")
}

fn available(w: &HeadlessWorld, id: WorldEntityId) -> bool {
    w.player_held_object() != Some(id) && w.entity(id).is_some_and(|o| o.carried_by.is_none() && !o.consumed)
}
fn partner(v: &alife_world::Village, from: u64, kind: &str) -> Option<u64> {
    let origin = v.pieces.get(&from)?;
    v.pieces
        .iter()
        .filter(|(id, p)| p.kind == kind && v.progress(**id) >= 1.)
        .min_by(|(_, a), (_, b)| a.distance(origin.x, origin.z).total_cmp(&b.distance(origin.x, origin.z)))
        .map(|(&id, _)| id)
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
pub(in crate::production_voxel_renderer) fn station_hit(
    p: &Piece,
    ground: f32,
    ray: Ray3d,
    progress: f32,
) -> Option<f32> {
    let [x, z] = p.extent();
    let height = if p.kind == KILN { 1.43 } else { 3.37 } * p.scale;
    // Match the vertical pull of living_clay.wesl while the Shaper is open.
    let u = (progress / 0.58).clamp(0., 1.);
    let height = height * (0.58 + 0.42 * u * u * (3. - 2. * u));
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

pub(in crate::production_voxel_renderer) fn station_entry(w: &HeadlessWorld, ray: Ray3d) -> Option<(u64, f32)> {
    if w.player_held_object().is_some() {
        return None;
    }
    station_under_ray(w, ray)
}

fn station_under_ray(w: &HeadlessWorld, ray: Ray3d) -> Option<(u64, f32)> {
    let terrain = w.terrain()?;
    let v = w.village_snapshot();
    v.pieces
        .iter()
        .filter(|(_, p)| station(p))
        .filter_map(|(&i, p)| Some((i, station_hit(p, terrain.surface().bed_height(p.x, p.z)?, ray, v.progress(i))?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

pub(in crate::production_voxel_renderer) const DROP_RADIUS: f32 = 0.72;

pub(in crate::production_voxel_renderer) fn studio_pad(p: &Piece) -> Vec2 {
    let (s, c) = p.yaw.sin_cos();
    Vec2::new(p.x, p.z) + Vec2::new(s, c) * (p.extent()[1] + 0.9)
}

pub(in crate::production_voxel_renderer) fn clay_destination(
    w: &HeadlessWorld,
    ray: Ray3d,
    ground: Option<Vec3>,
) -> Option<(u64, bool)> {
    let v = w.island_dressing_state()?.village.as_ref()?;
    if let Some((id, t)) = station_under_ray(w, ray) {
        if t > 0. && ground.is_none_or(|p| p.distance(ray.origin) > t) {
            return Some((id, v.pieces[&id].kind == "studio"));
        }
    }
    let at = ground?.xz();
    v.pieces
        .iter()
        .filter(|(i, p)| p.kind == "studio" && v.progress(**i) >= 1.)
        .map(|(&id, p)| (id, studio_pad(p).distance(at)))
        .filter(|(_, d)| *d <= DROP_RADIUS)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(id, _)| (id, true))
}

// Compare the first surface, not the center. A resident or a grabbable
// object can protrude through the wall. The fixed incubator token cannot
// take the click from its own Kiln.
pub(in crate::production_voxel_renderer) fn body_blocks_station<'a>(
    w: &HeadlessWorld,
    ray: Ray3d,
    t: f32,
    objects: impl Iterator<Item = &'a alife_world::WorldObject>,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> bool {
    pick_object_bodies(objects, true, surface, &ray, ray.get_point(t), god_hand::chime_body_pick_id(w)).is_some_and(
        |(entry, id, kind, _)| entry < f64::from(t) && (kind == WorldObjectKind::Agent || w.can_begin_player_hold(id)),
    )
}

impl Kiln {
    pub(in crate::production_voxel_renderer) fn active(&self) -> bool {
        self.screen.is_some() || self.editing.is_some()
    }
    pub(in crate::production_voxel_renderer) fn pick(
        &mut self,
        w: &HeadlessWorld,
        ray: Ray3d,
        frame: Option<&LiveBrainPresentationFrameResource>,
        surface: &creature_grounding::RenderedTerrainSurface,
    ) -> bool {
        let Some((i, t)) = station_entry(w, ray) else { return false };
        let Some(terrain) = w.terrain() else { return false };
        let dir = *ray.direction;
        if terrain
            .surface()
            .ray_hit(Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z), Vec3f::new(dir.x, dir.y, dir.z), t.max(0.01))
            .is_some()
        {
            return false;
        }
        if frame.is_some_and(|f| body_blocks_station(w, ray, t, f.current.objects(), surface)) {
            return false;
        }
        self.request = Some((i, None));
        true
    }
    pub(in crate::production_voxel_renderer) fn receive(&mut self, piece: u64, id: WorldEntityId) {
        self.request = Some((piece, Some(id)));
    }
    fn begin(&mut self, id: Option<WorldEntityId>, pause: bool, schedule: &mut ProductionGpuBrainTickScheduleResource) {
        self.editing = Some((id, pause && !schedule.is_paused()));
        if pause {
            schedule.pause_for_menu();
        }
    }
    pub(in crate::production_voxel_renderer) fn note_external_pause(&mut self) {
        if let Some((_, resume)) = &mut self.editing {
            *resume = false;
        }
    }
    fn end(&mut self, schedule: &mut ProductionGpuBrainTickScheduleResource) {
        if self.editing.take().is_some_and(|(_, resume)| resume) && schedule.is_paused() {
            schedule.toggle_playback();
        }
    }
    fn studio_success(&mut self, world: &HeadlessWorld, ball: WorldEntityId, action: &str) -> String {
        self.last_studio = world
            .island_dressing_state()
            .and_then(|s| s.eggs.get(&ball.raw())?.form.as_ref())
            .map(|form| (ball, Arc::downgrade(form)));
        format!("Clay ball #{} {action}.", ball.raw())
    }
    fn studio_target(
        &self,
        w: &HeadlessWorld,
        piece: u64,
        dropped: Option<WorldEntityId>,
        draft: Option<&StudioDraft>,
    ) -> Option<WorldEntityId> {
        // A failed copy is a draft, never an update to its source.
        if dropped.is_none() && draft.is_some_and(|d| d.reopen_at == Some(piece)) {
            return None;
        }
        // Create ball leaves the original beside the copy. Reopen the accepted
        // design while it is still here, unless the player brought another ball.
        dropped
            .or_else(|| self.latest_ball(w).filter(|&id| selectable(w, id) && nearest_station(w, id) == Some(piece)))
            .or_else(|| at_station(w, piece))
    }
    fn latest_ball(&self, world: &HeadlessWorld) -> Option<WorldEntityId> {
        let (id, design) = self.last_studio.as_ref()?;
        let egg = world.island_dressing_state()?.eggs.get(&id.raw())?;
        (egg.hatch_at != Tick::ZERO && Arc::ptr_eq(egg.form.as_ref()?, &design.upgrade()?)).then_some(*id)
    }
}

// A fired ball can still exist while its birth is pending, including after a reload.
fn selectable(w: &HeadlessWorld, id: WorldEntityId) -> bool {
    w.island_dressing_state()
        .and_then(|s| s.eggs.get(&id.raw()))
        .is_some_and(|egg| egg.hatch_at != Tick::ZERO && available(w, id))
}

fn at_station(w: &HeadlessWorld, piece: u64) -> Option<WorldEntityId> {
    w.island_dressing_state()?
        .eggs
        .keys()
        .copied()
        .map(WorldEntityId)
        .find(|&id| selectable(w, id) && nearest_station(w, id) == Some(piece))
}

pub(super) fn install(app: &mut App) {
    crate::production_voxel_renderer::shaper::install(app);
    let mut template = StudioTemplate::default();
    // The island owns its workshop palette. Keep the kiln lighting and the
    // artist's preview materials independent of the editor controls.
    template.theme = bevy_ferracotta::StudioTheme {
        text: [46, 35, 26],
        muted: [90, 60, 40],
        ink: [240, 222, 191],
        panel: [251, 238, 214],
        rim: [90, 60, 40],
        button: [252, 242, 223],
        recess: [231, 211, 180],
        border: [184, 151, 112],
        accent: [140, 75, 27],
        highlight: [66, 36, 17],
        active: [244, 199, 126],
        hover: [245, 215, 169],
        warning: [147, 51, 30],
        glow: 0,
        ..bevy_ferracotta::StudioTheme::kiln()
    };
    template.rules.initial_form = Some(Form::Baby);
    template.rules.alternate_accept =
        Some(("Create ball".into(), "Make a new clay ball at this Studio. Keep the original unchanged.".into()));
    template.rules.transfer_accept = Some((
        "Kiln".into(),
        "Apply to this ball and open the Kiln. A draft becomes a new ball. Fire separately to awaken.".into(),
    ));
    template.install_with_cards(app).expect("embedded Ferracotta Studio");
    app.init_resource::<Kiln>()
        .configure_sets(
            Update,
            ProductionVoxelPresentationSet::Input
                .run_if(|s: Res<StudioSession>, k: Res<Kiln>| !s.is_open() && !k.active()),
        )
        // Retire the guide cue after input and station entry, before care paints its next result.
        .configure_sets(Update, ProductionVoxelPresentationSet::RootReaders.after(shaper::notice::fade))
        .add_systems(Update, (finish, seed).chain().before(ProductionVoxelPresentationSet::Input))
        .add_systems(
            Update,
            (furnace::publish_birth, furnace::operate, open)
                .chain()
                .after(ProductionVoxelPresentationSet::Input)
                .before(shaper::notice::fade)
                .before(ProductionVoxelPresentationSet::LiveGpuTick),
        );
    furnace::install(app);
}
fn seed(
    mut commands: Commands,
    drafts: Query<&StudioDraft>,
    library: Res<Wardrobe>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
) {
    let Some(mut r) = runtime else { return };
    if drafts.is_empty() {
        if let Some(state) = r.runtime.world().island_dressing_state().filter(|s| !s.studio_drafts.is_empty()) {
            commands.spawn((
                Fvr04ProductionRuntimeSceneRoot,
                StudioDraft {
                    forms: state.studio_drafts.iter().map(|f| f.as_ref().clone()).collect(),
                    active: 0,
                    browsing: 0,
                    reopen_at: None,
                    backup: false,
                },
            ));
        }
    }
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

// An unfinished shell is still visible and clickable. Leave its contents, the
// draft selection and the clock untouched until the station is ready.
fn ready_station(v: &alife_world::Village, id: u64, paused: bool) -> Result<&Piece, String> {
    let Some(p) = v.pieces.get(&id).filter(|p| station(p)) else {
        return Err("Station unavailable".into());
    };
    let progress = v.progress(id);
    if progress >= 1. {
        return Ok(p);
    }
    let name = if p.kind == KILN { "Kiln" } else { "Studio" };
    let percent = (progress * 100.).floor().clamp(0., 99.) as u8;
    let tip = if paused { "Resume or open Shaper to keep building." } else { "Click again when it finishes." };
    Err(format!("{name} {percent}% built. {tip}"))
}

#[allow(clippy::too_many_arguments)]
fn open(
    mut commands: Commands,
    mut kiln: ResMut<Kiln>,
    mut studio: ResMut<StudioSession>,
    drafts: Query<&StudioDraft>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    library: Res<Wardrobe>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
) {
    let (Some(mut r), Some(mut schedule), Some(mut ux)) = (runtime, schedule, ux) else { return };
    if kiln.active() || studio.is_open() {
        return;
    }
    let w = r.runtime.world();
    if let Some(ray) = kiln.pending_pick.take() {
        if kiln.request.is_none() {
            kiln.pick(w, ray, frame.as_deref(), &surface);
        }
    }
    let Some((piece, dropped)) = kiln.request.take() else { return };
    let v = w.village_snapshot();
    let p = match ready_station(&v, piece, schedule.is_paused()) {
        Ok(p) => p,
        Err(reason) => {
            shaper::notice::show(&mut commands, reason);
            return;
        }
    };
    let Some(s) = w.island_dressing_state() else { return };
    if dropped.is_some_and(|id| !selectable(w, id)) {
        shaper::notice::show(&mut commands, "Clay ball unavailable");
        return;
    }
    // Direct hand-offs already placed and reserved this exact ball in this
    // update. Don't perform another move or choose a different seat.
    let seated = dropped.is_some() && dropped == s.editing_ball;
    if p.kind == KILN {
        let loaded = dropped.filter(|&b| seated || load_ball(&mut r.runtime, frame.as_deref_mut(), b, piece));
        kiln.screen =
            Some(furnace::Screen::open(&kiln, r.runtime.world(), piece, dropped, loaded, &library.0[0].adult));
        return;
    }
    let draft = drafts.single().ok();
    let id = kiln.studio_target(w, piece, dropped, draft);
    let design = if let Some(id) = id {
        let Some(egg) = s.eggs.get(&id.raw()) else { return };
        let bp = egg.form.as_ref().unwrap_or(&library.0[0].adult).as_ref().clone();
        if !seated && !load_ball(&mut r.runtime, frame.as_deref_mut(), id, piece) {
            shaper::notice::show(&mut commands, "Could not load this ball at the Studio");
            return;
        }
        bp
    } else {
        draft.map_or(library.0[0].adult.as_ref(), StudioDraft::form).clone()
    };
    let action = match id {
        Some(ball) => format!("updates ball #{}", ball.raw()),
        None => "keeps a draft with your world".into(),
    };
    let tip = format!("Checkmark or Enter {action}. Create ball makes a copy.");
    if let Err(e) = studio.edit_with_accept_tip(design, Some(tip)) {
        ux.last_error = Some(e);
        shaper::notice::show(&mut commands, "Could not open the Studio");
        if id.is_some() {
            r.runtime.reserve_clay_ball(None);
        }
        return;
    }
    kiln.studio_piece = piece;
    kiln.begin(id, settings.is_some_and(|s| s.applied.gameplay.pause_in_studio), &mut schedule);
    ux.settings.paused = schedule.is_paused();
}

#[allow(clippy::too_many_arguments)]
fn finish(
    mut commands: Commands,
    mut kiln: ResMut<Kiln>,
    mut studio: ResMut<StudioSession>,
    mut drafts: Query<&mut StudioDraft>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    ux: Option<ResMut<Fvr05ProductionUxStateResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
    settings: Option<Res<settings_runtime::PlayerSettingsState>>,
    menu: Option<ResMut<crate::production_voxel_renderer::menu::MenuState>>,
) {
    let (Some((id, _)), Some(mut r), Some(mut schedule), Some(mut ux)) = (kiln.editing, runtime, schedule, ux) else {
        return;
    };
    let Some(result) = studio.take_result() else { return };
    let reserved =
        id.filter(|&ball| r.runtime.world().island_dressing_state().is_some_and(|s| s.editing_ball == Some(ball)));
    let mut message = None;
    let mut accepted = None;
    let mut keep = None;
    // The third button commits an existing ball, or materializes a draft
    // once. Never turn an unavailable existing ball into a different one.
    let transfer = matches!(result, StudioOutcome::AcceptedTransfer(_));
    let result = match result {
        StudioOutcome::AcceptedTransfer(form) if id.is_some() => StudioOutcome::Accepted(form),
        StudioOutcome::AcceptedTransfer(form) => StudioOutcome::AcceptedAlternate(form),
        other => other,
    };
    if let StudioOutcome::ExitDraft(form) = result {
        // Closing the window never applies an unconfirmed edit to a physical ball.
        keep = Some(KeptForm { form, reopen_at: Some(kiln.studio_piece), backup: false });
        if let Some(mut menu) = menu {
            menu.request_workspace_quit();
        }
        message = Some("Click the Studio to reopen your draft. Save your world to keep it.".into());
    } else if let StudioOutcome::Accepted(form) = result {
        if let Some(ball) = reserved {
            // The station can disappear while the player edits an active island.
            // Keep the editable family if the world declines the replacement.
            match r.runtime.accept_clay_form(ball, (*form).clone()) {
                Ok(()) => {
                    ux.last_error = None;
                    accepted = Some(ball);
                    message = Some(kiln.studio_success(r.runtime.world(), ball, "updated"));
                }
                Err(e) => {
                    keep = Some(KeptForm { form, reopen_at: Some(kiln.studio_piece), backup: false });
                    ux.last_error = Some(e.to_string());
                    message = Some("Ball unchanged. Click this Studio to reopen your draft.".into());
                }
            }
        } else {
            keep = Some(KeptForm { form, reopen_at: id.map(|_| kiln.studio_piece), backup: false });
            message = Some(
                if id.is_some() {
                    "Ball unavailable. Click this Studio to reopen your draft."
                } else {
                    "Draft kept. Save your world to keep it. Use ? > Island > Find draft."
                }
                .into(),
            );
        }
    } else if let StudioOutcome::AcceptedAlternate(form) = result {
        // Copying an existing design makes an independent ball. It must not
        // also overwrite the ball the player brought to the Studio.
        let form = Arc::<CreatureBlueprint>::from(form);
        match r.runtime.create_studio_ball(kiln.studio_piece, form.clone()) {
            Ok(ball) => {
                accepted = Some(ball);
                message = Some(kiln.studio_success(r.runtime.world(), ball, "created"));
                ux.last_error = None;
            }
            Err(e) => {
                message = Some("Could not place a ball. Click this Studio to reopen your draft.".into());
                ux.last_error = Some(e.to_string());
            }
        }
        keep = Some(KeptForm::after_create(form, kiln.studio_piece, accepted));
    }
    let mut draft = drafts.single_mut().ok();
    if let Some(kept) = keep {
        let forms = kept.store(&mut commands, draft.as_deref_mut(), id.is_none());
        r.runtime.set_studio_drafts(forms);
    } else if let Some(mut d) = draft {
        // Closing the recovered draft or updating a ball restores normal selection.
        // Cancelling an explicit drop leaves the next plain click available.
        if accepted.is_some() || (id.is_none() && d.reopen_at == Some(kiln.studio_piece)) {
            d.reopen_at = None;
        }
    }
    if reserved.is_some() {
        r.runtime.reserve_clay_ball(None);
    }
    if let Some(message) = message {
        if let Some(frame) = frame.as_deref_mut() {
            frame.refresh_world_objects(r.runtime.world());
        }
        if let Some(ball) = accepted {
            let destination =
                transfer.then(|| partner(&r.runtime.world().village_snapshot(), kiln.studio_piece, KILN)).flatten();
            if let Some(piece) = destination {
                kiln.request = Some((piece, Some(ball)));
            } else {
                status_hud::show_studio_ball(&mut commands, r.runtime.world(), kiln.studio_piece, ball);
                let notice =
                    if transfer { format!("{message} Finish building a Kiln first.") } else { message.clone() };
                shaper::notice::studio_ball(&mut commands, ball, &notice, settings.as_deref());
            }
        } else {
            shaper::notice::show(&mut commands, message.clone());
        }
        ux.last_action = message;
    }
    kiln.end(&mut schedule);
    ux.settings.paused = schedule.is_paused();
}

#[test]
fn studio_restores_the_previous_play_state_after_focus_returns() {
    use crate::production_voxel_renderer::{care_dock, install_focus_pause};
    use bevy::window::WindowFocused;

    for enabled in [true, false] {
        for pause_in_studio in [true, false] {
            let mut app = App::new();
            let mut kiln = Kiln::default();
            let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
            let mut ux = care_dock::tests::ux();
            kiln.begin(Some(WorldEntityId(7)), pause_in_studio, &mut schedule);
            ux.settings.paused = schedule.is_paused();
            ux.settings.pause_on_focus_loss = enabled;
            app.insert_resource(kiln)
                .insert_resource(schedule)
                .insert_resource(ux)
                .add_message::<WindowFocused>()
                .configure_sets(Update, ProductionVoxelPresentationSet::Input.run_if(|k: Res<Kiln>| !k.active()));
            install_focus_pause(&mut app);
            app.world_mut().write_message(WindowFocused { window: Entity::PLACEHOLDER, focused: false });
            // Stay in Studio longer than the lifetime of a focus message.
            for _ in 0..4 {
                app.update();
            }
            assert_eq!(
                app.world().resource::<ProductionGpuBrainTickScheduleResource>().is_paused(),
                enabled || pause_in_studio
            );
            assert_eq!(
                app.world().resource::<Fvr05ProductionUxStateResource>().settings.paused,
                enabled || pause_in_studio
            );
            app.world_mut().write_message(WindowFocused { window: Entity::PLACEHOLDER, focused: true });
            app.update();
            app.world_mut().resource_scope(|world, mut kiln: Mut<Kiln>| {
                assert_eq!(kiln.editing.unwrap().0, Some(WorldEntityId(7)));
                kiln.end(&mut world.resource_mut::<ProductionGpuBrainTickScheduleResource>());
            });
            assert!(!app.world().resource::<ProductionGpuBrainTickScheduleResource>().is_paused());
        }
    }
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
        assert_eq!(station_hit(&p, 0., ray, 1.).is_some(), studio);
        assert_eq!(station_hit(&k, 0., ray, 1.).is_some(), !studio);
    }
}

#[test]
fn unfinished_station_press_hits_the_clay_without_opening_the_editor() {
    let mut world =
        alife_world::HeadlessScenarioBuilder::new(17).agent("walker", OrganismId(1), Vec3f::ZERO).build().unwrap();
    world.enable_island_v2_for_new_game().unwrap();
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    for kind in ["studio", KILN] {
        let p = (80..=112)
            .flat_map(|x| (180..=206).map(move |z| (x, z)))
            .map(|(x, z)| Piece { kind: kind.into(), x: x as f32, z: z as f32, yaw: 0., scale: 1., born: 0 })
            .find(|p| world.preview_piece(p, None).is_ok())
            .expect("a place to build");
        world.shape_island(alife_world::Shape::Place(p.clone(), None)).unwrap();
        let v = world.village_snapshot();
        let id = v.latest();
        let progress = v.progress(id);
        assert!(progress < 1.);
        let y = world.terrain().unwrap().surface().bed_height(p.x, p.z).unwrap();
        let ray = Ray3d::new(Vec3::new(p.x, y + 8., p.z), Dir3::NEG_Y);
        let clay = station_hit(&p, y, ray, progress).unwrap();
        assert!(clay > station_hit(&p, y, ray, 1.).unwrap());
        assert_eq!(station_entry(&world, ray), Some((id, clay)));
        let mut kiln = Kiln::default();
        assert!(kiln.pick(&world, ray, None, &surface));
        assert_eq!(kiln.request, Some((id, None)));
        assert!(!kiln.active());
        assert_eq!(world.village_snapshot().progress(id), progress);
        let message = ready_station(&v, id, true).unwrap_err();
        assert!(message.contains("% built") && message.contains("Resume") && message.contains("Shaper"));
        assert!(ready_station(&v, id, false).unwrap_err().contains("Click again"));
        let mut finished = v.as_ref().clone();
        finished.forming.insert(id, 0.9999);
        assert!(ready_station(&finished, id, true).unwrap_err().contains("99% built"));
        finished.forming.remove(&id);
        assert_eq!(ready_station(&finished, id, true).unwrap().kind, kind);
    }
}

#[test]
fn station_press_respects_the_front_of_the_body_on_both_sides_of_the_wall() {
    let config = alife_world::CanonicalNewGameConfig::phase3(20261222, 2).unwrap();
    let foundation = alife_core::FoundationWeightAsset::builtin_nano512_v1(config.sensor_profile).unwrap();
    let mut world = alife_world::create_canonical_new_game(&config, &foundation).unwrap().world;
    world.enable_island_v2_for_new_game().unwrap();
    let village = world.village_snapshot();
    let (&studio, p) = village.pieces.iter().find(|(_, p)| p.kind == "studio").unwrap();
    let mut design = CreatureBlueprint::preset_biped();
    design.auto_generate_variants();
    let ball = world.create_studio_ball(studio, Arc::new(design)).unwrap();
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    let frame = LiveBrainPresentationFrameResource::from_current_frame(
        LiveBrainPresentationFrame::try_new(vec![], world.tick(), vec![world.entity(ball).unwrap().clone()]).unwrap(),
    );
    let pos = world.entity(ball).unwrap().position;
    let center = Vec3::new(pos.x, pos.y + 0.30, pos.z);
    let outward = Vec3::new(pos.x - p.x, 0., pos.z - p.z).normalize();
    for side in [-1., 1.] {
        // Aim at the same actual doorstep ball from opposite sides of the Studio.
        let eye = center + outward * (side * 7.) + Vec3::Y * 2.;
        let ray = Ray3d::new(eye, Dir3::new(center - eye).unwrap());
        let wall = station_hit(p, world.terrain().unwrap().surface().bed_height(p.x, p.z).unwrap(), ray, 1.).unwrap();
        let (entry, id, _, _) =
            pick_live_object_body_with_chime(&frame.current, true, &surface, &ray, ray.get_point(10.), None).unwrap();
        assert_eq!(id, ball);
        assert_eq!(entry < f64::from(wall), side > 0.);
        let mut kiln = Kiln::default();
        assert_eq!(kiln.pick(&world, ray, Some(&frame), &surface), side < 0.);
        assert_eq!(kiln.request, (side < 0.).then_some((studio, None)));
    }
}

#[test]
fn station_press_shares_creature_food_and_toy_hits_with_the_hand() {
    let mut world = alife_world::HeadlessScenarioBuilder::new(17)
        .agent("walker", OrganismId(1), Vec3f::ZERO)
        .food("fruit", Vec3f::new(1., 0., 0.), 0.25)
        .toy("ball", Vec3f::new(2., 0., 0.), true)
        .build()
        .unwrap();
    world.enable_island_v2_for_new_game().unwrap();
    let surface = creature_grounding::RenderedTerrainSurface::from_meshes([], 0.);
    let village = world.village_snapshot();
    for kind in ["studio", KILN] {
        let (&piece, p) = village.pieces.iter().find(|(_, p)| p.kind == kind).unwrap();
        let y = world.terrain().unwrap().surface().bed_height(p.x, p.z).unwrap();
        let ray = Ray3d::new(Vec3::new(p.x, y + 8., p.z), Dir3::NEG_Y);
        let wall = station_hit(p, y, ray, 1.).unwrap();
        for label in ["walker", "fruit", "ball"] {
            let id = world.entity_id(label).unwrap();
            let mut body = world.entity(id).unwrap().clone();
            let lift =
                if body.kind == WorldObjectKind::Agent { 1.35 } else { live_food_projection::keepsake_lift(&body) };
            for (depth, station_wins) in [(0.1, false), (0.46, true)] {
                // The center is behind the boundary in both cases. Only the
                // first body's near surface protrudes through the station.
                body.position = Vec3f::new(p.x, ray.get_point(wall + depth).y - lift, p.z);
                let frame = LiveBrainPresentationFrameResource::from_current_frame(
                    LiveBrainPresentationFrame::try_new(vec![], world.tick(), vec![body.clone()]).unwrap(),
                );
                // Both centers lie within the hand picker's 0.5 m allowance.
                // The station must compare entry distances even on the far hit.
                let (entry, picked, _, _) =
                    pick_live_object_body_with_chime(&frame.current, true, &surface, &ray, ray.get_point(wall), None)
                        .unwrap();
                assert_eq!(picked, id);
                assert_eq!(entry > f64::from(wall), station_wins);
                let mut kiln = Kiln::default();
                assert_eq!(
                    kiln.pick(&world, ray, Some(&frame), &surface),
                    station_wins,
                    "{kind} {label} depth {depth}"
                );
                assert_eq!(kiln.request, station_wins.then_some((piece, None)));
            }
        }
    }
}
