//! Isolated turntable. The kiln, lighting and moving ball are rendered in 3D.
use super::*;
use crate::production_voxel_renderer::{parchment as paper, ui_kit::a11y};
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    camera::{
        visibility::{RenderLayers, VisibilitySystems},
        RenderTarget,
    },
    gltf::GltfAssetLabel,
    render::render_resource::TextureFormat,
    ui::FocusPolicy,
};
use bevy_ferracotta::editor::StudioFonts;
mod reveal;

const LAYER: usize = 27;
#[derive(Component, Clone, Copy, PartialEq)]
pub(super) enum Control {
    Previous,
    Next,
    Load,
    Unload,
    Take,
    Studio,
    Fire,
    Close,
}

#[derive(Component)]
struct ButtonText(Control);

impl Control {
    fn label(self) -> &'static str {
        match self {
            Self::Previous => "Previous clay ball",
            Self::Next => "Next clay ball",
            Self::Load => "Load selected clay ball",
            Self::Unload => "Unload the clay ball and leave it in place (Backspace)",
            Self::Take => "Leave the Kiln carrying this clay ball",
            Self::Studio => "Edit this clay ball in Studio",
            Self::Fire => "Fire the Kiln to awaken the creature",
            Self::Close => "Close the Kiln",
        }
    }
}

pub(super) struct Screen {
    piece: u64,
    loaded: Option<WorldEntityId>,
    pending: Option<Control>,
    selected: Option<WorldEntityId>,
    latest: Option<WorldEntityId>,
    form: Option<Arc<CreatureBlueprint>>,
    count: usize,
    index: usize,
    empty_hint: &'static str,
    message: &'static str,
    insertion: f32,
    firing: Option<Firing>,
}

#[derive(Clone, Copy)]
enum Firing {
    Waiting,
    Watching(OrganismId),
}

#[derive(Clone, Copy)]
pub(super) struct FiredBall {
    at: Tick,
    ball: WorldEntityId,
    genome: alife_core::GenomeId,
    selected: Option<StableVoxelObjectRef>,
}

impl FiredBall {
    fn needs_hatch_step(self, world: &HeadlessWorld, schedule: &ProductionGpuBrainTickScheduleResource) -> bool {
        schedule.is_paused()
            && world.tick() == self.at
            && world
                .island_dressing_state()
                .and_then(|state| state.eggs.get(&self.ball.raw()))
                .is_some_and(|egg| egg.hatch_at == Tick::ZERO && egg.genome.id == self.genome)
    }
}

pub(super) struct Arrival {
    child: OrganismId,
    body: WorldEntityId,
    selected: Option<StableVoxelObjectRef>,
}

fn empty_hint(stored: bool, carried: bool) -> &'static str {
    if stored {
        "Take a clay ball from the satchel and bring it to this Kiln."
    } else if carried {
        "Bring the clay ball to this Kiln."
    } else {
        "Use Create ball in Studio, then bring the ball to this Kiln."
    }
}

impl Kiln {
    pub(in crate::production_voxel_renderer) fn request_close(&mut self) -> bool {
        let Some(screen) = self.screen.as_mut() else { return false };
        screen.queue(Some(Control::Close));
        true
    }
}

impl Screen {
    fn new(piece: u64, id: Option<WorldEntityId>) -> Self {
        Self {
            piece,
            loaded: id,
            pending: None,
            selected: id,
            latest: None,
            form: None,
            count: 0,
            index: 0,
            empty_hint: empty_hint(false, false),
            message: "",
            insertion: 0.,
            firing: None,
        }
    }
    pub(super) fn open(
        kiln: &Kiln,
        world: &HeadlessWorld,
        piece: u64,
        dropped: Option<WorldEntityId>,
        loaded: Option<WorldEntityId>,
        fallback: &Arc<CreatureBlueprint>,
    ) -> Self {
        let mut screen = Self::new(piece, loaded);
        screen.latest = kiln.latest_ball(world);
        // Only seed an empty turntable once. Never steer the arrows back to the Studio.
        screen.selected = loaded.or(dropped).or_else(|| at_station(world, piece));
        let _ = screen.refresh(world, fallback, None);
        if dropped.is_some() && loaded.is_none() {
            screen.message = "Could not load this ball";
        }
        screen
    }
    fn choose(&mut self, options: &[WorldEntityId], step: isize) {
        let i = options.iter().position(|id| Some(*id) == self.selected).unwrap_or(0);
        self.count = options.len();
        self.index = (i as isize + step).rem_euclid(self.count.max(1) as isize) as usize;
        self.selected = options.get(self.index).copied();
    }
    fn refresh(
        &mut self,
        w: &HeadlessWorld,
        fallback: &Arc<CreatureBlueprint>,
        mut action: Option<Control>,
    ) -> Option<Control> {
        let state = w.island_dressing_state()?;
        if self.loaded.is_none() {
            let options: Vec<_> = state
                .eggs
                .keys()
                .copied()
                .map(WorldEntityId)
                .filter(|&id| selectable(w, id) && nearest_station(w, id) == Some(self.piece))
                .collect();
            if options.is_empty() {
                let stored = state.satchel.values().any(|i| i.egg.is_some());
                let carried = state.eggs.keys().any(|&raw| {
                    let id = WorldEntityId(raw);
                    w.player_held_object() == Some(id) || w.entity(id).is_some_and(|o| o.carried_by.is_some())
                });
                self.empty_hint = if state.eggs.keys().any(|&id| selectable(w, WorldEntityId(id))) {
                    "Bring a clay ball here or send it from Studio."
                } else if !stored && !carried && state.eggs.values().any(|e| e.hatch_at == Tick::ZERO) {
                    "Awakening already requested."
                } else {
                    empty_hint(stored, carried)
                };
            }
            let step = match action {
                Some(Control::Previous) => -1,
                Some(Control::Next) => 1,
                _ => 0,
            };
            if step != 0 {
                self.message = "";
            }
            let previous = self.selected;
            self.choose(&options, step);
            if previous != self.selected {
                // Don't load the replacement under a player's click, or leave an
                // old error covering the identity of the only remaining choice.
                self.message = "";
                if matches!(action, Some(Control::Load | Control::Take | Control::Studio)) {
                    action = None;
                }
            }
        }
        self.form =
            self.selected.and_then(|id| state.eggs.get(&id.raw())).map(|e| e.form.as_ref().unwrap_or(fallback).clone());
        action
    }
    fn queue(&mut self, action: Option<Control>) {
        let Some(action) = action.filter(|c| self.enabled(*c)) else { return };
        // While the worker owns the world, allow cancellation until Fire is accepted.
        if self.pending.is_none()
            || action == Control::Close
            || (action == Control::Unload && self.pending == Some(Control::Fire))
        {
            self.pending = Some(action);
        }
    }
    fn unavailable_ball(&self, w: &HeadlessWorld) -> Option<WorldEntityId> {
        let state = w.island_dressing_state()?;
        self.loaded.filter(|&id| state.editing_ball != Some(id) || !selectable(w, id))
    }
    fn unloaded(&mut self, world: &HeadlessWorld, fallback: &Arc<CreatureBlueprint>) {
        self.loaded = None;
        self.insertion = 0.;
        self.message = "Unloaded. Ball left in place.";
        // A drop can open the Kiln already loaded, without a list of choices.
        let _ = self.refresh(world, fallback, None);
    }
    fn caption(&self) -> String {
        let name = self.form.as_ref().map(|f| f.name.trim()).filter(|name| !name.is_empty()).unwrap_or("Clay ball");
        let short: String = name.chars().take(30).map(|c| if c.is_control() { ' ' } else { c }).collect();
        let suffix = if name.chars().nth(30).is_some() { "…" } else { "" };
        let Some(id) = self.selected else { return self.empty_hint.into() };
        let ball = format!("{short}{suffix} #{}", id.raw());
        if self.firing.is_some() {
            return format!("Awakening {ball}");
        }
        let latest = if self.latest == Some(id) { " (latest from Studio)" } else { "" };
        if !self.message.is_empty() {
            return format!("{ball}{latest} · {}", self.message);
        }
        if self.loaded.is_some() {
            return format!("{ball}{latest} loaded. Fire to awaken.");
        }
        format!("{ball}{latest}   {} / {}", self.index + 1, self.count)
    }
    fn enabled(&self, button: Control) -> bool {
        if self.firing.is_some() {
            return button == Control::Close;
        }
        match button {
            Control::Load => self.selected.is_some() && self.loaded.is_none(),
            Control::Previous | Control::Next => self.count > 1 && self.loaded.is_none(),
            Control::Take | Control::Studio => self.selected.is_some(),
            Control::Unload | Control::Fire => self.loaded.is_some(),
            Control::Close => true,
        }
    }
}

// Multiple firings are admitted in ball-ID order. Match the genome actually
// transferred from this ball, never a guessed next organism or a lookalike.
fn newborn(
    world: &HeadlessWorld,
    ball: WorldEntityId,
    genome: alife_core::GenomeId,
    fired_at: Tick,
) -> Option<OrganismId> {
    let island = world.island_dressing_state()?;
    if world.entity(ball).is_some() || island.eggs.contains_key(&ball.raw()) || island.satchel.contains_key(&ball.raw())
    {
        return None;
    }
    let mut matches = world
        .organism_registry()
        .iter()
        .filter(|r| r.birth_tick().raw() == fired_at.raw().saturating_add(1) && r.genome().id == genome);
    let child = matches.next()?;
    (matches.next().is_none() && child.lifecycle().is_alive()).then_some(child.organism_id())
}

fn needs_birth_publication_step(world: &HeadlessWorld, frame: &LiveBrainPresentationFrame, fired_at: Tick) -> bool {
    world.tick() > fired_at
        && frame.authoritative_world_tick <= fired_at
        && world.organism_registry().iter().any(|record| {
            record.birth_tick() == world.tick()
                && record.lifecycle().is_alive()
                && frame.organism(record.world_entity_id()).is_none()
        })
}

// Eggs hatch after decisions. The shell retains the last complete cohort
// until the newborn gets a decision too, even if the turntable was skipped.
pub(super) fn publish_birth(
    mut commands: Commands,
    mut kiln: ResMut<Kiln>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
) {
    let (Some(fired), Some(r)) = (kiln.fired, runtime) else { return };
    let fired_at = fired.at;
    let world = r.runtime.world();
    if world.tick() == fired_at {
        // Focus can pause a running Kiln after Fire but before the worker admits
        // the hatch tick. Reassert just that pending step without resuming play.
        if let Some(mut schedule) = schedule.filter(|s| fired.needs_hatch_step(world, s)) {
            schedule.queue_step();
        }
        return;
    }
    // The accepted ball identifies the child, even after Escape has removed the view.
    let child = newborn(world, fired.ball, fired.genome, fired_at);
    if let Some(screen) = kiln.screen.as_mut().filter(|s| s.loaded == Some(fired.ball)) {
        if let Some(Firing::Waiting) = screen.firing {
            if let Some(child) = child {
                screen.firing = Some(Firing::Watching(child));
            } else {
                kiln.screen = None;
                shaper::notice::show(&mut commands, "No newborn found for this clay ball");
            }
        }
    }
    // A second cohort can hatch during the publication step. Only another
    // actual birth can require another decision, never a missing visual rig.
    if frame.is_some_and(|f| needs_birth_publication_step(world, &f.current, fired_at)) {
        if let Some(mut schedule) = schedule.filter(|s| s.is_paused()) {
            schedule.queue_step();
        }
    } else {
        kiln.fired = None;
        kiln.arrival = child.and_then(|child| {
            let body = world.organism_registry().get(child)?.world_entity_id();
            Some(Arrival { child, body, selected: fired.selected })
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn operate(
    mut commands: Commands,
    mut kiln: ResMut<Kiln>,
    keys: Res<ButtonInput<KeyCode>>,
    controls: Query<(Entity, &Control, Ref<UiPointer>)>,
    mut requests: MessageReader<ActionRequest>,
    selection: Option<Res<Fvr03ProductionVoxelSelectionResource>>,
    mut hand: Option<ResMut<god_hand::HandInteraction>>,
    runtime: Option<NonSendMut<ProductionGpuBrainRuntimeResource>>,
    schedule: Option<ResMut<ProductionGpuBrainTickScheduleResource>>,
    mut frame: Option<ResMut<LiveBrainPresentationFrameResource>>,
    library: Res<Wardrobe>,
) {
    let Some(screen) = kiln.screen.as_mut() else {
        requests.clear();
        return;
    };
    let accessible = requests.read().filter(|r| r.0.action == accesskit::Action::Click).find_map(|r| {
        controls
            .iter()
            .find_map(|(entity, &c, _)| (entity.to_bits() == r.0.target_node.0 && screen.enabled(c)).then_some(c))
    });
    requests.clear();
    let action = if screen.pending == Some(Control::Close) || keys.just_pressed(KeyCode::Escape) {
        Some(Control::Close)
    } else if keys.just_pressed(KeyCode::Backspace) && screen.enabled(Control::Unload) {
        Some(Control::Unload)
    } else if keys.just_pressed(KeyCode::ArrowLeft) {
        Some(Control::Previous)
    } else if keys.just_pressed(KeyCode::ArrowRight) {
        Some(Control::Next)
    } else if keys.just_pressed(KeyCode::Enter) && screen.loaded.is_none() {
        Some(Control::Load)
    } else {
        controls
            .iter()
            .find_map(|(_, &c, b)| (b.is_changed() && *b == UiPointer::Pressed && screen.enabled(c)).then_some(c))
            .or(accessible)
    };
    // The GPU worker temporarily owns the world between ticks.
    if screen.firing.is_some() {
        if action == Some(Control::Close) || keys.just_pressed(KeyCode::Enter) {
            kiln.screen = None;
        }
        return;
    }
    screen.queue(action);
    let Some(mut r) = runtime else { return };
    let action = screen.pending.take();
    let w = r.runtime.world();
    let v = w.village_snapshot();
    let Some(state) = w.island_dressing_state() else {
        kiln.screen = None;
        return;
    };
    if action == Some(Control::Close)
        || !v.pieces.get(&screen.piece).is_some_and(|p| p.kind == KILN && v.progress(screen.piece) >= 1.)
    {
        if screen.loaded.is_some() && state.editing_ball == screen.loaded {
            r.runtime.reserve_clay_ball(None);
        }
        if action != Some(Control::Close) {
            shaper::notice::show(&mut commands, "Kiln unavailable");
        }
        kiln.screen = None;
        return;
    }
    if let Some(id) = screen.unavailable_ball(w) {
        if state.editing_ball == Some(id) {
            r.runtime.reserve_clay_ball(None);
        }
        kiln.screen = None;
        shaper::notice::show(&mut commands, "Clay ball unavailable");
        return;
    }
    let action = screen.refresh(w, &library.0[0].adult, action);
    match action.filter(|c| screen.enabled(*c)) {
        Some(Control::Load) => {
            let Some(id) = screen.selected else { return };
            if load_ball(&mut r.runtime, frame.as_deref_mut(), id, screen.piece) {
                screen.loaded = Some(id);
                screen.message = "";
            } else {
                screen.message = "This ball is unavailable";
            }
        }
        Some(Control::Take) => {
            let Some(id) = screen.selected else { return };
            let Some(hand) = hand.as_deref_mut() else { return };
            let reserved = screen.loaded == Some(id);
            if reserved {
                r.runtime.reserve_clay_ball(None);
            }
            if r.runtime.begin_player_hold(id).is_ok() {
                hand.pin(id);
                if let Some(frame) = frame.as_deref_mut() {
                    frame.refresh_world_objects(r.runtime.world());
                }
                kiln.screen = None;
            } else {
                if reserved {
                    r.runtime.reserve_clay_ball(Some(id));
                }
                screen.message = "Can't pick up this ball right now.";
            }
        }
        Some(Control::Studio) => {
            let Some(id) = screen.selected else { return };
            let Some(piece) = partner(&v, screen.piece, "studio") else {
                screen.message = "Finish building a Studio first.";
                return;
            };
            // Move before dismissing this view so a blocked doorway keeps
            // the original selection and reservation intact.
            if !load_ball(&mut r.runtime, frame.as_deref_mut(), id, piece) {
                screen.message = "Clear space outside the Studio.";
                return;
            }
            kiln.screen = None;
            kiln.request = Some((piece, Some(id)));
        }
        Some(Control::Unload) => {
            // Loading moved the physical ball. Only release our validated reservation.
            if r.runtime.reserve_clay_ball(None) {
                screen.unloaded(r.runtime.world(), &library.0[0].adult);
            } else {
                screen.message = "Unable to unload this ball";
            }
        }
        Some(Control::Fire) => {
            let Some(id) = screen.loaded else { return };
            let genome = state.eggs[&id.raw()].genome.id;
            let fired_at = w.tick();
            match r.runtime.fire_clay_ball(id) {
                Ok(true) => {
                    screen.firing = Some(Firing::Waiting);
                    kiln.arrival = None;
                    kiln.fired = Some(FiredBall {
                        at: fired_at,
                        ball: id,
                        genome,
                        selected: selection.and_then(|s| s.selected),
                    });
                    r.runtime.reserve_clay_ball(None);
                    if let Some(mut schedule) = schedule {
                        if schedule.is_paused() {
                            schedule.queue_step();
                        }
                    }
                }
                Ok(false) => screen.message = "Island population limit reached",
                Err(_) => screen.message = "Unable to fire this ball",
            }
        }
        _ => {}
    }
}

#[derive(Resource)]
struct View {
    root: Entity,
    camera: Entity,
    oven: Entity,
    disk: Entity,
    shot: reveal::CloseUp,
    ui: Entity,
    ball: Entity,
    lamp: Entity,
    label: Entity,
    shown: Option<Arc<CreatureBlueprint>>,
    sparks: Vec<Entity>,
}
#[derive(Component)]
struct Vault;
pub(super) fn install(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (present, reveal::welcome, isolate)
            .chain()
            .after(birth::Awakening)
            .before(bevy::transform::TransformSystems::Propagate)
            .before(VisibilitySystems::CheckVisibility),
    );
}
fn isolate(
    mut commands: Commands,
    roots: Query<Entity, With<Vault>>,
    children: Query<&Children>,
    layers: Query<&RenderLayers>,
) {
    let layer = RenderLayers::layer(LAYER);
    for root in &roots {
        for e in children.iter_descendants(root) {
            if layers.get(e).ok() != Some(&layer) {
                commands.entity(e).insert(layer.clone());
            }
        }
    }
}

fn setup(world: &mut World) -> View {
    let layer = RenderLayers::layer(LAYER);
    let root = world.spawn((Transform::default(), Visibility::Inherited, Vault)).id();
    let image = world.resource_mut::<Assets<Image>>().add(Image::new_target_texture(
        1200,
        800,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    let bg = Color::srgb_u8(32, 21, 22);
    let camera = world
        .spawn((
            Camera3d::default(),
            Camera { order: -4, clear_color: ClearColorConfig::Custom(bg), ..default() },
            RenderTarget::Image(image.clone().into()),
            Transform::from_xyz(0., 1.07, 2.78).looking_at(Vec3::new(0., 0.615, 0.), Vec3::Y),
            layer.clone(),
            ChildOf(root),
        ))
        .id();
    let scene = world
        .resource::<AssetServer>()
        .load(GltfAssetLabel::Scene(0).from_asset("landscape/island-v2/props/egg_incubator_cradle.glb"));
    let oven = world
        .spawn((WorldAssetRoot(scene), Transform::default(), Visibility::Inherited, layer.clone(), ChildOf(root)))
        .id();
    let disk = world.resource_mut::<Assets<Mesh>>().add(Cylinder::new(0.87, 0.075));
    let base = world.resource_mut::<Assets<StandardMaterial>>().add(Color::srgb_u8(79, 48, 39));
    let disk = world
        .spawn((Mesh3d(disk), MeshMaterial3d(base), Transform::from_xyz(0., -0.039, 0.), layer.clone(), ChildOf(root)))
        .id();
    // The island sunlight is deliberately excluded from this camera.
    // Light the front and rim independently of the player's time of day.
    for (position, intensity, color) in [
        (Vec3::new(-1.6, 2.8, 2.4), 6200., Color::srgb(1., 0.91, 0.80)),
        (Vec3::new(1.6, 1.85, -0.85), 3800., Color::srgb(1., 0.64, 0.39)),
    ] {
        world.spawn((
            DirectionalLight { illuminance: intensity, color, ..default() },
            Transform::from_translation(position).looking_at(Vec3::ZERO, Vec3::Y),
            layer.clone(),
            ChildOf(root),
        ));
    }
    let lamp = world
        .spawn((
            PointLight { color: Color::srgb(1., 0.49, 0.11), range: 1.9, radius: 0.13, ..default() },
            Transform::from_xyz(0., 0.275, 0.53),
            layer.clone(),
            ChildOf(oven),
        ))
        .id();
    let spark = world.resource_mut::<Assets<Mesh>>().add(Sphere::new(0.005).mesh().uv(6, 4));
    let ember = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial { emissive: LinearRgba::rgb(6., 1.6, 0.1), ..default() });
    let sparks = (0..42)
        .map(|_| {
            world
                .spawn((
                    Mesh3d(spark.clone()),
                    MeshMaterial3d(ember.clone()),
                    Transform::default(),
                    layer.clone(),
                    ChildOf(oven),
                ))
                .id()
        })
        .collect();
    let clay = world.resource::<birth::Clay>();
    let ball = world
        .spawn((
            Mesh3d(clay.ball.clone()),
            MeshMaterial3d(clay.surface.clone()),
            Transform::default(),
            Visibility::Hidden,
            layer,
            ChildOf(root),
        ))
        .id();
    let fonts = world.resource::<StudioFonts>().clone();
    let ui = world
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                width: percent(100),
                height: percent(100),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                row_gap: px(9),
                ..default()
            },
            BackgroundColor(paper::PAPER.with_alpha(1.0)),
            FocusPolicy::Block,
            GlobalZIndex(30000),
        ))
        .id();
    let heading = paper::INK;
    world.spawn((
        Text::new("Kiln"),
        TextFont::from(fonts.bold.clone()).with_font_size(26.),
        TextColor(heading),
        ChildOf(ui),
    ));
    world.spawn((
        Node { height: percent(66), max_width: percent(98), aspect_ratio: Some(1.5), ..default() },
        ImageNode::new(image),
        ChildOf(ui),
    ));
    let label = mount_controls(world, ui, &fonts, heading, paper::WELL);
    View { root, ui, camera, oven, disk, shot: default(), ball, lamp, label, shown: None, sparks }
}

const GAP: f32 = 7.;
const BUTTONS: [(Control, &str, f32); 8] = [
    (Control::Previous, "‹", 42.),
    (Control::Load, "Load ball", 90.),
    (Control::Next, "›", 42.),
    (Control::Unload, "Unload", 72.),
    (Control::Take, "Take ball", 84.),
    (Control::Studio, "Studio", 66.),
    (Control::Fire, "Fire", 56.),
    (Control::Close, "Close", 63.),
];

fn mount_controls(world: &mut World, ui: Entity, fonts: &StudioFonts, heading: Color, bg: Color) -> Entity {
    let panel = world
        .spawn((
            Node {
                width: percent(94),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                row_gap: px(9),
                column_gap: px(GAP),
                ..default()
            },
            ChildOf(ui),
        ))
        .id();
    let mut status = a11y(accesskit::Role::Status, "");
    status.set_live(accesskit::Live::Polite);
    let label = world
        .spawn((
            status,
            Text::new(""),
            TextLayout::justify(Justify::Center),
            Node { max_width: percent(100), ..default() },
            TextFont::from(fonts.regular.clone()).with_font_size(16.),
            TextColor(heading),
            ChildOf(panel),
        ))
        .id();
    let row =
        world.spawn((Node { align_items: AlignItems::Center, column_gap: px(GAP), ..default() }, ChildOf(panel))).id();
    for (action, text, width) in BUTTONS {
        let btn = world
            .spawn((
                action,
                a11y(accesskit::Role::Button, action.label()),
                UiPointer::None,
                FocusPolicy::Block,
                Node {
                    width: px(width),
                    height: px(42),
                    border: UiRect::all(px(1)),
                    border_radius: BorderRadius::all(px(10)),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                BorderColor::all(paper::WALNUT),
                BackgroundColor(bg),
                ChildOf(row),
            ))
            .id();
        world.spawn((
            ButtonText(action),
            Text::new(text),
            TextFont::from(fonts.bold.clone()).with_font_size(if width < 50. { 25. } else { 16. }),
            TextColor(heading),
            bevy::picking::Pickable::IGNORE,
            ChildOf(btn),
        ));
    }
    label
}

fn present(world: &mut World) {
    if world.resource::<Kiln>().screen.is_none() {
        if let Some(view) = world.remove_resource::<View>() {
            view.dismiss(world);
        }
        return;
    }
    let mut view = world.remove_resource::<View>().unwrap_or_else(|| setup(world));
    let mut kiln = world.remove_resource::<Kiln>().unwrap();
    let screen = kiln.screen.as_mut().unwrap();
    let time = world.resource::<Time<Real>>();
    let t = time.elapsed_secs();
    if screen.loaded.is_some() {
        screen.insertion = (screen.insertion + time.delta_secs() * 1.5).min(1.);
    }
    let u = screen.insertion;
    let u = u * u * (3. - 2. * u);
    let pulse = (t * 13.).sin() * 0.6 + (t * 33.).cos() * 0.23 + (t * 8.).cos() * 0.17;
    world.get_mut::<PointLight>(view.lamp).unwrap().intensity = (1450. + pulse * 320.) * (1. + u * 0.67);
    if let Some(form) = &screen.form {
        if view.shown.as_ref().is_none_or(|prev| !Arc::ptr_eq(prev, form)) {
            let mut ball = birth::Ball::new(screen.selected.unwrap());
            let mut mesh = Mesh3d(world.resource::<birth::Clay>().ball.clone());
            ball.repaint(form, &mut mesh, &mut world.resource_mut::<Assets<Mesh>>());
            world.entity_mut(view.ball).insert(mesh);
            view.shown = Some(form.clone());
        }
        let y = 0.451 + u * 0.075 + (t * 2.).sin() * 0.014 + (u * std::f32::consts::PI).sin() * 0.08;
        world.entity_mut(view.ball).insert((
            Visibility::Inherited,
            Transform::from_xyz(0., y, 0.90 - u * 0.535)
                .with_scale(Vec3::splat(0.70))
                .with_rotation(Quat::from_rotation_y((t * 0.41).sin() * (1. - u))),
        ));
    } else {
        world.entity_mut(view.ball).insert(Visibility::Hidden);
    }
    for (i, e) in view.sparks.iter().enumerate() {
        let angle = i as f32 * 2.399;
        let q = (t * (0.49 + 0.22 * angle.cos()) + i as f32 * 0.617).fract();
        let pos = Vec3::new(
            0.225 * angle.sin() + 0.035 * (q * 6. + angle).cos(),
            0.18 + q * 0.56,
            0.48 + angle.cos() * 0.105,
        );
        *world.get_mut::<Transform>(*e).unwrap() =
            Transform::from_translation(pos).with_scale(Vec3::new(0.8, 2., 0.8) * (1. - q));
    }
    if let Some(firing) = screen.firing {
        if !view.watch(world, firing) {
            view.dismiss(world);
            kiln.screen = None;
            world.insert_resource(kiln);
            return;
        }
    }
    sync_controls(world, screen, view.label);
    world.insert_resource(kiln);
    world.insert_resource(view);
}

fn sync_controls(world: &mut World, screen: &Screen, status: Entity) {
    let firing = screen.firing.is_some();
    let caption = screen.caption();
    let mut label = world.get_mut::<Text>(status).unwrap();
    if label.0 != caption {
        label.0.clone_from(&caption);
        world.get_mut::<AccessibilityNode>(status).unwrap().set_label(caption);
    }
    // Once fired, replace the inactive controls with the caption. Centering
    // the remaining button alone put it under the left side of Fire, so a
    // double-click could accidentally skip the birth.
    if firing {
        let panel = world.get::<ChildOf>(status).unwrap().parent();
        let mut node = world.get_mut::<Node>(panel).unwrap();
        if node.flex_direction == FlexDirection::Column {
            node.flex_direction = FlexDirection::Row;
            let width =
                BUTTONS.iter().filter(|(c, _, _)| *c != Control::Close).map(|(_, _, w)| *w + GAP).sum::<f32>() - GAP;
            world.get_mut::<Node>(status).unwrap().width = px(width);
        }
    }
    for (control, hover, mut bg, mut border, mut node, mut accessible) in world
        .query::<(&Control, &UiPointer, &mut BackgroundColor, &mut BorderColor, &mut Node, &mut AccessibilityNode)>()
        .iter_mut(world)
    {
        if firing {
            if *control != Control::Close {
                node.display = Display::None;
            } else if accessible.label() == Some(Control::Close.label()) {
                accessible.set_label("Skip the awakening scene and return to the island");
            }
        }
        let enabled = screen.enabled(*control);
        if enabled == accessible.is_disabled() {
            if enabled {
                accessible.clear_disabled();
            } else {
                accessible.set_disabled();
            }
        }
        if node.display == Display::None && !accessible.is_hidden() {
            accessible.set_hidden();
        }
        let hot = enabled && *hover != UiPointer::None;
        bg.0 = if hot {
            paper::GOLD
        } else if enabled && matches!(control, Control::Fire | Control::Load) {
            paper::HOVER
        } else {
            paper::WELL
        };
        *border = BorderColor::all(if enabled { paper::WALNUT } else { paper::STONE });
    }
    // Leave the buttons in place between steps so a second click on
    // Load can never land on Unload or Fire as the view changes.
    for (button, mut color, mut text) in world.query::<(&ButtonText, &mut TextColor, &mut Text)>().iter_mut(world) {
        if firing && button.0 == Control::Close && text.0 != "Skip" {
            text.0 = "Skip".into();
        }
        let ink = if screen.enabled(button.0) { paper::INK } else { Color::srgb_u8(125, 106, 88) };
        color.set_if_neq(TextColor(ink));
    }
}

