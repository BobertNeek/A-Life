//! The host owns each session and the final save. Games may opt in to
//! editable PNG cards. The player's library stays outside the session.
use super::*;
use bevy::camera::visibility::{RenderLayers, VisibilitySystems};
use ferracotta_core::{PartBlueprint, PartCategory, PartDescriptor};
use std::{collections::BTreeMap, fs, io::Read, path::Path, sync::Arc};

/// Player tools exposed by the game. Missing JSON fields use these defaults.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct StudioRules {
    /// Use the default mascot, themed icons and signature parts.
    pub branding: bool,
    /// Include the game's registered catalog alongside supplied .fpart recipes.
    pub builtin_parts: bool,
    /// Optional subset of catalog IDs. An empty list disables the catalog.
    /// This never filters recipes the game supplies directly.
    pub part_ids: Option<Vec<String>>,
    pub build: bool,
    pub paint: bool,
    /// Restrict Paint to these RGB swatches for the four pigment channels.
    /// Omit to allow coat presets, materials, brushes and the color picker.
    pub palette: Option<Vec<[u8; 3]>>,
    pub test_drive: bool,
    pub forms: bool,
    pub lighting: bool,
    /// Reserve a nonzero Bevy layer for the temporary studio scene.
    pub layer: usize,
    pub camera_order: isize,
    /// Initial yaw in degrees from the front. Players can still orbit freely.
    pub initial_view_degrees: Option<f32>,
    /// Form to show when opening a multi-form document.
    pub initial_form: Option<CreatureFormId>,
    /// Optional second way to accept the edits, with a host-provided label and tooltip.
    pub alternate_accept: Option<(String, String)>,
    /// Accept the current forms and pass them on to another host screen.
    pub transfer_accept: Option<(String, String)>,
}

impl Default for StudioRules {
    fn default() -> Self {
        Self {
            branding: true,
            builtin_parts: true,
            part_ids: None,
            build: true,
            paint: true,
            palette: None,
            test_drive: true,
            forms: true,
            lighting: true,
            layer: 31,
            camera_order: 100,
            initial_view_degrees: None,
            initial_form: None,
            alternate_accept: None,
            transfer_accept: None,
        }
    }
}

impl StudioRules {
    pub(super) fn tab(&self, tab: StudioTab) -> bool {
        match tab {
            StudioTab::Sculpt => self.build,
            StudioTab::Paint => self.paint,
            StudioTab::TestDrive => self.test_drive,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if !(self.build || self.paint || self.test_drive) {
            return Err("Enable build, paint or test_drive in studio.json".into());
        }
        if self.palette.as_ref().is_some_and(|p| !self.paint || !(1..=32).contains(&p.len())) {
            return Err("A palette needs Paint enabled and 1 to 32 RGB swatches".into());
        }
        if !self.builtin_parts && self.part_ids.is_some() {
            return Err("Choose part_ids or disable builtin_parts, not both".into());
        }
        if self.initial_view_degrees.is_some_and(|angle| !angle.is_finite()) {
            return Err("Choose a finite starting angle in degrees".into());
        }
        if !(1..=31).contains(&self.layer) {
            return Err("Reserve a studio render layer between 1 and 31".into());
        }
        Ok(())
    }
}

/// A read-only game template, independent of players' personal Studio files.
/// The default uses Kilnivore and the kiln palette.
#[derive(Clone, Default)]
pub struct StudioTemplate {
    pub rules: StudioRules,
    pub theme: StudioTheme,
    /// Optional handles supplied by the game instead of a directory.
    pub icons: Option<StudioIcons>,
    /// If omitted, use Kilnivore or a bare spine according to the branding setting.
    pub starter: Option<CreatureBlueprint>,
    pub parts: Vec<PartBlueprint>,
    pub icon_path: Option<PathBuf>,
}

fn json(path: &Path) -> Result<serde_json::Value, String> {
    let mut data = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(65_537).read_to_end(&mut data))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if data.len() > 65_536 {
        return Err(format!("{} exceeds 64 KiB", path.display()));
    }
    serde_json::from_slice(data.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&data))
        .map_err(|e| format!("{}: {e}", path.display()))
}

impl StudioTemplate {
    /// Plain backdrop, generic icons, no signature catalog or mascot starter.
    pub fn unbranded() -> Self {
        Self { rules: StudioRules { branding: false, ..default() }, theme: StudioTheme::neutral(), ..default() }
    }

    /// Read optional studio.json, theme.json, Icons/, Parts/ and a starter
    /// card or JSON from a trusted game folder. The loader never invokes Blender.
    pub fn from_directory(root: impl AsRef<Path>) -> Result<Self, String> {
        let root = root.as_ref();
        if !root.is_dir() {
            return Err(format!("No template folder at {}", root.display()));
        }
        let mut t = Self::default();
        let rules = root.join("studio.json");
        if rules.try_exists().map_err(|e| e.to_string())? {
            t.rules = serde_json::from_value(json(&rules)?).map_err(|e| format!("{}: {e}", rules.display()))?;
        }
        t.rules.validate()?;
        if !t.rules.branding {
            t.theme = StudioTheme::neutral();
        }
        let path = root.join("theme.json");
        if path.try_exists().map_err(|e| e.to_string())? {
            let mut values = serde_json::to_value(t.theme).map_err(|e| e.to_string())?;
            let partial = json(&path)?;
            let props = partial.as_object().ok_or("Expected a theme.json object")?;
            for (name, value) in props {
                values[name] = value.clone();
            }
            t.theme = serde_json::from_value(values).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        let icons = root.join("Icons");
        if icons.try_exists().map_err(|e| e.to_string())? {
            t.icon_path = Some(icons);
        }
        for name in ["starter.png", "starter.json"] {
            let path = root.join(name);
            if path.try_exists().map_err(|e| e.to_string())? {
                if t.starter.is_some() {
                    return Err("Choose just one starter.png or starter.json".into());
                }
                t.starter = Some(CreatureBlueprintComponent::from_file(path)?.blueprint);
            }
        }
        let parts = root.join("Parts");
        if parts.try_exists().map_err(|e| e.to_string())? {
            let mut paths = Vec::new();
            for entry in fs::read_dir(parts).map_err(|e| e.to_string())? {
                let item = entry.map_err(|e| e.to_string())?;
                if item.file_type().map_err(|e| e.to_string())?.is_file() && files::ext(&item.path()) == "fpart" {
                    paths.push(item.path());
                }
            }
            paths.sort();
            for path in paths {
                t.parts.push(open_part(&path).map_err(|e| format!("{}: {e}", path.display()))?);
            }
        }
        Ok(t)
    }

    /// Install after DefaultPlugins. No camera, stage or document is opened
    /// until the host calls [StudioSession::open] or [StudioSession::edit].
    pub fn install(self, app: &mut App) -> Result<(), String> {
        self.install_editor(app, false)
    }

    /// Enable editable PNG card dialogs and drops in an unrestricted editor.
    /// Opening a card replaces the draft, with undo. Only the host applies an
    /// accepted result. No model converters or personal libraries are enabled.
    pub fn install_with_cards(self, app: &mut App) -> Result<(), String> {
        let r = &self.rules;
        if !r.build || !r.forms || !r.paint || !r.builtin_parts || r.part_ids.is_some() || r.palette.is_some() {
            return Err("Creature cards require full building, painting, forms and the built-in catalog".into());
        }
        self.install_editor(app, true)
    }

    fn install_editor(mut self, app: &mut App, cards: bool) -> Result<(), String> {
        if app.is_plugin_added::<FerracottaEditorPlugin>() {
            return Err("Install one StudioTemplate instead of the standalone editor plugin".into());
        }
        self.rules.validate()?;
        let starter = self.starter.take().unwrap_or_else(|| {
            if self.rules.branding {
                CreatureBlueprint::default()
            } else {
                CreatureBlueprint::preset_blank()
            }
        });
        starter.validate().map_err(|e| e.to_string())?;
        let mut menu = Menu::new(self.rules, self.parts, app.world().get_resource::<CreaturePartRegistry>())?;
        menu.cards = cards;
        let menu = Arc::new(menu);
        if !app.world().contains_resource::<Assets<Shader>>() {
            return Err("Install DefaultPlugins before the game editor".into());
        }
        let mut icons = match (self.icons, self.icon_path) {
            (Some(icons), _) => icons,
            (_, Some(path)) => {
                let mut assets =
                    app.world_mut().get_resource_mut::<Assets<Image>>().ok_or("Install DefaultPlugins first")?;
                StudioIcons::from_directory(&path, &mut assets)?
            }
            _ => StudioIcons::default(),
        };
        if !menu.rules.branding {
            if self.theme == StudioTheme::kiln() {
                self.theme = StudioTheme::neutral();
            }
            self.theme.icons = IconSet::Neutral;
            icons.base = Some(IconSet::Neutral);
        }
        app.insert_resource(self.theme)
            .insert_resource(icons)
            .insert_resource(StudioSession {
                starter: starter.clone(),
                menu,
                pending: None,
                running: false,
                host_notice: None,
                exit: None,
                exit_draft: false,
                result: None,
                had_forms: false,
            })
            .add_plugins(FerracottaEditorPlugin { initial_blueprint: starter, ..default() });
        Ok(())
    }
}

pub(super) struct Slot {
    pub descriptor: PartDescriptor,
    pub category: PartCategory,
    pub recipe: Option<PartBlueprint>,
}

pub(super) struct Menu {
    pub rules: StudioRules,
    pub cards: bool,
    pub slots: BTreeMap<String, Slot>,
}

impl Menu {
    pub(super) fn new(
        rules: StudioRules,
        parts: Vec<PartBlueprint>,
        registry: Option<&CreaturePartRegistry>,
    ) -> Result<Self, String> {
        let mut slots = BTreeMap::new();
        if rules.builtin_parts {
            let catalog;
            let source = match registry {
                Some(r) => &r.catalog,
                None => {
                    catalog = ferracotta_core::PartCatalog::starter_library();
                    &catalog
                }
            };
            let mascot = CreatureBlueprint::preset_kilnivore();
            for d in source.iter() {
                if rules.part_ids.as_ref().is_some_and(|ids| !ids.contains(&d.id)) {
                    continue;
                }
                if !rules.branding && mascot.attachments.iter().any(|a| a.part_id == d.id) {
                    continue;
                }
                let category = PartCategory::ALL
                    .into_iter()
                    .find(|k| k.title() == d.category)
                    .unwrap_or_else(|| ferracotta_core::PartTag::guess(&d.id).category);
                slots.insert(d.id.clone(), Slot { descriptor: d.clone(), category, recipe: None });
            }
        }
        if let Some(ids) = &rules.part_ids {
            for id in ids {
                if !slots.contains_key(id) {
                    return Err(format!("Unknown or disabled part in part_ids: {id}"));
                }
            }
        }
        for item in parts {
            item.validate().map_err(|e| e.to_string())?;
            let id = format!("@{}", item.key());
            let descriptor = item.descriptor(&id);
            if slots.insert(id, Slot { descriptor, category: item.category(), recipe: Some(item) }).is_some() {
                return Err("Duplicate .fpart recipe in template".into());
            }
        }
        Ok(Self { rules, slots, cards: false })
    }

    /// Toolbar and shortcuts share this allowlist. Only an explicit host
    /// opt-in permits the two card operations on the editable draft.
    pub(super) fn allows(&self, action: &StudioAction) -> bool {
        use tools::Command as C;
        use StudioAction::*;
        match action {
            SwitchTab(tab) => self.rules.tab(*tab),
            SwitchForm(_) => self.rules.forms,
            SelectPart(id) => self.rules.build && self.slots.contains_key(id),
            SelectPartCategory(name) => self.rules.build && self.slots.values().any(|s| s.category.title() == name),
            UndoEdit | RedoEdit => self.rules.build || self.rules.paint,
            SculptMode
            | InflateNode(_)
            | AddSpineNode
            | RemoveSpineNode
            | ScaleSelectedPart(_)
            | RotateSelectedPart(_)
            | CycleSelectedSymmetry
            | DuplicateSelectedPart
            | DeleteSelectedPart
            | AdjustLimbLength(_)
            | AdjustLimbThickness(_)
            | FlipLimbKnee => self.rules.build,
            CycleEndEffector => self.rules.build && self.rules.builtin_parts && self.rules.part_ids.is_none(),
            SelectPaintChannel(_) => self.rules.paint,
            PickSwatch(rgb) => self.rules.paint && self.rules.palette.as_ref().is_none_or(|p| p.contains(rgb)),
            ApplyTheme(_) | SetSurface(_) | SetPattern(_) | AdjustFluff(_) | AdjustDensity(_) | ToggleWhiteBelly
            | AdjustBellyPatch(_) => self.rules.paint && self.rules.palette.is_none(),
            ToggleTurntableSpin | TogglePause => true,
            SetActivity(..) => self.rules.test_drive,
            AutoGenAllForms => self.rules.forms && self.rules.build,
            MutateSlight => false,
            Tool(cmd) => match cmd {
                C::File(tools::FileAction::Open | tools::FileAction::Card) => self.cards,
                C::PromptAutoGen | C::CancelAutoGen => self.rules.forms && self.rules.build,
                C::FinishAlternate => self.rules.alternate_accept.is_some(),
                C::FinishTransfer => self.rules.transfer_accept.is_some(),
                C::Finish(_) | C::Frame | C::Zoom(_) | C::QuickHelp => true,
                C::Light => self.rules.lighting,
                C::Rig(_)
                | C::Edit(_)
                | C::TogglePair
                | C::ToggleExtras
                | C::Drag(_)
                | C::Flip
                | C::MirrorAcross
                | C::Categories
                | C::Browse(_) => self.rules.build,
                C::Paint(palette::Action::Save | palette::Action::Recall(_)) => false,
                C::Paint(palette::Action::Daylight) => self.rules.lighting,
                C::Paint(_)
                | C::Brush(_)
                | C::BrushSize(_)
                | C::PartPaint
                | C::PickColor
                | C::CustomColor
                | C::SetColor(_)
                | C::ClearPaint
                | C::StampPair => self.rules.paint && self.rules.palette.is_none(),
                C::Companion => self.rules.test_drive && self.rules.forms,
                C::Emotion(_) | C::Sprint | C::Arena | C::Jump | C::Dance | C::Sing | C::Home => self.rules.test_drive,
                _ => false,
            },
        }
    }
}

/// The host decides where to keep the accepted blueprint. Cancelling never
/// mutates the original entity or document.
#[derive(Debug)]
pub enum StudioOutcome {
    Accepted(Box<CreatureBlueprint>),
    AcceptedAlternate(Box<CreatureBlueprint>),
    AcceptedTransfer(Box<CreatureBlueprint>),
    /// The host requested a recoverable copy before showing its quit choices.
    ExitDraft(Box<CreatureBlueprint>),
    Cancelled,
}

/// Only the host can open a session, replace the subject, or persist a result.
#[derive(Resource)]
pub struct StudioSession {
    starter: CreatureBlueprint,
    menu: Arc<Menu>,
    pending: Option<(CreatureBlueprint, Option<String>)>,
    running: bool,
    host_notice: Option<String>,
    exit: Option<bool>,
    exit_draft: bool,
    result: Option<StudioOutcome>,
    had_forms: bool,
}

impl StudioSession {
    pub fn is_open(&self) -> bool {
        self.pending.is_some() || self.running
    }

    /// Start a fresh copy of the configured game starter.
    pub fn open(&mut self) -> Result<(), String> {
        self.edit(self.starter.clone())
    }

    /// Open an existing game-owned creature. New choices are restricted to
    /// the template. The host is responsible for trusting its initial input.
    pub fn edit(&mut self, creature: CreatureBlueprint) -> Result<(), String> {
        self.edit_with_accept_tip(creature, None)
    }

    /// Like [Self::edit], with an optional checkmark tip for this opening only.
    /// Describe both the checkmark and Enter. The tip also appears on entry
    /// and after opening a card, which replaces the design but not its destination.
    pub fn edit_with_accept_tip(&mut self, creature: CreatureBlueprint, tip: Option<String>) -> Result<(), String> {
        if self.is_open() || self.result.is_some() {
            return Err("Finish the current session and take its result first".into());
        }
        creature.validate().map_err(|e| e.to_string())?;
        self.pending = Some((creature, tip.filter(|s| !s.trim().is_empty())));
        Ok(())
    }

    /// Show a host instruction and ignore any finish gesture on this frame.
    pub fn keep_open_with_notice(&mut self, message: impl Into<String>) {
        if self.is_open() {
            self.host_notice = Some(message.into());
        }
    }

    pub fn request_exit_draft(&mut self) {
        if self.is_open() {
            self.exit_draft = true;
        }
    }

    pub fn accept(&mut self) {
        if self.is_open() {
            self.exit = Some(true);
        }
    }

    pub fn cancel(&mut self) {
        if self.is_open() {
            self.exit = Some(false);
        }
    }

    pub fn take_result(&mut self) -> Option<StudioOutcome> {
        self.result.take()
    }
}

#[derive(Component)]
pub(super) struct Owned;

#[derive(Default, Reflect, GizmoConfigGroup)]
pub(super) struct Guides;

pub(super) fn active(session: Option<Res<StudioSession>>) -> bool {
    session.is_none_or(|s| s.running)
}
pub(super) fn standalone(session: Option<Res<StudioSession>>) -> bool {
    session.is_none()
}
pub(super) fn file_access(session: Option<Res<StudioSession>>) -> bool {
    session.is_none_or(|s| s.menu.cards)
}

pub(super) fn install(app: &mut App) {
    use bevy::gizmos::AppGizmoBuilder;
    app.init_gizmo_group::<Guides>();
    if let Some(session) = app.world().get_resource::<StudioSession>() {
        let layers = RenderLayers::layer(session.menu.rules.layer);
        app.world_mut().resource_mut::<GizmoConfigStore>().config_mut::<Guides>().0.render_layers = layers;
        app.add_systems(
            PreUpdate,
            (begin, stage::setup, drive::setup)
                .chain()
                .run_if(|s: Res<StudioSession>| s.pending.is_some())
                .before(stage::apply),
        )
        .add_systems(
            PostUpdate,
            isolate.after(crate::FerracottaPresentation).before(VisibilitySystems::CheckVisibility).run_if(active),
        )
        .add_systems(Last, finish.run_if(active));
    } else {
        app.add_systems(Startup, (stage::setup, drive::setup));
    }
}

pub(super) fn camera(session: Option<&StudioSession>) -> Camera {
    Camera { order: session.map_or(0, |s| s.menu.rules.camera_order), ..default() }
}

#[derive(bevy::ecs::system::SystemParam)]
struct Workspace<'w> {
    state: ResMut<'w, StudioState>,
    bank: ResMut<'w, StudioFormBank>,
    history: ResMut<'w, StudioHistory>,
    hud: ResMut<'w, ui::Hud>,
}

fn begin(
    mut session: ResMut<StudioSession>,
    workspace: Workspace,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut driver: ResMut<drive::Drive>,
    mut theme: ResMut<StudioTheme>,
) {
    let Workspace { mut state, mut bank, mut history, mut hud } = workspace;
    let Some((subject, accept_tip)) = session.pending.take() else { return };
    session.had_forms = subject.variants.is_some();
    bank.load_from_blueprint(subject);
    *state = StudioState::initial(PathBuf::new());
    let menu = &session.menu;
    if let Some(form) = menu.rules.initial_form.filter(|_| menu.rules.forms) {
        bank.active_form = form;
    }
    state.active_tab = [StudioTab::Sculpt, StudioTab::Paint, StudioTab::TestDrive]
        .into_iter()
        .find(|t| menu.rules.tab(*t))
        .expect("validated tabs");
    state.active_part_category = menu.slots.values().next().map_or("", |s| s.category.title()).into();
    state.tools.shelf.game = Some(menu.clone());
    state.tools.notice = accept_tip.clone();
    state.tools.accept_tip = accept_tip;
    *history = default();
    *orbit = default();
    if let Some(angle) = menu.rules.initial_view_degrees {
        orbit.yaw = std::f32::consts::PI - angle.rem_euclid(360.).to_radians();
        state.frame_subject();
    }
    *driver = default();
    *hud = default();
    theme.set_changed();
    session.running = true;
}

// A render layer keeps the host scene, lights and camera separate. Include
// descendants created asynchronously by the renderer and late-loaded scenes.
fn isolate(
    mut commands: Commands,
    session: Res<StudioSession>,
    roots: Query<Entity, With<Owned>>,
    children: Query<&Children>,
    layers: Query<&RenderLayers>,
) {
    let layer = RenderLayers::layer(session.menu.rules.layer);
    for root in &roots {
        for e in std::iter::once(root).chain(children.iter_descendants(root)) {
            if layers.get(e).ok() != Some(&layer) {
                commands.entity(e).insert(layer.clone());
            }
        }
    }
}

fn finish(
    mut commands: Commands,
    mut session: ResMut<StudioSession>,
    mut io: ResMut<files::Io>,
    workspace: Workspace,
    subject: Query<&CreatureBlueprintComponent, With<StudioCreatureRoot>>,
    roots: Query<Entity, With<Owned>>,
) {
    let Workspace { mut state, mut bank, mut history, mut hud } = workspace;
    use tools::Decision;
    let draft = std::mem::take(&mut session.exit_draft);
    let gesture = session.exit.take().map(Decision::from).or(state.tools.finish.take());
    let decision = if draft { Some(Decision::from(true)) } else { gesture };
    if let Some(message) = session.host_notice.take() {
        state.tools.quick_help = false;
        hud.host_notice = Some(message);
        return;
    }
    let Some(decision) = decision else { return };
    let outcome = if decision != Decision::Cancel {
        let Ok(component) = subject.single() else { return };
        if io.busy() {
            state.tools.notice = Some("Finish opening or saving the card before accepting changes".into());
            return;
        }
        bank.store_current(&component.blueprint);
        let bp = if session.had_forms || session.menu.rules.forms { bank.pack_for_save() } else { bank.female.clone() };
        if let Err(e) = bp.validate() {
            state.tools.notice = Some(e.to_string());
            return;
        }
        if draft {
            StudioOutcome::ExitDraft(Box::new(bp))
        } else if decision == Decision::Alternate && session.menu.rules.alternate_accept.is_some() {
            StudioOutcome::AcceptedAlternate(Box::new(bp))
        } else if decision == Decision::Transfer && session.menu.rules.transfer_accept.is_some() {
            StudioOutcome::AcceptedTransfer(Box::new(bp))
        } else {
            StudioOutcome::Accepted(Box::new(bp))
        }
    } else {
        StudioOutcome::Cancelled
    };
    for root in &roots {
        commands.entity(root).try_despawn();
    }
    session.result = Some(outcome);
    session.running = false;
    // A pending dialog or decoder must never open a card in the next session.
    *io = default();
    // No previous player's history, in-flight tool or document survives.
    bank.load_from_blueprint(session.starter.clone());
    *state = StudioState::initial(PathBuf::new());
    *history = default();
    *hud = default();
}

#[cfg(test)]
pub(super) mod tests;
