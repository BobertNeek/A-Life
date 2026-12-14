//! Player-owned slot catalog and parchment screens. World changes still use the
//! authoritative save/load transaction.
use super::*;
use bevy::ecs::relationship::RelatedSpawner;
use bevy::tasks::{block_on, poll_once, IoTaskPool, Task};
use bevy::ui::RelativeCursorPosition;
use std::time::{SystemTime, UNIX_EPOCH};

const SLOT_COUNT: usize = 6;
const TABS: [(&str, &str); 4] = [
    ("◈", "Graphics"),
    ("♪", "Audio"),
    ("↔", "Controls"),
    ("◎", "Access"),
];
const BUSES: [&str; 4] = ["Master", "Ambience", "Creatures", "Foley"];
const QUALITY: [ProductionFrontendProfileId; 3] = [
    ProductionFrontendProfileId::MinSpecComfort1080p,
    ProductionFrontendProfileId::Balanced1080p,
    ProductionFrontendProfileId::HighSpecScaleUp,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::production_voxel_renderer) enum Control {
    Tab(usize),
    Quality(usize),
    Volume(usize),
    Mute,
    Contrast,
    Captions,
    Motion,
    Seed,
    Shuffle,
    Fewer,
    More,
    Founder,
    Lifespan,
    Create,
    Load(usize),
    Delete(usize),
    Remove,
}

struct Slot {
    path: PathBuf,
    managed: bool,
    day: u64,
    residents: Vec<(alife_core::OrganismId, String)>,
    modified: SystemTime,
    plate: Option<image::DynamicImage>,
}

impl Slot {
    // Cards are sorted by save time. Their positions are not stable identifiers.
    fn name(&self) -> String {
        if self.managed {
            if let Some(number) = self
                .path
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("world-"))
            {
                return format!("World {number}");
            }
        }
        "Current".to_owned()
    }

    fn description(&self) -> String {
        format!(
            "{} · Day {} · {} living Hearthlings",
            self.name(),
            self.day,
            self.residents.len()
        )
    }
}

#[derive(Resource)]
pub(super) struct Shelf {
    root: Option<Entity>,
    screen: Screen,
    dirty: bool,
    tab: usize,
    slots: Vec<Slot>,
    scan: Option<Task<Vec<Slot>>>,
    cameo: Option<Handle<Image>>,
    operation: Option<Task<Result<Option<PathBuf>, String>>>,
    delete: Option<(PathBuf, String)>,
    seed: String,
    pub(super) edit_seed: bool,
    volume_dirty: bool,
    population: u16,
    founder: usize,
    #[cfg(feature = "gpu-runtime")]
    breeds: Vec<crate::founder_promotion::BreedChoice>,
    #[cfg(not(feature = "gpu-runtime"))]
    breeds: Vec<(String, PathBuf)>,
    ageless: bool,
    keys: MessageCursor<KeyboardInput>,
    last_error: Option<String>,
}

impl Default for Shelf {
    fn default() -> Self {
        Self {
            root: None,
            screen: Screen::Closed,
            dirty: true,
            tab: 0,
            slots: Vec::new(),
            scan: None,
            cameo: None,
            operation: None,
            delete: None,
            seed: random_seed(),
            edit_seed: false,
            volume_dirty: false,
            population: 3,
            founder: 0,
            breeds: Vec::new(),
            ageless: false,
            keys: MessageCursor::default(),
            last_error: None,
        }
    }
}

impl Shelf {
    pub(super) fn available(&self, action: Action) -> bool {
        match action {
            Action::Continue => !self.slots.is_empty(),
            _ => true,
        }
    }
}

#[cfg(debug_assertions)]
impl Shelf {
    pub(super) fn show_audio(&mut self) {
        self.tab = 1;
    }
}

fn stamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}

fn random_seed() -> String {
    // Canonical founder ordinals reserve the low four seed bits.
    (1 + stamp() % 999_999_999_999).to_string()
}

pub(super) fn directory(ux: &Fvr05ProductionUxStateResource) -> PathBuf {
    ux.ui_settings_path.with_file_name("world-slots")
}

#[cfg(feature = "gpu-runtime")]
pub(in crate::production_voxel_renderer) fn archive_path(
    ux: &Fvr05ProductionUxStateResource,
    path: &Path,
) -> PathBuf {
    let sibling = path.with_file_name(format!(
        ".{}.lineage",
        path.file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("sanctuary")
    ));
    if path.starts_with(directory(ux)) || sibling.is_dir() {
        sibling
    } else {
        crate::production_conversation_lineage_ui::default_lineage_root()
    }
}

fn slot_dir(root: &std::path::Path, index: usize) -> PathBuf {
    root.join(format!("world-{}", index + 1))
}

fn is_plain_directory(path: &std::path::Path) -> bool {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return false;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if metadata.file_attributes() & 0x400 != 0 {
            return false;
        }
    }
    metadata.is_dir() && !metadata.file_type().is_symlink()
}

fn catalog(root: &std::path::Path, current: &std::path::Path) -> Vec<Slot> {
    let mut slots = Vec::new();
    if is_plain_directory(root) {
        for index in 0..SLOT_COUNT {
            let folder = slot_dir(root, index);
            if is_plain_directory(&folder) {
                if let Some(slot) = card(folder.join("sanctuary.json"), true) {
                    slots.push(slot);
                }
            }
        }
    }
    if slots.len() < SLOT_COUNT && !slots.iter().any(|slot| slot.path == current) {
        if let Some(slot) = card(current.to_path_buf(), false) {
            slots.push(slot);
        }
    }
    slots.sort_by_key(|slot| std::cmp::Reverse(slot.modified));
    slots
}

fn card(path: PathBuf, managed: bool) -> Option<Slot> {
    let modified = fs::metadata(&path).ok()?.modified().ok()?;
    let save = alife_world::PortableSaveFile::from_json_file(&path).ok()?;
    let residents = save
        .world
        .organism_records
        .as_deref()
        .unwrap_or_default()
        .iter()
        .filter(|record| record.lifecycle().is_alive())
        .map(|record| {
            let label = save
                .world
                .objects
                .iter()
                .find(|object| object.id == record.world_entity_id())
                .map_or("Hearthling", |object| object.label.as_str());
            (record.organism_id(), label.to_string())
        })
        .collect();
    let day = save.world.island_climate.map_or(1, |climate| climate.day);
    let plate = path.parent().and_then(field_camera::latest_near_save);
    Some(Slot {
        path,
        managed,
        day,
        residents,
        modified,
        plate,
    })
}

fn request_scan(shelf: &mut Shelf, ux: &Fvr05ProductionUxStateResource) {
    let root = directory(ux);
    let current = PathBuf::from(&ux.settings.runtime_save_path);
    let source = ux.source_save_path.clone();
    shelf.scan =
        Some(IoTaskPool::get().spawn(async move {
            catalog(&root, if current.is_file() { &current } else { &source })
        }));
}

pub(super) fn prepare(world: &mut World) {
    let screen = world.resource::<MenuState>().screen;
    world.resource_scope(|world, mut shelf: Mut<Shelf>| {
        let entering = shelf.screen != screen;
        let current_error = world
            .resource::<Fvr05ProductionUxStateResource>()
            .last_error
            .clone();
        if current_error != shelf.last_error {
            shelf.last_error = current_error;
            if matches!(
                screen,
                Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete
            ) {
                shelf.dirty = true;
            }
        }
        if entering && matches!(screen, Screen::Worlds | Screen::Main | Screen::NewWorld) {
            request_scan(&mut shelf, world.resource());
        }
        #[cfg(feature = "gpu-runtime")]
        if entering && screen == Screen::NewWorld {
            let root = breeds_directory(world.resource());
            shelf.breeds = crate::founder_promotion::choices(&root);
            shelf.founder = shelf.founder.min(founder_choice_count(&shelf) - 1);
        }
        if let Some(slots) = shelf
            .scan
            .as_mut()
            .and_then(|task| block_on(poll_once(task)))
        {
            shelf.scan = None;
            shelf.slots = slots;
            shelf.dirty = true;
        }
        if !entering && !shelf.dirty {
            return;
        }
        shelf.screen = screen;
        shelf.dirty = false;
        if let Some(root) = shelf.root.take() {
            world.despawn(root);
        }
        let mut rows = Vec::new();
        if matches!(
            screen,
            Screen::Worlds | Screen::NewWorld | Screen::ConfirmDelete
        ) {
            let settings = world
                .resource::<Fvr05ProductionUxStateResource>()
                .settings
                .clone();
            let plates: Vec<_> = if matches!(screen, Screen::Worlds | Screen::NewWorld) {
                let mut images = world.resource_mut::<Assets<Image>>();
                if shelf.cameo.is_none() {
                    shelf.cameo = Some(
                        images.add(
                            Image::from_buffer(
                                include_bytes!("../../../../../assets/ui/kinship/cameo.png"),
                                bevy::image::ImageType::Extension("png"),
                                bevy::image::CompressedImageFormats::NONE,
                                true,
                                bevy::image::ImageSampler::linear(),
                                RenderAssetUsages::RENDER_WORLD,
                            )
                            .expect("embedded Hearthling cameo"),
                        ),
                    );
                }
                shelf
                    .slots
                    .iter()
                    .map(|slot| {
                        slot.plate.clone().map(|plate| {
                            images.add(Image::from_dynamic(
                                plate,
                                true,
                                RenderAssetUsages::RENDER_WORLD,
                            ))
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let title = match screen {
                Screen::Settings => "Settings",
                Screen::NewWorld => "New Sanctuary",
                Screen::ConfirmDelete => "Delete World",
                _ => "Worlds",
            };
            let wide = screen == Screen::Worlds || screen == Screen::Settings;
            let mut panel = panel_node();
            panel.width = Val::Px(if screen == Screen::NewWorld {
                874.
            } else if wide {
                710.
            } else {
                455.
            });
            panel.max_width = Val::Percent(94.);
            panel.padding = UiRect::all(Val::Px(21.));
            panel.row_gap = Val::Px(14.);
            let root = world
                .spawn((
                    MenuRoot(screen),
                    Node {
                        position_type: PositionType::Absolute,
                        width: Val::Percent(100.),
                        height: Val::Percent(100.),
                        align_items: AlignItems::Center,
                        justify_content: JustifyContent::Center,
                        ..default()
                    },
                    BackgroundColor(Color::srgba_u8(46, 35, 26, 95)),
                    GlobalZIndex(101),
                ))
                .with_children(|root| {
                    root.spawn((
                        MenuPanel(screen),
                        accessible(Role::Dialog, title),
                        panel,
                        BackgroundColor(paper::PAPER.with_alpha(1.)),
                        BorderColor::all(paper::WALNUT),
                    ))
                    .with_children(|panel| {
                        panel.spawn((
                            paper::text(title, 28.),
                            TextLayout::new_with_justify(Justify::Center),
                        ));
                        let mut controls = Controls {
                            screen,
                            rows: &mut rows,
                        };
                        match screen {
                            Screen::Settings => {
                                mount_settings(panel, &mut controls, &shelf, &settings)
                            }
                            Screen::NewWorld => {
                                panel
                                    .spawn((
                                        Node {
                                            column_gap: Val::Px(21.),
                                            align_items: AlignItems::Start,
                                            ..default()
                                        },
                                        group(),
                                    ))
                                    .with_children(|split| {
                                        split.spawn((column(54.), group())).with_children(
                                            |worlds| {
                                                worlds.spawn(paper::text("Worlds", 20.));
                                                mount_worlds(
                                                    worlds,
                                                    &mut controls,
                                                    &shelf,
                                                    &settings,
                                                    &plates,
                                                    true,
                                                );
                                            },
                                        );
                                        split.spawn((column(45.), group())).with_children(|new| {
                                            mount_new(new, &mut controls, &shelf);
                                        });
                                    });
                            }
                            Screen::Worlds => mount_worlds(
                                panel,
                                &mut controls,
                                &shelf,
                                &settings,
                                &plates,
                                false,
                            ),
                            Screen::ConfirmDelete => {
                                if let Some((_, description)) = &shelf.delete {
                                    panel.spawn(paper::text(description.clone(), 17.));
                                }
                                controls.button(
                                    panel,
                                    Action::Sanctuary(Control::Remove),
                                    "Delete",
                                    "Delete",
                                    false,
                                );
                            }
                            _ => {}
                        }
                        if let Some(error) = shelf
                            .last_error
                            .as_deref()
                            .filter(|msg| !msg.trim().is_empty())
                        {
                            panel
                                .spawn((
                                    Node {
                                        padding: UiRect::axes(Val::Px(10.), Val::Px(6.)),
                                        ..paper::border(1.5, 6.)
                                    },
                                    BackgroundColor(paper::CORAL.with_alpha(0.18)),
                                    BorderColor::all(paper::CORAL),
                                    paper::label(Role::Alert, error),
                                ))
                                .with_children(|banner| {
                                    banner.spawn(paper::text(error, 14.));
                                });
                        }
                        controls.button(panel, Action::Back, "Back", "Back", false);
                    });
                })
                .id();
            shelf.root = Some(root);
        }
        let mut menu = world.resource_mut::<MenuState>();
        if !rows.is_empty() {
            menu.selected = menu.selected.min(rows.len() - 1);
        }
        menu.sanctuary_rows = rows;
    });
}

struct Controls<'a> {
    screen: Screen,
    rows: &'a mut Vec<(Action, &'static str)>,
}
type ChildrenSpawner<'a> = RelatedSpawner<'a, ChildOf>;

fn row() -> Node {
    Node {
        align_items: AlignItems::Center,
        column_gap: Val::Px(10.),
        ..default()
    }
}

fn group() -> AccessibilityNode {
    AccessibilityNode(accesskit::Node::new(Role::Group))
}
fn column(width: f32) -> Node {
    Node {
        width: Val::Percent(width),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(9.),
        ..default()
    }
}

#[derive(Component)]
pub(super) struct SettingSelected(pub(super) bool);
#[derive(Component)]
struct SliderFill(usize);

impl Controls<'_> {
    fn button(
        &mut self,
        parent: &mut ChildrenSpawner<'_>,
        action: Action,
        label: &'static str,
        display: &str,
        selected: bool,
    ) {
        let index = self.rows.len();
        self.rows.push((action, label));
        let mut node = button_node();
        node.width = Val::Auto;
        node.min_width = Val::Px(58.);
        node.flex_shrink = 1.;
        node.flex_grow = 1.;
        node.height = Val::Px(36.);
        node.padding = UiRect::axes(Val::Px(10.), Val::Px(4.));
        parent
            .spawn((
                MenuButton {
                    screen: self.screen,
                    action,
                    index,
                },
                SettingSelected(selected),
                Interaction::None,
                FocusPolicy::Block,
                accessible(Role::Button, label),
                node,
                BackgroundColor(paper::WELL),
                BorderColor::all(paper::STONE),
            ))
            .with_children(|button| {
                button.spawn(paper::text(display, 15.));
            });
    }

    fn slider(&mut self, parent: &mut ChildrenSpawner<'_>, bus: usize, volume: f32) {
        let index = self.rows.len();
        let action = Action::Sanctuary(Control::Volume(bus));
        self.rows.push((action, BUSES[bus]));
        parent.spawn((row(), group())).with_children(|row| {
            row.spawn((
                paper::text(BUSES[bus], 16.),
                Node {
                    width: Val::Px(116.),
                    ..default()
                },
            ));
            let mut a11y = accessible(Role::Slider, BUSES[bus]);
            a11y.set_min_numeric_value(0.);
            a11y.set_max_numeric_value(100.);
            a11y.set_numeric_value(f64::from(volume) * 100.);
            a11y.set_numeric_value_step(5.);
            a11y.add_action(AccessibleAction::Increment);
            a11y.add_action(AccessibleAction::Decrement);
            row.spawn((
                MenuButton {
                    screen: self.screen,
                    action,
                    index,
                },
                SettingSelected(false),
                RelativeCursorPosition::default(),
                Interaction::None,
                FocusPolicy::Block,
                a11y,
                BackgroundColor(paper::WELL),
                BorderColor::all(paper::STONE),
                Node {
                    height: Val::Px(25.),
                    flex_grow: 1.,
                    align_items: AlignItems::Center,
                    padding: UiRect::horizontal(Val::Px(7.)),
                    border: UiRect::all(Val::Px(1.)),
                    border_radius: BorderRadius::all(Val::Px(8.)),
                    ..default()
                },
            ))
            .with_children(|track| {
                track.spawn((
                    SliderFill(bus),
                    Node {
                        height: Val::Px(5.),
                        width: Val::Percent(100. * volume),
                        border_radius: BorderRadius::all(Val::Px(5.)),
                        ..default()
                    },
                    BackgroundColor(paper::SAGE),
                ));
                track.spawn((
                    Node {
                        width: Val::Px(13.),
                        height: Val::Px(13.),
                        margin: UiRect::left(Val::Px(-6.)),
                        border_radius: BorderRadius::all(Val::Percent(50.)),
                        ..default()
                    },
                    BackgroundColor(paper::WALNUT),
                ));
            });
        });
    }
}

fn mount_settings(
    panel: &mut ChildrenSpawner<'_>,
    controls: &mut Controls,
    shelf: &Shelf,
    settings: &Fvr05ProductionUxSettings,
) {
    panel.spawn((row(), group())).with_children(|tabs| {
        for (index, (icon, label)) in TABS.iter().enumerate() {
            controls.button(
                tabs,
                Action::Sanctuary(Control::Tab(index)),
                label,
                &format!("{icon}  {label}"),
                shelf.tab == index,
            );
        }
    });
    match shelf.tab {
        0 => {
            panel.spawn(paper::text("Quality", 16.));
            panel.spawn((row(), group())).with_children(|quality| {
                for (index, label) in ["Low", "Med", "High"].into_iter().enumerate() {
                    controls.button(
                        quality,
                        Action::Sanctuary(Control::Quality(index)),
                        label,
                        label,
                        settings.preferred_profile_for_next_launch == QUALITY[index],
                    );
                }
            });
        }
        1 => {
            for (bus, volume) in settings.preferences.volumes.into_iter().enumerate() {
                controls.slider(panel, bus, volume);
            }
            controls.button(
                panel,
                Action::Sanctuary(Control::Mute),
                "Focus Mute",
                "Focus Mute",
                settings.preferences.mute_on_unfocus,
            );
        }
        2 => {
            controls.button(
                panel,
                Action::Focus,
                "Autopause",
                "Autopause",
                settings.pause_on_focus_loss,
            );
            panel.spawn((row(), group())).with_children(|keys| {
                for binding in ["Map [M]", "Talk [Enter]", "Follow [F]", "Menu [Esc]"] {
                    keys.spawn(paper::text(binding, 15.));
                }
            });
        }
        _ => {
            for (control, label, enabled) in [
                (
                    Control::Contrast,
                    "High Contrast",
                    settings.preferences.high_contrast,
                ),
                (Control::Captions, "Captions", settings.preferences.captions),
                (
                    Control::Motion,
                    "Reduced Motion",
                    settings.preferences.reduced_motion,
                ),
            ] {
                controls.button(panel, Action::Sanctuary(control), label, label, enabled);
            }
        }
    }
}

fn founder_choice_count(shelf: &Shelf) -> usize {
    shelf.breeds.len() + 2
}

fn founder_display_label(shelf: &Shelf) -> String {
    match shelf.founder {
        0 => "Built-in · N512".to_string(),
        1 => "Built-in · N2048".to_string(),
        index => {
            #[cfg(feature = "gpu-runtime")]
            {
                shelf.breeds.get(index - 2).map_or_else(
                    || "Built-in · N512".to_string(),
                    |breed| format!("Promoted {} · {}", breed.name, breed.badge),
                )
            }
            #[cfg(not(feature = "gpu-runtime"))]
            {
                shelf.breeds.get(index - 2).map_or_else(
                    || "Built-in · N512".to_string(),
                    |(name, _)| format!("Promoted {name}"),
                )
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn selected_founder(shelf: &Shelf) -> (crate::NewGameFounderSelection, alife_core::BrainScaleTier) {
    match shelf.founder {
        0 => (
            crate::NewGameFounderSelection::BuiltinNano512,
            alife_core::BrainScaleTier::Nano512,
        ),
        1 => (
            crate::NewGameFounderSelection::BuiltinStandard2048,
            alife_core::BrainScaleTier::Standard2048,
        ),
        index => shelf.breeds.get(index - 2).map_or(
            (
                crate::NewGameFounderSelection::BuiltinNano512,
                alife_core::BrainScaleTier::Nano512,
            ),
            |breed| {
                (
                    crate::NewGameFounderSelection::DurableLearnedFounder {
                        manifest_path: breed.path.clone(),
                    },
                    breed.tier,
                )
            },
        ),
    }
}

fn mount_new(panel: &mut ChildrenSpawner<'_>, controls: &mut Controls, shelf: &Shelf) {
    panel.spawn(paper::text("Seed", 15.));
    panel.spawn((row(), group())).with_children(|row| {
        controls.button(
            row,
            Action::Sanctuary(Control::Seed),
            "Seed",
            &shelf.seed,
            shelf.edit_seed,
        );
        controls.button(
            row,
            Action::Sanctuary(Control::Shuffle),
            "Randomize",
            "Roll",
            false,
        );
    });
    panel.spawn(paper::text("Founders", 15.));
    panel.spawn((row(), group())).with_children(|row| {
        controls.button(row, Action::Sanctuary(Control::Fewer), "Fewer", "−", false);
        row.spawn(paper::text(shelf.population.to_string(), 19.));
        controls.button(row, Action::Sanctuary(Control::More), "More", "+", false);
    });
    let founder = founder_display_label(shelf);
    panel.spawn(paper::text("Founder Line", 15.));
    controls.button(
        panel,
        Action::Sanctuary(Control::Founder),
        "Founder Line",
        &founder,
        shelf.founder != 0,
    );
    controls.button(
        panel,
        Action::Sanctuary(Control::Lifespan),
        "Lifespan",
        if shelf.ageless {
            "Ageless"
        } else {
            "Natural Lifespan"
        },
        shelf.ageless,
    );
    if shelf.operation.is_some() {
        panel.spawn(paper::text("Creating", 16.));
    } else {
        controls.button(
            panel,
            Action::Sanctuary(Control::Create),
            "Create",
            "Create",
            false,
        );
    }
}

fn mount_worlds(
    panel: &mut ChildrenSpawner<'_>,
    controls: &mut Controls,
    shelf: &Shelf,
    settings: &Fvr05ProductionUxSettings,
    plates: &[Option<Handle<Image>>],
    inline: bool,
) {
    panel
        .spawn((
            Node {
                flex_wrap: FlexWrap::Wrap,
                row_gap: Val::Px(10.),
                ..row()
            },
            group(),
        ))
        .with_children(|grid| {
            for (index, slot) in shelf.slots.iter().enumerate() {
                let mut card_label = group();
                card_label.set_label(slot.description());
                grid.spawn((
                    Node {
                        width: Val::Percent(if inline { 47. } else { 31.8 }),
                        padding: UiRect::all(Val::Px(7.)),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.),
                        border: UiRect::all(Val::Px(1.)),
                        border_radius: BorderRadius::all(Val::Px(8.)),
                        ..default()
                    },
                    BackgroundColor(paper::WELL),
                    card_label,
                    BorderColor::all(paper::STONE),
                ))
                .with_children(|card| {
                    if let Some(photo) = &plates[index] {
                        card.spawn((
                            ImageNode::new(photo.clone()),
                            Node {
                                width: Val::Percent(100.),
                                aspect_ratio: Some(16. / 9.),
                                ..default()
                            },
                        ));
                    }
                    card.spawn((row(), group())).with_children(|caption| {
                        caption.spawn(paper::text(
                            format!("{} · Day {}", slot.name(), slot.day),
                            14.,
                        ));
                        caption.spawn(paper::text(format!("{} Living", slot.residents.len()), 14.));
                    });
                    card.spawn((row(), group())).with_children(|cameos| {
                        for (id, name) in slot.residents.iter().take(6) {
                            let fill = CAMEOS[id.raw() as usize % CAMEOS.len()];
                            let image = shelf.cameo.as_ref().expect("slot cameo is loaded");
                            let mut label = accesskit::Node::new(Role::Image);
                            label.set_label(name.clone());
                            cameos
                                .spawn((
                                    Node {
                                        width: Val::Px(22.),
                                        height: Val::Px(22.),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        border_radius: BorderRadius::all(Val::Percent(50.)),
                                        ..default()
                                    },
                                    BackgroundColor(fill),
                                    AccessibilityNode(label),
                                ))
                                .with_child((
                                    ImageNode::new(image.clone()).with_color(paper::INK),
                                    Node {
                                        width: Val::Px(16.),
                                        height: Val::Px(16.),
                                        ..default()
                                    },
                                ));
                        }
                    });
                    card.spawn((row(), group())).with_children(|buttons| {
                        controls.button(
                            buttons,
                            Action::Sanctuary(Control::Load(index)),
                            "Load",
                            "Load",
                            false,
                        );
                        if slot.managed
                            && slot.path != std::path::Path::new(&settings.runtime_save_path)
                        {
                            controls.button(
                                buttons,
                                Action::Sanctuary(Control::Delete(index)),
                                "Delete",
                                "Delete",
                                false,
                            );
                        }
                    });
                });
            }
        });
    if shelf.slots.is_empty() {
        panel.spawn(paper::text(
            if shelf.scan.is_some() {
                "Opening"
            } else {
                "Empty Shelf"
            },
            16.,
        ));
    }
    if !inline {
        controls.button(panel, Action::NewWorld, "New", "New", false);
    }
}

const CAMEOS: [Color; 6] = [
    Color::srgb_u8(221, 182, 129),
    Color::srgb_u8(163, 182, 148),
    Color::srgb_u8(215, 158, 139),
    Color::srgb_u8(183, 169, 143),
    Color::srgb_u8(191, 175, 191),
    Color::srgb_u8(225, 193, 142),
];

fn update_seed(
    world: &mut World,
    shelf: &mut Shelf,
    before: Screen,
    focused: bool,
    shortcuts: MenuShortcuts,
) {
    let menu = world.resource::<MenuState>();
    let selected = menu.rows().get(menu.selected).map(|row| row.0);
    if shelf.edit_seed
        && (menu.screen != Screen::NewWorld
            || selected != Some(Action::Sanctuary(Control::Seed))
            || menu
                .pending
                .is_some_and(|action| action != Action::Sanctuary(Control::Seed)))
    {
        shelf.edit_seed = false;
        shelf.dirty = true;
    }
    let editing = focused
        && before == Screen::NewWorld
        && shelf.edit_seed
        && !menu.release_gate
        && !menu.busy()
        && menu.pending.is_none();
    let window = if editing {
        world
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .iter(world)
            .next()
    } else {
        None
    };
    // Drain blocked messages too so focus changes cannot replay old typing.
    if let Some(messages) = world.get_resource::<bevy::ecs::message::Messages<KeyboardInput>>() {
        for input in shelf.keys.read(messages) {
            if !editing
                || input.state != ButtonState::Pressed
                || window.is_some_and(|id| input.window != id)
            {
                continue;
            }
            let len = shelf.seed.len();
            if input.key_code == KeyCode::Backspace {
                shelf.seed.pop();
            } else if let Some(text) = &input.text {
                shelf
                    .seed
                    .extend(text.chars().filter(char::is_ascii_digit).take(20 - len));
            }
            shelf.dirty |= shelf.seed.len() != len;
        }
    }
    // Menu navigation already excludes buttons rebound to Confirm, Back, Map or Menu.
    if editing && shortcuts.gp_up != shortcuts.gp_down {
        let current = shelf.seed.parse::<u64>().unwrap_or(1);
        let next = if shortcuts.gp_up {
            current.saturating_add(1)
        } else {
            current.saturating_sub(1)
        };
        let next = next.to_string();
        if next != shelf.seed {
            shelf.seed = next;
            shelf.dirty = true;
        }
    }
}

pub(super) fn handle(
    world: &mut World,
    before: Screen,
    keyboard: &ButtonInput<KeyCode>,
    outcome: &mut InputOutcome,
    availability: LoadAvailability,
    focused: bool,
    shortcuts: MenuShortcuts,
) {
    world.resource_scope(|world, mut shelf: Mut<Shelf>| {
        let screen = world.resource::<MenuState>().screen;
        let ready = !world.resource::<MenuState>().release_gate;
        update_seed(world, &mut shelf, before, focused, shortcuts);
        if screen != Screen::ConfirmDelete {
            shelf.delete = None;
        }

        let finished = shelf
            .operation
            .as_mut()
            .and_then(|task| block_on(poll_once(task)));
        if let Some(result) = finished {
            shelf.operation = None;
            world.resource_mut::<MenuState>().sanctuary_busy = false;
            shelf.dirty = true;
            request_scan(&mut shelf, world.resource());
            match result {
                Ok(Some(path)) if screen == Screen::NewWorld => {
                    select_load(world, path, outcome, availability)
                }
                Ok(_) => {}
                Err(error) => {
                    world
                        .resource_mut::<Fvr05ProductionUxStateResource>()
                        .last_error = Some(error)
                }
            }
        }
        let pending = world.resource::<MenuState>().pending;
        if matches!(pending, Some(Action::Continue | Action::Sanctuary(_))) {
            world.resource_mut::<MenuState>().pending = None;
        }
        if pending == Some(Action::Continue) {
            if let Some(slot) = shelf.slots.first() {
                select_load(world, slot.path.clone(), outcome, availability);
            }
        }
        if let Some(Action::Sanctuary(control)) = pending {
            shelf.dirty |= !matches!(control, Control::Volume(_));
            match control {
                Control::Tab(tab) => shelf.tab = tab,
                Control::Load(index) => {
                    if let Some(slot) = shelf.slots.get(index) {
                        select_load(world, slot.path.clone(), outcome, availability);
                    }
                }
                Control::Delete(index) => {
                    if let Some(slot) = shelf.slots.get(index).filter(|slot| slot.managed) {
                        shelf.delete = Some((slot.path.clone(), slot.description()));
                        world.resource_mut::<MenuState>().confirm_delete();
                    }
                }
                Control::Remove => {
                    if screen == Screen::ConfirmDelete {
                        if let Some((path, _)) = shelf.delete.take() {
                            remove(world, &mut shelf, path);
                        }
                        world.resource_mut::<MenuState>().finish_delete();
                    }
                }
                Control::Seed => shelf.edit_seed = !shelf.edit_seed,
                Control::Shuffle => shelf.seed = random_seed(),
                Control::Fewer => shelf.population = (shelf.population - 1).max(1),
                Control::More => shelf.population = (shelf.population + 1).min(6),
                Control::Founder => {
                    shelf.founder = (shelf.founder + 1) % founder_choice_count(&shelf);
                }
                Control::Lifespan => shelf.ageless = !shelf.ageless,
                Control::Create if availability == LoadAvailability::Ready => {
                    create(world, &mut shelf)
                }
                Control::Create => {
                    outcome.load_error = availability.error();
                    shelf.dirty = true;
                }
                Control::Volume(_) => {}
                preference => change_preference(world, preference),
            }
        }
        if screen == Screen::Settings && pending == Some(Action::Focus) {
            shelf.dirty = true;
        }
        if screen == Screen::Settings && shelf.tab == 1 && ready {
            update_volumes(world, &mut shelf, keyboard);
        } else if shelf.volume_dirty {
            world
                .resource_mut::<Fvr05ProductionUxStateResource>()
                .persist_ui_settings();
            shelf.volume_dirty = false;
        }
        world.resource_mut::<MenuState>().sanctuary_busy = shelf.operation.is_some();
    });
    prepare(world);
}

fn change_preference(world: &mut World, control: Control) {
    let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
    let prefs = &mut ux.settings.preferences;
    match control {
        Control::Mute => prefs.mute_on_unfocus = !prefs.mute_on_unfocus,
        Control::Contrast => prefs.high_contrast = !prefs.high_contrast,
        Control::Captions => prefs.captions = !prefs.captions,
        Control::Motion => prefs.reduced_motion = !prefs.reduced_motion,
        Control::Quality(index) => ux.settings.preferred_profile_for_next_launch = QUALITY[index],
        _ => return,
    }
    ux.persist_ui_settings();
}

fn update_volumes(world: &mut World, shelf: &mut Shelf, keyboard: &ButtonInput<KeyCode>) {
    let menu = world.resource::<MenuState>();
    let focused = menu.rows().get(menu.selected).map(|row| row.0);
    let assistive = menu.accessible_volume;
    let drag = world
        .resource::<ButtonInput<MouseButton>>()
        .pressed(MouseButton::Left)
        .then(|| {
            world
                .query::<(&MenuButton, &Interaction, &RelativeCursorPosition)>()
                .iter(world)
                .find_map(|(button, interaction, cursor)| {
                    let Action::Sanctuary(Control::Volume(bus)) = button.action else {
                        return None;
                    };
                    (*interaction == Interaction::Pressed)
                        .then_some((bus, (cursor.normalized?.x + 0.5).clamp(0., 1.)))
                })
        })
        .flatten();
    let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
    let volume = if let Some(drag) = drag {
        Some(drag)
    } else if let Some((bus, step)) = assistive {
        Some((
            bus,
            (ux.settings.preferences.volumes[bus] + step).clamp(0., 1.),
        ))
    } else if let Some(Action::Sanctuary(Control::Volume(bus))) = focused {
        let step = f32::from(u8::from(keyboard.just_pressed(KeyCode::ArrowRight)))
            - f32::from(u8::from(keyboard.just_pressed(KeyCode::ArrowLeft)));
        (step != 0.).then_some((
            bus,
            (ux.settings.preferences.volumes[bus] + step * 0.05).clamp(0., 1.),
        ))
    } else {
        None
    };
    if let Some((bus, value)) = volume {
        if (value - ux.settings.preferences.volumes[bus]).abs() >= 0.004 {
            ux.settings.preferences.volumes[bus] = value;
            shelf.volume_dirty = true;
            for (fill, mut node) in world.query::<(&SliderFill, &mut Node)>().iter_mut(world) {
                if fill.0 == bus {
                    node.width = Val::Percent(value * 100.);
                }
            }
            for (button, mut a11y) in world
                .query::<(&MenuButton, &mut AccessibilityNode)>()
                .iter_mut(world)
            {
                if button.action == Action::Sanctuary(Control::Volume(bus)) {
                    a11y.set_numeric_value(f64::from(value) * 100.);
                }
            }
        }
    }
    if drag.is_none() && shelf.volume_dirty {
        world
            .resource_mut::<Fvr05ProductionUxStateResource>()
            .persist_ui_settings();
        shelf.volume_dirty = false;
    }
}

fn select_load(
    world: &mut World,
    path: PathBuf,
    outcome: &mut InputOutcome,
    availability: LoadAvailability,
) {
    let mut state = world.resource_mut::<MenuState>();
    if state.request_load(true, availability) {
        state.slot_to_load = Some(path);
        outcome.opening = true;
    } else {
        outcome.load_error = availability.error();
    }
}

fn remove(world: &mut World, shelf: &mut Shelf, path: PathBuf) {
    if shelf.operation.is_some() {
        return;
    }
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    if path == Path::new(&ux.settings.runtime_save_path) {
        return;
    }
    let root = directory(ux);
    let Some(folder) = path.parent().map(Path::to_path_buf) else {
        return;
    };
    shelf.operation = Some(IoTaskPool::get().spawn(async move {
        if !is_plain_directory(&root)
            || !is_plain_directory(&folder)
            || !(0..SLOT_COUNT).any(|index| slot_dir(&root, index) == folder)
        {
            return Err("World slot changed".into());
        }
        let retired = root.join(format!("retired-{}", stamp()));
        fs::rename(folder, retired).map_err(|error| error.to_string())?;
        Ok(None)
    }));
}

#[cfg(feature = "gpu-runtime")]
fn create(world: &mut World, shelf: &mut Shelf) {
    if shelf.operation.is_some() {
        return;
    }
    let Ok(seed) = shelf.seed.parse::<u64>() else {
        world
            .resource_mut::<Fvr05ProductionUxStateResource>()
            .last_error = Some("Invalid seed".into());
        return;
    };
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let root = directory(ux);
    let asset_root = ux.asset_root.clone();
    let assets_path = PathBuf::from(&ux.settings.asset_manifest_path);
    let population = shelf.population;
    let disable_age_death = shelf.ageless;
    let (founder, tier) = selected_founder(shelf);
    shelf.operation = Some(IoTaskPool::get().spawn(async move {
        let assets = alife_world::AssetManifest::from_json_file(&assets_path)
            .map_err(|error| error.to_string())?;
        fs::create_dir_all(&root).map_err(|error| error.to_string())?;
        if !is_plain_directory(&root) {
            return Err("World shelf is unavailable".into());
        }
        let folder = (0..SLOT_COUNT)
            .find_map(|index| {
                let folder = slot_dir(&root, index);
                fs::create_dir(&folder).ok().map(|()| folder)
            })
            .ok_or_else(|| "World shelf is full".to_string())?;
        let save_path = folder.join("sanctuary.json");
        let request = crate::CanonicalNewGameLaunchRequest {
            world_seed: seed,
            population,
            disable_age_death,
            save_path: save_path.clone(),
            asset_root,
            config: crate::new_game_lifecycle::gpu_new_game_config_for_tier(seed, tier),
            assets,
        };
        match crate::create_canonical_new_game_runtime_with_founder(request, founder) {
            Ok(_) => Ok(Some(save_path)),
            Err(error) => {
                let _ = fs::remove_dir(folder);
                Err(error.to_string())
            }
        }
    }));
}

#[cfg(not(feature = "gpu-runtime"))]
fn create(_: &mut World, _: &mut Shelf) {}

#[cfg(feature = "gpu-runtime")]
fn breeds_directory(ux: &Fvr05ProductionUxStateResource) -> PathBuf {
    ux.ui_settings_path.with_file_name("founder-breeds")
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn breed_eligible(
    runtime: &crate::GpuLiveBrainRuntime,
    stable: u64,
) -> Option<alife_core::OrganismId> {
    let world = runtime.world();
    let record = world
        .organism_registry()
        .iter()
        .find(|record| record.world_entity_id().raw() == stable)?;
    let id = record.organism_id();
    (crate::founder_promotion::adult(record)
        && crate::founder_promotion::supported_capacity_class_id(
            record.genome().foundation.brain_class_id,
        )
        && (record.lifecycle().is_alive()
            || runtime
                .archive_retirement_receipt(id)
                .is_some_and(|receipt| receipt.learned_checkpoint_digest.is_some())))
    .then_some(id)
}

#[cfg(feature = "gpu-runtime")]
pub(crate) fn promote_breed(
    world: &mut World,
    stable: u64,
    name: &str,
    archived: Option<(alife_core::OrganismId, alife_core::Blake3Digest)>,
) -> Result<(), String> {
    let ux = world.resource::<Fvr05ProductionUxStateResource>();
    let root = breeds_directory(ux);
    let name = name.to_owned();
    crate::bevy_shell::run_authoritative_command(world, move |runtime| {
        let invalid = |message: &str| GameAppShellError::InvalidProductionFrontend {
            message: message.into(),
        };
        let (id, source) = if let Some((id, digest)) = archived {
            (id, Some(digest))
        } else {
            (
                breed_eligible(runtime, stable)
                    .ok_or_else(|| invalid("Individual is ineligible"))?,
                None,
            )
        };
        let token = stamp();
        fs::create_dir_all(&root)?;
        if !is_plain_directory(&root) {
            return Err(invalid("Breed catalog is unavailable"));
        }
        let pending = root.join(format!(".pending-{token}"));
        fs::create_dir(&pending)?;
        crate::founder_promotion::promote(runtime, id, &name, &pending, source)?;
        fs::rename(pending, root.join(format!("breed-{token}")))?;
        Ok(())
    })
    .map_err(|error| error.to_string())
}

#[cfg(test)]
mod seed_tests {
    use super::*;
    use bevy::ecs::message::Messages;
    use bevy::input::keyboard::Key;

    fn editor() -> (World, Shelf) {
        let mut world = World::new();
        world.insert_resource(MenuState {
            screen: Screen::NewWorld,
            sanctuary_rows: vec![
                (Action::Sanctuary(Control::Seed), "Seed"),
                (Action::Sanctuary(Control::Shuffle), "Randomize"),
            ],
            ..default()
        });
        world.init_resource::<Messages<KeyboardInput>>();
        let shelf = Shelf {
            seed: "123".into(),
            edit_seed: true,
            ..default()
        };
        (world, shelf)
    }

    #[test]
    fn seed_rejects_unfocused_and_foreign_keys_without_replaying_them() {
        let (mut world, mut shelf) = editor();
        let primary = world.spawn(PrimaryWindow).id();
        let digit = |window| KeyboardInput {
            key_code: KeyCode::Digit7,
            logical_key: Key::Character("7".into()),
            state: ButtonState::Pressed,
            text: Some("7".into()),
            repeat: false,
            window,
        };
        let up = MenuShortcuts {
            gp_up: true,
            ..default()
        };
        world.write_message(digit(primary));
        update_seed(&mut world, &mut shelf, Screen::NewWorld, false, up);
        world.write_message(digit(Entity::PLACEHOLDER));
        update_seed(&mut world, &mut shelf, Screen::NewWorld, true, default());
        assert_eq!(shelf.seed, "123");
        world.write_message(digit(primary));
        update_seed(&mut world, &mut shelf, Screen::NewWorld, true, default());
        assert_eq!(shelf.seed, "1237");
    }

    #[test]
    fn seed_dpad_keeps_large_values_and_tab_returns_to_navigation() {
        let (mut world, mut shelf) = editor();
        let mut shortcuts = MenuShortcuts {
            editing_seed: true,
            gp_up: true,
            ..default()
        };
        shelf.seed = (u64::MAX - 1).to_string();
        for _ in 0..2 {
            update_seed(&mut world, &mut shelf, Screen::NewWorld, true, shortcuts);
            assert_eq!(shelf.seed, u64::MAX.to_string());
        }
        shortcuts.gp_up = false;
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::Tab);
        world.resource_mut::<MenuState>().input_with_shortcuts(
            &keys,
            false,
            false,
            false,
            None,
            false,
            &[],
            false,
            false,
            LoadAvailability::Ready,
            shortcuts,
        );
        update_seed(&mut world, &mut shelf, Screen::NewWorld, true, shortcuts);
        assert_eq!(world.resource::<MenuState>().selected, 1);
        assert!(!shelf.edit_seed);
    }
}

#[cfg(test)]
mod delete_tests {
    use super::*;

    #[test]
    fn delete_rejects_held_clicks_and_escape_returns_to_invoking_page() {
        let remove = Action::Sanctuary(Control::Remove);
        let click = [(Screen::ConfirmDelete, remove)];
        for origin in [Screen::NewWorld, Screen::Worlds] {
            let mut menu = MenuState {
                screen: origin,
                pointer_confirm_armed: true,
                sanctuary_rows: vec![(remove, "Delete"), (Action::Back, "Back")],
                ..default()
            };
            menu.confirm_delete();
            assert_eq!(menu.rows()[menu.selected].0, Action::Back);
            let frame = |menu: &mut MenuState, down: bool, escape: bool| {
                let mut keys = ButtonInput::default();
                if escape {
                    keys.press(KeyCode::Escape);
                }
                menu.input(
                    &keys,
                    down,
                    down,
                    false,
                    None,
                    true,
                    if down { &click } else { &[] },
                    false,
                    false,
                    LoadAvailability::Ready,
                );
            };
            frame(&mut menu, true, false);
            frame(&mut menu, false, false);
            frame(&mut menu, true, false);
            assert!(menu.pending.is_none());
            frame(&mut menu, false, false);
            frame(&mut menu, true, true);
            assert!(menu.pending.is_none());
            assert_eq!(menu.screen, origin);

            menu.confirm_delete();
            frame(&mut menu, false, false);
            frame(&mut menu, false, false);
            frame(&mut menu, true, false);
            assert_eq!(menu.pending, Some(remove));
        }
    }

    #[test]
    fn world_card_identity_comes_from_the_slot_not_the_sorted_index() {
        let slot = Slot {
            path: slot_dir(Path::new("saves"), 4).join("sanctuary.json"),
            managed: true,
            day: 12,
            residents: Vec::new(),
            modified: UNIX_EPOCH,
            plate: None,
        };
        assert_eq!(slot.name(), "World 5");
    }
}

#[cfg(all(test, feature = "gpu-runtime"))]
mod founder_selector_tests {
    use super::*;
    use crate::founder_promotion::BreedChoice;
    use alife_core::BrainScaleTier;

    #[test]
    fn founder_selector_exposes_builtin_n512_builtin_n2048_and_promoted_tier_badges() {
        let mut shelf = Shelf::default();
        shelf.breeds = vec![
            BreedChoice {
                name: "Cinder Line".into(),
                path: PathBuf::from("breed-cinder/breed.json"),
                tier: BrainScaleTier::Standard2048,
                badge: "N2048",
            },
            BreedChoice {
                name: "Meadow Line".into(),
                path: PathBuf::from("breed-meadow/breed.json"),
                tier: BrainScaleTier::Nano512,
                badge: "N512",
            },
        ];
        assert_eq!(founder_choice_count(&shelf), 4);

        shelf.founder = 0;
        assert_eq!(founder_display_label(&shelf), "Built-in · N512");
        assert_eq!(
            selected_founder(&shelf),
            (
                crate::NewGameFounderSelection::BuiltinNano512,
                BrainScaleTier::Nano512,
            )
        );

        shelf.founder = 1;
        assert_eq!(founder_display_label(&shelf), "Built-in · N2048");
        assert_eq!(
            selected_founder(&shelf),
            (
                crate::NewGameFounderSelection::BuiltinStandard2048,
                BrainScaleTier::Standard2048,
            )
        );

        shelf.founder = 2;
        assert_eq!(
            founder_display_label(&shelf),
            "Promoted Cinder Line · N2048"
        );
        assert_eq!(
            selected_founder(&shelf),
            (
                crate::NewGameFounderSelection::DurableLearnedFounder {
                    manifest_path: PathBuf::from("breed-cinder/breed.json"),
                },
                BrainScaleTier::Standard2048,
            )
        );

        shelf.founder = 3;
        assert_eq!(founder_display_label(&shelf), "Promoted Meadow Line · N512");
        assert_eq!(
            selected_founder(&shelf),
            (
                crate::NewGameFounderSelection::DurableLearnedFounder {
                    manifest_path: PathBuf::from("breed-meadow/breed.json"),
                },
                BrainScaleTier::Nano512,
            )
        );
    }
}
