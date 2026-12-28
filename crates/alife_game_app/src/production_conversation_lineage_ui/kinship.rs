//! Compact family album. Genome links are evidence, not a license
//! to invent the individual behind an ambiguous or absent genome.
use super::*;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use crate::production_voxel_renderer::{
    menu, parchment as paper, sanctuary_ink as ink, spatial_audio,
    status_hud::{Control as HudControl, HudInput},
    ProductionVoxelPresentationSet,
};
use accesskit::{Action as A11yAction, Role};
use bevy::{
    a11y::{AccessibilityNode, ActionRequest},
    ecs::message::MessageCursor,
    input::{keyboard::KeyboardInput, ButtonState},
    input_focus::InputFocus,
    prelude::*,
    ui::{FocusPolicy, RelativeCursorPosition},
    window::PrimaryWindow,
};

mod art;
mod pedigree;
mod view;
use art::{a11y, button, image, signs, Signs};
use pedigree::{Album, ColonyChronicle, Member, Relative, TraitBand, PAGE};
use view::draw;
type ArchivedSelection = (OrganismId, Blake3Digest);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AlbumTab {
    #[default]
    Tree,
    Chronicle,
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum Control {
    Open,
    Close,
    Tab(AlbumTab),
    Back,
    Visit(u64),
    Earlier,
    Later,
    Promote,
    BreedName,
    KeepBreed,
    CancelBreed,
}

#[derive(Resource, Default)]
struct State {
    album: Option<Album>,
    chronicle: ColonyChronicle,
    tab: AlbumTab,
    root: Option<Entity>,
    dirty: bool,
    compact: bool,
    reader: MessageCursor<ActionRequest>,
    held: bool,
    controls: Vec<Entity>,
    promotion_name: Option<String>,
    promotion_status: Option<String>,
    edit_focus: Option<Control>,
    name_reader: MessageCursor<KeyboardInput>,
    archived: std::collections::BTreeMap<u64, ArchivedSelection>,
    #[cfg(debug_assertions)]
    review_scene: bool,
}

pub(super) fn install(app: &mut App) {
    app.init_resource::<State>();
    #[cfg(debug_assertions)]
    if std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some()
        && std::env::var("ALIFE_GRAPHICS_CAPTURE_MENU").as_deref() == Ok("kinship")
    {
        app.world_mut().resource_mut::<State>().review_scene = true;
    }
    app.add_systems(
        Update,
        input
            .after(crate::production_voxel_renderer::status_hud::collect_input)
            .before(care_dock::collect_input)
            .in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(Update, (draw, focus_appearance).chain().in_set(ProductionVoxelPresentationSet::RootReaders));
}

fn input(world: &mut World) {
    #[cfg(debug_assertions)]
    if world.resource::<State>().review_scene {
        if world.resource::<State>().album.is_none() {
            let adult = world.get_non_send::<ProductionGpuBrainRuntimeResource>().and_then(|rt| {
                rt.runtime
                    .world()
                    .organism_registry()
                    .iter()
                    .find(|r| crate::founder_promotion::adult(r))
                    .map(|r| r.world_entity_id().raw())
            });
            if adult.is_some() {
                open_album(world, adult);
            }
        }
        return;
    }

    let primary = world
        .query_filtered::<(Entity, &Window), With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map(|(id, w)| (id, w.focused));
    if primary.is_some_and(|(_, focused)| !focused) {
        world.resource_scope(|world, mut s: Mut<State>| {
            if let Some(m) = world.get_resource::<Messages<KeyboardInput>>() {
                s.name_reader.clear(m);
            }
            if let Some(m) = world.get_resource::<Messages<ActionRequest>>() {
                s.reader.clear(m);
            }
        });
        return;
    }
    let family = world.get_resource::<HudInput>().is_some_and(|i| i.action == Some(HudControl::Family));
    let (was_open, naming) = {
        let s = world.resource::<State>();
        (s.album.is_some(), s.promotion_name.is_some())
    };
    let editing_name = naming
        && world.get_resource::<InputFocus>().and_then(|f| f.get()).and_then(|e| world.get::<Control>(e))
            == Some(&Control::BreedName);
    let keys = world.resource::<ButtonInput<KeyCode>>();
    let (enter, space) = (
        keys.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]),
        !editing_name && keys.just_pressed(KeyCode::Space),
    );
    let mut activate = false;
    world.resource_scope(|world, mut state: Mut<State>| {
        let Some(input) = world.get_resource::<Messages<KeyboardInput>>() else { return };
        let mut next = if editing_name { state.promotion_name.clone().unwrap_or_default() } else { String::new() };
        for key in state.name_reader.read(input) {
            if key.state != ButtonState::Pressed || primary.is_some_and(|(id, _)| id != key.window) {
                continue;
            }
            activate |= !key.repeat
                && match key.key_code {
                    KeyCode::Enter | KeyCode::NumpadEnter => enter,
                    KeyCode::Space => space,
                    _ => false,
                };
            if !editing_name {
                continue;
            }
            if key.key_code == KeyCode::Backspace {
                next.pop();
            }
            if let Some(text) = &key.text {
                let rem = 26usize.saturating_sub(next.chars().count());
                next.extend(text.chars().filter(|c| !c.is_control()).take(rem));
            }
        }
        if editing_name && state.promotion_name.as_ref() != Some(&next) {
            state.promotion_name = Some(next);
            state.edit_focus = Some(Control::BreedName);
            state.dirty = true;
        }
    });

    let keys = world.resource::<ButtonInput<KeyCode>>();
    let (tab, rev, up, down) = (
        keys.just_pressed(KeyCode::Tab),
        keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight),
        keys.just_pressed(KeyCode::ArrowUp),
        keys.just_pressed(KeyCode::ArrowDown),
    );
    let mut key = if keys.just_pressed(KeyCode::Escape) {
        Some(if naming { Control::CancelBreed } else { Control::Close })
    } else if !naming
        && (family
            || !crate::production_voxel_renderer::system_chord(keys)
                && settings_runtime::is_action_just_pressed(
                    world.get_resource::<PlayerSettingsState>(),
                    keys,
                    GameAction::OpenFamily,
                ))
    {
        Some(Control::Open)
    } else if !naming && keys.just_pressed(KeyCode::Backspace) {
        Some(Control::Back)
    } else if !naming && keys.just_pressed(KeyCode::ArrowLeft) {
        Some(Control::Earlier)
    } else if !naming && keys.just_pressed(KeyCode::ArrowRight) {
        Some(Control::Later)
    } else {
        None
    };
    let any_key = keys.get_pressed().next().is_some();
    if was_open {
        let state = world.resource::<State>();
        let focused = world.get_resource::<InputFocus>().and_then(|f| f.get());
        if tab && !state.controls.is_empty() {
            let n = state.controls.len();
            let next = state.controls[(state.controls.iter().position(|&e| Some(e) == focused).unwrap_or(0)
                + if rev { n - 1 } else { 1 })
                % n];
            if let Some(mut f) = world.get_resource_mut::<InputFocus>() {
                f.set(next, bevy::input_focus::FocusCause::Navigated);
            }
        } else if activate && key.is_none() {
            key = focused.and_then(|e| world.get::<Control>(e)).copied().filter(|c| *c != Control::Open);
        } else if !naming && (up || down) && key.is_none() {
            let a = world.resource::<State>().album.as_ref().unwrap();
            let me = &a.members[&a.focus];
            key = (if up {
                me.parents.iter().find_map(|&g| match a.parent(me, g) {
                    Relative::Individual(id) => Some(id),
                    _ => None,
                })
            } else {
                a.children().get(a.page * PAGE).copied()
            })
            .map(Control::Visit);
        }
    }

    let mouse = world.resource::<ButtonInput<MouseButton>>();
    let (pressed, any_down) = (mouse.just_pressed(MouseButton::Left), any_key || mouse.pressed(MouseButton::Left));
    let pointer = pressed
        .then(|| {
            world
                .query::<(&Control, &UiPointer)>()
                .iter(world)
                .find_map(|(c, i)| (*i == UiPointer::Pressed && (was_open != (*c == Control::Open))).then_some(*c))
        })
        .flatten();
    let requested = world.resource_scope(|w, mut s: Mut<State>| {
        let mut choice = None;
        if let Some(msgs) = w.get_resource::<Messages<ActionRequest>>() {
            for req in s.reader.read(msgs).filter(|r| r.0.action == A11yAction::Click) {
                if let Some(&c) = Entity::try_from_bits(req.0.target_node.0).and_then(|id| w.get::<Control>(id)) {
                    if was_open != (c == Control::Open) && choice != Some(Control::CancelBreed) {
                        choice = Some(c);
                    }
                }
            }
        }
        choice
    });
    let blocked = world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        || world.get_resource::<Fvr05ProductionUxStateResource>().is_some_and(|u| u.debug_mode);
    if world.resource::<State>().held {
        if !any_down {
            world.resource_mut::<State>().held = false;
            world.resource_mut::<ProductionConversationLineageUiState>().family_capture = false;
        }
        return;
    }
    let action = if naming && [key, pointer, requested].contains(&Some(Control::CancelBreed)) {
        Some(Control::CancelBreed)
    } else {
        key.or(pointer).or(requested)
    };

    if was_open && (blocked || matches!(action, Some(Control::Close | Control::Open))) {
        let mut s = world.resource_mut::<State>();
        s.album = None;
        s.tab = AlbumTab::Tree;
        s.promotion_name = None;
        s.promotion_status = None;
        s.archived.clear();
        s.dirty = true;
        s.held = any_down;
        let mut ui = world.resource_mut::<ProductionConversationLineageUiState>();
        ui.family_open = false;
        ui.family_capture = any_down;
    } else if was_open {
        match action {
            Some(Control::Tab(tab)) if !naming => {
                let mut s = world.resource_mut::<State>();
                if s.tab != tab {
                    s.tab = tab;
                    s.dirty = true;

                    rustle(world);
                }
            }
            Some(Control::Promote) => {
                let mut s = world.resource_mut::<State>();
                let focus = s.album.as_ref().unwrap().focus;
                s.promotion_name = Some(s.album.as_ref().unwrap().members[&focus].name.chars().take(26).collect());
                s.promotion_status = None;
                s.edit_focus = Some(Control::BreedName);
                s.dirty = true;
            }
            Some(Control::BreedName) => {
                if let Some(e) = world
                    .query::<(Entity, &Control)>()
                    .iter(world)
                    .find_map(|(e, &c)| (c == Control::BreedName).then_some(e))
                {
                    if let Some(mut f) = world.get_resource_mut::<InputFocus>() {
                        f.set(e, bevy::input_focus::FocusCause::Navigated);
                    }
                }
            }
            Some(Control::KeepBreed) if naming => {
                let (name, stable, archived) = {
                    let s = world.resource::<State>();
                    let st = s.album.as_ref().unwrap().focus;
                    (s.promotion_name.clone().unwrap(), st, s.archived.get(&st).copied())
                };
                let res = menu::promote_breed(world, stable, &name, archived);
                let mut s = world.resource_mut::<State>();
                s.promotion_status = Some(match res {
                    Ok(()) => {
                        s.promotion_name = None;
                        "Promoted".into()
                    }
                    Err(reason) => reason,
                });
                s.dirty = true;
            }
            Some(Control::CancelBreed) => {
                let mut s = world.resource_mut::<State>();
                s.promotion_name = None;
                s.promotion_status = None;
                s.dirty = true;
            }
            Some(a) if !naming => {
                let mut s = world.resource_mut::<State>();
                if s.album.as_mut().unwrap().activate(a) {
                    s.promotion_status = None;
                    s.dirty = true;

                    rustle(world);
                }
            }
            _ => {}
        }
    } else if !blocked
        && !crate::production_voxel_renderer::station_or_shaper_open(world)
        && action == Some(Control::Open)
        && !world.resource::<ProductionConversationLineageUiState>().blocks_world_shortcuts()
    {
        let selected = world
            .get_resource::<Fvr03ProductionVoxelSelectionResource>()
            .and_then(|s| s.selected)
            .and_then(|s| s.stable_id)
            .map(WorldEntityId::raw);
        if selected.is_some() || key == Some(Control::Open) {
            open_album(world, selected);
        }
    }
}

fn open_album(world: &mut World, selected: Option<u64>) -> bool {
    let snapshot = world.get_non_send::<ProductionGpuBrainRuntimeResource>().and_then(|r| {
        let mut members = Album::living_members(&r.runtime);
        let mut archived = std::collections::BTreeMap::new();
        if r.runtime.world().island_dressing_state().is_some() {
            Album::add_memorials(&r.runtime, &mut members, &mut archived);
        } else {
            let mut key = u64::MAX;
            for m in crate::founder_promotion::archived(&r.runtime) {
                while members.iter().any(|live| live.id == key) {
                    key -= 1;
                }
                archived.insert(key, (m.organism, m.digest));
                members.push(Member {
                    id: key,
                    genome: m.genome.id.raw(),
                    parents: m.genome.parent_genome_ids.iter().map(|id| id.raw()).collect(),
                    founder: !m.genome.provenance.ordinary_birth,
                    born: m.born.raw(),
                    alive: false,
                    name: format!("Archived {}", m.organism.raw()),
                    brain_tier: crate::production_voxel_renderer::ui_kit::tier_badge(
                        m.genome.foundation.brain_class_id,
                    ),
                    promotion: pedigree::PromotionEligibility::Eligible,
                });
                key -= 1;
            }
        }
        Album::new(members, selected).map(|album| {
            let c = ColonyChronicle::from_runtime(&r.runtime, &album);
            (album, c, archived)
        })
    });
    if let Some((album, chronicle, archived)) = snapshot {
        let mut s = world.resource_mut::<State>();
        s.album = Some(album);
        s.chronicle = chronicle;
        s.tab = AlbumTab::Tree;
        s.archived = archived;
        s.dirty = true;
        world.resource_mut::<ProductionConversationLineageUiState>().family_open = true;
        rustle(world);
        true
    } else {
        false
    }
}

fn rustle(world: &mut World) {
    if world.contains_resource::<Messages<spatial_audio::Cue>>() {
        world.write_message(spatial_audio::Cue::interface(spatial_audio::Sound::Paper));
    }
}

fn focus_appearance(
    state: Res<State>,
    focus: Option<Res<InputFocus>>,
    mut buttons: Query<(Entity, &Control, &UiPointer, &mut BackgroundColor)>,
) {
    let focused = focus.as_deref().and_then(|f| f.get());
    for (entity, control, interaction, mut color) in &mut buttons {
        if *control == Control::Open && state.album.is_some() {
            continue;
        }
        let active = (state.album.is_some() && focused == Some(entity))
            || *interaction != UiPointer::None
            || matches!(*control, Control::Tab(t) if t == state.tab);
        color.set_if_neq(BackgroundColor(if active { paper::HOVER } else { paper::WELL }));
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "production-voxel-frontend"))]
mod live_lifecycle;
