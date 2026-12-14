//! Compact family album. Genome links are evidence, not a license
//! to invent the individual behind an ambiguous or absent genome.
use super::*;
use crate::production_voxel_renderer::{
    menu, parchment as paper, sanctuary_ink as ink, spatial_audio, ProductionVoxelPresentationSet,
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
type ArchivedSelection = (alife_core::OrganismId, alife_core::Blake3Digest);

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
    promotion_status: Option<&'static str>,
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
            .before(crate::production_voxel_renderer::care_dock::collect_input)
            .in_set(ProductionVoxelPresentationSet::Input),
    )
    .add_systems(
        Update,
        (draw, focus_appearance)
            .chain()
            .in_set(ProductionVoxelPresentationSet::RootReaders),
    );
}
fn input(world: &mut World) {
    #[cfg(debug_assertions)]
    if world.resource::<State>().review_scene {
        if world.resource::<State>().album.is_none() {
            let adult = world
                .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
                .and_then(|runtime| {
                    runtime
                        .runtime
                        .world()
                        .organism_registry()
                        .iter()
                        .find(|record| crate::founder_promotion::adult(record))
                        .map(|record| record.world_entity_id().raw())
                });
            if adult.is_some() {
                open_album(world, adult);
            }
        }
        return;
    }

    use crate::production_voxel_renderer::status_hud::{Control as HudControl, HudInput};
    let primary = world
        .query_filtered::<(Entity, &Window), With<PrimaryWindow>>()
        .iter(world)
        .next()
        .map(|(id, w)| (id, w.focused));
    if primary.is_some_and(|(_, focused)| !focused) {
        // Alt-Tab suspends the album. Discard background input without
        // discarding the player's name, selection or navigation history.
        world.resource_scope(|world, mut state: Mut<State>| {
            if let Some(messages) = world.get_resource::<Messages<KeyboardInput>>() {
                state.name_reader.clear(messages);
            }
            if let Some(messages) = world.get_resource::<Messages<ActionRequest>>() {
                state.reader.clear(messages);
            }
        });
        return;
    }
    let family = world
        .get_resource::<HudInput>()
        .is_some_and(|input| input.action == Some(HudControl::Family));
    let was_open = world.resource::<State>().album.is_some();
    let naming = world.resource::<State>().promotion_name.is_some();
    let editing_name = naming
        && world
            .get_resource::<InputFocus>()
            .and_then(|focus| focus.0)
            .and_then(|entity| world.get::<Control>(entity))
            == Some(&Control::BreedName);
    let keys = world.resource::<ButtonInput<KeyCode>>();
    let enter = keys.any_just_pressed([KeyCode::Enter, KeyCode::NumpadEnter]);
    let space = !editing_name && keys.just_pressed(KeyCode::Space);
    let mut activate = false;
    world.resource_scope(|world, mut state: Mut<State>| {
        let Some(input) = world.get_resource::<Messages<KeyboardInput>>() else {
            return;
        };
        let mut next = state.promotion_name.clone().unwrap_or_default();
        for key in state.name_reader.read(input) {
            if key.state != ButtonState::Pressed || primary.is_some_and(|(id, _)| id != key.window)
            {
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
                let remaining = 26usize.saturating_sub(next.chars().count());
                next.extend(text.chars().filter(|c| !c.is_control()).take(remaining));
            }
        }
        if editing_name && state.promotion_name.as_ref() != Some(&next) {
            state.promotion_name = Some(next);
            state.edit_focus = Some(Control::BreedName);
            state.dirty = true;
        }
    });
    let keys = world.resource::<ButtonInput<KeyCode>>();
    let tab = keys.just_pressed(KeyCode::Tab);
    let reverse = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    let up = keys.just_pressed(KeyCode::ArrowUp);
    let down = keys.just_pressed(KeyCode::ArrowDown);
    let mut key = if keys.just_pressed(KeyCode::Escape) {
        Some(if naming {
            Control::CancelBreed
        } else {
            Control::Close
        })
    } else if !naming && (family || crate::production_voxel_renderer::settings_runtime::is_action_just_pressed(
        world.get_resource::<crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>(),
        keys, crate::player_settings::GameAction::OpenFamily,
    )) {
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
        let focused = world.get_resource::<InputFocus>().and_then(|f| f.0);
        if tab && !state.controls.is_empty() {
            let count = state.controls.len();
            let index = state
                .controls
                .iter()
                .position(|&e| Some(e) == focused)
                .unwrap_or(0);
            let next = state.controls[(index + if reverse { count - 1 } else { 1 }) % count];
            if let Some(mut focus) = world.get_resource_mut::<InputFocus>() {
                focus.set(next);
            }
        } else if activate && key.is_none() {
            key = focused
                .and_then(|e| world.get::<Control>(e))
                .copied()
                .filter(|c| *c != Control::Open);
        } else if !naming && (up || down) && key.is_none() {
            let a = world.resource::<State>().album.as_ref().unwrap();
            let me = &a.members[&a.focus];
            let id = if up {
                me.parents.iter().find_map(|&g| match a.parent(me, g) {
                    Relative::Individual(id) => Some(id),
                    _ => None,
                })
            } else {
                a.children().get(a.page * PAGE).copied()
            };
            key = id.map(Control::Visit);
        }
    }
    let mouse = world.resource::<ButtonInput<MouseButton>>();
    let pressed = mouse.just_pressed(MouseButton::Left);
    let any_down = any_key || mouse.pressed(MouseButton::Left);
    let pointer = pressed
        .then(|| {
            world
                .query::<(&Control, &Interaction)>()
                .iter(world)
                .find_map(|(c, i)| {
                    (*i == Interaction::Pressed && (was_open != (*c == Control::Open)))
                        .then_some(*c)
                })
        })
        .flatten();
    let requested = world.resource_scope(|w, mut s: Mut<State>| {
        let mut choice = None;
        if let Some(msgs) = w.get_resource::<Messages<ActionRequest>>() {
            for request in s
                .reader
                .read(msgs)
                .filter(|r| r.0.action == A11yAction::Click)
            {
                if let Some(id) = Entity::try_from_bits(request.0.target.0) {
                    if let Some(c) = w.get::<Control>(id) {
                        if was_open != (*c == Control::Open) && choice != Some(Control::CancelBreed)
                        {
                            choice = Some(*c);
                        }
                    }
                }
            }
        }
        choice
    });
    let blocked = world
        .get_resource::<menu::MenuState>()
        .is_some_and(menu::captures_input_state)
        || world
            .get_resource::<Fvr05ProductionUxStateResource>()
            .is_some_and(|u| u.debug_mode);
    if world.resource::<State>().held {
        if !any_down {
            world.resource_mut::<State>().held = false;
            world
                .resource_mut::<ProductionConversationLineageUiState>()
                .family_capture = false;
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
                let mut state = world.resource_mut::<State>();
                if state.tab != tab {
                    state.tab = tab;
                    state.dirty = true;
                    drop(state);
                    rustle(world);
                }
            }
            Some(Control::Promote) => {
                let mut state = world.resource_mut::<State>();
                let album = state.album.as_ref().unwrap();
                let name = album.members[&album.focus].name.chars().take(26).collect();
                state.promotion_name = Some(name);
                state.promotion_status = None;
                state.edit_focus = Some(Control::BreedName);
                state.dirty = true;
            }
            Some(Control::BreedName) => {
                let field = world.query::<(Entity, &Control)>().iter(world).find_map(
                    |(entity, &control)| (control == Control::BreedName).then_some(entity),
                );
                if let (Some(entity), Some(mut focus)) =
                    (field, world.get_resource_mut::<InputFocus>())
                {
                    focus.set(entity);
                }
            }
            Some(Control::KeepBreed) if naming => {
                let state = world.resource::<State>();
                let name = state.promotion_name.clone().unwrap();
                let stable = state.album.as_ref().unwrap().focus;
                let archived = state.archived.get(&stable).copied();
                let result = menu::promote_breed(world, stable, &name, archived);
                let mut state = world.resource_mut::<State>();
                state.promotion_status = Some(if result.is_ok() {
                    "Promoted"
                } else {
                    "Unavailable"
                });
                if result.is_ok() {
                    state.promotion_name = None;
                }
                state.dirty = true;
                if let Err(error) = result {
                    eprintln!("Breed promotion: {error}");
                }
            }
            Some(Control::CancelBreed) => {
                let mut state = world.resource_mut::<State>();
                state.promotion_name = None;
                state.promotion_status = None;
                state.dirty = true;
            }
            Some(a) if !naming => {
                let mut state = world.resource_mut::<State>();
                if state.album.as_mut().unwrap().activate(a) {
                    state.promotion_status = None;
                    state.dirty = true;
                    drop(state);
                    rustle(world);
                }
            }
            _ => {}
        }
    } else if !blocked
        && action == Some(Control::Open)
        && !world
            .resource::<ProductionConversationLineageUiState>()
            .blocks_world_shortcuts()
    {
        let selected = world
            .get_resource::<Fvr03ProductionVoxelSelectionResource>()
            .and_then(|sel| sel.selected)
            .and_then(|s| s.stable_id)
            .map(|id| id.raw());
        // A stale click on a now-hidden header cannot silently explore someone else.
        // The keyboard shortcut may deliberately open the world album without selection.
        if selected.is_none() && key != Some(Control::Open) {
            return;
        }
        open_album(world, selected);
    }
}

fn open_album(world: &mut World, selected: Option<u64>) -> bool {
    let snapshot = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .and_then(|r| {
            let mut members = Album::living_members(&r.runtime);
            let mut archived = std::collections::BTreeMap::new();
            let mut key = u64::MAX;
            for member in crate::founder_promotion::archived(&r.runtime) {
                while members.iter().any(|live| live.id == key) {
                    key -= 1;
                }
                archived.insert(key, (member.organism, member.digest));
                members.push(Member {
                    id: key,
                    genome: member.genome.id.raw(),
                    parents: member
                        .genome
                        .parent_genome_ids
                        .iter()
                        .map(|id| id.raw())
                        .collect(),
                    founder: !member.genome.provenance.ordinary_birth,
                    born: member.born.raw(),
                    alive: false,
                    name: format!("Archived {}", member.organism.raw()),
                    brain_tier: crate::founder_promotion::tier_badge(
                        member.genome.foundation.brain_class_id,
                    ),
                    promotion: pedigree::PromotionEligibility::Eligible,
                });
                key -= 1;
            }
            Album::new(members, selected).map(|album| {
                let chronicle = ColonyChronicle::from_runtime(&r.runtime, &album);
                (album, chronicle, archived)
            })
        });
    if let Some((album, chronicle, archived)) = snapshot {
        let mut s = world.resource_mut::<State>();
        s.album = Some(album);
        s.chronicle = chronicle;
        s.tab = AlbumTab::Tree;
        s.archived = archived;
        s.dirty = true;
        world
            .resource_mut::<ProductionConversationLineageUiState>()
            .family_open = true;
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
    mut buttons: Query<(Entity, &Control, &Interaction, &mut BackgroundColor)>,
) {
    let focused = focus.as_deref().and_then(|f| f.0);
    for (entity, control, interaction, mut color) in &mut buttons {
        let active = (state.album.is_some() && focused == Some(entity))
            || *interaction != Interaction::None
            || matches!(*control, Control::Tab(tab) if tab == state.tab);
        if *control == Control::Open && state.album.is_some() {
            continue;
        }
        color.set_if_neq(BackgroundColor(if active {
            paper::HOVER
        } else {
            paper::WELL
        }));
    }
}

#[cfg(test)]
mod tests;
