//! Selected-individual name entry reuses the speech composer's draft and input capture.
use super::*;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use crate::production_voxel_renderer::{menu, status_hud::RenameButton};
use accesskit::Action as AccessibleAction;
use bevy::{
    a11y::ActionRequest,
    ecs::message::MessageCursor,
    prelude::*,
    window::{Ime, PrimaryWindow, WindowEvent},
};

#[derive(Debug, Clone)]
pub(super) struct Draft {
    stable_id: WorldEntityId,
    organism_id: OrganismId,
    original_name: String,
    runtime_identity: SpeechRuntimeIdentity,
    opening: Option<bool>,
    pub(super) preedit: String,
    pending_input: Option<Vec<WindowEvent>>,
    pub(super) error: Option<&'static str>,
}

#[derive(Default, Resource)]
pub(super) struct OpenInput {
    reader: MessageCursor<ActionRequest>,
    pressed: bool,
    window_reader: MessageCursor<WindowEvent>,
    ime_window: Option<(Entity, bool)>,
}

fn menu_blocked(world: &World) -> bool {
    world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
}
fn focused_primary_window(world: &mut World) -> Option<Entity> {
    world
        .query_filtered::<(Entity, &Window), With<PrimaryWindow>>()
        .iter(world)
        .find_map(|(e, w)| w.focused.then_some(e))
}

fn shown(world: &World, mut entity: Entity) -> bool {
    loop {
        if world.get::<Visibility>(entity) == Some(&Visibility::Hidden)
            || world.get::<Node>(entity).is_some_and(|n| n.display == bevy::ui::Display::None)
        {
            return false;
        }
        match world.get::<ChildOf>(entity) {
            Some(p) => entity = p.parent(),
            None => return true,
        }
    }
}

// The dock samples shortcuts before the composer. Both must see the same
// fresh press, including a move onto the name and click in one frame.
pub(crate) fn rename_pressed(world: &mut World) -> bool {
    world.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left)
        && world.get_resource::<OpenInput>().is_some_and(|input| !input.pressed)
        && world
            .query_filtered::<(Entity, &UiPointer), With<RenameButton>>()
            .iter(world)
            .any(|(e, i)| *i == UiPointer::Pressed && shown(world, e))
}

fn collect_opening(world: &mut World) -> Option<bool> {
    let buttons: Vec<_> =
        world.query_filtered::<(Entity, &UiPointer), With<RenameButton>>().iter(world).map(|(e, i)| (e, *i)).collect();
    let down = world.resource::<ButtonInput<MouseButton>>().pressed(MouseButton::Left);
    let pressed = rename_pressed(world);
    let actions = world.resource_scope(|world, mut input: Mut<OpenInput>| {
        world
            .get_resource::<Messages<ActionRequest>>()
            .map(|m| input.reader.read(m).map(|r| r.0.clone()).collect::<Vec<_>>())
            .unwrap_or_default()
    });
    world.resource_mut::<OpenInput>().pressed = down;
    let focused = world.query_filtered::<&Window, With<PrimaryWindow>>().iter(world).next().is_none_or(|w| w.focused);
    let blocked = menu_blocked(world)
        || crate::production_voxel_renderer::station_or_shaper_open(world)
        || world.resource::<Fvr05ProductionUxStateResource>().debug_mode;
    let hover = !blocked && focused && buttons.iter().any(|(e, i)| *i != UiPointer::None && shown(world, *e));
    if world.resource::<ProductionConversationLineageUiState>().name_pointer_capture != hover {
        world.resource_mut::<ProductionConversationLineageUiState>().name_pointer_capture = hover;
    }
    if !focused && world.resource::<ProductionConversationLineageUiState>().naming.is_some() {
        cancel(&mut world.resource_mut::<ProductionConversationLineageUiState>());
        return None;
    }
    let st = world.resource::<ProductionConversationLineageUiState>();
    if blocked || !focused || st.input_open || st.lineage_open || st.input_capture_held {
        return None;
    }
    let keys = world.resource::<ButtonInput<KeyCode>>();
    let kb = !crate::production_voxel_renderer::system_chord(keys) && keys.just_pressed(KeyCode::F2);
    let ptr = pressed
        || actions.iter().any(|r| {
            r.action == AccessibleAction::Click
                && buttons.iter().any(|(e, _)| e.to_bits() == r.target_node.0 && shown(world, *e))
        });
    (kb || ptr).then_some(kb)
}

pub(super) fn collect_input(world: &mut World) {
    if let Some(kb) = collect_opening(world) {
        open_selected(world, kb);
    }
    sync_ime_window(world);
    collect_ordered_input(world);
}

fn open_selected(world: &mut World, kb: bool) {
    let (sel, creatures) = (
        world.resource::<Fvr03ProductionVoxelSelectionResource>(),
        world.resource::<Fvr04ProductionCreatureSceneResource>(),
    );
    let Some(rt) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() else { return };
    let Some(stable_id) = sel.selected.filter(|s| s.kind == StableVoxelRefKind::Creature).and_then(|s| s.stable_id)
    else {
        return;
    };
    let Some(organism_id) = selected_organism(sel, creatures) else { return };
    let sim = rt.runtime.world();
    let Some(obj) = sim
        .entity(stable_id)
        .filter(|o| o.kind == WorldObjectKind::Agent && o.organism_id == Some(organism_id) && !o.consumed)
    else {
        return;
    };
    if !sim
        .organism_registry()
        .get(organism_id)
        .is_some_and(|r| r.world_entity_id() == stable_id && r.lifecycle().is_alive())
    {
        return;
    }
    let Ok(runtime_identity) = SpeechRuntimeIdentity::capture(&rt.runtime) else { return };
    let draft = Draft {
        stable_id,
        organism_id,
        original_name: obj.label.clone(),
        runtime_identity,
        opening: Some(kb),
        preedit: String::new(),
        pending_input: None,
        error: None,
    };
    open(&mut world.resource_mut::<ProductionConversationLineageUiState>(), draft);
}

pub(super) fn sync_ime_window(world: &mut World) {
    let active = {
        let st = world.resource::<ProductionConversationLineageUiState>();
        st.naming.is_some() && st.input_open && !st.input_help_open
    };
    let target = (active && !menu_blocked(world)).then(|| focused_primary_window(world)).flatten();
    let prev = world.resource::<OpenInput>().ime_window;
    if prev.map(|(e, _)| e) != target {
        if let Some((e, en)) = prev {
            if let Some(mut w) = world.get_mut::<Window>(e) {
                w.ime_enabled = en;
            }
        }
        let next = target.map(|e| (e, world.get::<Window>(e).unwrap().ime_enabled));
        world.resource_mut::<OpenInput>().ime_window = next;
    }
    if let Some(e) = target {
        let mut w = world.get_mut::<Window>(e).unwrap();
        if !w.ime_enabled {
            w.ime_enabled = true;
        }
    } else if world
        .resource::<ProductionConversationLineageUiState>()
        .naming
        .as_ref()
        .is_some_and(|d| !d.preedit.is_empty())
    {
        world.resource_mut::<ProductionConversationLineageUiState>().naming.as_mut().unwrap().preedit.clear();
    }
}

fn collect_ordered_input(world: &mut World) {
    let state = world.resource::<ProductionConversationLineageUiState>();
    let naming = state.naming.is_some();
    let clicked = state.input_open
        && state.naming.as_ref().map_or_else(
            || world.get_resource::<care_dock::State>().is_some_and(|d| d.speech_opened),
            |draft| draft.opening == Some(false),
        );
    let msgs = world.resource_scope(|world, mut input: Mut<OpenInput>| {
        world
            .get_resource::<Messages<WindowEvent>>()
            .map(|m| input.window_reader.read(m).filter(|_| naming || clicked).cloned().collect::<Vec<_>>())
    });
    if !naming && !clicked {
        return;
    }
    let kb_win = (!menu_blocked(world)).then(|| focused_primary_window(world)).flatten();
    if clicked {
        // Only WindowEvent orders keys relative to a real mouse press. The
        // normal opening guards still discard unordered text and prevent Send.
        let (Some(events), Some(window)) = (msgs, kb_win) else { return };
        if crate::production_voxel_renderer::system_chord(world.resource()) {
            return;
        }
        let Some(press) = events.iter().rposition(|ev| {
            matches!(ev,
                WindowEvent::MouseButtonInput(m)
                    if m.window == window && m.button == MouseButton::Left && m.state == ButtonState::Pressed
            )
        }) else {
            return;
        };
        let keys = events[press + 1..].iter().filter_map(|ev| match ev {
            WindowEvent::KeyboardInput(k) if k.window == window && !k.repeat => Some(k),
            _ => None,
        });
        append_player_speech_key_text(
            &mut world.resource_mut::<ProductionConversationLineageUiState>().input,
            keys,
            false,
        );
        return;
    }
    let ime_win = world.resource::<OpenInput>().ime_window.map(|(e, _)| e);
    let mut st = world.resource_mut::<ProductionConversationLineageUiState>();
    let Some(draft) = st.naming.as_mut() else { return };
    draft.pending_input = msgs.map(|ms| {
        ms.into_iter()
            .filter(|m| match m {
                WindowEvent::KeyboardInput(k) => Some(k.window) == kb_win,
                WindowEvent::Ime(i) => {
                    Some(match i {
                        Ime::Preedit { window, .. }
                        | Ime::Commit { window, .. }
                        | Ime::Enabled { window }
                        | Ime::Disabled { window } => *window,
                    }) == ime_win
                }
                _ => false,
            })
            .collect()
    });
}

fn apply_ime(state: &mut ProductionConversationLineageUiState, ime: Ime) {
    match ime {
        Ime::Preedit { value, .. } => {
            state.naming.as_mut().unwrap().preedit =
                value.chars().filter(|c| !c.is_control()).take(MAX_TYPED_CHARS).collect()
        }
        Ime::Commit { value, .. } => {
            let d = state.naming.as_mut().unwrap();
            d.preedit.clear();
            d.error = None;
            let rem = MAX_TYPED_CHARS.saturating_sub(state.input.chars().count());
            state.input.extend(value.chars().filter(|c| !c.is_control()).take(rem));
            state.input_help_open = false;
        }
        Ime::Disabled { .. } => state.naming.as_mut().unwrap().preedit.clear(),
        Ime::Enabled { .. } => {}
    }
}

fn open(state: &mut ProductionConversationLineageUiState, draft: Draft) {
    state.input.clear();
    state.input_open = true;
    state.input_help_open = false;
    state.input_cue = SpeechInputCue::None;
    state.input_error = None;
    state.naming = Some(draft);
    state.status = "Naming the selected individual".into();
}

fn cancel(state: &mut ProductionConversationLineageUiState) {
    state.naming = None;
    state.input_open = false;
    state.input.clear();
    state.input_help_open = false;
    state.input_cue = SpeechInputCue::None;
    state.input_error = None;
    state.status = "Name entry cancelled".into();
}

fn target_matches(
    d: &Draft,
    sel: &Fvr03ProductionVoxelSelectionResource,
    org: Option<OrganismId>,
    world: &HeadlessWorld,
) -> bool {
    sel.selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == Some(d.stable_id))
        && org == Some(d.organism_id)
        && world.entity(d.stable_id).is_some_and(|o| {
            o.kind == WorldObjectKind::Agent
                && !o.consumed
                && o.organism_id == Some(d.organism_id)
                && o.label == d.original_name
        })
        && world
            .organism_registry()
            .get(d.organism_id)
            .is_some_and(|r| r.world_entity_id() == d.stable_id && r.lifecycle().is_alive())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_input<'a>(
    kb: &ButtonInput<KeyCode>,
    msgs: impl Iterator<Item = &'a KeyboardInput>,
    ptr: Option<composer::Control>,
    sel: &Fvr03ProductionVoxelSelectionResource,
    creatures: &Fvr04ProductionCreatureSceneResource,
    rt: &mut GpuLiveBrainRuntime,
    state: &mut ProductionConversationLineageUiState,
    #[cfg(feature = "production-voxel-frontend")] dock: Option<&mut care_dock::State>,
) {
    let d = state.naming.as_ref().unwrap();
    if !d.runtime_identity.still_matches(rt) || !target_matches(d, sel, selected_organism(sel, creatures), rt.world()) {
        cancel(state);
        return;
    }
    if edit(state, kb, msgs, ptr) {
        let draft = state.naming.as_ref().unwrap();
        let id = draft.stable_id;
        let res = rt.rename_player_creature(id, &state.input);
        #[cfg(feature = "production-voxel-frontend")]
        if res.is_ok() {
            // The paused presentation frame can still carry the old label.
            if let (Some(dock), Some(body)) = (dock, rt.world().entity(id)) {
                dock.newborn_named(id, draft.organism_id, &body.label);
            }
        }
        complete(state, res);
    }
}

fn edit<'a>(
    state: &mut ProductionConversationLineageUiState,
    kb: &ButtonInput<KeyCode>,
    msgs: impl Iterator<Item = &'a KeyboardInput>,
    ptr: Option<composer::Control>,
) -> bool {
    if kb.just_pressed(KeyCode::Escape) || ptr == Some(composer::Control::Cancel) {
        cancel(state);
        return false;
    }
    if kb.just_pressed(KeyCode::F1) || ptr == Some(composer::Control::Help) {
        state.input_help_open = !state.input_help_open;
    }
    let opening = state.naming.as_mut().unwrap().opening.take();
    let events = state
        .naming
        .as_mut()
        .unwrap()
        .pending_input
        .take()
        .unwrap_or_else(|| msgs.cloned().map(WindowEvent::KeyboardInput).collect());
    let ime_confirm = !state.naming.as_ref().unwrap().preedit.is_empty()
        || events.iter().any(|e| matches!(e, WindowEvent::Ime(Ime::Preedit { .. } | Ime::Commit { .. })));
    let submit = if opening == Some(false) || events.is_empty() {
        false
    } else {
        let before = state.input.clone();
        let (mut after_open, mut submit) = (opening.is_none(), false);
        for ev in events {
            let m = match ev {
                WindowEvent::Ime(ime) => {
                    if after_open && opening.is_none() {
                        apply_ime(state, ime);
                    }
                    continue;
                }
                WindowEvent::KeyboardInput(m) => m,
                _ => continue,
            };
            if m.state != ButtonState::Pressed {
                continue;
            }
            if !after_open {
                after_open = m.key_code == KeyCode::F2 && !m.repeat;
                continue;
            }
            if !state.naming.as_ref().unwrap().preedit.is_empty() {
                continue;
            }
            if is_enter_key(m.key_code) {
                submit |= opening.is_none() && !ime_confirm && !m.repeat;
                if submit {
                    break;
                }
            } else if m.key_code == KeyCode::Backspace {
                state.input.pop();
            } else if let Some(t) = &m.text {
                let rem = MAX_TYPED_CHARS.saturating_sub(state.input.chars().count());
                state.input.extend(t.chars().filter(|c| !c.is_control()).take(rem));
            }
        }
        if before != state.input {
            state.naming.as_mut().unwrap().error = None;
            state.input_help_open = false;
        }
        submit
    };
    opening.is_none() && !ime_confirm && (submit || ptr == Some(composer::Control::Send))
}

fn complete(state: &mut ProductionConversationLineageUiState, result: Result<(), alife_world::RenameAgentError>) {
    use alife_world::RenameAgentError::*;
    match result {
        Ok(()) => {
            cancel(state);
            state.status = "Individual name saved in the world; save the game to keep it across sessions".into();
        }
        Err(InvalidTarget) => cancel(state),
        Err(err) => {
            let msg = match err {
                EmptyName => "Choose a name.",
                NameInUse => "That name is already in use.",
                ReservedName => "That name is reserved. Choose another name.",
                TooLong { .. } => "Use at most 32 characters.",
                ControlCharacter => "Use a single line without control characters.",
                InvalidTarget => unreachable!(),
            };
            state.naming.as_mut().unwrap().error = Some(msg);
            state.status = msg.into();
        }
    }
}

#[cfg(test)]
mod tests;
