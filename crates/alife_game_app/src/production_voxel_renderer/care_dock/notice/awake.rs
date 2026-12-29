//! A missed pet or praise can point the player to one awake resident.
use super::*;
use alife_world::HeadlessWorld;

#[derive(Clone, Copy)]
pub(super) struct Miss {
    pub(super) action: Action,
    pub(super) request: AwaitingCare,
    pub(super) offered: Option<Control>,
}

fn available(row: &WorldOrganismPresentationRow, live: Option<&HeadlessWorld>) -> bool {
    let (id, organism) = (row.world_entity_id, row.organism_id);
    status_hud::valid_row(id, organism, row)
        && row.object.carried_by.is_none()
        && live.is_none_or(|w| {
            w.entity(id).is_some_and(|o| {
                o.id == id
                    && o.kind == WorldObjectKind::Agent
                    && o.organism_id == Some(organism)
                    && !o.consumed
                    && o.carried_by.is_none()
            }) && w.organism_registry().get(organism).is_some_and(|r| {
                r.world_entity_id() == id
                    && r.lifecycle().is_alive()
                    && r.biochemistry().body.sleeping == row.body.sleeping
            })
        })
}

impl Miss {
    fn current<'a>(self, world: &'a World, live: Option<&HeadlessWorld>) -> Option<&'a LiveBrainPresentationFrame> {
        let dock = world.resource::<State>();
        let ux = world.resource::<Fvr05ProductionUxStateResource>();
        if dock.notice.seconds <= 0.
            || dock.evidence[self.action.index()] != Evidence::Asleep
            || dock.selected != world.resource::<Fvr03ProductionVoxelSelectionResource>().selected
            || dock.picker_open()
            || dock.garden_armed
            || dock.tools_suspended
            || ux.show_help
            || ux.debug_mode
            || ux.pending_food_move.is_some()
            || !ordinary_world_input(world)
            || live.is_some_and(|w| w.player_held_object().is_some() || w.led_creature().is_some())
            || world
                .get_resource::<god_hand::HandInteraction>()
                .is_some_and(|h| h.held.is_some() || h.leading.is_some())
            || world.get_resource::<settings_runtime::PlayerSettingsState>().is_some_and(|s| {
                let l = s.live_preview();
                !l.interface.show_care_dock || !l.gameplay.contextual_hints
            })
        {
            return None;
        }
        let frame = &world.get_resource::<LiveBrainPresentationFrameResource>()?.current;
        let row = frame.organism(self.request.id)?;
        (frame.authoritative_world_tick.raw() >= self.request.sent_tick
            && row.organism_id == self.request.organism
            && row.body.sleeping
            && available(row, live))
        .then_some(frame)
    }
}

impl State {
    pub(in crate::production_voxel_renderer) fn awake_ready(
        world: &World,
        live: &HeadlessWorld,
        control: Control,
    ) -> bool {
        let Control::FindAwake(id, organism, _) = control else { return false };
        let Some(miss) = world.resource::<State>().notice.asleep else { return false };
        // Validate the exact resident that was on screen. Never run the search again on a press.
        miss.offered == Some(control)
            && id != miss.request.id
            && miss
                .current(world, Some(live))
                .and_then(|f| f.organism(id))
                .is_some_and(|row| row.organism_id == organism && !row.body.sleeping && available(row, Some(live)))
            && !world.get_resource::<ButtonInput<KeyCode>>().is_some_and(|k| k.get_just_pressed().next().is_some())
            && !world.get_resource::<settings_runtime::GamepadWorldInput>().is_some_and(|g| !g.just_pressed.is_empty())
    }
}

pub(super) fn sync(world: &mut World, hidden: bool, paused: bool) -> Option<Control> {
    let miss = world.resource::<State>().notice.asleep?;
    let mut roots = world.query::<(&ProductionCreatureAssemblyRoot, &Fvr03ProductionVoxelCreatureMarker)>();
    let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
    let Some(frame) = miss.current(world, live).filter(|_| !hidden) else {
        let mut dock = world.resource_mut::<State>();
        dock.notice.asleep = None;
        dock.notice.seconds = 0.;
        return None;
    };

    // Keep the indicated body while it is selectable, even if a lower ID wakes.
    let attempt = world.resource::<State>().notice.attempt;
    let choice = roots
        .iter(world)
        .filter_map(|(root, marker)| {
            let id = root.stable_id;
            let row = frame.organism(id)?;
            if id == miss.request.id
                || marker.stable_id != id
                || row.organism_id != root.organism_id
                || row.body.sleeping
                || !available(row, live)
            {
                return None;
            }
            let control = Control::FindAwake(id, row.organism_id, attempt);
            Some((control, row))
        })
        .min_by_key(|(control, row)| (Some(*control) != miss.offered, row.world_entity_id.raw()));
    let (text, offered) = if let Some((control, row)) = choice {
        let body = live.and_then(|w| w.entity(row.world_entity_id)).unwrap_or(&row.object);
        (format!("That creature was asleep. {} is awake.", body.label), Some(control))
    } else {
        // An awake resident without a selectable root is still awake.
        let asleep = frame.organisms().all(|r| !r.lifecycle.is_alive() || r.body.sleeping)
            && live.is_none_or(|w| {
                w.organism_registry().iter().all(|r| !r.lifecycle().is_alive() || r.biochemistry().body.sleeping)
            });
        let text = match (asleep, paused) {
            (true, true) => "Everyone is asleep. Resume time to let them wake.",
            (true, false) => "Everyone is asleep. Wait for one to wake.",
            _ => "That creature was asleep.",
        };
        (text.to_owned(), None)
    };
    let mut dock = world.resource_mut::<State>();
    dock.notice.asleep = Some(Miss { offered, ..miss });
    if dock.notice.text.as_ref() != text {
        dock.notice.text = text.into();
    }
    offered
}
