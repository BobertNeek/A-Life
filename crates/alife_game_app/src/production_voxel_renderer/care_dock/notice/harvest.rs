//! A single harvest can suggest one resident. It never requests an offering.
use super::*;
use alife_world::HeadlessWorld;

const DRAG: &str = "Pear picked. Click near a creature or click the satchel to store it.";
const FIND: &str = "Pear picked. Find a nearby creature or right-click the pear.";
const OFFER: &str = "Click the pear beside the satchel to offer it to this creature.";

#[derive(Clone, Copy)]
pub(super) struct Harvest {
    bed: VoxelTileCoord,
    pear: WorldEntityId,
    at: Vec3f,
    recipient: Option<(WorldEntityId, OrganismId)>,
    offering: bool,
}

impl Harvest {
    fn eligible(self, live: &HeadlessWorld) -> bool {
        let Some((id, organism)) = self.recipient else { return false };
        live.entity(id).is_some_and(|o| o.organism_id == Some(organism))
            && live.entity(self.pear).is_some_and(|o| o.position == self.at)
            && live.orchard_offering(id) == Some(self.pear)
            && harvest_tile(live, id).is_some()
    }

    fn selected(self, selected: Option<StableVoxelObjectRef>) -> bool {
        selected.is_some_and(|s| s.kind == StableVoxelRefKind::Creature && s.stable_id == self.recipient.map(|r| r.0))
    }

    fn visible(self, world: &World) -> bool {
        let dock = world.resource::<State>();
        let ux = world.resource::<Fvr05ProductionUxStateResource>();
        dock.notice.seconds > 0.
            && dock.last_gift == Some(self.pear)
            && !dock.picker_open()
            && !dock.garden_armed
            && !dock.tools_suspended
            && !ux.show_help
            && ux.pending_food_move.is_none()
            && ordinary_world_input(world)
            && !world
                .get_resource::<god_hand::HandInteraction>()
                .is_some_and(|h| h.held.is_some() || h.leading.is_some())
            && !world.get_resource::<settings_runtime::PlayerSettingsState>().is_some_and(|s| {
                let l = s.live_preview();
                !l.interface.show_care_dock || !l.gameplay.contextual_hints
            })
            && world
                .get_resource::<LiveBrainPresentationFrameResource>()
                .and_then(|f| f.current.object(self.pear))
                .is_some_and(|p| {
                    p.kind == WorldObjectKind::Food && !p.consumed && p.carried_by.is_none() && p.position == self.at
                })
    }

    fn target(self, world: &World) -> Option<Control> {
        let (id, organism) = self.recipient?;
        let row = world.get_resource::<LiveBrainPresentationFrameResource>()?.current.organism(id)?;
        status_hud::valid_row(id, organism, row).then_some(Control::FindRecipient(self.pear, id, organism))
    }
}

impl State {
    pub(in crate::production_voxel_renderer) fn pear_picked(
        &mut self,
        live: &HeadlessWorld,
        bed: VoxelTileCoord,
        pear: WorldEntityId,
    ) {
        self.last_gift = Some(pear);
        self.notice.show(DRAG);
        let Some(at) = live.entity(pear).map(|p| p.position) else { return };
        // Bind once. Movement may invalidate this choice, never silently replace it.
        let recipient = live
            .organism_registry()
            .iter()
            .filter_map(|r| {
                let id = r.world_entity_id();
                if live.orchard_offering(id) != Some(pear) || harvest_tile(live, id).is_none() {
                    return None;
                }
                let p = live.entity(id)?.position;
                let dz = if live.terrain().is_some() { p.z - at.z } else { p.y - at.y };
                Some(((p.x - at.x).hypot(dz), id, r.organism_id()))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.raw().cmp(&b.1.raw())))
            .map(|(_, id, org)| (id, org));
        if recipient.is_some() {
            self.notice.text = FIND.into();
        }
        self.notice.harvest = Some(Harvest { bed, pear, at, recipient, offering: false });
        self.notice.seconds = 8.;
    }

    pub(in crate::production_voxel_renderer) fn recipient_ready(
        world: &World,
        live: &HeadlessWorld,
        control: Control,
    ) -> bool {
        let Some(h) = world.resource::<State>().notice.harvest else { return false };
        let selected = world.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
        !h.offering && orchard::soil_tile(selected) == Some(h.bed)
            && h.visible(world) && h.target(world) == Some(control) && live.player_held_object().is_none() && h.eligible(live)
            // Don't change the target of a simultaneous shortcut, including rebound care keys.
            && !world.get_resource::<ButtonInput<KeyCode>>().is_some_and(|k| k.get_just_pressed().next().is_some())
    }

    pub(in crate::production_voxel_renderer) fn stale_pear_offer(
        &self,
        live: &HeadlessWorld,
        selected: Option<StableVoxelObjectRef>,
    ) -> bool {
        self.notice
            .harvest
            .is_some_and(|h| h.offering && self.notice.seconds > 0. && (!h.selected(selected) || !h.eligible(live)))
    }
}

pub(super) fn sync(world: &mut World, hidden: bool) -> Option<Control> {
    let h = world.resource::<State>().notice.harvest?;
    let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
    let selected = world.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
    let active = !hidden && h.visible(world) && !live.is_some_and(|w| w.player_held_object().is_some());
    let target = h
        .target(world)
        .filter(|_| active && live.is_none_or(|w| h.eligible(w)))
        .filter(|&control| status_hud::recipient_tile(world, control).is_some());
    if active && !h.offering && orchard::soil_tile(selected) == Some(h.bed) {
        if target.is_none() && h.recipient.is_some() {
            let mut dock = world.resource_mut::<State>();
            dock.notice.text = DRAG.into();
            dock.notice.harvest = Some(Harvest { recipient: None, ..h });
        }
        return target;
    }

    let mut dock = world.resource_mut::<State>();
    if target.is_some() && h.selected(selected) {
        if !h.offering {
            dock.notice.show(OFFER);
            dock.notice.harvest = Some(Harvest { offering: true, ..h });
        }
    } else {
        dock.notice.harvest = None;
        dock.notice.seconds = 0.;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{authoritative_world, layout_app};
    use super::*;
    use alife_world::orchard::OrchardReceipt::Picked;

    fn pick(scene: &mut HeadlessWorld, bed: VoxelTileCoord) -> WorldEntityId {
        scene.tend_orchard(bed).unwrap();
        for _ in 0..440 {
            scene.try_advance_tick().unwrap();
        }
        let Picked(pear) = scene.tend_orchard(bed).unwrap() else { panic!("expected ripe pear") };
        pear
    }

    #[test]
    fn harvest_requires_the_original_loose_pear_and_living_recipient() {
        let mut scene = authoritative_world();
        let id = scene.entity_id("agent").unwrap();
        let bed = VoxelTileCoord::new(4, 4);
        let pear = pick(&mut scene, bed);
        let mut dock = State::default();
        dock.pear_picked(&scene, bed, pear);
        let h = dock.notice.harvest.unwrap();
        assert!(h.eligible(&scene));
        scene.begin_player_hold(pear).unwrap();
        assert!(!h.eligible(&scene));
        scene.release_player_hold().unwrap();
        scene.editor_move_object(pear, Vec3f::new(5., 4., 0.)).unwrap();
        assert_eq!(scene.orchard_offering(id), Some(pear));
        assert!(!h.eligible(&scene), "the hand moved the original harvest");
        scene.editor_move_object(pear, h.at).unwrap();
        scene.editor_move_object(id, Vec3f::new(25., 0., 0.)).unwrap();
        assert!(!h.eligible(&scene));
        dock.pear_picked(&scene, bed, pear);
        assert_eq!(&*dock.notice.text, DRAG);
        assert!(dock.notice.harvest.unwrap().recipient.is_none());
        scene.editor_move_object(id, Vec3f::ZERO).unwrap();
        let second = pick(&mut scene, VoxelTileCoord::new(-3, -3));
        assert_eq!(scene.orchard_offering(id), Some(second));
        assert!(!h.eligible(&scene));
        scene.editor_move_object(second, Vec3f::new(27., 0., 0.)).unwrap();
        assert!(h.eligible(&scene));
        let mut dead = scene.organism_registry().get(OrganismId(1)).unwrap().clone();
        dead.mark_dead(scene.tick()).unwrap();
        scene.replace_organism_record_exact(dead).unwrap();
        assert!(!h.eligible(&scene));
    }

    #[test]
    fn picked_pear_press_is_captured_and_only_frames_the_checked_body() {
        use bevy::ecs::system::RunSystemOnce;
        let size = Vec2::new(640., 360.);
        let mut app = layout_app(size);
        let w = app.world_mut();
        let mut scene = authoritative_world();
        let bed = VoxelTileCoord::new(4, 4);
        let pear = pick(&mut scene, bed);
        let id = scene.entity_id("agent").unwrap();
        let original = Some(orchard::selected_soil(bed));
        let before = scene.canonical_signature_digest().unwrap();
        w.init_resource::<status_hud::HudInput>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.init_resource::<ButtonInput<KeyCode>>();
        w.insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None });
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = original;
        w.resource_mut::<Fvr05ProductionUxStateResource>().settings.paused = true;
        let tile = VoxelTileCoord::new(0, 0);
        let root = w
            .spawn((
                ProductionCreatureAssemblyRoot { stable_id: id, organism_id: OrganismId(1), display_only: true },
                Fvr03ProductionVoxelCreatureMarker { stable_id: id, tile },
            ))
            .id();
        orchard::show_tending(&mut w.resource_mut::<State>(), &scene, bed, Picked(pear));
        super::super::sync(w, size, false);
        let button = w.query_filtered::<Entity, With<FindButton>>().single(w).unwrap();
        let control = *w.get::<Control>(button).unwrap();
        assert_eq!(control, Control::FindRecipient(pear, id, OrganismId(1)));
        assert_eq!(w.get::<AccessibilityNode>(button).unwrap().label(), Some("Find creature"));
        let selected = |w: &World| w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
        assert_eq!(selected(w), original);
        w.entity_mut(button).insert((InheritedVisibility::VISIBLE, UiPointer::Pressed));
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
        status_hud::collect_input(w);
        collect_input(w);
        assert!(!w.run_system_once(world_input_allowed).unwrap());
        assert_eq!(selected(w), original, "without live authority only capture the click");
        assert!(w.resource::<status_hud::HudInput>().action.is_none());
        // Supply the CPU world to the same admission and framing steps as a live click.
        assert!(State::recipient_ready(w, &scene, control));
        use crate::player_settings::{BindableKey, BindingSlotIndex, GameAction};
        let mut settings = settings_runtime::tests::test_state(std::path::Path::new("."));
        assert_eq!(
            settings.draft.kbm.rebind_key(GameAction::GardenTool, BindingSlotIndex::Primary, BindableKey::KeyD),
            None
        );
        w.insert_resource(settings);
        w.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyD);
        assert!(!State::recipient_ready(w, &scene, control));
        w.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(2);
        status_hud::focus_recipient(w, control);
        assert_eq!(selected(w), original);
        w.get_mut::<ProductionCreatureAssemblyRoot>(root).unwrap().organism_id = OrganismId(1);
        assert!(State::recipient_ready(w, &scene, control));
        status_hud::focus_recipient(w, control);
        super::super::sync(w, size, false);
        assert_eq!(selected(w).unwrap().stable_id, Some(id));
        let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
        assert!(follow.enabled && follow.target_stable_id == Some(id));
        assert!(w.get::<FindButton>(button).is_none());
        assert_eq!(&*w.resource::<State>().notice.text, OFFER);
        assert!(!State::recipient_ready(w, &scene, control));
        assert_eq!(scene.canonical_signature_digest().unwrap(), before);
        scene.editor_move_object(id, Vec3f::new(25., 0., 0.)).unwrap();
        assert!(w.resource::<State>().stale_pear_offer(&scene, selected(w)));
        w.resource_mut::<State>().notice.seconds = 0.;
        super::super::sync(w, size, false);
        assert!(w.resource::<State>().notice.harvest.is_none());
        w.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = original;
        scene.editor_move_object(id, Vec3f::ZERO).unwrap();
        w.resource_mut::<State>().pear_picked(&scene, bed, pear);
        w.resource_mut::<State>().drawer.open = true;
        super::super::sync(w, size, false);
        w.resource_mut::<State>().drawer.open = false;
        super::super::sync(w, size, false);
        assert!(!State::recipient_ready(w, &scene, control));
        assert_eq!(w.query::<&FindButton>().iter(w).count(), 0);
    }
}
