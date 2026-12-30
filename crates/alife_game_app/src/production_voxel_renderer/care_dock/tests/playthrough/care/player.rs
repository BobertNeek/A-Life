use super::*;
use alife_world::{FoundingChemistryBreed, PlayerCareKind};
use bevy::time::Virtual;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Visit {
    Listener(Option<WorldEntityId>),
    Pet,
    Praise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Guide,
    Browse,
    CloseGuide,
    Portrait,
    Approach,
    InspectBio,
    ReadBio,
    CloseBio,
    Stroke,
    Reverse,
    Release,
    Pet,
    Praise,
    WakeForPet,
    WakeForPraise,
    Offer,
    KeyBasket,
    OpenByMouse,
    Basket,
    Composer,
    Type,
    Send,
    Say,
    Listen,
    Spoken,
    CheckHearing,
    PausedMiss(Visit),
    VisitResident(WorldEntityId, Visit),
    CycleBack(Visit),
    BackAtPortrait(Visit),
    Lift,
    Grab,
    Carry,
    Position,
    SetDown,
    Pavilion,
    FollowPavilion(Duration),
    CheckPavilion,
    RestoreLead,
    StartLead,
    Lead([u32; 3]),
    TurnAfterLead([u32; 3]),
    LeadAfterTurn([u32; 3]),
    PointAcross,
    Blocked,
    Around,
    LetGo,
    Free,
}

pub(super) fn inspect_founders(w: &World) {
    let live = runtime(w);
    assert_eq!(live.residency_summary().resident_count, 4);
    let mut records = live.world().organism_registry().iter().collect::<Vec<_>>();
    records.sort_by_key(|r| r.organism_id().raw());
    assert_eq!(records.len(), 4);
    let weights = records[0].genome().n2048_foundation_candidate.as_ref().unwrap().weights();
    let certified = crate::certified_n2048_germline().unwrap();
    assert_eq!(weights.len(), 32_768);
    assert!(weights == certified.compiler_inputs.n2048_candidate_asset().unwrap().weights());
    for (i, rec) in records.iter().enumerate() {
        let breed = if i < 2 { FoundingChemistryBreed::Hearthkin } else { FoundingChemistryBreed::Bramblekin };
        assert_eq!(rec.phenotype().kin_scent, Some(breed.kin_scent_signature()));
        assert!(rec.genome().n2048_foundation_candidate.as_ref().unwrap().weights() == weights);
        eprintln!("founder {:?} {:?}, {} shared weights", rec.organism_id(), breed, weights.len());
    }
}

// First point through the starter hearth, then steer along the apron
// between the hearth and the Kiln. Neither structure should swallow a body.
#[derive(Default)]
pub(super) struct Route {
    center: Vec3,
    clearance: f32,
    first_contact: f32,
    points: [Vec3; 4],
    contact: Option<(u64, Vec3)>,
}

impl Route {
    fn frame(&self, w: &mut World) {
        let r = self.clearance + 0.8;
        aim(w, self.center, Vec3::new(0., r * 5., r * 2.));
    }

    fn blocked(&mut self, tick: u64, p: Vec3) -> bool {
        if (p.distance(self.center) - self.first_contact).abs() > 0.06 {
            self.contact = None;
            return false;
        }
        // A near sample can still be a walking step. Keep pointing through
        // the obstacle until a later world tick leaves the feet in place.
        if let Some((since, at)) = self.contact {
            if at == p {
                return tick > since;
            }
        }
        self.contact = Some((tick, p));
        false
    }
}

fn target_lift(w: &mut World, c: &mut Controls, p: Vec3) {
    // A natural drop restores the follow state recorded at pickup. Leave
    // portrait follow before Shift+right so it can't take the route offscreen.
    if w.resource::<Fvr04ProductionCreatureFollowResource>().enabled {
        c.tap(KeyCode::KeyF);
    }
    c.at = position(w, p + Vec3::Y * 0.4);
}

fn route(w: &World) -> Route {
    let world = scene(w);
    let fire = world.entity_id("island-landmark-pavilion_hearth").unwrap();
    let center = feet(w, fire);
    let terrain = world.terrain().unwrap();
    let clearance = world.entity(fire).unwrap().radius + terrain.limits().body_radius;
    let points =
        [(-1.95, 0.), (-1.95, 1.18), (0.86, 1.18), (1.92, 0.)].map(|(x, z)| ground(w, center.x + x, center.z + z));
    // The visual hearth extends well past the coals. On this crossing
    // the left edge of the masonry is 1.63 m from the heat source.
    let first_contact = 1.632;
    let path = Route { center, clearance, first_contact, points, contact: None };
    assert!(!clear_leg(w, points[0], points[3]));
    for leg in points.windows(2) {
        assert!(clear_leg(w, leg[0], leg[1]), "obstructed starter path: {leg:.3?}");
    }
    eprintln!("lead around {fire:?} center={center:.3?} clearance={clearance:.3} via {points:.3?}");
    path
}

fn clear_leg(w: &World, from: Vec3, to: Vec3) -> bool {
    let world = scene(w);
    let point = |v: Vec3| alife_core::Vec3f::new(v.x, v.y, v.z);
    if world.grounded_unladen_endpoint(point(from), point(to)).is_none() {
        return false;
    }
    let hazards = world
        .object_snapshot_map()
        .values()
        .filter(|o| !o.consumed && o.kind == WorldObjectKind::Hazard)
        .collect::<Vec<_>>();
    (0..=32).all(|i| {
        let p = from.lerp(to, i as f32 / 32.);
        world.island_water_at(p.x, p.z).is_none()
            && hazards.iter().all(|o| p.xz().distance(feet(w, o.id).xz()) > o.radius + 0.45)
    })
}

// Use the main camera's mesh list. The portrait has its own view, and
// rafters can still be visible to shadow cameras after the cut.
fn check_pavilion(w: &mut World, id: WorldEntityId, cut: bool) {
    use bevy::camera::visibility::VisibleEntities;
    use bevy::ecs::system::RunSystemOnce;
    use bevy::picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings};

    assert!(w.resource::<State>().captured, "pavilion shot must hover the HUD");
    assert!(hovered_ground(w.get_resource::<State>(), w.resource::<god_hand::HandInteraction>()).is_none());
    let resident = w.resource::<BevyEntityMap>().bevy_entity(id).unwrap();
    let target = w.get::<GlobalTransform>(resident).unwrap().translation() + Vec3::Y * 0.45;
    w.run_system_once(
        move |mut rays: MeshRayCast,
              cameras: Query<(&Camera, &GlobalTransform, &VisibleEntities), With<Fvr03ProductionVoxelCamera>>,
              parents: Query<&ChildOf>,
              names: Query<&Name>,
              scenery: Query<(), With<PortraitObstacle>>| {
            let (camera, pose, visible) = cameras.single().unwrap();
            let meshes = visible.get(std::any::TypeId::of::<Mesh3d>());
            assert!(
                meshes.iter().any(|&e| parents.iter_ancestors(e).any(|a| a == resident)),
                "missing {id:?} in field view"
            );
            let at = camera.world_to_viewport(pose, target).unwrap();
            let view = camera.logical_viewport_rect().unwrap();
            let uv = (at - view.min) / view.size();
            assert!((0.74..0.87).contains(&uv.x) && (0.4..0.8).contains(&uv.y), "expected edge view at {uv:?}");
            let rafters =
                meshes.iter().any(|&e| names.get(e).is_ok_and(|n| n.as_str() == "Pavilion rafters and wall plates"));
            assert_eq!(rafters, !cut, "pavilion timber at {uv:?}");
            let ray = camera.viewport_to_world(pose, at).unwrap();
            let filter = |e| scenery.contains(e) && meshes.contains(&e);
            let settings = MeshRayCastSettings::default().with_filter(&filter);
            let blocker = rays
                .cast_ray(ray, &settings)
                .first()
                .filter(|(_, hit)| hit.distance < ray.origin.distance(target))
                .map(|(e, _)| *e);
            if cut {
                assert!(blocker.is_none(), "resident obscured at {uv:?} by {blocker:?}");
            } else {
                let e = blocker.expect("expected the roof across the resident before Follow");
                assert!(std::iter::once(e)
                    .chain(parents.iter_ancestors(e))
                    .any(|a| names.get(a).is_ok_and(|n| n.as_str().starts_with("Thatched_roof_"))));
            }
            eprintln!("pavilion {id:?} at {uv:?}, rafters={rafters}, blocker={blocker:?}");
        },
    )
    .unwrap();
}

fn lead_marker(w: &mut World) -> Option<Vec2> {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    w.query::<(&Name, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find(|(name, _, visible)| visible.get() && name.as_str() == "Lead destination")
        .map(|(_, pose, _)| pose.affine().transform_point2(Vec2::ZERO) / scale)
}

pub(super) fn apple_button(w: &mut World) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (_, pose, _) = w
        .query::<(&care_dock::Action, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find(|(a, _, v)| **a == care_dock::Action::Food && v.get())
        .expect("apple button");
    pose.affine().transform_point2(Vec2::ZERO) / scale
}

fn basket_marker(w: &mut World) -> Option<Vec2> {
    use bevy::mesh::VertexAttributeValues;
    let (_, mesh) = w.query::<(&Name, &Mesh3d)>().iter(w).find(|(name, _)| name.as_str() == "Basket destination")?;
    let mesh = w.resource::<Assets<Mesh>>().get(&mesh.0)?;
    let VertexAttributeValues::Float32x3(points) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)? else { return None };
    let pair = Vec3::from_array(points[0]) + Vec3::from_array(points[points.len() / 2 - 1]);
    Some(pair.xz() * 0.5)
}

impl Walk {
    pub(super) fn player(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64, elapsed: f64) -> Stage {
        use Step::*;
        let (organism, id) = *self.who.get_or_insert_with(|| scene(w).organism_entity_ids()[0]);
        let p = feet(w, id);
        let hover = w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.and_then(|t| t.stable_id);
        let hand = scene(w).player_held_object();
        let wait = self.stage;
        let next = match step {
            Guide => {
                c.click(button(w, "?"));
                Browse
            }
            Browse => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                assert!(w.resource::<Fvr05ProductionUxStateResource>().show_help);
                shot(w, "01-guide");
                c.click(button(w, "Care"));
                CloseGuide
            }
            CloseGuide => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                assert!(
                    w.query::<(&Text, &InheritedVisibility)>()
                        .iter(w)
                        .any(|(t, v)| v.get() && t.0.contains("pick a food")),
                    "care tab did not open"
                );
                shot(w, "01-guide-care");
                c.tap(KeyCode::Escape);
                Portrait
            }
            Portrait => {
                if self.frames < 2 {
                    return wait;
                }
                assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
                assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
                click_portrait(w, c);
                Approach
            }
            Approach => {
                c.button = None;
                if self.frames < 10 || elapsed < 0.9 {
                    return wait;
                }
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert!(follow.enabled && follow.target_stable_id == Some(id), "portrait did not find the resident");
                let projection = w.query_filtered::<&Projection, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
                match projection {
                    Projection::Perspective(p) => assert!(p.fov < 0.6),
                    Projection::Orthographic(_) => assert!(island::view_height(projection) < 5.),
                    _ => panic!("unexpected island projection"),
                }
                shot(w, "01-portrait");
                click_hud(w, c, status_hud::Control::BioLens);
                InspectBio
            }
            InspectBio => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                c.at = bio_reading(w);
                ReadBio
            }
            ReadBio => {
                if self.frames < 4 {
                    return wait;
                }
                inspect_bio(w, "01a-bio");
                click_hud(w, c, status_hud::Control::BioLens);
                CloseBio
            }
            CloseBio => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                assert!(!w.resource::<status_hud::HudInput>().bio_lens_open);
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert!(follow.enabled && follow.target_stable_id == Some(id), "Bio lost the portrait target");
                assert!(paused(w) && hand.is_none());
                c.at = position(w, p + Vec3::Y * 0.43);
                Stroke
            }
            Stroke => {
                assert_eq!(hover, Some(id));
                c.button = Some(MouseButton::Left);
                Reverse
            }
            Reverse => {
                if self.frames == 0 {
                    c.at.x += 35.;
                }
                if elapsed < 0.95 || self.frames < 2 {
                    return wait;
                }
                c.at.x -= 52.;
                Release
            }
            Release => {
                assert_eq!(w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().stable_id, Some(id));
                assert!(scene(w).last_player_care(organism).is_none());
                shot(w, "01b-rubbing");
                c.button = None;
                c.tap(KeyCode::Space);
                Pet
            }
            WakeForPet | WakeForPraise => {
                // A gesture ignored in sleep is discarded. Wait for a real wake
                // and make a new, visible player request through the keyboard.
                if self.frames < 2 {
                    return wait;
                }
                if scene(w).organism_registry().get(organism).unwrap().biochemistry().body.sleeping {
                    if self.frames == 4 {
                        if !revisit::visible(w, |s| s == "Asleep") {
                            self.missed_cues.push("sleeping creature had no visible state on its card");
                        }
                        shot(w, if step == WakeForPet { "01d-sleep-card" } else { "02c-sleep-card" });
                    }
                    return wait;
                }
                c.at = position(w, p + Vec3::Y * 0.38);
                eprintln!("awake again at tick {tick}, retrying {step:?}");
                if step == WakeForPet {
                    c.tap(KeyCode::KeyC);
                    Pet
                } else {
                    c.tap(KeyCode::KeyK);
                    Praise
                }
            }
            Pet | Praise => {
                let (kind, action, on_wake) = if step == Pet {
                    (PlayerCareKind::Pet, Action::Pet, WakeForPet)
                } else {
                    (PlayerCareKind::Praise, Action::Praise, WakeForPraise)
                };
                let receipt = scene(w).last_player_care(organism).filter(|r| r.display_kind() == Some(kind));
                let Some(care) = receipt else {
                    let evidence = w.resource::<State>().evidence[action.index()];
                    let sleeping = scene(w).organism_registry().get(organism).unwrap().biochemistry().body.sleeping;
                    if self.frames > 0 && (evidence == Evidence::Asleep || (tick > self.entered + 1 && sleeping)) {
                        eprintln!("{step:?} interrupted in sleep at {tick}, dock={evidence:?}");
                        if evidence == Evidence::Asleep {
                            shot(w, if step == Pet { "01c-pet-asleep" } else { "02b-praise-asleep" });
                            if sleeping {
                                assert!(!paused(w));
                                c.tap(KeyCode::Space);
                                return Stage::Player(PausedMiss(if step == Pet { Visit::Pet } else { Visit::Praise }));
                            }
                        }
                        return Stage::Player(on_wake);
                    }
                    assert!(
                        elapsed < 12.,
                        "{step:?} did not reach {organism:?} at {tick}, dock={evidence:?} sleeping={sleeping}"
                    );
                    return wait;
                };
                // The body can publish a receipt one frame before the dock.
                // Check the actual player-facing result before starting the next action.
                let evidence = w.resource::<State>().evidence[action.index()];
                if evidence != Evidence::Received {
                    assert!(elapsed < 8., "{step:?} was applied but the dock still shows {evidence:?}");
                    return wait;
                }
                if step == Pet {
                    eprintln!("applied {care:?}");
                    shot(w, "02-stroke");
                    c.at = position(w, p + Vec3::Y * 0.38);
                    c.tap(KeyCode::KeyK);
                    return Stage::Player(Praise);
                }
                let affinity = scene(w).last_player_familiarity(organism).unwrap();
                assert_eq!(affinity.interactions, 2);
                eprintln!("applied {care:?} familiarity={affinity:?}");
                c.tap(KeyCode::Space);
                Offer
            }
            Offer => {
                assert!(paused(w));
                c.tap(KeyCode::KeyE);
                KeyBasket
            }
            KeyBasket => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(w.resource::<State>().feed_open);
                if basket_marker(w).is_none() {
                    self.missed_cues.push("no marker on keyboard basket");
                }
                c.tap(KeyCode::Escape);
                OpenByMouse
            }
            OpenByMouse => {
                if self.frames < 2 {
                    return wait;
                }
                assert!(paused(w) && !menu::is_open(w.resource::<menu::MenuState>()));
                assert!(!w.resource::<State>().feed_open && w.resource::<State>().last_gift.is_none());
                assert!(basket_marker(w).is_none());
                c.at = apple_button(w);
                if self.frames < 4 {
                    return wait;
                }
                c.click(c.at);
                Basket
            }
            Basket => {
                c.button = None;
                assert!(w.resource::<State>().feed_open);
                if self.frames < 2 {
                    return wait;
                }
                self.food_preview = basket_marker(w);
                eprintln!("basket destination {:?}", self.food_preview);
                shot(w, "03-food");
                c.tap(KeyCode::Enter);
                Composer
            }
            Composer => {
                let gift = w.resource::<State>().last_gift.expect("basket placed food");
                let food = scene(w).entity(gift).unwrap();
                assert_eq!(food.kind, WorldObjectKind::Food);
                self.food_spawn = food.tracking_provenance.spawn_sequence;
                eprintln!("placed food {gift:?} spawn={} at {:?}", self.food_spawn, food.position);
                if self.frames < 3 {
                    return wait;
                }
                if !self.food_preview.is_some_and(|p| p.distance(Vec2::new(food.position.x, food.position.z)) < 0.02) {
                    self.missed_cues.push("mouse basket marker and actual food landing disagree");
                }
                assert!(basket_marker(w).is_none());
                assert!(button(w, "Find food").is_finite());
                assert!(revisit::visible(w, |s| s == "Food placed"), "expected the parked apple hover");
                shot(w, "03b-placed");
                c.tap(KeyCode::Enter);
                Type
            }
            Type => {
                assert!(w.resource::<ProductionConversationLineageUiState>().blocks_world_shortcuts());
                c.keys.extend(
                    [
                        KeyCode::KeyE,
                        KeyCode::KeyA,
                        KeyCode::KeyT,
                        KeyCode::Space,
                        KeyCode::KeyF,
                        KeyCode::KeyO,
                        KeyCode::KeyO,
                        KeyCode::KeyD,
                    ]
                    .into_iter()
                    .zip("eat food".chars().map(Some)),
                );
                Send
            }
            Send => {
                assert!(paused(w), "space inside speech toggled the world");
                if self.frames < 2 {
                    return wait;
                }
                let (draft, node, visibility) = w.query_filtered::<(&Text, &Node, &InheritedVisibility),
                    With<crate::production_conversation_lineage_ui::ProductionSpeechEntryPanel>>().single(w).unwrap();
                assert_eq!(draft.0, "eat food|");
                assert!(visibility.get() && node.display == Display::Flex, "draft hidden while typing");
                assert!(
                    w.query_filtered::<&Visibility, With<god_hand::GodHand>>()
                        .iter(w)
                        .all(|v| *v == Visibility::Hidden),
                    "the hand still covers the listener while typing"
                );
                assert!(
                    w.query_filtered::<&bevy::window::CursorOptions, With<PrimaryWindow>>().single(w).unwrap().visible,
                    "the composer needs a normal pointer"
                );
                assert!(!revisit::visible(w, |s| s == "Food placed"), "apple tooltip covers the draft");
                shot(w, "04-speech");
                c.at = button(w, "Say");
                Say
            }
            Say => {
                assert!(paused(w));
                c.click(button(w, "Say"));
                Listen
            }
            Listen => {
                if c.button.take().is_some() {
                    c.at = apple_button(w);
                }
                let Some(emitted) = self.utterance.as_ref() else {
                    let Some((uid, source)) = w.resource::<ProductionConversationLineageUiState>().last_player_emission
                    else {
                        return wait;
                    };
                    let event =
                        runtime(w).active_utterances().into_iter().find(|e| e.utterance_id.raw() == uid).unwrap();
                    assert_eq!(event.source_position, source);
                    assert_eq!(scene(w).entity(id).unwrap().position, source);
                    assert_eq!(event.source_kind, alife_core::UtteranceSourceKind::Player);
                    assert!(event.teacher_channel.is_none() && !event.tokens.is_empty());
                    eprintln!("emitted {event:?}");
                    self.utterance = Some(event);
                    return Stage::Player(Spoken);
                };
                if tick == self.entered {
                    return wait;
                }
                let rt = runtime(w);
                let patch = rt
                    .last_sealed_patches()
                    .iter()
                    .chain(rt.sealed_patches())
                    .find(|patch| {
                        patch.header().organism_id == organism
                            && patch
                                .pre_action()
                                .sensory()
                                .language_context
                                .heard_tokens
                                .iter()
                                .flatten()
                                .any(|t| t.utterance_id == emitted.utterance_id)
                    })
                    .expect("selected listener actually heard the player's utterance");
                let heard = patch
                    .pre_action()
                    .sensory()
                    .language_context
                    .heard_tokens
                    .iter()
                    .flatten()
                    .filter(|t| t.utterance_id == emitted.utterance_id)
                    .collect::<Vec<_>>();
                assert_eq!(heard.len(), emitted.tokens.len());
                for (token, received) in emitted.tokens.iter().zip(&heard) {
                    assert_eq!(received.token_id, u32::from(token.raw()));
                    assert_eq!(received.source_kind, emitted.source_kind);
                    assert!(received.teacher_channel.is_none() && received.confidence.raw() > 0.);
                }
                // Use the observer's tracking registry to check which object
                // the perception frame actually included. No ID enters the brain.
                let slots = patch.pre_action().perception().grounded_object_slots();
                let food = slots.iter().find(|slot| {
                    scene(w)
                        .tracked_objects()
                        .record(organism, slot.tracked_object_id)
                        .is_some_and(|r| r.tracking_provenance.spawn_sequence == self.food_spawn)
                });
                eprintln!("{} grounded slots, placed food in perception {food:?}", slots.len());
                let action = patch.decision().selected_action;
                assert!(patch.decision().neural_evidence().is_ok());
                let learning = rt
                    .last_learning_receipts()
                    .iter()
                    .find(|r| r.handle.organism_id() == organism && r.sequence_id == patch.header().sequence_id);
                eprintln!(
                    "perceived {heard:?} tick={:?} GPU selected {:?} target={:?} outcome={:?} learning={learning:?}",
                    patch.header().world_tick,
                    action.kind,
                    action.target_entity,
                    patch.outcome().physical
                );
                authority(w);
                c.tap(KeyCode::Space);
                CheckHearing
            }
            Spoken => {
                assert!(paused(w));
                if self.frames < 3 {
                    return wait;
                }
                if !w
                    .query::<(&Text, &InheritedVisibility)>()
                    .iter(w)
                    .any(|(t, v)| v.get() && t.0.starts_with("Words spoken. Resume"))
                {
                    self.missed_cues.push("no pause prompt after speech");
                }
                assert!(revisit::visible(w, |s| s == "Food placed"), "apple hover did not return after sending");
                shot(w, "04b-spoken");
                c.tap(KeyCode::Space);
                Listen
            }
            CheckHearing => {
                assert!(paused(w));
                if self.frames < 3 {
                    return wait;
                }
                let emission = self.utterance.as_ref().unwrap();
                let Some(listener) =
                    w.query::<(&status_hud::Control, &InheritedVisibility)>().iter(w).find_map(|(control, vis)| {
                        match *control {
                            status_hud::Control::FindListener(body, org, utterance) if vis.get() => {
                                assert_eq!(utterance, emission.utterance_id.raw());
                                assert_eq!(org, organism);
                                Some(body)
                            }
                            _ => None,
                        }
                    })
                else {
                    self.missed_cues.push("no named listener for the confirmed utterance");
                    shot(w, "04c-listener");
                    return Stage::Player(Lift);
                };
                // Listen checked the selected creature's own sensory evidence,
                // even if a neighbour happened to appear first in the batch.
                assert_eq!(listener, id, "a neighbour displaced the selected listener");
                let rt = runtime(w);
                let confirmed = rt
                    .last_sealed_patches()
                    .iter()
                    .chain(rt.sealed_patches())
                    .filter_map(|patch| {
                        let oid = patch.header().organism_id;
                        let body = scene(w).organism_registry().get(oid)?;
                        (body.lifecycle().is_alive()
                            && patch.pre_action().sensory().language_context.heard_tokens.iter().flatten().any(
                                |token| {
                                    token.utterance_id == emission.utterance_id
                                        && token.source_position == emission.source_position
                                        && token.source_kind == alife_core::UtteranceSourceKind::Player
                                        && token.addressee.is_none_or(|to| to == oid)
                                        && token.confidence.raw() > 0.
                                },
                            ))
                        .then_some(body.world_entity_id().raw())
                    })
                    .collect::<std::collections::BTreeSet<_>>();
                assert!(confirmed.contains(&listener.raw()));
                let name = &scene(w).entity(listener).unwrap().label;
                let caption = match confirmed.len() {
                    1 => format!("{name} heard you."),
                    2 => format!("{name} and one other heard you."),
                    n => format!("{name} and {} others heard you.", n - 1),
                };
                eprintln!("listener {name} matched the recorded utterance, distinct hearers {confirmed:?}");
                assert!(revisit::visible(w, |text| text == caption), "missing hearing caption {caption}");
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id);
                assert_eq!(selected, Some(id), "hearing alone changed the selection");
                shot(w, "04c-listener");
                c.click(button(w, "Find listener"));
                let next = confirmed.into_iter().find(|&raw| raw != listener.raw()).and_then(WorldEntityId::new);
                VisitResident(listener, Visit::Listener(next))
            }
            PausedMiss(visit) => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(paused(w) && hand.is_none());
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id),
                    Some(id)
                );
                let awake =
                    w.query::<(&status_hud::Control, &InheritedVisibility)>().iter(w).find_map(|(control, vis)| {
                        if let status_hud::Control::FindAwake(body, org, _) = *control {
                            return vis.get().then_some((body, org));
                        }
                        None
                    });
                if let Some((body, org)) = awake {
                    let row = scene(w).organism_registry().get(org).unwrap();
                    assert!(row.lifecycle().is_alive() && !row.biochemistry().body.sleeping);
                    assert_eq!(body, row.world_entity_id());
                    assert_ne!(body, id);
                    assert!(scene(w).last_player_care(org).is_none());
                    let search = format!("{} is awake.", scene(w).entity(body).unwrap().label);
                    assert!(revisit::visible(w, |s| s.contains(&search)));
                    shot(w, "02d-awake-neighbour");
                    c.click(button(w, "Find awake"));
                    VisitResident(body, visit)
                } else {
                    let registry = scene(w).organism_registry();
                    if registry.get(organism).unwrap().biochemistry().body.sleeping {
                        assert!(
                            registry.iter().all(|r| !r.lifecycle().is_alive() || r.biochemistry().body.sleeping),
                            "an awake neighbour exists but no button was shown"
                        );
                        assert!(revisit::visible(w, |s| s.contains("Everyone is asleep. Resume")));
                        shot(w, "02d-everyone-asleep");
                    }
                    c.tap(KeyCode::Space);
                    if visit == Visit::Pet {
                        WakeForPet
                    } else {
                        WakeForPraise
                    }
                }
            }
            VisitResident(listener, visit) => {
                c.button = None;
                assert!(paused(w) && tick == self.entered && hand.is_none());
                if self.frames < 10 {
                    return wait;
                }
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id);
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert_eq!(selected, Some(listener));
                assert!(follow.enabled && follow.target_stable_id == selected);
                let at = position(w, feet(w, listener) + Vec3::Y * 0.45);
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                assert!(at.distance(size * 0.5) < size.y * 0.25, "resident off centre at {at:?}");
                if let Visit::Listener(next) = visit {
                    if listener == id {
                        shot(w, "04d-visit");
                    } else {
                        shot(w, "04e-other-listener");
                    }
                    // A count of two must give the player a way to see the
                    // neighbour, not just refocus the creature already selected.
                    if let Some(other) = next {
                        let org = scene(w).entity(other).unwrap().organism_id.unwrap();
                        let emission = self.utterance.as_ref().unwrap().utterance_id.raw();
                        assert!(revisit::visible(w, |s| s == "Next listener"));
                        click_hud(w, c, status_hud::Control::FindListener(other, org, emission));
                        return Stage::Player(VisitResident(other, Visit::Listener(None)));
                    }
                } else {
                    let other = scene(w).entity(listener).unwrap().organism_id.unwrap();
                    assert!(scene(w).last_player_care(other).is_none());
                    assert!(!revisit::visible(w, |s| s == "Find awake"));
                    eprintln!("visited awake neighbour {listener:?} while paused without retrying care");
                    shot(w, "02e-visited-awake");
                }
                CycleBack(visit)
            }
            CycleBack(visit) => {
                // Find the original resident through the same on-screen card.
                assert!(paused(w) && tick == self.entered);
                if c.button.take().is_some() {
                    return wait;
                }
                if w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id) != Some(id)
                {
                    assert!(self.frames < 2 * scene(w).organism_entity_ids().len() as u32);
                    click_hud(w, c, status_hud::Control::Next);
                    return wait;
                }
                click_portrait(w, c);
                BackAtPortrait(visit)
            }
            BackAtPortrait(visit) => {
                c.button = None;
                assert!(paused(w) && tick == self.entered);
                if self.frames < 10 {
                    return wait;
                }
                if matches!(visit, Visit::Listener(_)) {
                    Lift
                } else {
                    c.tap(KeyCode::Space);
                    if visit == Visit::Pet {
                        WakeForPet
                    } else {
                        WakeForPraise
                    }
                }
            }
            Lift => {
                assert!(paused(w));
                target_lift(w, c, p);
                Grab
            }
            Grab => {
                assert_eq!(hover, Some(id));
                assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
                if self.frames == 0 {
                    // Hold Shift before button down. Its release and the
                    // mouse press reach the game in the same frame.
                    c.tap(KeyCode::ShiftLeft);
                    return wait;
                }
                c.button = Some(MouseButton::Right);
                Carry
            }
            Carry => {
                assert_eq!(hand, Some(id));
                c.button = None;
                self.route = route(w);
                self.route.frame(w);
                Position
            }
            Position => {
                assert_eq!(hand, Some(id));
                if self.frames < 3 {
                    return wait;
                }
                c.click(position(w, self.route.points[0]));
                SetDown
            }
            SetDown => {
                c.button = None;
                assert!(hand.is_none() && p.distance(self.route.points[0]) < 0.15, "landed at {p:?}");
                assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
                if self.frames < 3 {
                    return wait;
                }
                // Stage only the starting field, six metres left of the actual drop.
                let extent = production_camera_extent(w.resource::<Fvr03ProductionVoxelSceneResource>().profile_id);
                let (mut pose, mut lens, mut view) = w
                    .query::<(&mut Transform, &mut Projection, &mut Fvr03ProductionVoxelCamera)>()
                    .single_mut(w)
                    .unwrap();
                view.mode = Fvr03ProductionVoxelCameraMode::OrthographicIsometric;
                *lens = Projection::Orthographic(OrthographicProjection::default_3d());
                camera_navigation::arrival_view(
                    &mut pose,
                    &mut lens,
                    view.mode,
                    extent,
                    camera_navigation::FIELD_HEIGHT / extent,
                    p - Vec3::X * 6.,
                );
                c.at = apple_button(w);
                Pavilion
            }
            Pavilion => {
                assert!(paused(w) && tick == self.entered);
                if self.frames < 3 {
                    return wait;
                }
                assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
                check_pavilion(w, id, false);
                shot(w, "04d-pavilion-before");
                click_hud(w, c, status_hud::Control::Follow);
                // Bound just the click frame, even on slow renderers. Time has
                // already advanced when Update receives the click.
                let mut clock = w.resource_mut::<Time<Virtual>>();
                let limit = clock.max_delta();
                clock.set_max_delta(limit.min(Duration::from_millis(80)));
                FollowPavilion(limit)
            }
            FollowPavilion(limit) => {
                w.resource_mut::<Time<Virtual>>().set_max_delta(limit);
                c.button = None;
                assert!(paused(w) && tick == self.entered);
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert!(follow.enabled && follow.target_stable_id == Some(id));
                assert!(w.resource::<State>().captured, "Follow click escaped the HUD");
                shot(w, "04d-pavilion-follow");
                CheckPavilion
            }
            CheckPavilion => {
                // PostUpdate has propagated the photographed frame. Check it
                // before the next Follow update can centre the camera.
                assert!(paused(w) && tick == self.entered);
                check_pavilion(w, id, true);
                click_hud(w, c, status_hud::Control::Follow);
                RestoreLead
            }
            RestoreLead => {
                c.button = None;
                assert!(paused(w) && tick == self.entered);
                assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
                if self.frames == 0 {
                    self.route.frame(w);
                }
                if self.frames < 3 {
                    return wait;
                }
                c.at = position(w, p + Vec3::Y * 0.36);
                StartLead
            }
            StartLead => {
                assert_eq!(hover, Some(id));
                c.button = Some(MouseButton::Right);
                c.drag_to = Some(position(w, self.route.points[3]));
                Lead(navigate::camera(w).0.to_array().map(f32::to_bits))
            }
            Lead(direction) => {
                assert_eq!(scene(w).led_creature(), Some(id));
                let before = Vec3::from_array(direction.map(f32::from_bits));
                assert!(before.distance(navigate::camera(w).0) < 1e-4, "a quick lead turned the camera");
                eprintln!("fast right drag kept its creature and camera at tick {tick}");
                // Release over the destination and immediately press on that ground.
                c.repress_right = true;
                TurnAfterLead(direction)
            }
            TurnAfterLead(direction) => {
                assert!(scene(w).led_creature().is_none());
                assert!(w.resource::<god_hand::HandInteraction>().leading.is_none());
                let hit = w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.unwrap();
                assert_eq!(hit.kind, StableVoxelRefKind::Tile);
                // Release before moving back to the creature and pressing again.
                c.repress_right = true;
                c.at = position(w, p + Vec3::Y * 0.36);
                LeadAfterTurn(direction)
            }
            LeadAfterTurn(direction) => {
                assert_eq!(scene(w).led_creature(), Some(id));
                if self.frames == 0 {
                    c.at = position(w, self.route.points[3]);
                    return wait;
                }
                let before = Vec3::from_array(direction.map(f32::from_bits));
                assert!(before.distance(navigate::camera(w).0) < 1e-4, "inherited a released orbit");
                PointAcross
            }
            PointAcross | Blocked | Around => {
                let hand = w.resource::<god_hand::HandInteraction>();
                let goal = self.route.points[if step == Around { self.corner } else { 3 }];
                assert!(
                    hand.ground.is_some_and(|hit| hit.xz().distance(goal.xz()) < 0.12),
                    "cursor {:?} hit {:?}, expected {goal:?}",
                    c.at,
                    hand.ground
                );
                assert_eq!(hand.leading, Some(id));
                assert_eq!(scene(w).led_creature(), Some(id));
                if step == PointAcross {
                    assert!(paused(w));
                    if self.frames < 3 {
                        return wait;
                    }
                    let mark = lead_marker(w).expect("paused lead has a visible destination");
                    assert!(mark.distance(c.at) < 4., "marker {mark:?} missed cursor {:?}", c.at);
                    if !w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(text, visible)| {
                        visible.get() && text.0.contains("Space to lead") && text.0.contains("let go")
                    }) {
                        self.missed_cues.push("the paused lead did not explain how to move or let go");
                    }
                    shot(w, "04e-lead-aim");
                    eprintln!("pointing through obstacle at {goal:.3?} via {:?}", c.at);
                    c.tap(KeyCode::Space);
                    return Stage::Player(Blocked);
                }
                assert!(!paused(w));
                let distance = p.distance(self.route.center);
                assert!(distance + 1e-4 >= self.route.clearance, "crossed obstacle at {p:.3?}");
                assert!((ground(w, p.x, p.z).y - p.y).abs() < 0.01);
                if step == Blocked {
                    if !self.route.blocked(tick, p) {
                        return wait;
                    }
                    assert!(clear_leg(w, p, self.route.points[1]), "no clear path past the hearth");
                    let advice = w
                        .query::<(&Text, &InheritedVisibility)>()
                        .iter(w)
                        .any(|(text, visible)| visible.get() && text.0.contains("leading around"));
                    if !advice && elapsed < 4. {
                        return wait;
                    }
                    if !advice {
                        self.missed_cues.push("no advice after stopping against the hearth");
                    }
                    assert!(lead_marker(w).is_some_and(|mark| mark.distance(c.at) < 4.));
                    eprintln!("blocked at {p:.3?} distance={distance:.4}");
                    shot(w, "05-obstacle");
                } else {
                    if p.xz().distance(self.route.points[self.corner].xz()) > 0.12 {
                        return wait;
                    }
                    assert!(clear_leg(w, p, p), "inside a solid at {p:.3?}");
                    assert!(lead_marker(w).is_some_and(|mark| mark.distance(c.at) < 4.));
                    eprintln!("reached {} at {p:.3?}", self.corner);
                    if self.corner == 2 {
                        shot(w, "06-lead");
                    }
                    if self.corner == 3 {
                        c.button = None;
                        return Stage::Player(LetGo);
                    }
                }
                self.corner += 1;
                c.at = position(w, self.route.points[self.corner]);
                Around
            }
            LetGo => {
                assert!(scene(w).led_creature().is_none() && hand.is_none());
                assert!(w.resource::<god_hand::HandInteraction>().leading.is_none());
                Free
            }
            Free => {
                if self.frames == 0 {
                    let released = format!("You let go of {}.", scene(w).entity(id).unwrap().label);
                    assert!(revisit::visible(w, |s| s == released), "missing release caption {released}");
                    assert!(lead_marker(w).is_none(), "lead target survived mouse-up");
                }
                if tick <= self.entered + 2 {
                    return wait;
                }
                let patch =
                    runtime(w).last_sealed_patches().iter().find(|p| p.header().organism_id == organism).unwrap();
                assert!(patch.header().world_tick.raw() >= self.entered && patch.decision().neural_evidence().is_ok());
                eprintln!(
                    "released at tick {}, next observed neural action {:?} at {p:.3?}",
                    self.entered,
                    patch.decision().selected_action.kind
                );
                assert!(lead_marker(w).is_none(), "lead target survived release");
                shot(w, "07-released");
                c.tap(KeyCode::Space);
                return Stage::Garden(garden_shaper::Step::SelectSoil);
            }
        };
        Stage::Player(next)
    }
}

#[test]
fn speech_keeps_dock_hints_and_the_satchel_off_the_draft() {
    use crate::production_voxel_renderer::care_dock::tests::{action_entity, layout_app};

    let mut app = layout_app(Vec2::new(1920., 1080.));
    app.init_resource::<ProductionConversationLineageUiState>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_systems(PostUpdate, parchment::sync_tooltips);
    let w = app.world_mut();
    w.query_filtered::<&mut Window, With<PrimaryWindow>>().single_mut(w).unwrap().focused = true;
    let speech = action_entity(w, Action::Speech);
    let food = action_entity(w, Action::Food);
    w.resource_mut::<State>().record(Action::Food, Evidence::Placed(WorldEntityId(41)));
    w.entity_mut(speech).insert(UiPointer::Pressed);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    care_dock::collect_input(w);
    assert!(w.resource::<State>().speech_opened);
    w.resource_mut::<ButtonInput<MouseButton>>().reset_all();

    // Exercise every tooltip parent, including Garden and Satchel, with an unrelated HUD hint as a control.
    let tips = w
        .query_filtered::<(Entity, &ChildOf), With<parchment::Tooltip>>()
        .iter(w)
        .map(|(tip, parent)| (tip, parent.parent()))
        .collect::<Vec<_>>();
    assert_eq!(tips.len(), 9);
    for &(_, key) in &tips {
        w.entity_mut(key).insert(UiPointer::Hovered);
    }
    let other = w.spawn((Node::default(), UiPointer::Hovered)).id();
    let label = parchment::tooltip(w, other, "Field guide", true);
    let guide = w.get::<ChildOf>(label).unwrap().parent();
    care_dock::collect_input(w);
    care_dock::sync(w);
    app.update();
    let w = app.world_mut();
    assert!(tips.iter().all(|&(tip, _)| w.get::<Visibility>(tip) == Some(&Visibility::Hidden)));
    assert_eq!(w.get::<Visibility>(guide), Some(&Visibility::Inherited));
    assert_eq!(w.get::<AccessibilityNode>(food).unwrap().value(), Some("Placed"));

    w.resource_mut::<ProductionConversationLineageUiState>().clear_recorded_capture();
    app.update();
    let w = app.world_mut();
    assert!(tips.iter().all(|&(tip, _)| w.get::<Visibility>(tip) == Some(&Visibility::Inherited)));

    // A shortcut can open the composer between dock input and presentation.
    w.resource_mut::<State>().drawer.open = true;
    care_dock::sync(w);
    assert!(w.query_filtered::<&Node, With<DockPopup>>().iter(w).any(|n| n.display == Display::Flex));
    w.resource_mut::<ProductionConversationLineageUiState>().prepare_typed_speech_fixture("eat food");
    care_dock::sync(w);
    assert!(w.query_filtered::<&Node, With<DockPopup>>().iter(w).all(|n| n.display == Display::None));
    w.entity_mut(food).insert(UiPointer::Pressed);
    w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Left);
    care_dock::collect_input(w);
    assert!(w.resource::<State>().pending.is_none() && !w.resource::<State>().picker_open());
    assert_eq!(crate::production_conversation_lineage_ui::speech_entry_text(w.resource()), "eat food|");
}

#[test]
fn lift_leaves_portrait_follow_before_framing_the_starter_obstacle() {
    use bevy::camera::{CameraProjection, ComputedCameraValues, RenderTargetInfo};

    // The starter baby and the four terrain hits around obstacle 1278.
    let route = Route {
        center: Vec3::new(95., 9.934, 182.99),
        clearance: 0.85,
        points: [
            Vec3::new(93.05, 9.917, 182.99),
            Vec3::new(93.05, 9.849, 184.17),
            Vec3::new(95.86, 9.862, 184.17),
            Vec3::new(96.92, 9.954, 182.99),
        ],
        ..default()
    };
    let start = route.points[0];
    let lens = PerspectiveProjection { fov: 0.68, aspect_ratio: 16. / 9., ..default() };
    let portrait = field_portrait(island::field_view(start), start, 0.43, 0.58, portrait_zoom(lens.fov));
    let mut app = App::new();
    app.add_plugins(bevy::input::InputPlugin)
        .add_message::<WindowEvent>()
        .add_message::<bevy::window::WindowFocused>()
        .init_resource::<Controls>()
        .insert_resource(Fvr03ProductionVoxelSelectionResource { selected: None, hovered: None })
        .insert_resource(Fvr04ProductionCreatureFollowResource {
            enabled: true,
            target_stable_id: Some(WorldEntityId(1)),
        })
        .add_systems(First, send_input)
        .add_systems(Update, handle_fvr04_camera_follow_input);
    let w = app.world_mut();
    let window = w.spawn((Window { visible: false, resolution: (1920, 1080).into(), ..default() }, PrimaryWindow)).id();
    let camera = w
        .spawn((
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo { physical_size: UVec2::new(1920, 1080), scale_factor: 1. }),
                    clip_from_view: lens.get_clip_from_view(),
                    ..default()
                },
                ..default()
            },
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
            Projection::Perspective(lens),
            portrait,
            GlobalTransform::from(portrait),
        ))
        .id();
    let far = position(w, route.points[3]);
    assert!(far.x >= w.get::<Window>(window).unwrap().width(), "{far:?}");
    for _ in 0..2 {
        // Use the production binding. A second lift with follow already off
        // must not turn it back on.
        app.world_mut().resource_scope(|w, mut c: Mut<Controls>| target_lift(w, &mut c, start));
        app.update();
        assert!(!app.world().resource::<Fvr04ProductionCreatureFollowResource>().enabled);
    }
    let w = app.world_mut();
    route.frame(w);
    let pose = GlobalTransform::from(*w.get::<Transform>(camera).unwrap());
    let size = w.get::<Window>(window).unwrap().size();
    for point in route.points {
        let at = w.get::<Camera>(camera).unwrap().world_to_viewport(&pose, point).unwrap();
        assert!(at.cmpge(Vec2::ZERO).all() && at.cmplt(size).all(), "{point:?} projected to {at:?}");
    }
}

#[test]
fn near_contact_requires_stationary_feet_across_distinct_world_ticks() {
    let mut route = Route { first_contact: 0.85, ..default() };
    assert!(!route.blocked(27, Vec3::X * 0.90));
    assert!(!route.blocked(28, Vec3::X * 0.88));
    assert!(!route.blocked(28, Vec3::X * 0.88));
    assert!(!route.blocked(29, Vec3::X * 0.86));
    assert!(route.blocked(30, Vec3::X * 0.86));
}
