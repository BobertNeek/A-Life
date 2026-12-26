use super::*;
use alife_world::{FoundingChemistryBreed, PlayerCareKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Portrait,
    Stroke,
    Reverse,
    Release,
    Pet,
    Praise,
    Offer,
    Basket,
    Composer,
    Type,
    Send,
    Listen,
    Lift,
    Carry,
    Position,
    SetDown,
    StartLead,
    Lead,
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

// Pick an existing obstacle with dry, traversable shoulders. The hand
// first points straight through it, then guides around it via two corners.
#[derive(Default)]
pub(super) struct Route {
    center: Vec3,
    clearance: f32,
    points: [Vec3; 4],
}

fn route(w: &World, origin: Vec3) -> Route {
    let world = scene(w);
    let terrain = world.terrain().unwrap();
    let solids = world
        .object_snapshot_map()
        .values()
        .filter(|o| !o.consumed && matches!(o.kind, WorldObjectKind::Obstacle | WorldObjectKind::Hazard))
        .collect::<Vec<_>>();
    let mut candidates = solids.iter().copied().filter(|o| o.kind == WorldObjectKind::Obstacle).collect::<Vec<_>>();
    candidates.sort_by(|a, b| feet(w, a.id).distance(origin).total_cmp(&feet(w, b.id).distance(origin)));
    for object in candidates {
        let center = feet(w, object.id);
        let clearance = object.radius + terrain.limits().body_radius;
        if !(0.25..=2.8).contains(&clearance) || (center.y - ground(w, center.x, center.z).y).abs() > clearance * 0.3 {
            continue;
        }
        for side in [1., -1.] {
            let d = clearance + 0.8;
            let points =
                [(-d, 0.), (-d, d * side), (d, d * side), (d, 0.)].map(|(x, z)| ground(w, center.x + x, center.z + z));
            let clear = |p: Vec3| {
                terrain.walkable(p.x, p.z)
                    && world.island_water_at(p.x, p.z).is_none()
                    && solids.iter().all(|o| o.id == object.id || p.xz().distance(feet(w, o.id).xz()) > o.radius + 0.45)
            };
            if points
                .windows(2)
                .chain([&[points[0], points[3]][..]])
                .all(|pair| (0..=32).all(|i| clear(pair[0].lerp(pair[1], i as f32 / 32.))))
            {
                eprintln!("lead around {:?} center={center:.3?} clearance={clearance:.3} via {points:.3?}", object.id);
                return Route { center, clearance, points };
            }
        }
    }
    panic!("no clear route around an island obstacle");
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
            Portrait => {
                if self.frames == 0 {
                    focus(w, id);
                }
                if self.frames < 6 {
                    return wait;
                }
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
            Pet => {
                let Some(receipt) = scene(w).last_player_care(organism) else { return wait };
                assert_eq!(receipt.display_kind(), Some(PlayerCareKind::Pet));
                eprintln!("applied {receipt:?}");
                shot(w, "02-stroke");
                c.at = position(w, p + Vec3::Y * 0.38);
                c.tap(KeyCode::KeyK);
                Praise
            }
            Praise => {
                let care = scene(w).last_player_care(organism).unwrap();
                if care.display_kind() != Some(PlayerCareKind::Praise) {
                    return wait;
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
                Basket
            }
            Basket => {
                assert!(w.resource::<State>().feed_open);
                if self.frames < 2 {
                    return wait;
                }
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
                if self.frames == 0 {
                    return wait;
                }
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
                shot(w, "04-speech");
                c.tap(KeyCode::Enter);
                Listen
            }
            Listen => {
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
                    c.tap(KeyCode::Space);
                    return wait;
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
                Lift
            }
            Lift => {
                assert!(paused(w));
                c.at = position(w, p + Vec3::Y * 0.4);
                c.tap(KeyCode::ShiftLeft);
                c.button = Some(MouseButton::Right);
                Carry
            }
            Carry => {
                assert_eq!(hand, Some(id));
                c.button = None;
                self.route = route(w, p);
                let r = self.route.clearance + 0.8;
                aim(w, self.route.center, Vec3::new(0., r * 5., r * 2.));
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
                if self.frames < 3 {
                    return wait;
                }
                c.at = position(w, p + Vec3::Y * 0.36);
                StartLead
            }
            StartLead => {
                assert_eq!(hover, Some(id));
                c.button = Some(MouseButton::Right);
                Lead
            }
            Lead => {
                assert_eq!(scene(w).led_creature(), Some(id));
                c.at = position(w, self.route.points[3]);
                c.tap(KeyCode::Space);
                Blocked
            }
            Blocked | Around => {
                assert_eq!(scene(w).led_creature(), Some(id));
                assert!(!paused(w));
                let distance = p.distance(self.route.center);
                assert!(distance + 1e-4 >= self.route.clearance, "crossed obstacle at {p:.3?}");
                assert!((ground(w, p.x, p.z).y - p.y).abs() < 0.01);
                if step == Blocked {
                    if distance > self.route.clearance + 0.06 {
                        return wait;
                    }
                    eprintln!("blocked at {p:.3?} distance={distance:.4}");
                    shot(w, "05-obstacle");
                } else {
                    if p.xz().distance(self.route.points[self.corner].xz()) > 0.12 {
                        return wait;
                    }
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
                shot(w, "07-released");
                c.tap(KeyCode::KeyU);
                return Stage::Garden(garden_shaper::Step::Pouch);
            }
        };
        Stage::Player(next)
    }
}
