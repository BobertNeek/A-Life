use super::*;
use crate::production_conversation_lineage_ui::{speech_entry_text, SpeechInputCue};

pub(super) const NEWBORN_NAME: &str = "Cinder";

// Exercise animation edits without substituting an animator's test rig for
// the family the player actually takes to the Kiln.
#[derive(Resource)]
struct ClipSample(WorkshopCard);

pub(super) fn load_clip_sample(app: &mut App) {
    if let Some(path) = std::env::var_os("QUALIA_STUDIO_CLIP_CARD") {
        let sample = WorkshopCard::read(path.into());
        let family = &app.world().resource::<WorkshopCard>().family;
        assert_ne!(sample.family.digest(), family.digest(), "provide a separate animation sample");
        app.insert_resource(ClipSample(sample));
    }
}

fn studio_source(w: &World) -> Option<&WorkshopCard> {
    w.get_resource::<ClipSample>().map(|s| &s.0).or_else(|| w.get_resource::<WorkshopCard>())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Studio,
    OpenStudio,
    OpenKiln,
    Design,
    CardReady,
    Preview,
    Joints,
    Clips,
    Keyframe,
    RemovedKey([u8; 32]),
    RestoredKey,
    HoverCreate,
    HoverCheckmark,
    CloseStudio([u8; 32]),
    DraftKept([u8; 32]),
    FindDraft([u8; 32]),
    Create([u8; 32]),
    Ball,
    GrabBall,
    DirectKiln,
    BackToBall,
    HoverCancel,
    CancelledEdit,
    BagBall,
    WaitBag,
    SpeakAfterStorage,
    KeepDraft,
    ReopenSpeech,
    Retrieve,
    Pin,
    PlaceBall,
    Kiln,
    Load,
    Unload,
    Reload([u32; 3]),
    Fire,
    Awaken,
    Visit,
    Born,
    TryEmptyName,
    CancelName,
    RetryName,
    TypeName,
    CorrectName,
    ConfirmName,
    Named,
}

// The form bank is only committed when switching forms or saving. Include
// the model on the canvas, just like Create ball does.
fn studio_family(w: &mut World) -> bevy_ferracotta::ferracotta_core::CreatureBlueprint {
    let mut bank = w.resource::<bevy_ferracotta::StudioFormBank>().clone();
    let active =
        w.query_filtered::<&CreatureBlueprintComponent, With<bevy_ferracotta::StudioCreatureRoot>>().single(w).unwrap();
    bank.store_current(&active.blueprint);
    bank.pack_for_save()
}

fn studio_preview_ready(w: &mut World) -> bool {
    let bank = w.resource::<bevy_ferracotta::StudioFormBank>();
    let current = bank.get_form(bank.active_form);
    w.query_filtered::<&CreatureBlueprintComponent, (With<bevy_ferracotta::StudioCreatureRoot>, With<CreatureVisualRig>)>()
        .single(w)
        .is_ok_and(|bp| !bp.dirty && bp.blueprint == current)
}

fn station(w: &World, kind: &str) -> Vec3 {
    let village = scene(w).village_snapshot();
    let p = village.pieces.values().find(|p| p.kind == kind).unwrap();
    ground(w, p.x, p.z)
}

// Settings also has an OK button. Match the visible text to the
// naming control, then aim at that button's centre.
fn confirm_name_button(w: &mut World) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (_, parent, _) = w
        .query::<(&Text, &ChildOf, &InheritedVisibility)>()
        .iter(w)
        .find(|(text, parent, visible)| {
            visible.get()
                && text.0 == "OK"
                && w.get::<AccessibilityNode>(parent.parent())
                    .and_then(|a| a.label())
                    .is_some_and(|label| label.contains("Confirm name"))
        })
        .expect("missing visible OK button in the name editor");
    let pose = w.get::<bevy::ui::UiGlobalTransform>(parent.parent()).unwrap();
    pose.affine().transform_point2(Vec2::ZERO) / scale
}

fn control(w: &mut World, label: &str) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let node = w
        .query::<(&AccessibilityNode, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find(|(a, _, v)| v.get() && a.label().is_some_and(|s| s.contains(label)))
        .unwrap_or_else(|| panic!("no visible control containing {label}"));
    node.1.affine().transform_point2(Vec2::ZERO) / scale
}

#[derive(Resource)]
struct BallView {
    offset: Vec3,
    selection: Option<StableVoxelObjectRef>,
}

fn shows_kiln_route(w: &mut World, ball: WorldEntityId) -> bool {
    let created = format!("Clay ball #{} created.", ball.raw());
    let found = format!("Bring ball #{} here.", ball.raw());
    w.query::<(&Text, &InheritedVisibility, &ComputedNode)>().iter(w).any(|(text, visible, node)| {
        visible.get()
            && node.size().min_element() > 0.
            && (text.0.starts_with(&created) || text.0.starts_with(&found))
            && !text.0.contains("? > Island")
            && text.0.contains("Kiln")
    })
}

// Read the care banner itself, excluding tooltips, the name card and hidden text.
fn care_caption(w: &mut World) -> String {
    let (text, label, visible) = w
        .query_filtered::<(&Text, &AccessibilityNode, &InheritedVisibility), With<notice::Caption>>()
        .single(w)
        .unwrap();
    if !text.0.is_empty() {
        assert!(visible.get() && !label.is_hidden());
        assert_eq!(label.label(), Some(text.0.as_str()));
    }
    text.0.clone()
}

// The floating locator can show the same text as the card.
fn name_button(w: &mut World, name: &str) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (children, pose, visible) = w
        .query_filtered::<(&Children, &bevy::ui::UiGlobalTransform, &InheritedVisibility), With<status_hud::RenameButton>>()
        .single(w)
        .unwrap();
    assert!(
        visible.get() && children.iter().any(|e| w.get::<Text>(e).is_some_and(|t| t.0 == name)),
        "expected {name} on the selected creature's name button"
    );
    pose.affine().transform_point2(Vec2::ZERO) / scale
}

impl Walk {
    pub(super) fn workshop(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
        use Step::*;
        let hover = w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.and_then(|t| t.stable_id);
        let hand = scene(w).player_held_object();
        let dressing = scene(w).island_dressing_state().unwrap();
        let kiln = w.resource::<hearthling::ferracotta::kiln::Kiln>().active();
        let studio = w.resource::<bevy_ferracotta::StudioSession>().is_open();
        let wait = self.stage;
        if matches!(
            step,
            Visit | Born | TryEmptyName | CancelName | RetryName | TypeName | CorrectName | ConfirmName | Named
        ) {
            assert!(paused(w));
            assert_eq!(tick, self.entered, "visiting and naming the newborn must leave the clock stopped");
        }
        if matches!(
            step,
            HoverCreate
                | HoverCheckmark
                | CloseStudio(_)
                | DraftKept(_)
                | FindDraft(_)
                | Create(_)
                | Ball
                | BackToBall
                | HoverCancel
                | CancelledEdit
        ) {
            assert!(paused(w) && hand.is_none());
            assert_eq!(tick, self.entered, "Studio mouse input advanced the clock");
        }
        if matches!(step, Load | Unload | Reload(_) | Fire) {
            assert!(paused(w));
            assert_eq!(tick, self.entered, "only Fire may advance the clock");
            let egg = &dressing.eggs[&self.ball.unwrap().raw()];
            assert_eq!(dressing.eggs.len(), 1);
            assert_eq!(egg.hatch_at.raw(), tick + self.remaining);
            assert!(Arc::ptr_eq(egg.form.as_ref().unwrap(), self.design.as_ref().unwrap()));
        }
        let next = match step {
            Studio | Kiln => {
                assert!(!w.resource::<shaper::Tray>().active());
                assert!(!menu::is_open(w.resource::<menu::MenuState>()));
                assert!(paused(w) && !studio && !kiln);
                // Release each press and give the next page a layout pass.
                c.button = None;
                match self.frames {
                    1 => c.click(button(w, "?")),
                    4 => c.click(button(w, "Island")),
                    7 => {
                        if step == Studio {
                            shot(w, "12-workshop-guide");
                        }
                        c.click(control(w, if step == Studio { "Find Studio" } else { "Find Kiln" }));
                        return Stage::Workshop(if step == Studio { OpenStudio } else { OpenKiln });
                    }
                    _ => {}
                }
                return wait;
            }
            OpenStudio | OpenKiln => {
                c.button = None;
                assert!(paused(w) && !studio && !kiln, "finding a station must only frame it");
                assert_eq!(tick, self.entered);
                if self.frames < 4 {
                    return wait;
                }
                assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
                let (kind, height) = if step == OpenStudio { ("studio", 1.4) } else { ("egg_incubator_cradle", 0.7) };
                let target = position(w, station(w, kind) + Vec3::Y * height);
                let window = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap();
                c.at = window.size() * 0.5;
                assert!(target.distance(c.at) < window.height() * 0.04, "{kind} off center at {target:?}");
                // The centered cursor arrives in First on frame 5. Inspect a settled
                // PostUpdate pose before requesting the screenshot and the next press.
                let now = w.resource::<Time<Real>>().elapsed_secs_f64();
                if self.frames == 5 {
                    self.since = now;
                }
                if self.frames < 7 || now - self.since < 0.45 {
                    return wait;
                }
                let (camera, pose) = w
                    .query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>()
                    .single(w)
                    .unwrap();
                let ray = camera.viewport_to_world(pose, c.at).unwrap();
                let (_, wall) = hearthling::ferracotta::kiln::station_entry(scene(w), ray).expect("framed station");
                let pointed = w.query::<(&god_hand::HandPlayer, &Transform, &Visibility)>().single(w).is_ok_and(
                    |(rig, tf, vis)| {
                        let tip = rig.anchor(tf) - ray.origin;
                        let depth = tip.dot(*ray.direction);
                        *vis != Visibility::Hidden
                            && depth > 0.
                            && depth < wall
                            && (tip - depth * *ray.direction).length() < 0.01
                    },
                );
                if !pointed {
                    self.missed_cues.push(if step == OpenKiln {
                        "Hand did not point in front of the framed Kiln"
                    } else {
                        "Hand did not point in front of the framed Studio"
                    });
                }
                shot(w, if step == OpenKiln { "16-kiln" } else { "12-studio-found" });
                c.click(c.at);
                if step == OpenStudio {
                    Design
                } else {
                    Load
                }
            }
            Design => {
                c.button = None;
                if !studio || self.frames < 32 {
                    return wait;
                }
                assert!(dressing.eggs.is_empty());
                if let Some(card) = studio_source(w) {
                    let path_buf = card.path.clone();
                    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
                    w.write_message(FileDragAndDrop::DroppedFile { window, path_buf });
                }
                CardReady
            }
            CardReady => {
                assert!(studio && dressing.eggs.is_empty());
                if let Some(card) = studio_source(w) {
                    // Decoding runs asynchronously. Click only after the full
                    // family is installed, even when a card has a large mesh.
                    let bank = w.resource::<bevy_ferracotta::StudioFormBank>();
                    if bank.pack_for_save() != card.family {
                        return wait;
                    }
                    let family_digest = card.family.digest_hex();
                    if !studio_preview_ready(w) {
                        return wait;
                    }
                    eprintln!("Studio loaded editable family {family_digest}");
                }
                Preview
            }
            Preview => {
                // A Studio card can take another frame to replace the old mesh.
                if self.frames < 6 {
                    return wait;
                }
                shot(w, if w.contains_resource::<ClipSample>() { "13a-clip-sample" } else { "13-studio" });
                let bank = w.resource::<bevy_ferracotta::StudioFormBank>();
                let form = bank.get_form(bank.active_form);
                if w.contains_resource::<WorkshopCard>()
                    && form.design.rig.as_ref().is_some_and(|r| !r.animations.is_empty())
                {
                    c.click(button(w, "Rig"));
                    Joints
                } else {
                    HoverCreate
                }
            }
            Joints | Clips | Keyframe | RemovedKey(_) | RestoredKey => {
                c.button = None;
                assert!(studio && paused(w) && dressing.eggs.is_empty());
                if self.frames < 5 {
                    return wait;
                }
                match step {
                    Joints => {
                        c.click(button(w, "Clips"));
                        Clips
                    }
                    Clips => {
                        let bank = w.resource::<bevy_ferracotta::StudioFormBank>();
                        let form = bank.get_form(bank.active_form);
                        let clip = &form.design.rig.as_ref().unwrap().animations[0];
                        assert!(!clip.keys.is_empty());
                        if clip.name.chars().count() <= 18 {
                            assert!(button(w, &clip.name).is_finite());
                        }
                        eprintln!("previewing {} ({} keys) through the Rig tray", clip.name, clip.keys.len());
                        c.click(button(w, "Next key"));
                        Keyframe
                    }
                    Keyframe => {
                        assert!(button(w, "Show working pose").is_finite());
                        shot(w, "13b-rig-clip");
                        let bank = w.resource::<bevy_ferracotta::StudioFormBank>();
                        let form = bank.get_form(bank.active_form);
                        let clip = &form.design.rig.as_ref().unwrap().animations[0];
                        if clip.keys.len() < 2 {
                            c.click(button(w, "Build"));
                            return Stage::Workshop(HoverCreate);
                        }
                        let key = clip.keys.iter().find(|k| k.time > 0.).unwrap();
                        let family = &studio_source(w).unwrap().family;
                        let program = serde_json::to_vec(&serde_json::json!({
                            "version": 1, "expected_digest": family.digest_hex(), "form": bank.active_form,
                            "operations": [{"op": "rig", "edit": {"op": "delete_key", "name": clip.name, "time": key.time}}]
                        })).unwrap();
                        let edited = bevy_ferracotta::ferracotta_core::edit::apply(family, &program, |_| {
                            Err("unexpected part".into())
                        })
                        .unwrap();
                        assert!(edited.blueprint != *family, "deleting a key must change the clip");
                        std::fs::write(w.resource::<Run>().folder.join("mouse-clip.json"), program).unwrap();
                        c.click(button(w, "Delete key"));
                        RemovedKey(edited.blueprint.digest())
                    }
                    RemovedKey(expected) => {
                        let edited = studio_family(w);
                        assert_eq!(edited.digest(), expected, "mouse edit disagreed with the same CLI operation");
                        eprintln!("Studio mouse delete key family {}", edited.digest_hex());
                        let visible = |w: &mut World, label: &str| {
                            w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(t, v)| v.get() && t.0 == label)
                        };
                        assert!(visible(w, "No key here") && !visible(w, "Delete key"), "stale delete after edit");
                        shot(w, "13c-rig-edit");
                        c.tap(KeyCode::ControlLeft);
                        c.tap(KeyCode::KeyZ);
                        RestoredKey
                    }
                    RestoredKey => {
                        let restored = studio_family(w);
                        assert!(restored == studio_source(w).unwrap().family, "undo changed the source family");
                        eprintln!("Studio undo family {}", restored.digest_hex());
                        c.click(button(w, "Build"));
                        if w.remove_resource::<ClipSample>().is_some() {
                            Design
                        } else {
                            HoverCreate
                        }
                    }
                    _ => unreachable!(),
                }
            }
            HoverCreate | HoverCheckmark | HoverCancel => {
                c.button = None;
                if step == HoverCreate && self.frames < 3 {
                    return wait;
                }
                assert!(studio && kiln);
                assert_eq!(dressing.editing_ball, self.ball);
                assert_eq!(dressing.eggs.len(), usize::from(self.ball.is_some()));
                assert!(!w.contains_resource::<ClipSample>(), "animation sample must never enter the Kiln");

                // The opening notice can be identical to the checkmark tip. First
                // see the distinct Create ball hover after the notice expires.
                // Icon-only centers share the Create tile's 44-unit centerline.
                let create = button(w, "Create ball");
                let icon = |x| Vec2::new(x, 44.) * (create.y / 44.);
                let (at, tip) = match step {
                    HoverCreate => {
                        (create, "Make a new clay ball at this Studio. Keep the original unchanged.".to_owned())
                    }
                    HoverCheckmark => {
                        let tip = match self.ball {
                            Some(ball) => {
                                format!("Checkmark or Enter updates ball #{}. Create ball makes a copy.", ball.raw())
                            }
                            None => {
                                "Checkmark or Enter keeps a draft with your world. Create ball makes a copy.".into()
                            }
                        };
                        (icon(49.), tip)
                    }
                    HoverCancel => (icon(119.), "Cancel and discard changes".to_owned()),
                    _ => unreachable!(),
                };
                let moved = c.at != at;
                c.at = at;
                if moved || !revisit::visible(w, |s| s == tip) || (step == HoverCheckmark && !studio_preview_ready(w)) {
                    assert!(
                        w.resource::<Time<Real>>().elapsed_secs_f64() - self.since < 12.,
                        "Studio preview or hover missing at {at:?}: {tip}"
                    );
                    return wait;
                }
                if step == HoverCreate {
                    return Stage::Workshop(HoverCheckmark);
                }
                if step == HoverCancel {
                    shot(w, "14c-cancel-ball-edit");
                    c.click(c.at);
                    return Stage::Workshop(CancelledEdit);
                }
                let family = studio_family(w);
                if self.ball.is_some() {
                    assert!(self.design.as_deref() == Some(&family), "Studio reopened the wrong ball family");
                    shot(w, "14b-numbered-checkmark");
                    HoverCancel
                } else {
                    if let Some(card) = w.get_resource::<WorkshopCard>() {
                        assert!(family == card.family, "Studio changed the editable card");
                    }
                    shot(w, "13d-draft-checkmark");
                    let window = w.query_filtered::<Entity, With<PrimaryWindow>>().single(w).unwrap();
                    w.write_message(bevy::window::WindowCloseRequested { window });
                    CloseStudio(family.digest())
                }
            }
            CloseStudio(digest) => {
                c.button = None;
                if self.frames < 4 || studio || kiln {
                    return wait;
                }
                assert!(dressing.eggs.is_empty() && dressing.editing_ball.is_none());
                assert_eq!(dressing.studio_drafts[0].digest(), digest);
                assert!(revisit::visible(w, |s| s.contains("Quit without saving")));
                shot(w, "13d-studio-close");
                c.tap(KeyCode::Escape);
                DraftKept(digest)
            }
            DraftKept(digest) => {
                c.button = None;
                assert!(dressing.eggs.is_empty() && dressing.editing_ball.is_none());
                c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                if self.frames < 2 {
                    return wait;
                }
                assert!(!studio && !kiln);
                assert_eq!(scene(w).island_dressing_state().unwrap().studio_drafts[0].digest(), digest);
                shot(w, "13e-draft-kept");
                FindDraft(digest)
            }
            FindDraft(digest) => {
                c.button = None;
                assert!(!studio && !kiln && dressing.eggs.is_empty() && dressing.editing_ball.is_none());
                match self.frames {
                    1 => c.click(button(w, "?")),
                    4 => c.click(button(w, "Island")),
                    7 => {
                        assert!(revisit::visible(w, |s| s == "Find draft"));
                        assert!(!revisit::visible(w, |s| s == "Next draft"));
                        shot(w, "13e-find-draft");
                        c.click(control(w, "Find draft 1 of 1"));
                    }
                    12 => {
                        assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
                        assert_eq!(scene(w).island_dressing_state().unwrap().editing_ball, None);
                        assert!(
                            revisit::visible(w, |s| s.starts_with("Click the Studio to edit draft 1.")),
                            "the guide must confirm which draft the Studio will open"
                        );
                        shot(w, "13e-draft-found");
                        let center = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                        c.click(center);
                        return Stage::Workshop(Create(digest));
                    }
                    _ => {}
                }
                return wait;
            }
            Create(digest) => {
                c.button = None;
                assert!(dressing.eggs.is_empty() && dressing.editing_ball.is_none());
                if self.frames < 6 {
                    return wait;
                }
                assert!(studio && kiln, "clicking the Studio did not reopen the draft");
                if !studio_preview_ready(w) {
                    return wait;
                }
                assert!(!w.contains_resource::<ClipSample>(), "animation sample must never enter the Kiln");
                let family = studio_family(w);
                assert_eq!(family.digest(), digest, "reopening Studio lost the accepted draft");
                if let Some(card) = w.get_resource::<WorkshopCard>() {
                    assert!(family == card.family, "reopened draft differs from the editable card");
                }
                shot(w, "13f-reopened-draft");
                c.click(button(w, "Create ball"));
                Ball
            }
            Ball => {
                c.button = None;
                if studio || kiln || dressing.eggs.is_empty() {
                    return wait;
                }
                assert_eq!(dressing.eggs.len(), 1);
                let (&key, egg) = dressing.eggs.first_key_value().unwrap();
                self.ball = Some(WorldEntityId(key));
                self.remaining = egg.hatch_at.raw() - tick;
                self.design = Some(egg.form.clone().unwrap());
                if let Some(card) = w.get_resource::<WorkshopCard>() {
                    assert!(self.design.as_deref() == Some(&card.family), "created ball changed the editable family");
                }
                assert!(self.remaining > 8);
                eprintln!(
                    "created clay ball {key} at {:?}, {} ticks to awakening",
                    feet(w, WorldEntityId(key)),
                    self.remaining
                );
                GrabBall
            }
            GrabBall => {
                if self.frames < 4 {
                    return wait;
                }
                let ball = self.ball.unwrap();
                let body = scene(w).entity(ball).unwrap();
                let center = feet(w, ball) + Vec3::Y * body.radius;
                let projected = position(w, center);
                let window = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap();
                c.at = window.size() * 0.5;
                assert!(projected.distance(c.at) < window.height() * 0.04, "created ball off center at {projected:?}");
                let camera = w.query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
                let away = center - station(w, "studio");
                assert!((camera.translation - center).xz().dot(away.xz()) > 0., "Studio blocks the new ball");
                if self.frames == 4 {
                    return wait;
                }
                assert_eq!(hover, Some(ball));
                let offset = camera.translation - center;
                assert!(shows_kiln_route(w, ball));
                shot(w, "14-clay-ball");
                w.insert_resource(BallView {
                    offset,
                    selection: w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                });
                c.click(control(w, "Find Kiln"));
                DirectKiln
            }
            DirectKiln => {
                let ball = self.ball.unwrap();
                assert!(paused(w) && !studio && !kiln && hand.is_none());
                assert_eq!(tick, self.entered);
                assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                    w.resource::<BallView>().selection
                );
                assert!(dressing.editing_ball.is_none() && !scene(w).ball_at_kiln(ball));
                assert!(Arc::ptr_eq(dressing.eggs[&ball.raw()].form.as_ref().unwrap(), self.design.as_ref().unwrap()));
                if self.frames < 2 {
                    let input = w.resource::<status_hud::HudInput>();
                    assert!(input.pointer && input.held && input.action.is_none());
                    assert!(w.resource::<State>().captured);
                    // Keep holding after the button disappears, moving onto the world.
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                    if self.frames == 1 {
                        c.button = None;
                    }
                    return wait;
                }
                let target = position(w, station(w, "egg_incubator_cradle") + Vec3::Y * 0.7);
                let window = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap();
                assert!(target.distance(c.at) < window.height() * 0.04, "direct Find Kiln missed at {target:?}");
                if self.frames == 2 {
                    assert!(shows_kiln_route(w, ball));
                    assert!(!w
                        .query::<&status_hud::Control>()
                        .iter(w)
                        .any(|c| matches!(c, status_hud::Control::FindKiln(_))));
                    shot(w, "14a-direct-kiln");
                    return wait;
                }
                // Restore only the camera for the original interrupted carry and guide route.
                let view = w.remove_resource::<BallView>().unwrap();
                let center = feet(w, ball) + Vec3::Y * scene(w).entity(ball).unwrap().radius;
                aim(w, center, view.offset);
                BackToBall
            }
            BackToBall | CancelledEdit => {
                c.button = None;
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                c.at = size * 0.5;
                if self.frames < 4 {
                    return wait;
                }
                let ball = self.ball.unwrap();
                let dressing = scene(w).island_dressing_state().unwrap();
                assert!(!studio && !kiln && dressing.editing_ball.is_none());
                assert_eq!(dressing.eggs.len(), 1);
                let egg = &dressing.eggs[&ball.raw()];
                assert_eq!(egg.hatch_at.raw(), tick + self.remaining);
                assert!(Arc::ptr_eq(egg.form.as_ref().unwrap(), self.design.as_ref().unwrap()));
                assert_eq!(hover, Some(ball));
                if step == BackToBall {
                    // Click the exposed Studio wall above the ball, leaving the camera
                    // and the original direct Find Kiln and interrupted carry intact.
                    c.click(size * Vec2::new(0.5, 0.30));
                    return Stage::Workshop(HoverCreate);
                }
                regressions::check_ball_position(w, ball);
                shot(w, "14d-ball-after-cancel");
                c.click(c.at);
                BagBall
            }
            BagBall => {
                if hand.is_none() {
                    return wait;
                }
                assert_eq!(hand, self.ball);
                c.tap(KeyCode::KeyX);
                WaitBag
            }
            WaitBag => {
                c.button = None;
                let ball = self.ball.unwrap();
                assert!(hand.is_none() && scene(w).entity(ball).is_none());
                assert!(!dressing.eggs.contains_key(&ball.raw()));
                assert_eq!(dressing.satchel[&ball.raw()].awakening_remaining(), Some(self.remaining));
                if self.frames == 0 {
                    c.tap(KeyCode::Space);
                }
                if tick < self.entered + 5 {
                    return wait;
                }
                assert!(!paused(w));
                c.tap(KeyCode::Space);
                if shows_kiln_route(w, ball)
                    || w.query::<&status_hud::Control>().iter(w).any(|c| matches!(c, status_hud::Control::FindKiln(_)))
                {
                    self.missed_cues.push("Kiln steps still shown for a packed ball");
                }
                shot(w, "15-paused-ball");
                SpeakAfterStorage
            }
            SpeakAfterStorage => {
                // Storing the selected object removes the speaking spot too.
                // Do this entirely through ordinary input while the clock is stopped.
                assert!(paused(w));
                assert!(w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.is_none());
                match self.frames {
                    0 => c.tap(KeyCode::Escape),
                    2 => {
                        assert!(!w.resource::<State>().drawer.open);
                        c.tap(KeyCode::Enter);
                    }
                    4 => {
                        assert!(w.resource::<ProductionConversationLineageUiState>().blocks_world_shortcuts());
                        c.keys.extend([(KeyCode::KeyH, Some('h')), (KeyCode::KeyI, Some('i'))]);
                    }
                    6 => {
                        c.tap(KeyCode::Enter);
                        return Stage::Workshop(KeepDraft);
                    }
                    _ => {}
                }
                return wait;
            }
            KeepDraft => {
                if self.frames < 3 {
                    return wait;
                }
                let state = w.resource::<ProductionConversationLineageUiState>();
                assert_eq!(state.speech_input_cue(), SpeechInputCue::MissingSpot);
                assert!(speech_entry_text(state).starts_with("hi|"));
                c.at = button(w, "Keep draft");
                if self.frames == 3 {
                    return wait;
                }
                shot(w, "15a-missing-spot");
                c.click(c.at);
                ReopenSpeech
            }
            ReopenSpeech => {
                c.button = None;
                let speech = w.resource::<ProductionConversationLineageUiState>();
                assert!(paused(w));
                if let Some((id, _)) = speech.last_player_emission {
                    assert_eq!(Some(id), self.utterance.as_ref().map(|u| u.utterance_id.raw()), "draft spoke itself");
                }
                match self.frames {
                    3 => {
                        assert!(!speech.blocks_world_shortcuts());
                        c.tap(KeyCode::Home);
                    }
                    5 => {
                        assert_eq!(
                            w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().kind,
                            StableVoxelRefKind::Creature
                        );
                        c.tap(KeyCode::Enter);
                    }
                    8 => {
                        assert!(speech.blocks_world_shortcuts());
                        assert_eq!(crate::production_conversation_lineage_ui::speech_entry_text(speech), "hi|");
                        c.tap(KeyCode::Escape);
                    }
                    11 => {
                        assert!(!speech.blocks_world_shortcuts());
                        c.tap(KeyCode::KeyX);
                        return Stage::Workshop(Retrieve);
                    }
                    _ => {}
                }
                return wait;
            }
            Retrieve => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(paused(w));
                let ball = self.ball.unwrap();
                assert_eq!(dressing.satchel[&ball.raw()].awakening_remaining(), Some(self.remaining));
                eprintln!("stored ball {ball:?} still has {} ticks at tick {tick}", self.remaining);
                let number = format!("Take #{} ", ball.raw());
                c.at = control(w, &number);
                assert_eq!(c.at, control(w, "Awakening paused"));
                if self.frames == 3 {
                    return wait;
                }
                shot(w, "15a-numbered");
                c.click(c.at);
                Pin
            }
            Pin => {
                c.button = None;
                let ball = self.ball.unwrap();
                assert_eq!(hand, Some(ball));
                assert!(!dressing.satchel.contains_key(&ball.raw()));
                assert_eq!(dressing.eggs[&ball.raw()].hatch_at.raw() - tick, self.remaining);
                let village = scene(w).village_snapshot();
                let p = village.pieces.values().find(|p| p.kind == "egg_incubator_cradle").unwrap();
                let offset = Quat::from_rotation_y(p.yaw) * Vec3::Z * (p.extent()[1] + 0.55);
                let destination = ground(w, p.x + offset.x, p.z + offset.z);
                if self.frames == 0 {
                    aim(w, destination, Vec3::new(0.3, 4., 5.));
                    return wait;
                }
                if self.frames < 4 {
                    return wait;
                }
                c.at = position(w, destination);
                if self.frames < 6 {
                    return wait;
                }
                if !w
                    .query::<(&Text, &InheritedVisibility)>()
                    .iter(w)
                    .any(|(text, visible)| visible.get() && text.0.contains("load it") && text.0.contains("Kiln"))
                {
                    self.missed_cues.push("no next step for the retrieved ball");
                }
                shot(w, "15b-retrieved");
                c.click(c.at);
                PlaceBall
            }
            PlaceBall => {
                c.button = None;
                assert!(hand.is_none());
                let p = feet(w, self.ball.unwrap());
                assert!(!kiln, "setting a ball on the ground must not enter a workshop");
                let village = scene(w).village_snapshot();
                assert!(village
                    .pieces
                    .values()
                    .any(|piece| piece.kind == "egg_incubator_cradle" && piece.distance(p.x, p.z) <= 0.8));
                eprintln!("retrieved and placed clay ball at {p:.3?}");
                Kiln
            }
            Load => {
                c.button = None;
                if !kiln || self.frames < 6 {
                    return wait;
                }
                assert!(!studio && dressing.editing_ball.is_none(), "opening the Kiln must not load a ball");
                let number = format!(" #{} ", self.ball.unwrap().raw());
                assert!(
                    w.query::<&AccessibilityNode>()
                        .iter(w)
                        .any(|a| a.label().is_some_and(|s| s.contains(&number) && s.ends_with("1 / 1"))),
                    "wrong ball before manual Load"
                );
                c.at = button(w, "Load ball");
                if self.frames == 6 {
                    return wait;
                }
                c.click(c.at);
                Unload
            }
            Reload(loaded_position) => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let ball = self.ball.unwrap();
                assert!(kiln && !studio && dressing.editing_ball.is_none());
                assert!(scene(w).ball_at_kiln(ball));
                assert_eq!(feet(w, ball).to_array().map(f32::to_bits), loaded_position);
                regressions::check_ball_position(w, ball);
                let number = format!(" #{} ", ball.raw());
                assert!(w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(text, visible)| {
                    visible.get() && text.0.contains(&number) && text.0.ends_with("Unloaded. Ball left in place.")
                }));
                c.at = button(w, "Load ball");
                if self.frames == 3 {
                    return wait;
                }
                shot(w, "16b-unloaded");
                c.click(c.at);
                Fire
            }
            Unload | Fire => {
                c.button = None;
                if dressing.editing_ball != self.ball || self.frames < 3 {
                    return wait;
                }
                let ball = self.ball.unwrap();
                assert!(scene(w).ball_at_kiln(ball));
                regressions::check_ball_position(w, ball);
                if let Some(card) = w.get_resource::<WorkshopCard>() {
                    let name = card.family.name.trim().chars().take(30).collect::<String>();
                    let mut nodes = w.query::<&AccessibilityNode>();
                    assert!(nodes.iter(w).any(|a| a
                        .label()
                        .is_some_and(|s| s.starts_with(&name) && s.ends_with("loaded. Fire to awaken."))));
                    assert!(nodes.iter(w).any(|a| a.label() == Some("Load selected clay ball") && a.is_disabled()));
                    assert!(nodes
                        .iter(w)
                        .any(|a| a.label() == Some("Fire the Kiln to awaken the creature") && !a.is_disabled()));
                }
                if step == Unload {
                    c.at = button(w, "Unload");
                    if self.frames == 3 {
                        return wait;
                    }
                    c.click(c.at);
                    return Stage::Workshop(Reload(feet(w, ball).to_array().map(f32::to_bits)));
                }
                // Use the left side of Fire, where the old centered Close
                // button caught the second press of a double-click.
                let fire = button(w, "Fire");
                c.at = fire - (control(w, "Close the Kiln") - fire) * 0.35;
                if self.frames == 3 {
                    return wait;
                }
                shot(w, "17-loaded");
                c.click(c.at);
                Awaken
            }
            Awaken => {
                c.button = None;
                if self.frames == 2 {
                    assert!(kiln);
                    let skip = button(w, "Skip");
                    assert_eq!(skip, control(w, "Skip the awakening scene"));
                    assert!(skip.x > c.at.x, "Skip crossed the Fire target");
                    c.click(c.at);
                }
                let markers = [(0.28, "18-lit"), (2.8, "19-form"), (5.8, "19b-breath"), (7.04, "20-awake")];
                if let (Some(&(at, name)), Some(clock)) =
                    (markers.get(self.shots), hearthling::ferracotta::birth::review_clock(w))
                {
                    if clock >= at {
                        shot(w, name);
                        self.shots += 1;
                    }
                }
                if kiln || tick <= self.entered {
                    return wait;
                }
                assert_eq!(self.shots, markers.len());
                assert!(paused(w));
                assert_eq!(tick, self.entered + 2, "expected one hatch and one publication tick");
                let dressing = scene(w).island_dressing_state().unwrap();
                assert!(dressing.eggs.is_empty() && dressing.editing_ball.is_none());
                let newborn =
                    scene(w).organism_registry().iter().find(|r| r.birth_tick().raw() > self.entered).unwrap();
                let child = newborn.organism_id();
                self.birth = Some(child);
                assert_eq!(dressing.clay_forms.get(&child.raw()), self.design.as_ref());
                let frame = &w.resource::<LiveBrainPresentationFrameResource>().current;
                assert!(frame.object(self.ball.unwrap()).is_none());
                assert!(frame.organism(newborn.world_entity_id()).is_some());
                assert_eq!(runtime(w).residency_summary().resident_count, 5);
                eprintln!("fired {:?}, admitted GPU resident {child:?} with matching Studio form", self.ball);
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap();
                assert_eq!(selected.stable_id, Some(newborn.world_entity_id()), "Kiln lost the newborn portrait");
                Visit
            }
            Visit => {
                if self.frames < 3 {
                    return wait;
                }
                let welcome = care_caption(w);
                if !(welcome.contains("portrait") && welcome.contains("find") && welcome.contains("rename")) {
                    self.missed_cues.push("newborn welcome did not explain finding and naming");
                }
                click_portrait(w, c);
                Born
            }
            Born => {
                c.button = None;
                if self.frames < 12 {
                    return wait;
                }
                assert_eq!(w.query::<&Fvr04ProductionCreatureVisualMarker>().iter(w).count(), 5);
                if w.contains_resource::<WorkshopCard>() {
                    verify_rendered_card(w, self.birth.unwrap());
                }
                let child = scene(w).organism_registry().get(self.birth.unwrap()).unwrap().world_entity_id();
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert!(follow.enabled && follow.target_stable_id == Some(child), "portrait did not find newborn");
                let cue = care_caption(w);
                if !cue.contains("rename") || cue.contains("find") {
                    self.missed_cues.push("Find did not advance to naming the newborn");
                }
                shot(w, "21-newborn");
                let label = scene(w).entity(child).unwrap().label.clone();
                assert_ne!(label, NEWBORN_NAME);
                c.click(name_button(w, &label));
                TryEmptyName
            }
            TryEmptyName => {
                c.button = None;
                // Input runs before the banner and composer update their nodes.
                if self.frames == 0 {
                    return wait;
                }
                assert_eq!(speech_entry_text(w.resource()), "|");
                assert!(care_caption(w).is_empty());
                c.at = confirm_name_button(w);
                c.tap(KeyCode::Enter);
                CancelName
            }
            CancelName => {
                assert!(speech_entry_text(w.resource()).contains("Choose a name."));
                assert!(care_caption(w).is_empty());
                c.tap(KeyCode::Escape);
                RetryName
            }
            RetryName => {
                if self.frames < 3 {
                    return wait;
                }
                let cue = care_caption(w);
                if !cue.contains("rename") || cue.contains("find") {
                    self.missed_cues.push("cancelling name entry lost the newborn naming cue");
                }
                let child = scene(w).organism_registry().get(self.birth.unwrap()).unwrap().world_entity_id();
                let label = scene(w).entity(child).unwrap().label.clone();
                c.click(name_button(w, &label));
                TypeName
            }
            TypeName => {
                c.button = None;
                let state = w.resource::<ProductionConversationLineageUiState>();
                assert!(state.captures_menu_input());
                assert_eq!(speech_entry_text(state), "|", "typing should replace the generated name");
                c.keys.extend([
                    (KeyCode::KeyC, Some('C')),
                    (KeyCode::KeyI, Some('i')),
                    (KeyCode::KeyN, Some('n')),
                    (KeyCode::KeyD, Some('d')),
                    (KeyCode::KeyR, Some('r')),
                ]);
                CorrectName
            }
            CorrectName => {
                assert_eq!(speech_entry_text(w.resource()), "Cindr|");
                c.tap(KeyCode::Backspace);
                c.keys.extend([(KeyCode::KeyE, Some('e')), (KeyCode::KeyR, Some('r'))]);
                c.at = confirm_name_button(w);
                ConfirmName
            }
            ConfirmName => {
                assert_eq!(speech_entry_text(w.resource()), format!("{NEWBORN_NAME}|"));
                assert!(care_caption(w).is_empty());
                shot(w, "21a-naming");
                c.click(c.at);
                Named
            }
            Named => {
                // Allow the release to clear input capture and the HUD to show the new caption.
                c.button = None;
                if self.frames < 2 {
                    return wait;
                }
                let state = w.resource::<ProductionConversationLineageUiState>();
                assert!(!state.blocks_world_shortcuts());
                assert_eq!(state.speech_input_cue(), SpeechInputCue::None);
                assert_eq!(
                    state.last_player_emission.map(|(id, _)| id),
                    self.utterance.as_ref().map(|u| u.utterance_id.raw()),
                    "naming sent speech"
                );
                let child = scene(w).organism_registry().get(self.birth.unwrap()).unwrap().world_entity_id();
                assert_eq!(scene(w).entity(child).unwrap().label, NEWBORN_NAME);
                assert!(name_button(w, NEWBORN_NAME).is_finite());
                let cue = care_caption(w);
                if !cue.contains(NEWBORN_NAME)
                    || !cue.contains("Resume")
                    || !cue.contains("rub side to side")
                    || !cue.contains("pet")
                    || cue.contains("find")
                    || cue.contains("rename")
                {
                    self.missed_cues.push("confirmed newborn name did not advance to paused care");
                }
                shot(w, "21b-named");
                authority(w);
                return Stage::Save;
            }
        };
        Stage::Workshop(next)
    }
}

pub(super) fn verify_rendered_card(w: &mut World, child: OrganismId) {
    let mut query = w
        .query_filtered::<(&Fvr04ProductionCreatureVisualMarker, &CreatureBlueprintComponent), With<CreatureVisualRig>>(
        );
    let (_, skin) = query.iter(w).find(|(m, _)| m.organism_id == child).expect("newborn rig");
    let card = &w.resource::<WorkshopCard>().family;
    let forms = &scene(w).island_dressing_state().unwrap().clay_forms;
    assert!(
        forms.get(&child.raw()).is_some_and(|family| family.as_ref() == card),
        "saved family differs from the card"
    );
    assert!(card.variants.as_ref().unwrap().baby.as_ref() == &skin.blueprint, "rendered newborn differs from the card");
    eprintln!(
        "Verified organism {} family {} and rendered baby {}",
        child.raw(),
        card.digest_hex(),
        skin.blueprint.digest_hex()
    );
}

mod regressions;
