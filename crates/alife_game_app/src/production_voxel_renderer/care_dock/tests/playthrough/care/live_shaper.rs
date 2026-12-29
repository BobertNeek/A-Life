//! Replay a short Studio click at normal speed with the live tick worker.
//! Check actual projected meshes on screen, independently of save state.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Resume,
    Open,
    Card,
    Aim,
    Blocked,
    Preview,
    Release,
    Foundation,
    Complete,
    Ready,
    Enter,
    Editor,
    Return,
    Reopen,
    Undo,
    Redo,
    Remove,
    Paths,
    Paint,
    Check,
    Restore,
    FrameKiln,
    Roof,
    RemovedKiln,
    RestoredKiln,
}

pub(super) fn pictures(w: &mut World, labels: &[&str]) {
    let mut portraits = Vec::new();
    for label in labels {
        let (_, parent, _) = w
            .query::<(&Text, &ChildOf, &InheritedVisibility)>()
            .iter(w)
            .find(|(t, _, v)| v.get() && t.0 == *label)
            .unwrap_or_else(|| panic!("missing {label} card"));
        let mut todo = vec![parent.parent()];
        let mut images = Vec::new();
        while let Some(entity) = todo.pop() {
            if let Some(children) = w.get::<Children>(entity) {
                todo.extend(children.iter());
            }
            let Some(image) = w.get::<ImageNode>(entity) else { continue };
            let node = w.get::<ComputedNode>(entity).expect("portrait layout");
            assert!(w.get::<InheritedVisibility>(entity).is_some_and(|vis| vis.get()), "hidden {label} portrait");
            assert!(node.size().min_element() > 0., "collapsed {label} portrait");
            let pixels =
                w.resource::<Assets<Image>>().get(&image.image).unwrap_or_else(|| panic!("unloaded {label} portrait"));
            assert_eq!((pixels.width(), pixels.height()), (240, 192), "{label}");
            assert!(!images.contains(&image.image.id()), "repeated {label} layer");
            images.push(image.image.id());
        }
        // Mixed combines the same pictures used on the individual cards.
        if *label == "Mixed" {
            assert_eq!(images.len(), 3, "missing Mixed planting layers");
        } else {
            assert_eq!(images.len(), 1, "expected a single {label} portrait");
            assert!(!portraits.contains(&images[0]), "duplicate portrait for {label}");
            portraits.push(images[0]);
        }
    }
    eprintln!("loaded visible portraits {labels:?}");
}

fn studio(w: &mut World, piece: &alife_world::Piece) -> bool {
    let Some((root, _, _)) = w
        .query::<(Entity, &Name, &GlobalTransform)>()
        .iter(w)
        .find(|(_, n, t)| n.as_str() == "studio" && t.translation().xz().distance(Vec2::new(piece.x, piece.z)) < 0.02)
    else {
        return false;
    };
    let mut todo = vec![root];
    while let Some(e) = todo.pop() {
        if w.get::<Mesh3d>(e).is_some() && w.get::<InheritedVisibility>(e).is_some_and(|v| v.get()) {
            return true;
        }
        if let Some(children) = w.get::<Children>(e) {
            todo.extend(children.iter());
        }
    }
    false
}

fn site(w: &World) -> alife_world::Piece {
    let world = scene(w);
    [89, 88, 90, 87, 91, 86, 92, 85, 93]
        .into_iter()
        .flat_map(|x| (189..=193).rev().map(move |z| (x, z)))
        .map(|(x, z)| alife_world::Piece {
            kind: "studio".into(),
            x: x as f32,
            z: z as f32,
            yaw: 0.,
            scale: 1.,
            born: 0,
        })
        .find(|p| world.preview_piece(p, None).is_ok())
        .expect("clear Studio site next to the path")
}

// An island can deliver a clutch during construction. Inherited artwork
// can also be present on an ordinary egg. A new Studio ball, in contrast,
// always has a founder genome, regardless of its artwork.
fn check_no_studio_ball(w: &World, step: Step) {
    let island = scene(w).island_dressing_state().unwrap();
    assert!(island.editing_ball.is_none(), "unexpected reservation at {step:?}");
    for (&id, egg) in &island.eggs {
        assert!(
            egg.genome.provenance.ordinary_birth && egg.genome.parent_genome_ids.len() == 2,
            "unexpected founder ball {id} at {step:?}"
        );
        eprintln!("{step:?}: egg {id} inherited from two parents, due at {}", egg.hatch_at.raw());
    }
}

fn path(w: &World, finish: u8) {
    let drawn = w.resource::<creature_grounding::SelectedTerrain>().0.surface().relief();
    for x in 86..=92 {
        let key = alife_world::shaping::at(x as f32, 195.);
        assert_eq!(garden_shaper::finish(w, x as f32), Some(finish));
        assert_eq!(drawn.finish.get(&key), Some(&finish), "stale path projection at {x}");
    }
}

impl Walk {
    pub(super) fn live_shaper(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
        use Step::*;
        let wait = Stage::LiveShaper(step);
        if !matches!(step, Resume | Open | Enter | Editor | Return) {
            assert!(!paused(w));
            assert_eq!(
                w.resource::<Fvr05ProductionUxStateResource>().settings.playback_mode(),
                crate::ProductionRunMode::OneX
            );
            assert!(w.resource::<shaper::Tray>().active());
        }
        let next = match step {
            Resume => {
                if self.frames < 5 {
                    return wait;
                }
                assert!(paused(w));
                let here = ground(w, 89., 193.);
                aim(w, here, Vec3::new(0.2, 15., 11.));
                c.at = Vec2::new(960., 540.);
                c.tap(KeyCode::Space);
                Open
            }
            Open => {
                if tick < self.entered + 3 {
                    return wait;
                }
                assert!(!paused(w));
                c.tap(KeyCode::F9);
                Card
            }
            Card => {
                if self.frames < 5 {
                    return wait;
                }
                pictures(w, &["Pavilion", "Shrine", "Kiln", "Studio", "Sundial", "Chime arch"]);
                shot(w, "34-live-cards");
                c.click(button(w, "Studio"));
                Aim
            }
            Aim => {
                c.button = None;
                if self.frames < 2 {
                    return wait;
                }
                let v = scene(w).village_snapshot();
                let arch = v
                    .pieces
                    .values()
                    .find(|p| {
                        p.kind == "wind_chime_arch" && (82.5..94.5).contains(&p.x) && (188.5..192.5).contains(&p.z)
                    })
                    .expect("saved chime arch");
                c.click(position(w, ground(w, arch.x, arch.z)));
                self.before = Some(v);
                Blocked
            }
            Blocked => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                assert_eq!(scene(w).village_snapshot().latest(), self.before.as_ref().unwrap().latest());
                if !revisit::visible(w, |s| s.starts_with("Can't place here. Overlaps")) {
                    self.missed_cues.push("blocked Studio placement omitted the overlap reason");
                }
                shot(w, "34b-live-blocked");
                let p = site(w);
                c.at = position(w, ground(w, p.x, p.z));
                Preview
            }
            Preview => {
                if self.frames < 4 {
                    return wait;
                }
                assert!(revisit::visible(w, |s| s.contains("Studio") && s.contains("Click to place")));
                assert!(!revisit::visible(w, |s| s.starts_with("Can't place here.")));
                shot(w, "35-live-preview");
                c.click(c.at);
                Release
            }
            Release => {
                c.button = None;
                c.at = position(w, ground(w, 95., 195.));
                let v = scene(w).village_snapshot();
                self.building = v.latest();
                assert_eq!(v.latest(), self.before.as_ref().unwrap().latest() + 1);
                assert_eq!(v.pieces[&self.building].kind, "studio");
                assert!(v.progress(self.building) < 1.);
                Foundation
            }
            Foundation => {
                if self.frames < 4 {
                    return wait;
                }
                let v = scene(w).village_snapshot();
                assert!(v.progress(self.building) < 1.);
                assert!(studio(w, &v.pieces[&self.building]), "the Studio foundation disappeared while playing");
                if !revisit::visible(w, |s| s.starts_with("Studio placed.")) {
                    self.missed_cues.push("no placement confirmation after short Studio click");
                }
                shot(w, "36-live-foundation");
                Complete
            }
            Complete => {
                let v = scene(w).village_snapshot();
                assert_eq!(v.latest(), self.building);
                if v.progress(self.building) < 1. || tick < self.entered + 3 {
                    return wait;
                }
                assert!(studio(w, &v.pieces[&self.building]), "finished Studio missing");
                eprintln!("Studio {} finished at 1x after {} live ticks", self.building, tick - self.entered);
                let p = &v.pieces[&self.building];
                c.at = position(w, ground(w, p.x, p.z));
                self.before = Some(v);
                Ready
            }
            Ready => {
                if self.frames < 4 {
                    return wait;
                }
                if !revisit::visible(w, |s| s.contains("Studio") && s.contains("Esc then click to use")) {
                    self.missed_cues.push("finished Studio gave no way out of Move");
                }
                shot(w, "37-live-studio");
                c.tap(KeyCode::Escape);
                Enter
            }
            Enter => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(!w.resource::<shaper::Tray>().active());
                check_no_studio_ball(w, step);
                let p = &self.before.as_ref().unwrap().pieces[&self.building];
                c.click(position(w, ground(w, p.x, p.z) + Vec3::Y * 1.3));
                Editor
            }
            Editor => {
                c.button = None;
                if self.frames < 24 || !w.resource::<bevy_ferracotta::StudioSession>().is_open() {
                    return wait;
                }
                assert!(paused(w), "Studio should pause a running world by default");
                check_no_studio_ball(w, step);
                shot(w, "37b-entered-new-studio");
                // Centre of the visible X in Studio's 1280 by 760 design space.
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                c.click(Vec2::new(119., 44.) * (size.x / 1280.).min(size.y / 760.));
                Return
            }
            Return => {
                c.button = None;
                if self.frames < 4 || w.resource::<bevy_ferracotta::StudioSession>().is_open() || tick <= self.entered {
                    return wait;
                }
                assert!(!paused(w));
                check_no_studio_ball(w, step);
                c.tap(KeyCode::F9);
                Reopen
            }
            Reopen => {
                if self.frames < 3 {
                    return wait;
                }
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                Undo
            }
            Undo | Redo | Remove => {
                if self.frames < 4 {
                    return wait;
                }
                let present = step == Redo;
                let p = &self.before.as_ref().unwrap().pieces[&self.building];
                assert_eq!(scene(w).village_snapshot().pieces.contains_key(&self.building), present);
                assert_eq!(studio(w, p), present, "stale Studio after {step:?}");
                if step == Remove {
                    c.click(button(w, "Paths"));
                    Paths
                } else {
                    c.tap(KeyCode::ControlLeft);
                    if step == Undo {
                        shot(w, "38-live-undo");
                        c.tap(KeyCode::KeyY);
                        Redo
                    } else {
                        c.tap(KeyCode::KeyZ);
                        Remove
                    }
                }
            }
            Paths => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                c.click(button(w, "Stone"));
                Paint
            }
            Paint => {
                c.button = None;
                if self.frames < 2 {
                    return wait;
                }
                path(w, 1);
                c.click(position(w, ground(w, 86., 195.)));
                Check
            }
            Check => {
                c.at = position(w, ground(w, 92., 195.));
                c.button = None;
                if self.frames < 5 {
                    return wait;
                }
                path(w, 2);
                shot(w, "39-live-stone");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                Restore
            }
            Restore => {
                if self.frames < 4 {
                    return wait;
                }
                path(w, 1);
                shot(w, "40-live-brick");
                FrameKiln
            }
            FrameKiln => {
                // At the normal field angle the ground under the Kiln roof
                // is inside the Studio behind it. Target the actual foreground.
                let village = scene(w).village_snapshot();
                let (&id, p) = village.pieces.iter().find(|(_, p)| p.kind == "egg_incubator_cradle").unwrap();
                let y = scene(w).terrain().unwrap().surface().bed_height(p.x, p.z).unwrap();
                let target = Vec3::new(p.x, y + 1.4 * p.scale, p.z);
                let camera = island::field_view(target - Vec3::Y * 0.70);
                aim(w, target, camera.translation - target);
                self.before = Some(village);
                self.building = id;
                c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                c.tap(KeyCode::Delete);
                Roof
            }
            Roof => {
                if self.frames < 8 {
                    return wait;
                }
                let (camera, pose) = w
                    .query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>()
                    .single(w)
                    .unwrap();
                let ray = camera.viewport_to_world(pose, c.at).unwrap();
                let d = *ray.direction;
                let behind = scene(w)
                    .terrain()
                    .unwrap()
                    .surface()
                    .ray_hit(Vec3f::new(ray.origin.x, ray.origin.y, ray.origin.z), Vec3f::new(d.x, d.y, d.z), 4000.)
                    .unwrap();
                let village = self.before.as_ref().unwrap();
                assert!(
                    village.pieces.values().any(|p| p.kind == "studio" && p.distance(behind.x, behind.z) <= 0.),
                    "lost the overlapping roof view, terrain intersection {behind:?}"
                );
                shot(w, "41-foreground-kiln");
                assert!(
                    revisit::visible(w, |s| s.contains("Kiln") && s.contains("Click to remove")),
                    "Remove did not point to the foreground Kiln"
                );
                c.click(c.at);
                RemovedKiln
            }
            RemovedKiln => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let before = self.before.as_ref().unwrap();
                let v = scene(w).village_snapshot();
                assert!(!v.pieces.contains_key(&self.building));
                assert_eq!(v.pieces.len() + 1, before.pieces.len());
                assert!(v.pieces.iter().all(|(i, p)| before.pieces.get(i) == Some(p)));
                shot(w, "42-kiln-removed");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                RestoredKiln
            }
            RestoredKiln => {
                if self.frames < 5 {
                    return wait;
                }
                assert_eq!(scene(w).village_snapshot().pieces, self.before.as_ref().unwrap().pieces);
                eprintln!("Kiln roof selected over the Studio and restored with one Undo");
                shot(w, "43-kiln-restored");
                authority(w);
                return Stage::Done;
            }
        };
        Stage::LiveShaper(next)
    }
}
