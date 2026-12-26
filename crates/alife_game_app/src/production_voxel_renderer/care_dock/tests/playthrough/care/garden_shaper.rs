use super::*;
use alife_world::orchard::OrchardGesture;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Pouch,
    Plant,
    Leaves,
    Water,
    Fruit,
    Harvest,
    PickUp,
    Store,
    Stored,
    Open,
    Build,
    Rotate,
    FireBuilding,
    Paths,
    StartPath,
    EndPath,
    Undo,
    Redo,
    Sculpt,
    Raise,
    Close,
}

pub(super) fn finish(w: &World, x: f32) -> Option<u8> {
    scene(w).village_snapshot().terrain.finish.get(&alife_world::shaping::at(x, 195.)).copied()
}

impl Walk {
    pub(super) fn garden_shaper(&mut self, step: Step, w: &mut World, c: &mut Controls) -> Stage {
        use Step::*;
        let hover = w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.and_then(|t| t.stable_id);
        let hand = scene(w).player_held_object();
        let dressing = scene(w).island_dressing_state().unwrap();
        let wait = self.stage;
        let next = match step {
            Pouch => {
                let dock = w.resource::<State>();
                assert!(dock.garden_armed && dock.garden_cursor.is_some());
                if self.frames < 2 {
                    return wait;
                }
                c.tap(KeyCode::KeyU);
                Plant
            }
            Plant => {
                let beds = &scene(w).ecology().orchard_beds;
                assert_eq!(beds.len(), 1);
                eprintln!("sown {:?}", beds[0]);
                Leaves
            }
            Leaves => {
                let b = scene(w).ecology().orchard_beds[0];
                if b.gesture(scene(w).tick()) != OrchardGesture::Water {
                    return wait;
                }
                shot(w, "08-orchard");
                c.tap(KeyCode::KeyU);
                Water
            }
            Water => {
                let bed = scene(w).ecology().orchard_beds[0];
                assert!(bed.watered);
                eprintln!("watered {bed:?}");
                Fruit
            }
            Fruit => {
                let bed = scene(w).ecology().orchard_beds[0];
                if scene(w).orchard_gesture(bed.tile) != Some(OrchardGesture::Pick) {
                    return wait;
                }
                c.tap(KeyCode::Space);
                Harvest
            }
            Harvest => {
                assert!(paused(w));
                if self.frames < 2 {
                    return wait;
                }
                shot(w, "09-ripe");
                c.tap(KeyCode::KeyU);
                PickUp
            }
            PickUp => {
                let fruit = scene(w).ecology().orchard_beds[0].last_fruit.unwrap();
                assert_eq!(scene(w).entity(fruit).unwrap().kind, WorldObjectKind::Food);
                self.fruit = Some(fruit);
                if self.frames == 0 {
                    aim(w, feet(w, fruit), Vec3::new(0.4, 3., 3.8));
                    return wait;
                }
                if self.frames < 3 {
                    return wait;
                }
                c.at = position(
                    w,
                    live_food_projection::care_object_center(
                        scene(w).entity(fruit).unwrap(),
                        true,
                        w.resource::<creature_grounding::RenderedTerrainSurface>(),
                    ),
                );
                Store
            }
            Store => {
                if self.frames == 0 {
                    assert_eq!(hover, self.fruit);
                    c.button = Some(MouseButton::Left);
                    return wait;
                }
                if hand.is_none() {
                    return wait;
                }
                assert_eq!(hand, self.fruit);
                c.tap(KeyCode::KeyX);
                Stored
            }
            Stored => {
                c.button = None;
                let fruit = self.fruit.unwrap();
                assert!(
                    hand.is_none() && scene(w).entity(fruit).is_none() && dressing.satchel.contains_key(&fruit.raw())
                );
                if self.frames < 3 {
                    return wait;
                }
                eprintln!("stored harvested {fruit:?}");
                shot(w, "10-satchel");
                c.tap(KeyCode::KeyX);
                Open
            }
            Open => {
                let here = ground(w, 89., 193.);
                aim(w, here, Vec3::new(0.2, 15., 11.));
                c.tap(KeyCode::F9);
                Build
            }
            Build => {
                assert!(w.resource::<shaper::Tray>().active());
                if self.frames < 4 {
                    return wait;
                }
                c.click(button(w, "Chime arch"));
                Rotate
            }
            Rotate => {
                if self.frames == 0 {
                    c.button = None;
                    c.tap(KeyCode::KeyR);
                    return wait;
                }
                let world = scene(w);
                let piece = (83..=94)
                    .flat_map(|x| (189..=192).map(move |z| (x, z)))
                    .map(|(x, z)| alife_world::Piece {
                        kind: "wind_chime_arch".into(),
                        x: x as f32,
                        z: z as f32,
                        yaw: std::f32::consts::PI / 12.,
                        scale: 1.,
                        born: 0,
                    })
                    .find(|p| world.preview_piece(p, None).is_ok())
                    .expect("building site");
                self.building = world.village_snapshot().latest() + 1;
                c.click(position(w, ground(w, piece.x, piece.z)));
                FireBuilding
            }
            FireBuilding => {
                let village = scene(w).village_snapshot();
                let built = &village.pieces[&self.building];
                assert_eq!(built.kind, "wind_chime_arch");
                assert!((built.yaw - std::f32::consts::PI / 12.).abs() < 0.001);
                if village.progress(self.building) < 1. {
                    return wait;
                }
                eprintln!("constructed {} {built:?}", self.building);
                c.button = None;
                shot(w, "11-arch");
                Paths
            }
            Paths => {
                c.click(button(w, "Paths"));
                StartPath
            }
            StartPath => {
                if self.frames == 0 {
                    c.button = None;
                    return wait;
                }
                self.before = Some(scene(w).village_snapshot());
                c.click(position(w, ground(w, 86., 195.)));
                EndPath
            }
            EndPath => {
                // A single quick drag. The cursor reaches the far end on
                // release, before the next periodic brush sample.
                assert_eq!(finish(w, 86.), Some(1));
                c.at = position(w, ground(w, 92., 195.));
                c.button = None;
                Undo
            }
            Undo => {
                for i in 0..=12 {
                    let x = 86. + i as f32 * 0.5;
                    assert_eq!(finish(w, x), Some(1), "gap at x={x}");
                }
                eprintln!("brick path continuous 86..92 at z=195");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                Redo
            }
            Redo => {
                assert_eq!(
                    self.before.as_ref().unwrap().terrain.finish,
                    scene(w).village_snapshot().terrain.finish,
                    "one undo should restore the entire stroke"
                );
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyY);
                Sculpt
            }
            Sculpt => {
                assert_eq!(finish(w, 92.), Some(1));
                c.click(button(w, "Sculpt"));
                Raise
            }
            Raise => {
                if self.frames == 0 {
                    c.button = None;
                    return wait;
                }
                let here = ground(w, 91., 191.);
                self.height = here.y;
                c.click(position(w, here));
                Close
            }
            Close => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let h = ground(w, 91., 191.).y;
                eprintln!("raised terrain height {} -> {h}, path endpoint {:?}", self.height, finish(w, 92.));
                assert!(h > self.height);
                shot(w, "12-path-terrain");
                c.tap(KeyCode::Escape);
                return Stage::Workshop(workshop::Step::Studio);
            }
        };
        Stage::Garden(next)
    }
}
