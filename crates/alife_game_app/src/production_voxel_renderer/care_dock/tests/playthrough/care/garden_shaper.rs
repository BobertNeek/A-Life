use super::*;
use alife_world::orchard::{OrchardBed, OrchardGesture};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    SelectSoil,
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

fn planted_bed(w: &World, tile: VoxelTileCoord) -> OrchardBed {
    scene(w)
        .ecology()
        .orchard_beds
        .iter()
        .copied()
        .find(|bed| bed.tile == tile)
        .unwrap_or_else(|| panic!("planted bed missing at {tile:?}"))
}

// Island v2 starts with authored orchard beds, so KeyU on a creature returns to
// the existing garden. Pick clear unplanted nursery soil outside the Shaper area
// (z <= 187) with open neighbor tiles for harvest landing, then select it with a
// real ground click before sowing.
fn sowable_plot(world: &HeadlessWorld, origin: Vec3) -> VoxelTileCoord {
    const SIDES: [(i32, i32); 8] = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)];
    let objects = world.object_snapshot_map();
    let cx = origin.x.floor() as i32;
    let cz = origin.z.floor() as i32;
    let mut candidates = Vec::new();
    for dz in -8..=8 {
        for dx in -8..=8 {
            let tile = VoxelTileCoord::new(cx + dx, cz + dz);
            if tile.z > 187 || world.orchard_gesture(tile) != Some(OrchardGesture::Sow) {
                continue;
            }
            let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
            if world.island_water_at(x, z).is_some() {
                continue;
            }
            let clear_center =
                objects.values().all(|o| o.consumed || (o.position.x - x).hypot(o.position.z - z) > o.radius + 1.0);
            if !clear_center {
                continue;
            }
            let clear_sides = SIDES
                .into_iter()
                .filter(|&(sx, sz)| {
                    let side = VoxelTileCoord::new(tile.x + sx, tile.z + sz);
                    let (nx, nz) = (side.x as f32 + 0.5, side.z as f32 + 0.5);
                    world.orchard_gesture(side) == Some(OrchardGesture::Sow)
                        && world.island_water_at(nx, nz).is_none()
                        && objects.values().all(|o| {
                            o.consumed
                                || o.kind == WorldObjectKind::Agent
                                || (o.position.x - nx).hypot(o.position.z - nz) > o.radius + 0.45
                        })
                })
                .count();
            if clear_sides >= 4 {
                candidates.push(((x - origin.x).hypot(z - origin.z), tile));
            }
        }
    }
    candidates
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(|(_, tile)| tile)
        .expect("no clear sowable nursery soil outside Shaper zone")
}

impl Walk {
    pub(super) fn garden_shaper(&mut self, step: Step, w: &mut World, c: &mut Controls) -> Stage {
        use Step::*;
        let hover = w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.and_then(|t| t.stable_id);
        let hand = scene(w).player_held_object();
        let dressing = scene(w).island_dressing_state().unwrap();
        let wait = self.stage;
        let next = match step {
            SelectSoil => {
                assert!(paused(w));
                let tile = *self.bed.get_or_insert_with(|| {
                    self.beds_before = scene(w).ecology().orchard_beds.len();
                    sowable_plot(scene(w), feet(w, self.who.unwrap().1))
                });
                let soil = ground(w, tile.x as f32 + 0.5, tile.z as f32 + 0.5);
                if self.frames == 0 {
                    aim(w, soil, Vec3::new(0.3, 4.5, 5.0));
                    return wait;
                }
                if self.frames < 3 {
                    return wait;
                }
                if self.frames == 3 {
                    c.at = position(w, soil);
                    return wait;
                }
                if self.frames == 4 {
                    assert_eq!(
                        w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered,
                        Some(orchard::selected_soil(tile))
                    );
                    c.click(c.at);
                    return wait;
                }
                c.button = None;
                Pouch
            }
            Pouch => {
                let tile = self.bed.unwrap();
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
                assert_eq!(selected, Some(orchard::selected_soil(tile)));
                assert!(matches!(
                    orchard::plan(scene(w), selected),
                    orchard::Plan::Soil(t, OrchardGesture::Sow) if t == tile
                ));
                c.tap(KeyCode::KeyU);
                Plant
            }
            Plant => {
                let tile = self.bed.unwrap();
                let beds = &scene(w).ecology().orchard_beds;
                assert_eq!(beds.len(), self.beds_before + 1);
                let bed = planted_bed(w, tile);
                assert!(!bed.watered && bed.last_fruit.is_none());
                eprintln!("sown {bed:?}");
                c.tap(KeyCode::Space);
                Leaves
            }
            Leaves => {
                let b = planted_bed(w, self.bed.unwrap());
                if b.gesture(scene(w).tick()) != OrchardGesture::Water {
                    return wait;
                }
                assert!(!paused(w));
                shot(w, "08-orchard");
                c.tap(KeyCode::KeyU);
                Water
            }
            Water => {
                let bed = planted_bed(w, self.bed.unwrap());
                assert!(bed.watered);
                eprintln!("watered {bed:?}");
                Fruit
            }
            Fruit => {
                let bed = planted_bed(w, self.bed.unwrap());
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
                let fruit = planted_bed(w, self.bed.unwrap()).last_fruit.unwrap();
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

#[test]
fn starter_island_selects_clear_nursery_soil_outside_shaper_zone() {
    let center = alife_world::NURSERY_CENTER;
    let released = Vec3::new(96.650, 9.954, 183.005);
    let mut world = alife_world::HeadlessScenarioBuilder::new(SEED)
        .agent("walker", OrganismId(1), Vec3f::new(released.x - center.x, released.z - center.z, 0.))
        .build()
        .unwrap();
    world.enable_island_v2_for_new_game().unwrap();
    let before = world.ecology().orchard_beds.len();
    assert!(before > 0, "island v2 starts with authored orchard beds");

    // Pressing KeyU while a creature is selected returns to the existing garden
    // rather than arming a fresh soil cursor.
    let id = world.entity_id("walker").unwrap();
    let creature_tile = VoxelTileCoord::new(released.x.floor() as i32, released.z.floor() as i32);
    let creature_ref = StableVoxelObjectRef {
        kind: StableVoxelRefKind::Creature,
        stable_id: Some(id),
        chunk: VoxelChunkCoord::for_tile(16, creature_tile),
        tile: Some(creature_tile),
    };
    assert!(matches!(orchard::plan(&world, Some(creature_ref)), orchard::Plan::Return(_)));

    // Selecting clear unplanted nursery soil yields Plan::Soil(tile, Sow) and
    // sows a new bed without colliding with the Shaper zone (z >= 189).
    let tile = sowable_plot(&world, released);
    assert!(tile.z <= 187, "selected soil {tile:?} overlaps Shaper zone");
    assert!(matches!(
        orchard::plan(&world, Some(orchard::selected_soil(tile))),
        orchard::Plan::Soil(t, OrchardGesture::Sow) if t == tile
    ));
    let mut armed = false;
    assert_eq!(orchard::aim(&mut armed, true, false, Some(tile)), Some(tile));
    assert!(!armed);
    assert_eq!(world.tend_orchard(tile).unwrap(), alife_world::orchard::OrchardReceipt::Sown);
    assert_eq!(world.ecology().orchard_beds.len(), before + 1);
    let bed = world.ecology().orchard_beds.iter().copied().find(|b| b.tile == tile).unwrap();
    assert!(!bed.watered && bed.last_fruit.is_none());
}
