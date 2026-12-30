use super::*;
use alife_world::orchard::{OrchardBed, OrchardGesture};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    SelectSoil,
    Pouch,
    Retry,
    ClearGround,
    Plant,
    FindReady(OrchardBed),
    Ready(OrchardBed),
    BackToSeed(OrchardBed),
    Survey(OrchardBed),
    Point(OrchardBed),
    Marked(OrchardBed),
    Visit(OrchardBed),
    Arrive(OrchardBed),
    Leaves,
    Water,
    Fruit,
    Harvest,
    PickEdge,
    PickUp,
    VisitNeighbour { landed: [u32; 3], body: WorldEntityId, from: [u32; 3] },
    VisitPear([u32; 3]),
    Store,
    Stored,
    TakePear,
    ReturnPear,
    Open,
    Build,
    ZoomOut,
    Browse { plants: bool, page: usize, back: bool },
    Rotate,
    FireBuilding,
    ResumeBuilding,
    MoveBuilding,
    SetBuilding,
    FinishBuilding,
    RestoreBuilding(WorldEntityId, u8),
    Paths,
    StartPath,
    EndPath,
    Undo,
    Redo,
    Sculpt,
    Raise,
    RampStart(bool),
    RampEnd(bool),
    Graded,
    RampRestored,
    SelectPour,
    EmptyHand,
    Scooped,
    Poured(u32),
    RecoverClay(u32),
    CheckRestored(bool),
    SelectPool,
    Pool,
    PondPage(usize),
    PlantLotus,
    YoungLotus(u64),
    SculptPond(Lotus),
    PondTools(Lotus),
    PaintPond(Lotus),
    ReturnToGrow(Lotus),
    InspectLotus(Lotus),
    HoldLotus(Lotus),
    TendLotus(u64),
    LotusBulb(u64),
    UndoWater(u64, WorldEntityId),
    UndoDrain(u64, WorldEntityId),
    RemovePool(u64, WorldEntityId),
    PaveSlope,
    ReselectBrick,
    EraseCard,
    EraseSlope(bool),
    CheckSlope(bool),
    ChooseRamp,
    Soil,
    Planted(u64),
    Seedling(u64),
    Tend(u64),
    ReturnGrow(u64),
    InspectOak(u64),
    AimStem(u64),
    HoldStem(u64),
    Branches(u64),
    Growing(u64),
    Crown(u64),
    Mature(u64),
    Grown(u64),
    ReleaseOak(Acorn),
    DriftFromRoot(Acorn),
    RevisitOak(Acorn),
    FindAcorn(Acorn),
    LiftAcorn(Acorn),
    DragAcorn(Acorn),
    InterruptedAcorn(Acorn, [u32; 3], [u32; 2], Option<WorldEntityId>),
    Dropped(Acorn, Option<WorldEntityId>),
    FocusCrop(Acorn, [u32; 3], Option<WorldEntityId>),
    UndoTree(Acorn, [u32; 3]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Acorn {
    tree: u64,
    id: WorldEntityId,
    key: alife_world::PhysicalTrackingKey,
}

// Keep the hill snapshot in Walk::before for the original pool Undo checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Lotus {
    pad: u64,
    root: [u32; 2],
    progress: u32,
    refill: bool,
}

impl Lotus {
    fn check(self, w: &World, wet: bool) -> f32 {
        let world = scene(w);
        let v = world.village_snapshot();
        let plant = v.pieces.get(&self.pad).unwrap_or_else(|| panic!("lost {self:?}"));
        assert_eq!(plant.kind, "lotus_pad_bloom");
        assert_eq!([plant.x, plant.z].map(f32::to_bits), self.root, "moved {self:?}");
        assert_eq!(v.latest(), self.pad, "tending planted another piece beside {self:?}");
        assert_eq!(world.island_water_at(plant.x, plant.z).is_some(), wet, "wrong water at {plant:?}");
        let growth = v.progress(self.pad);
        if !wet {
            assert_eq!(growth, f32::from_bits(self.progress), "dry Lotus {} grew or reset", self.pad);
        }
        assert!(
            growth < 1. && world.entity_id(&format!("village-fruit-{}", self.pad)).is_none(),
            "premature bulb or maturity at {growth} for {self:?}"
        );
        growth
    }

    fn shot(self, w: &mut World, name: &'static str) {
        let at = Vec2::from_array(self.root.map(f32::from_bits));
        let (root, _, _) = w
            .query::<(Entity, &Name, &GlobalTransform)>()
            .iter(w)
            .find(|(_, n, t)| n.as_str() == "lotus_pad_bloom" && t.translation().xz().distance(at) < 0.01)
            .unwrap_or_else(|| panic!("{name}: missing Lotus {} at {at:?}", self.pad));
        let mut todo = vec![root];
        while let Some(e) = todo.pop() {
            if w.get::<Mesh3d>(e).is_some() && w.get::<InheritedVisibility>(e).is_some_and(|v| v.get()) {
                shot(w, name);
                return;
            }
            if let Some(children) = w.get::<Children>(e) {
                todo.extend(children.iter());
            }
        }
        panic!("{name}: no visible Lotus mesh at {at:?}");
    }
}

// Click the bottom of the visible landing tag, where its diamond points.
// Compare in window coordinates against the same food projection used by the hand.
fn acorn_tip(w: &mut World, id: WorldEntityId) -> Vec2 {
    assert!(revisit::visible(w, |s| s == "Hearth acorn"), "missing acorn in hand view");
    let window = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap();
    let (scale, size) = (window.scale_factor(), window.size());
    let (_, pose, node, _, _) = w
        .query::<(&Name, &bevy::ui::UiGlobalTransform, &ComputedNode, &InheritedVisibility, &Children)>()
        .iter(w)
        .find(|(name, _, n, vis, children)| {
            name.as_str() == "Grow landing"
                && vis.get()
                && !n.is_empty()
                && children.iter().any(|e| w.get::<Text>(e).is_some_and(|t| t.0 == "Hearth acorn"))
        })
        .expect("visible Hearth acorn landing tag");
    let tip = pose.affine().transform_point2(Vec2::Y * node.size().y * 0.5) / scale;
    let center = live_food_projection::care_object_center(
        scene(w).entity(id).unwrap(),
        true,
        w.resource::<creature_grounding::RenderedTerrainSurface>(),
    );
    let projected = position(w, center);
    assert!(tip.cmpge(Vec2::ZERO).all() && tip.cmplt(size).all());
    assert!(tip.distance(projected) < 2., "marker {tip:?} missed acorn {id:?} at {projected:?}");
    tip
}

// Stay west of the Studio search area and the brick path, in the same oak shot.
fn acorn_spot(w: &mut World) -> Vec2 {
    let (cam, pose) =
        w.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
    let view = cam.logical_viewport_rect().unwrap();
    let world = scene(w);
    let objects = world.object_snapshot_map();
    let village = world.village_snapshot();
    for x in (78..=81).rev() {
        for z in (189..=194).rev() {
            let (x, z) = (x as f32 + 0.5, z as f32 + 0.5);
            if world.terrain().unwrap().walkable(x, z)
                && world.island_water_at(x, z).is_none()
                && village.pieces.values().all(|p| p.distance(x, z) > 0.8)
                && objects.values().all(|o| o.consumed || (o.position.x - x).hypot(o.position.z - z) > o.radius + 0.8)
            {
                let Ok(pixel) = cam.world_to_viewport(pose, ground(w, x, z)) else { continue };
                let uv = (pixel - view.min) / view.size();
                if (0.12..0.88).contains(&uv.x) && (0.15..0.80).contains(&uv.y) {
                    return pixel;
                }
            }
        }
    }
    panic!("no open ground in the oak view west of Studio")
}

fn check_harvest(w: &World, acorn: Acorn) -> Vec3 {
    let world = scene(w);
    assert!(world.player_held_object().is_none() && w.resource::<god_hand::HandInteraction>().held.is_none());
    let object = world.entity(acorn.id).expect("gathered acorn vanished");
    assert_eq!(object.tracking_key, acorn.key);
    assert_eq!(object.kind, WorldObjectKind::Food);
    assert!(!object.consumed && object.carried_by.is_none());
    let food = world.island_food(acorn.id).unwrap();
    assert_eq!(food.variety, alife_world::FoodVariety::HearthAcorn);
    assert!(food.stage == alife_world::FoodStage::Fresh && food.bites_left > 0);
    let p = feet(w, acorn.id);
    assert!((p.y - ground(w, p.x, p.z).y).abs() < 0.01, "bad set-down at {p:?}");
    p
}

pub(super) fn finish(w: &World, x: f32) -> Option<u8> {
    scene(w).village_snapshot().terrain.finish.get(&alife_world::shaping::at(x, 195.)).copied()
}

fn visible_hint(w: &mut World, phrase: &str) -> bool {
    revisit::visible(w, |s| s.contains(phrase))
}

fn path_view(w: &mut World) {
    let here = ground(w, 89., 193.);
    aim(w, here, Vec3::new(0.2, 15., 11.));
}

// Scale the focus height and camera offset together. Pulling back for the
// crown then leaves the root under the held pointer without dragging Grow.
fn oak_view(w: &mut World, tree: u64, distance: f32) {
    let village = scene(w).village_snapshot();
    let oak = &village.pieces[&tree];
    let root = ground(w, oak.x, oak.z);
    aim(w, root + Vec3::Y * (0.085 * distance), Vec3::new(0.04, 0.52, 0.85) * distance);
}

fn check_oak(w: &mut World, tree: u64, name: &str) {
    let village = scene(w).village_snapshot();
    let oak = &village.pieces[&tree];
    let mut roots = w.query::<(Entity, &Name, &Transform)>();
    let (root, _, pose) = roots
        .iter(w)
        .find(|(_, label, pose)| {
            label.as_str() == "hearth_oak" && pose.translation.xz().distance(Vec2::new(oak.x, oak.z)) < 0.01
        })
        .expect("oak at planted position");
    assert_eq!(pose.scale, Vec3::splat(oak.scale), "scaled the whole tree instead of growing it");
    let mut todo = vec![root];
    let mut shoot = false;
    let mut canopy = None;
    while let Some(e) = todo.pop() {
        if let Some(children) = w.get::<Children>(e) {
            todo.extend(children.iter());
        }
        if !w.get::<InheritedVisibility>(e).is_some_and(|vis| vis.get()) {
            continue;
        }
        let Some(mesh) = w.get::<Mesh3d>(e) else { continue };
        if w.get::<Name>(e).is_some_and(|n| n.as_str() == "Seedling") {
            shoot = true;
        }
        if w.get::<bevy::gltf::GltfMeshName>(e).is_some_and(|n| n.0.starts_with("Canopy_")) {
            canopy = Some(mesh.0.clone());
        }
    }
    match name {
        "12a-seedling" => assert!(shoot, "missing first leaves"),
        "12a-crown" => {
            let mesh = canopy.expect("missing developing crown");
            assert!(mesh.path().is_none(), "mature tree shown before its time");
            let mesh = w.resource::<Assets<Mesh>>().get(&mesh).unwrap();
            let Some(bevy::mesh::VertexAttributeValues::Float32x3(points)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
            else {
                panic!()
            };
            let open = points.as_chunks::<7>().0.iter().filter(|p| p[0] != p[1]).count();
            eprintln!("oak {tree} has {open} open leaf sprays of {}", points.len() / 7);
            assert!(open > 0);
        }
        "12b-acorn" => {
            assert!(!shoot && canopy.is_some_and(|m| m.path().is_some()), "did not restore the original crown")
        }
        _ => {}
    }
}

fn oak_shot(w: &mut World, tree: u64, name: &'static str) {
    let village = scene(w).village_snapshot();
    assert_eq!(village.latest(), tree, "Grow planted a second tree");
    eprintln!("{name}: oak {tree} at {:.2}% grown", village.progress(tree) * 100.);
    check_oak(w, tree, name);
    shot(w, name);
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

// Use the same accessible action on the labeled and compact versions of the survey.
fn survey_button(w: &mut World, label: &str) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (_, pose, _) = w
        .query::<(&AccessibilityNode, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find(|(a, _, v)| v.get() && a.label() == Some(label) && !a.is_hidden() && !a.is_disabled())
        .unwrap_or_else(|| panic!("no available survey button {label}"));
    pose.affine().transform_point2(Vec2::ZERO) / scale
}

// Click a visible marker in the terrain image, independent of the map's
// pick projection. The starter orchard's last two beds are the two
// southernmost pins in the rightmost column, in tile order.
fn penultimate_pin(w: &mut World) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let (_, image, node, pose, _) = w
        .query::<(&Name, &ImageNode, &ComputedNode, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .find(|(name, _, _, _, v)| v.get() && name.as_str() == "Orchard terrain survey")
        .unwrap();
    let chart = w.resource::<Assets<Image>>().get(&image.image).unwrap();
    let pixels = chart.data.as_deref().unwrap();
    let (width, height) = (chart.width() as usize, chart.height() as usize);
    let ink = |x: usize, y: usize| {
        let i = (x + y * width) * 4;
        pixels[i..i + 3] == [90, 70, 52]
    };
    let mut pins = Vec::new();
    for x in 8..width - 8 {
        for y in 8..height - 8 {
            if ink(x - 8, y) && ink(x + 8, y) && ink(x, y - 8) && ink(x, y + 8) {
                pins.push((x, y));
            }
        }
    }
    assert!(pins.len() >= 2, "no distinct neighbouring bed markers");
    let (x, y) = pins[pins.len() - 2];
    let uv = Vec2::new((x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32);
    pose.affine().transform_point2((uv - Vec2::splat(0.5)) * node.size()) / scale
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
        if let FindReady(target) | Ready(target) | BackToSeed(target) | Survey(target) | Point(target)
        | Marked(target) | Visit(target) | Arrive(target) = step
        {
            assert!(paused(w) && hand.is_none() && w.resource::<god_hand::HandInteraction>().held.is_none());
            assert_eq!(scene(w).tick(), planted_bed(w, self.bed.unwrap()).cycle_started);
            assert_eq!(planted_bed(w, target.tile), target);
            assert_eq!(scene(w).ecology().orchard_beds.len(), self.beds_before + 1);
        }
        let next = match step {
            SelectSoil => {
                assert!(paused(w));
                // This click used to build a raised bed right through a post.
                let tile = VoxelTileCoord::new(98, 182);
                self.beds_before = scene(w).ecology().orchard_beds.len();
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
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
                assert_eq!(selected, Some(orchard::selected_soil(VoxelTileCoord::new(98, 182))));
                assert!(matches!(orchard::plan(scene(w), selected), orchard::Plan::Choose));
                c.tap(KeyCode::KeyU);
                Retry
            }
            Retry => {
                let dock = w.resource::<State>();
                assert!(dock.garden_armed && dock.hand_focus.is_none() && dock.framing.is_none());
                assert_eq!(scene(w).ecology().orchard_beds.len(), self.beds_before);
                if self.frames == 0 {
                    c.click(c.at);
                    return wait;
                }
                c.button = None;
                ClearGround
            }
            ClearGround => {
                assert!(w.resource::<State>().garden_armed);
                assert_eq!(scene(w).ecology().orchard_beds.len(), self.beds_before);
                let tile = *self.bed.get_or_insert_with(|| sowable_plot(scene(w), feet(w, self.who.unwrap().1)));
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
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered,
                    Some(orchard::selected_soil(tile))
                );
                if self.frames < 6 {
                    return wait;
                }
                assert_eq!(w.query_filtered::<Entity, With<orchard::fx::SoilPreview>>().iter(w).count(), 1);
                shot(w, "07b-planting");
                c.click(c.at);
                Plant
            }
            Plant => {
                c.button = None;
                let tile = self.bed.unwrap();
                assert!(!w.resource::<State>().garden_armed);
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                    Some(orchard::selected_soil(tile))
                );
                let beds = &scene(w).ecology().orchard_beds;
                assert_eq!(beds.len(), self.beds_before + 1);
                let bed = planted_bed(w, tile);
                assert!(!bed.watered && bed.last_fruit.is_none());
                if self.frames < 2 {
                    return wait;
                }
                assert!(paused(w) && visible_hint(w, "Pear planted. Resume to let it sprout."));
                shot(w, "07b-seed-paused");
                eprintln!("sown {bed:?}");
                assert!(self.beds_before > 0);
                click_hud(w, c, status_hud::Control::Garden);
                FindReady(bed)
            }
            FindReady(seed) => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let world = scene(w);
                let beds = &world.ecology().orchard_beds;
                let start = beds.iter().position(|b| b.tile == seed.tile).unwrap();
                let (ready, tip) = (1..beds.len())
                    .find_map(|n| {
                        let i = (start + n) % beds.len();
                        let verb = match world.orchard_gesture(beds[i].tile)? {
                            OrchardGesture::Water => "water",
                            OrchardGesture::Pick => "pick",
                            _ => return None,
                        };
                        Some((beds[i], format!("Next ready · Bed {} to {verb}", i + 1)))
                    })
                    .expect("a starter bed is ready");
                c.at = survey_button(w, &tip);
                if self.frames < 7 {
                    return wait;
                }
                assert!(revisit::visible(w, |s| s == tip), "missing hover tip {tip}");
                shot(w, "07b-next-ready");
                c.click(c.at);
                Ready(ready)
            }
            Ready(bed) => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let world = scene(w);
                let action = match world.orchard_gesture(bed.tile) {
                    Some(OrchardGesture::Water) => "Ready to water",
                    Some(OrchardGesture::Pick) => "Ready to pick",
                    other => panic!("the survey changed the bed {other:?}"),
                };
                let beds = &world.ecology().orchard_beds;
                let index = beds.iter().position(|b| b.tile == bed.tile).unwrap() + 1;
                let caption = format!("Bed {index} of {}  ·  {action}", beds.len());
                let start = beds.iter().position(|b| Some(b.tile) == self.bed).unwrap();
                let neighbour = beds[(start + beds.len() - 1) % beds.len()];
                assert!(revisit::visible(w, |s| s == caption), "missing {caption}");
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                    Some(orchard::selected_soil(self.bed.unwrap()))
                );
                eprintln!("browsed {caption} without tending or travelling");
                shot(w, "07b-ready-bed");
                c.tap(KeyCode::Escape);
                BackToSeed(neighbour)
            }
            BackToSeed(neighbour) => {
                // Back out through the Sanctuary, then reopen from the seed.
                if self.frames == 3 {
                    assert!(menu::is_open(w.resource::<menu::MenuState>()));
                    c.tap(KeyCode::Escape);
                }
                if self.frames < 6 {
                    return wait;
                }
                assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                    Some(orchard::selected_soil(self.bed.unwrap()))
                );
                // Visit a real starter bed first. A stale selection or a stationary
                // camera must not pass the trip back to the newly planted seed.
                Survey(neighbour)
            }
            Survey(target) => {
                if self.frames == 0 {
                    click_hud(w, c, status_hud::Control::Garden);
                    return wait;
                }
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                assert!(menu::is_open(w.resource::<menu::MenuState>()));
                let back = Some(target.tile) == self.bed;
                c.click(survey_button(w, if back { "Next planted bed" } else { "Previous planted bed" }));
                if back {
                    Visit(target)
                } else {
                    Point(target)
                }
            }
            Point(target) => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let beds = &scene(w).ecology().orchard_beds;
                assert_eq!(beds.last(), Some(&target));
                let count = beds.len();
                assert!(visible_hint(w, &format!("Bed {count} of {count}  ·  ")));
                // Aim at the adjacent pin found in the actual painted survey. Hover must
                // describe that hit without moving the destination of Visit Bed.
                c.at = penultimate_pin(w);
                if self.frames < 6 {
                    return wait;
                }
                let hint = format!("Bed {} · ", count - 1);
                assert!(
                    revisit::visible(w, |s| s.starts_with(&hint) && s.contains("Click to select")),
                    "hover should identify the next bed before changing selection"
                );
                shot(w, "07c-bed-hover");
                c.click(c.at);
                Marked(target)
            }
            Marked(target) => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let count = scene(w).ecology().orchard_beds.len();
                assert!(
                    visible_hint(w, &format!("Bed {} of {count}  ·  ", count - 1)),
                    "clicking an adjacent orchard pin did not mark that bed"
                );
                assert!(!visible_hint(w, "Click to select"), "the old hover survived selecting its own bed");
                eprintln!("marked a neighbouring bed with a map click");
                shot(w, "07c-orchard");
                c.click(survey_button(w, "Next planted bed"));
                Visit(target)
            }
            Visit(target) => {
                c.button = None;
                // Wait for navigation and the live bed summary to agree.
                c.at = survey_button(w, "Visit the marked bed");
                if self.frames < 2 {
                    return wait;
                }
                let beds = &scene(w).ecology().orchard_beds;
                let index = beds.iter().position(|b| b.tile == target.tile).unwrap() + 1;
                let prefix = format!("Bed {index} of {}  ·  ", beds.len());
                let caption = w
                    .query::<(&Text, &InheritedVisibility)>()
                    .iter(w)
                    .find_map(|(text, visible)| (visible.get() && text.0.starts_with(&prefix)).then_some(&text.0))
                    .expect("the map identifies the current bed");
                eprintln!("selected survey {caption}");
                if Some(target.tile) == self.bed {
                    assert!(caption.ends_with("Seeds planted"));
                    shot(w, "07c-garden-survey");
                }
                c.click(c.at);
                Arrive(target)
            }
            Arrive(target) => {
                c.button = None;
                if self.frames < 2 {
                    return wait;
                }
                assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                    Some(orchard::selected_soil(target.tile))
                );
                let dock = w.resource::<State>();
                if dock.hand_focus.is_some() || dock.framing.is_some() {
                    assert!(self.frames < 180, "camera never settled on {target:?}");
                    return wait;
                }
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                let soil = ground(w, target.tile.x as f32 + 0.5, target.tile.z as f32 + 0.5);
                let center = position(w, soil + Vec3::Y * 0.44);
                assert!(center.distance(size * 0.5) < size.y * 0.20, "missed {target:?} at {center:?}");
                if Some(target.tile) != self.bed {
                    return Stage::Garden(Survey(planted_bed(w, self.bed.unwrap())));
                }
                assert!(!target.watered && target.last_fruit.is_none());
                assert!(paused(w) && visible_hint(w, "Resume to let the pear sprout."));
                shot(w, "07d-bed-return");
                c.tap(KeyCode::Space);
                Leaves
            }
            Leaves => {
                let b = planted_bed(w, self.bed.unwrap());
                if b.gesture(scene(w).tick()) != OrchardGesture::Water {
                    return wait;
                }
                assert!(!paused(w));
                // Leave the hand exactly where Visit Bed put it, even off the wood.
                // The live action now takes precedence over the earlier visit cue.
                assert!(!visible_hint(w, "Resume to let the pear sprout."));
                if !visible_hint(w, "Click the water drop on the toolbar") {
                    if scene(w).tick().raw() < b.cycle_started.raw() + 120 {
                        return wait;
                    }
                    self.missed_cues.push("no watering hint after visiting the sprouting bed");
                }
                shot(w, "08-orchard");
                c.tap(KeyCode::KeyU);
                Water
            }
            Water => {
                let bed = planted_bed(w, self.bed.unwrap());
                assert!(bed.watered);
                if self.frames < 2 {
                    return wait;
                }
                assert!(!paused(w) && visible_hint(w, "Watered. Hold the pear"));
                shot(w, "08a-watered");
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
                if self.frames < 3 {
                    return wait;
                }
                if !visible_hint(w, "Click the pear on the toolbar") {
                    self.missed_cues.push("no harvest hint after visiting the ripening bed");
                }
                shot(w, "08b-ready");
                PickEdge
            }
            PickEdge => {
                assert!(paused(w));
                let tile = self.bed.unwrap();
                let soil = ground(w, tile.x as f32 + 0.5, tile.z as f32 + 0.5);
                // Select beside the garden, then return via an outer plant.
                // The latter ray hits a different terrain tile behind the wood.
                let bed = Some(orchard::selected_soil(tile));
                let picked = w.resource::<Fvr03ProductionVoxelSelectionResource>();
                match self.frames {
                    0 => {
                        let outside = ground(w, soil.x - 1.38, soil.z);
                        c.at = position(w, outside);
                    }
                    1 => {
                        assert_ne!(picked.hovered, bed, "bed took the adjacent ground");
                        c.click(c.at);
                    }
                    2 | 5 => c.button = None,
                    3 => {
                        assert_ne!(picked.selected, bed);
                        c.at = position(w, soil + Vec3::new(-0.76, 0.22, 0.12));
                    }
                    4 => {
                        assert_eq!(picked.hovered, bed, "missed plant at the edge of the bed");
                        c.click(c.at);
                    }
                    6 => assert_eq!(picked.selected, bed, "release lost the selected bed"),
                    _ => {}
                }
                if self.frames < 8 {
                    return wait;
                }
                assert_eq!(w.resource::<Fvr03ProductionVoxelSelectionResource>().selected, bed);
                eprintln!("outer plant selected {tile:?} at {:?}", c.at);
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                let center = position(w, soil + Vec3::Y * 0.44);
                let height = center.distance(position(w, soil + Vec3::Y * 1.44));
                assert!(center.distance(size * 0.5) < size.y * 0.20, "bed off center {center:?}");
                assert!(height > size.y * 0.08, "ripe bed too small to tend ({height} px/m)");
                if !visible_hint(w, "Click the pear on the toolbar") {
                    self.missed_cues.push("no harvest hint over the ripe bed");
                }
                assert!(visible_hint(w, "Hold the ripe pear to pick it"));
                assert!(scene(w).player_held_object().is_none());
                let fresh = planted_bed(w, tile);
                assert!(fresh.last_fruit.is_none(), "short bed selection picked the fruit");
                assert_eq!(scene(w).orchard_gesture(tile), Some(OrchardGesture::Pick));
                shot(w, "09-ripe");
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (pose, visible) = w
                    .query_filtered::<(&bevy::ui::UiGlobalTransform, &InheritedVisibility), With<orchard::GardenTool>>()
                    .single(w)
                    .unwrap();
                assert!(visible.get());
                c.click(pose.affine().transform_point2(Vec2::ZERO) / scale);
                PickUp
            }
            PickUp => {
                c.button = None;
                let fruit = planted_bed(w, self.bed.unwrap()).last_fruit.expect("clicking the ripe pear harvests it");
                assert_eq!(scene(w).entity(fruit).unwrap().kind, WorldObjectKind::Food);
                self.fruit = Some(fruit);
                // The camera used for tending should already frame the harvest.
                if self.frames < 3 {
                    return wait;
                }
                let body = w
                    .query::<(&status_hud::Control, &InheritedVisibility)>()
                    .iter(w)
                    .find_map(|(ctrl, visible)| match *ctrl {
                        status_hud::Control::FindRecipient(id, body, _) if visible.get() && id == fruit => Some(body),
                        _ => None,
                    })
                    .expect("no visible choice for this harvest");
                assert_eq!(scene(w).orchard_offering(body), Some(fruit));
                assert!(care_dock::harvest_tile(scene(w), body).is_some());
                let from = feet(w, body).to_array().map(f32::to_bits);
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected,
                    Some(orchard::selected_soil(self.bed.unwrap()))
                );
                let landed = feet(w, fruit).to_array().map(f32::to_bits);
                assert!(visible_hint(w, "Find a nearby creature or right-click the pear"));
                shot(w, "09b-picked");
                c.click(button(w, "Find creature"));
                VisitNeighbour { landed, body, from }
            }
            VisitNeighbour { landed, body, from } => {
                c.button = None;
                assert!(paused(w) && scene(w).tick().raw() == self.entered && hand.is_none());
                let fruit = self.fruit.unwrap();
                assert_eq!(feet(w, fruit).to_array().map(f32::to_bits), landed, "finding someone moved the pear");
                if self.frames < 10 {
                    return wait;
                }
                let selection = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
                let id = selection.and_then(|s| s.stable_id).expect("no selected creature");
                assert_eq!(id, body);
                assert_eq!(feet(w, id).to_array().map(f32::to_bits), from, "finding someone moved them");
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert!(follow.enabled && follow.target_stable_id == Some(id));
                assert_eq!(scene(w).orchard_offering(id), Some(fruit));
                assert!(visible_hint(w, "Click the pear beside the satchel"));
                assert!(!revisit::visible(w, |s| s == "Find creature"));
                assert!(matches!(orchard::plan(scene(w), selection), orchard::Plan::Offer(body) if body == id));
                let center = position(w, feet(w, id) + Vec3::Y * 0.45);
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                assert!(center.distance(size * 0.5) < size.y * 0.25, "recipient off centre at {center:?}");
                // Centering a neighbour behind someone else does not make
                // them reachable. Cast the Hand's real picking ray at the face.
                let actor = w.resource::<BevyEntityMap>().bevy_entity(id).unwrap();
                use bevy::ecs::system::RunSystemOnce;
                let root = *w.get::<Transform>(actor).unwrap();
                let stage = w
                    .get::<hearthling::HearthlingVisual>(actor)
                    .map_or(1.0, hearthling::HearthlingVisual::portrait_scale);
                let size = w
                    .run_system_once(move |rigs: status_hud::PortraitRigs| rigs.follow(actor, root, stage.into()).size)
                    .unwrap();
                let face = root.translation + Vec3::Y * (0.87 * size);
                let (camera, pose) = w
                    .query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>()
                    .single(w)
                    .unwrap();
                let at = camera.world_to_viewport(pose, face).unwrap();
                let ray = camera.viewport_to_world(pose, at).unwrap();
                let hit = pick_live_object_body_with_chime(
                    &w.resource::<LiveBrainPresentationFrameResource>().current,
                    true,
                    w.resource::<creature_grounding::RenderedTerrainSurface>(),
                    &ray,
                    face,
                    None,
                );
                assert_eq!(hit.map(|(_, id, _, _)| id), Some(id), "wrong creature in front of the pear recipient");
                navigate::check_view(w, "pear recipient", face, 0.18 * size);
                assert_eq!(w.resource::<State>().last_gift, Some(fruit));
                eprintln!("found eligible neighbour {id:?} for loose pear {fruit:?}, no offer yet");
                shot(w, "09c-neighbour");
                // The player can still decide to keep the pear. Return via Fieldglass.
                c.tap(KeyCode::KeyZ);
                VisitPear(landed)
            }
            VisitPear(landed) => {
                let fruit = self.fruit.unwrap();
                assert!(paused(w) && scene(w).tick().raw() == self.entered && hand.is_none());
                assert_eq!(feet(w, fruit).to_array().map(f32::to_bits), landed);
                if self.frames < 3 {
                    return wait;
                }
                let (target, age) = w.resource::<State>().framing.expect("Fieldglass did not find the fresh harvest");
                assert_eq!(target.gift, Some(fruit));
                if age < 0.85 {
                    return wait;
                }
                shot(w, "09d-return-pear");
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
                if self.frames == 3 {
                    eprintln!("stored harvested {fruit:?}");
                    shot(w, "10-satchel");
                    c.at = button(w, "Lantern pear");
                    return wait;
                }
                assert!(w.resource::<State>().captured, "satchel did not receive the pointer");
                c.click(c.at);
                TakePear
            }
            TakePear => {
                let fruit = self.fruit.unwrap();
                assert_eq!(hand, Some(fruit));
                assert!(!dressing.satchel.contains_key(&fruit.raw()));
                assert!(!w.resource::<State>().drawer.open);
                c.button = None;
                if self.frames == 0 {
                    let here = feet(w, fruit);
                    c.at = position(w, here);
                    return wait;
                }
                // Releasing the inventory slot leaves the same pear pinned.
                // Store it again for the existing save/reload check.
                assert_eq!(w.resource::<god_hand::HandInteraction>().held, Some(fruit));
                assert_eq!(scene(w).entity(fruit).unwrap().kind, WorldObjectKind::Food);
                c.tap(KeyCode::KeyX);
                ReturnPear
            }
            ReturnPear => {
                let fruit = self.fruit.unwrap();
                assert!(hand.is_none() && scene(w).entity(fruit).is_none());
                assert_eq!(dressing.satchel[&fruit.raw()].object.id, fruit);
                assert!(w.resource::<State>().drawer.open);
                if self.frames < 2 {
                    return wait;
                }
                c.tap(KeyCode::KeyX);
                Open
            }
            Open => {
                assert!(!w.resource::<State>().drawer.open);
                path_view(w);
                c.tap(KeyCode::F9);
                Build
            }
            Build => {
                assert!(w.resource::<shaper::Tray>().active());
                if self.frames < 4 {
                    return wait;
                }
                // The wheel still controls the camera on the island.
                c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                c.wheel = -1.;
                ZoomOut
            }
            ZoomOut => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(navigate::camera(w).1 > WORKSHOP_FOV, "wheel missed open ground in Shaper");
                c.wheel = 1.;
                Browse { plants: false, page: 0, back: false }
            }
            Browse { plants, page, back } => {
                // Read real card nodes and textures on every page. Return with
                // reverse scroll before using a card to place the arch or oak.
                const BUILD: &[(&str, &[&str])] = &[
                    ("10a-buildings", &["Pavilion", "Shrine", "Kiln", "Studio", "Sundial", "Chime arch"]),
                    ("10a-building-tools", &["Swing", "Bridge", "Steps", "Nest", "Lantern", "Song stone"]),
                    ("10a-cairn", &["Cairn"]),
                ];
                const GROW: &[(&str, &[&str])] = &[
                    (
                        "12-grow-tray",
                        &["Mixed", "Hearth oak", "Silver birch", "Autumn maple", "Highland pine", "River willow"],
                    ),
                    ("12-grow-fruit", &["Coastal cypress", "Lantern pear", "Peach", "Sun fig", "Sunberry", "Melon"]),
                    (
                        "12-grow-cover",
                        &["Sweet root", "Woodland fern", "Wildflowers", "Salve moss", "Seed grass", "Coastal shrub"],
                    ),
                    ("12-grow-water", &["Marsh reeds", "Lotus"]),
                ];
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let pages = if plants { GROW } else { BUILD };
                let (name, cards) = pages[page];
                live_shaper::pictures(w, cards);
                assert!((navigate::camera(w).1 - WORKSHOP_FOV).abs() < 0.0001, "card wheel changed zoom on {name}");
                if !back {
                    shot(w, name);
                }
                if back && page == 0 {
                    c.click(button(w, if plants { "Hearth oak" } else { "Chime arch" }));
                    if plants {
                        Soil
                    } else {
                        Rotate
                    }
                } else {
                    let back = back || page + 1 == pages.len();
                    // Scroll both ways without moving the mouse, even on
                    // sparse last pages where the first column is empty.
                    if page == 0 {
                        c.at = button(w, cards[0]);
                    }
                    c.wheel = if back { 1. } else { -1. };
                    Browse { plants, page: if back { page - 1 } else { page + 1 }, back }
                }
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
                if village.progress(self.building) < 0.3 {
                    return wait;
                }
                c.button = None;
                ResumeBuilding
            }
            ResumeBuilding => {
                if self.frames < 5 {
                    return wait;
                }
                let village = scene(w).village_snapshot();
                assert!(village.progress(self.building) < 1.);
                assert!(visible_hint(w, "% built"));
                assert!(visible_hint(w, "Shift + hold"));
                eprintln!(
                    "released the arch at {:.0}% with progress still visible",
                    village.progress(self.building) * 100.
                );
                shot(w, "10b-arch-building");
                self.before = Some(village);
                c.click(c.at);
                MoveBuilding
            }
            MoveBuilding => {
                c.button = None;
                if self.frames == 0 {
                    let world = scene(w);
                    let arch = &self.before.as_ref().unwrap().pieces[&self.building];
                    let site = (86..=94)
                        .flat_map(|x| (189..=192).map(move |z| (x as f32, z as f32)))
                        .map(|(x, z)| alife_world::Piece { x, z, ..arch.clone() })
                        .find(|p| {
                            (p.x - arch.x).hypot(p.z - arch.z) > 2.5
                                && world.preview_piece(p, Some(self.building)).is_ok()
                        })
                        .expect("open spot to move the partially built arch");
                    c.at = position(w, ground(w, site.x, site.z));
                    return wait;
                }
                if self.frames < 3 {
                    return wait;
                }
                assert!(visible_hint(w, "Click to set"));
                c.click(c.at);
                SetBuilding
            }
            SetBuilding => {
                c.button = None;
                let village = scene(w).village_snapshot();
                let old = self.before.as_ref().unwrap();
                let arch = &village.pieces[&self.building];
                let start = &old.pieces[&self.building];
                assert_eq!(village.latest(), self.building);
                assert!((arch.x - start.x).hypot(arch.z - start.z) > 2.);
                assert!(village.progress(self.building) >= old.progress(self.building));
                if self.frames < 3 {
                    return wait;
                }
                assert!(visible_hint(w, "Shift + hold"));
                c.tap(KeyCode::ShiftLeft);
                c.click(c.at);
                FinishBuilding
            }
            FinishBuilding => {
                let village = scene(w).village_snapshot();
                let built = &village.pieces[&self.building];
                assert_eq!(village.latest(), self.building);
                assert_eq!(c.button, Some(MouseButton::Left));
                if village.progress(self.building) < 1. {
                    if self.frames == 3 {
                        assert!(visible_hint(w, "built / Hold to speed up"), "could not resume the arch");
                        shot(w, "10c-arch-resumed");
                    }
                    return wait;
                }
                c.button = None;
                eprintln!("constructed {} {built:?}", self.building);
                let body = scene(w).entity_id(&format!("village-{}", self.building)).expect("finished chime arch");
                shot(w, "10d-arch-moved");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                RestoreBuilding(body, 0)
            }
            RestoreBuilding(body, pass) => {
                let world = scene(w);
                let village = world.village_snapshot();
                let arch = &village.pieces[&self.building];
                let start = &self.before.as_ref().unwrap().pieces[&self.building];
                let original = pass != 1;
                assert_eq!(arch == start, original);
                assert_eq!(village.progress(self.building), 1., "restoring a move rewound the build");
                assert_eq!(world.entity_id(&format!("village-{}", self.building)), Some(body));
                let position = world.entity(body).unwrap().position;
                assert!((position.x - arch.x).hypot(position.z - arch.z) < 0.01);
                if self.frames < 4 {
                    return wait;
                }
                if pass < 2 {
                    c.tap(KeyCode::ControlLeft);
                    c.tap(if original { KeyCode::KeyY } else { KeyCode::KeyZ });
                    RestoreBuilding(body, pass + 1)
                } else {
                    eprintln!("moved the wet arch, finished it, and kept the same chimes through Undo, Redo and Undo");
                    shot(w, "11-arch");
                    Paths
                }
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
                if self.frames < 5 {
                    return wait;
                }
                shot(w, "11b-path-undo");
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
                ChooseRamp
            }
            ChooseRamp => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let h = ground(w, 91., 191.).y;
                eprintln!("raised terrain height {} -> {h}, path endpoint {:?}", self.height, finish(w, 92.));
                assert!(h > self.height);
                assert!(
                    !w.query::<(&Text, &InheritedVisibility)>()
                        .iter(w)
                        .any(|(text, v)| v.get() && text.0 == "Edit restored."),
                    "previous path confirmation outlived a new sculpt stroke"
                );
                shot(w, "12-path-terrain");
                self.before = Some(scene(w).village_snapshot());
                c.click(button(w, "Ramp"));
                RampStart(true)
            }
            RampStart(cancel) => {
                c.button = None;
                // Leave the card tooltip and inspect the live ground prompt.
                c.at = position(w, ground(w, 91., 191.));
                if self.frames < 3 {
                    return wait;
                }
                assert!(w.resource::<shaper::Tray>().active());
                assert!(scene(w).village_snapshot().terrain == self.before.as_ref().unwrap().terrain);
                assert!(visible_hint(w, "Click where the ramp starts"));
                c.click(c.at);
                RampEnd(cancel)
            }
            RampEnd(cancel) => {
                c.button = None;
                c.at = position(w, ground(w, 86., 191.));
                if self.frames < 4 {
                    return wait;
                }
                assert!(visible_hint(w, "Click to finish") && visible_hint(w, "Esc cancels the ramp"));
                assert!(visible_hint(w, "Span "));
                assert!(scene(w).village_snapshot().terrain == self.before.as_ref().unwrap().terrain);
                if cancel {
                    shot(w, "12-ramp-preview");
                    c.tap(KeyCode::Escape);
                    RampStart(false)
                } else {
                    c.click(c.at);
                    Graded
                }
            }
            Graded => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let now = scene(w).village_snapshot();
                let before = self.before.as_ref().unwrap();
                assert_ne!(now.terrain.heights, before.terrain.heights);
                assert_eq!(now.terrain.finish, before.terrain.finish);
                assert_eq!(now.revision, before.revision + 1, "ramp must be one edit");
                assert!(visible_hint(w, "Ramp finished"));
                shot(w, "12-ramp-finished");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                RampRestored
            }
            RampRestored => {
                if self.frames < 4 {
                    return wait;
                }
                assert!(scene(w).village_snapshot().terrain == self.before.as_ref().unwrap().terrain);
                assert_eq!(finish(w, 92.), Some(1));
                assert!(ground(w, 91., 191.).y > self.height);
                eprintln!("cancelled a ramp, graded open land, one undo restored hill and path");
                shot(w, "12-ramp-undone");
                // Next-page arrow, measured in scaled card intervals.
                let last = button(w, "Terrace");
                c.click(last + (last - button(w, "Ramp")) * (74. / 104.));
                SelectPour
            }
            SelectPour => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                c.click(button(w, "Pour"));
                EmptyHand
            }
            EmptyHand | SelectPool => {
                c.button = None;
                c.at = position(w, ground(w, 88., 195.));
                if self.frames < 3 {
                    return wait;
                }
                assert_eq!(finish(w, 88.), Some(1));
                let clay = step == EmptyHand;
                if self.frames == 3 {
                    if clay {
                        assert!(visible_hint(w, "Pour needs clay.") && visible_hint(w, "Shift for Scoop"));
                    } else {
                        assert!(visible_hint(w, "Shift for Water"));
                    }
                }
                if self.frames < 5 {
                    // Hold through PostUpdate so the changed hint is visible.
                    // The Shift release then follows button-down in the same batch.
                    c.tap(KeyCode::ShiftLeft);
                    return wait;
                }
                assert!(visible_hint(w, if clay { "Release Shift for Pour" } else { "Release Shift for Drain" }));
                c.click(c.at);
                if clay {
                    Scooped
                } else {
                    Pool
                }
            }
            Scooped => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let now = scene(w).village_snapshot();
                let hill = self.before.as_ref().unwrap();
                assert!(now.clay > hill.clay + 0.1, "stationary scoop left only {} clay", now.clay - hill.clay);
                assert_ne!(now.terrain.heights, hill.terrain.heights);
                assert_eq!(now.terrain.finish, hill.terrain.finish);
                assert!(visible_hint(w, "Pour raises ground"));
                shot(w, "12-scoop");
                c.click(position(w, ground(w, 91., 195.)));
                Poured(now.clay.to_bits())
            }
            Poured(_) | RecoverClay(_) | Pool => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                let now = scene(w).village_snapshot();
                let hill = self.before.as_ref().unwrap();
                assert_eq!(now.terrain.finish, hill.terrain.finish);
                let next = match step {
                    Poured(load) => {
                        assert!(
                            now.clay + 0.1 < f32::from_bits(load),
                            "pour failed with {} clay",
                            f32::from_bits(load)
                        );
                        eprintln!(
                            "poured {} clay from a scoop of {}",
                            f32::from_bits(load) - now.clay,
                            f32::from_bits(load)
                        );
                        shot(w, "12-pour");
                        RecoverClay(load)
                    }
                    RecoverClay(load) => {
                        assert_eq!(now.clay.to_bits(), load);
                        CheckRestored(false)
                    }
                    Pool => {
                        let key = alife_world::shaping::at(88., 195.);
                        assert!(now.water.depth.get(&key).is_some_and(|d| *d > 0.));
                        assert_eq!(now.terrain.heights, hill.terrain.heights);
                        shot(w, "12-pool");
                        c.click(button(w, "Grow"));
                        return Stage::Garden(PondPage(0));
                    }
                    _ => unreachable!(),
                };
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                next
            }
            PondPage(page) => {
                c.button = None;
                if self.frames < 4 {
                    return wait;
                }
                if page < 3 {
                    if page == 0 {
                        c.at = button(w, "Mixed");
                    }
                    c.wheel = -1.;
                    PondPage(page + 1)
                } else {
                    live_shaper::pictures(w, &["Marsh reeds", "Lotus"]);
                    c.click(button(w, "Lotus"));
                    PlantLotus
                }
            }
            PlantLotus => {
                c.button = None;
                c.at = position(w, ground(w, 88., 195.));
                if self.frames < 4 {
                    return wait;
                }
                assert!(visible_hint(w, "Click to plant in water"));
                assert!(scene(w).island_water_at(88., 195.).is_some());
                let pad = scene(w).village_snapshot().latest() + 1;
                c.click(c.at);
                YoungLotus(pad)
            }
            YoungLotus(pad) => {
                let v = scene(w).village_snapshot();
                let plant = &v.pieces[&pad];
                assert_eq!(c.button, Some(MouseButton::Left));
                if v.progress(pad) < 0.25 {
                    return wait;
                }
                let lotus = Lotus {
                    pad,
                    root: [plant.x, plant.z].map(f32::to_bits),
                    progress: v.progress(pad).to_bits(),
                    refill: false,
                };
                lotus.check(w, true);
                // Release over the tray before the close-up moves the ground under the pointer.
                c.button = None;
                c.at = button(w, "Sculpt");
                aim(w, ground(w, plant.x, plant.z), Vec3::new(0.2, 4.5, 3.));
                SculptPond(lotus)
            }
            SculptPond(lotus) => {
                c.click(button(w, "Sculpt"));
                PondTools(lotus)
            }
            PondTools(lotus) => {
                c.button = None;
                if self.frames == 2 {
                    c.at = button(w, "Raise");
                    c.wheel = -1.;
                }
                if self.frames < 5 {
                    return wait;
                }
                c.click(button(w, if lotus.refill { "Water" } else { "Drain" }));
                PaintPond(lotus)
            }
            PaintPond(mut lotus) => {
                c.button = None;
                let [x, z] = lotus.root.map(f32::from_bits);
                c.at = position(w, ground(w, x, z));
                if self.frames < 3 {
                    return wait;
                }
                // Drain acts before the frame's growth step. Include passive
                // growth during the switch to Sculpt in the frozen reading.
                let action = if lotus.refill { "Drag to add water" } else { "Drain clears water and springs" };
                assert!(visible_hint(w, action), "missing {action:?} before painting {lotus:?}");
                let progress = lotus.check(w, !lotus.refill);
                if !lotus.refill {
                    lotus.progress = progress.to_bits();
                }
                c.click(c.at);
                ReturnToGrow(lotus)
            }
            ReturnToGrow(lotus) => {
                c.button = None;
                c.at = button(w, "Grow");
                lotus.check(w, lotus.refill);
                if self.frames < 2 {
                    return wait;
                }
                c.click(c.at);
                InspectLotus(lotus)
            }
            InspectLotus(lotus) => {
                c.button = None;
                let [x, z] = lotus.root.map(f32::from_bits);
                c.at = position(w, ground(w, x, z));
                let progress = lotus.check(w, lotus.refill);
                if self.frames < 3 {
                    return wait;
                }
                if lotus.refill {
                    assert!(progress > f32::from_bits(lotus.progress), "Water did not restart {lotus:?}: {progress}");
                    assert!(
                        visible_hint(w, "Lotus / ") && visible_hint(w, "% grown\nHold to tend"),
                        "missing wet Lotus hint after refill at {progress}"
                    );
                }
                c.click(c.at);
                HoldLotus(Lotus { progress: progress.to_bits(), ..lotus })
            }
            HoldLotus(lotus) => {
                assert_eq!(c.button, Some(MouseButton::Left));
                let progress = lotus.check(w, lotus.refill);
                if !lotus.refill {
                    if self.frames < 4 {
                        return wait;
                    }
                    let percent = ((progress * 20.) as u8).min(19) * 5;
                    let hint = format!("Lotus / Dry at {percent}%\nSculpt / Water or Spring");
                    assert!(revisit::visible(w, |s| s == hint.as_str()), "expected {hint:?} while holding {lotus:?}");
                    lotus.shot(w, "12-pool-lotus-dry");
                    c.button = None;
                    c.at = button(w, "Sculpt");
                    SculptPond(Lotus { refill: true, ..lotus })
                } else {
                    if self.frames == 0 || progress < f32::from_bits(lotus.progress) + 0.08 {
                        return wait;
                    }
                    assert!(
                        visible_hint(w, "% grown\nKeep holding"),
                        "missing resumed hold at {progress} for {lotus:?}"
                    );
                    eprintln!(
                        "Lotus {} resumed from {:.2}% to {:.2}% under Grow",
                        lotus.pad,
                        f32::from_bits(lotus.progress) * 100.,
                        progress * 100.
                    );
                    lotus.shot(w, "12-pool-lotus-resumed");
                    TendLotus(lotus.pad)
                }
            }
            TendLotus(pad) => {
                let v = scene(w).village_snapshot();
                let plant = &v.pieces[&pad];
                assert_eq!(plant.kind, "lotus_pad_bloom");
                assert!(scene(w).island_water_at(plant.x, plant.z).is_some());
                assert_eq!(c.button, Some(MouseButton::Left));
                if v.growth.contains_key(&pad) {
                    return wait;
                }
                c.button = None;
                LotusBulb(pad)
            }
            LotusBulb(pad) => {
                if self.frames < 4 {
                    return wait;
                }
                let bulb = scene(w).entity_id(&format!("village-fruit-{pad}")).expect("bulb beside the planted lotus");
                assert_eq!(scene(w).island_food(bulb).unwrap().variety, alife_world::FoodVariety::LotusBulb);
                assert_eq!(finish(w, 88.), Some(1));
                shot(w, "12-pool-lotus");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                UndoWater(pad, bulb)
            }
            UndoWater(pad, bulb) | UndoDrain(pad, bulb) => {
                if self.frames == 0 && matches!(step, UndoWater(..)) {
                    path_view(w);
                }
                if self.frames < 2 {
                    return wait;
                }
                let v = scene(w).village_snapshot();
                let plant = &v.pieces[&pad];
                let wet = matches!(step, UndoDrain(..));
                assert_eq!(scene(w).island_water_at(plant.x, plant.z).is_some(), wet, "{step:?}");
                assert_eq!(v.progress(pad), 1., "water history rewound Lotus {pad}");
                assert_eq!(scene(w).entity_id(&format!("village-fruit-{pad}")), Some(bulb), "{step:?}");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                if wet {
                    RemovePool(pad, bulb)
                } else {
                    UndoDrain(pad, bulb)
                }
            }
            RemovePool(pad, bulb) => {
                if self.frames < 4 {
                    return wait;
                }
                assert!(!scene(w).village_snapshot().pieces.contains_key(&pad));
                assert!(scene(w).entity(bulb).is_none(), "uncollected lotus bulb survived Undo");
                assert!(scene(w).island_water_at(88., 195.).is_some());
                assert_eq!(finish(w, 88.), Some(1));
                eprintln!(
                    "Lotus {pad} on the new pool produced {bulb:?}. Undo removed both and kept the pool over brick."
                );
                shot(w, "12-pool-restored");
                c.tap(KeyCode::ControlLeft);
                c.tap(KeyCode::KeyZ);
                CheckRestored(true)
            }
            CheckRestored(water) => {
                if self.frames < 4 {
                    return wait;
                }
                let now = scene(w).village_snapshot();
                let hill = self.before.as_ref().unwrap();
                assert_eq!(now.terrain, hill.terrain);
                assert_eq!(now.water, hill.water);
                assert_eq!(now.clay, hill.clay);
                if water {
                    eprintln!("Shift scooped clay and added water over brick, pouring and Undo preserved the path");
                    c.click(button(w, "Paths"));
                    PaveSlope
                } else {
                    c.click(button(w, "Drain"));
                    SelectPool
                }
            }
            PaveSlope => {
                c.button = None;
                c.at = position(w, ground(w, 91., 191.));
                if self.frames < 3 {
                    return wait;
                }
                assert!(visible_hint(w, "Shift erases paths"));
                c.click(position(w, ground(w, 91., 191.)));
                EraseCard
            }
            EraseCard => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let now = scene(w).village_snapshot();
                let key = alife_world::shaping::at(91., 191.);
                assert_eq!(now.terrain.finish.get(&key), Some(&1));
                assert_eq!(now.terrain.heights, self.before.as_ref().unwrap().terrain.heights);
                shot(w, "12-slope-paved");
                c.click(button(w, "Erase"));
                EraseSlope(false)
            }
            ReselectBrick => {
                if self.frames < 3 {
                    return wait;
                }
                c.click(button(w, "Brick"));
                EraseSlope(true)
            }
            EraseSlope(shift) => {
                c.button = None;
                c.at = position(w, ground(w, 91., 191.));
                if self.frames < 3 {
                    return wait;
                }
                if shift {
                    let now = scene(w).village_snapshot();
                    assert_eq!(now.terrain.finish.get(&alife_world::shaping::at(91., 191.)), Some(&1));
                    // send_input writes mouse edges before key changes. Hold Shift first
                    // so the click erases even when Shift-up shares the press frame.
                    if self.frames == 3 {
                        c.tap(KeyCode::ShiftLeft);
                        return wait;
                    }
                    assert!(w.resource::<ButtonInput<KeyCode>>().pressed(KeyCode::ShiftLeft));
                } else {
                    assert!(visible_hint(w, "Slopes and water stay"));
                }
                c.click(c.at);
                CheckSlope(shift)
            }
            CheckSlope(shift) => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                let now = scene(w).village_snapshot();
                let hill = self.before.as_ref().unwrap();
                assert_eq!(now.terrain.heights, hill.terrain.heights, "eraser changed the slope, shift={shift}");
                assert_eq!(now.terrain.finish, hill.terrain.finish, "wrong paving after erase, shift={shift}");
                assert!(now.terrain == hill.terrain, "path erasure changed other terrain, shift={shift}");
                assert_eq!(now.water, hill.water);
                assert!(ground(w, 91., 191.).y > self.height);
                if !shift {
                    shot(w, "12-slope-erased");
                    c.tap(KeyCode::ControlLeft);
                    c.tap(KeyCode::KeyZ);
                    return Stage::Garden(ReselectBrick);
                }
                eprintln!("removed paving by card and Shift without resetting the sculpted hill or water");
                c.click(button(w, "Grow"));
                Browse { plants: true, page: 0, back: false }
            }
            Soil => {
                c.button = None;
                if self.frames < 3 {
                    return wait;
                }
                // Keep the same camera as the path and leave room for the crown
                // to grow without dropping a tree on a resident or the arch.
                let world = scene(w);
                let objects = world.object_snapshot_map();
                let village = world.village_snapshot();
                let (x, z) = (85..=89)
                    .flat_map(|x| (190..=193).map(move |z| (x as f32, z as f32)))
                    .find(|&(x, z)| {
                        world.terrain().unwrap().walkable(x, z)
                            && world.island_water_at(x, z).is_none()
                            && village.pieces.values().all(|p| p.distance(x, z) >= 1.5)
                            && objects
                                .values()
                                .all(|o| o.consumed || (o.position.x - x).hypot(o.position.z - z) > o.radius + 1.5)
                    })
                    .expect("open ground beside the new path");
                let tree = village.latest() + 1;
                c.click(position(w, ground(w, x, z)));
                Planted(tree)
            }
            Planted(tree) => {
                assert_eq!(c.button, Some(MouseButton::Left));
                assert_eq!(scene(w).village_snapshot().pieces[&tree].kind, "hearth_oak");
                // Release over the tray. Another ground point would finish a
                // drag there. Keep the planting preview out of the shot.
                c.button = None;
                c.at = button(w, "Hearth oak");
                oak_view(w, tree, 4.5);
                Seedling(tree)
            }
            Seedling(tree) => {
                assert!(c.button.is_none());
                oak_shot(w, tree, "12a-seedling");
                self.before = Some(scene(w).village_snapshot());
                Tend(tree)
            }
            Tend(tree) => {
                assert!(c.button.is_none());
                let village = scene(w).village_snapshot();
                let start = self.before.as_ref().unwrap().progress(tree);
                let progress = village.progress(tree);
                if progress < start + 0.015 {
                    return wait;
                }
                eprintln!("oak {tree} grew passively from {:.2}% to {:.2}%", start * 100., progress * 100.);
                // Discard the planting receipt, then return with a different
                // brush and enough radius to scatter extra seeds on open soil.
                c.click(button(w, "Buildings"));
                ReturnGrow(tree)
            }
            ReturnGrow(tree) => {
                c.button = None;
                if self.frames < 2 {
                    return wait;
                }
                assert!(!visible_hint(w, "% grown"));
                c.click(button(w, "Grow"));
                InspectOak(tree)
            }
            InspectOak(tree) => {
                c.button = None;
                let village = scene(w).village_snapshot();
                let oak = &village.pieces[&tree];
                if matches!(self.frames, 0 | 2) {
                    c.tap(KeyCode::BracketRight);
                }
                c.at = position(w, ground(w, oak.x, oak.z));
                if self.frames < 5 {
                    return wait;
                }
                assert_eq!(village.pieces, self.before.as_ref().unwrap().pieces);
                assert!(village.growth.contains_key(&tree));
                assert!(visible_hint(w, "Hearth oak / ") && visible_hint(w, "% grown\nHold to tend"));
                shot(w, "12a-inspect-oak");
                // Left at the root, Grow already knows this tree. Aim higher
                // on the same stem where the ray reaches soil behind the tree.
                c.at = position(w, ground(w, oak.x, oak.z) + Vec3::Y * (0.70 * oak.scale));
                AimStem(tree)
            }
            AimStem(tree) => {
                if self.frames < 3 {
                    return wait;
                }
                let village = scene(w).village_snapshot();
                let oak = &village.pieces[&tree];
                let (camera, pose) = w
                    .query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>()
                    .single(w)
                    .unwrap();
                let ray = camera.viewport_to_world(pose, c.at).unwrap();
                let v = |p: Vec3| alife_core::Vec3f::new(p.x, p.y, p.z);
                let soil =
                    scene(w).terrain().unwrap().surface().ray_hit(v(ray.origin), v(*ray.direction), 4000.).unwrap();
                let behind = (soil.x - oak.x).hypot(soil.z - oak.z);
                assert!(behind > 0.72, "aim reached the original root anyway: {behind}");
                assert!(visible_hint(w, "Hearth oak / ") && visible_hint(w, "% grown\nHold to tend"));
                shot(w, "12a-tend-stem");
                self.before = Some(village);
                c.click(c.at);
                HoldStem(tree)
            }
            HoldStem(tree) => {
                assert_eq!(c.button, Some(MouseButton::Left));
                let village = scene(w).village_snapshot();
                let start = self.before.as_ref().unwrap();
                assert_eq!(village.pieces, start.pieces, "holding the stem planted behind it");
                // This walk runs after input in Update. A single long frame
                // can grow the tree past our threshold before PostUpdate has
                // replaced the hover hint with the held one.
                if self.frames == 0 || village.progress(tree) <= start.progress(tree) + 0.025 {
                    assert!(self.frames < 16);
                    return wait;
                }
                assert!(visible_hint(w, "% grown\nKeep holding"), "no held stem hint after drawing the press");
                shot(w, "12a-stem-held");
                let oak = &village.pieces[&tree];
                c.at = position(w, ground(w, oak.x, oak.z));
                Branches(tree)
            }
            Branches(tree) | Growing(tree) | Crown(tree) => {
                assert_eq!(c.button, Some(MouseButton::Left));
                let village = scene(w).village_snapshot();
                assert_eq!(village.latest(), tree, "tending planted a second tree");
                assert_eq!(village.pieces[&tree].kind, "hearth_oak");
                let progress = village.progress(tree);
                // Take one shot per update, even if a slow frame crosses a target.
                let (target, distance, name, next) = match step {
                    Branches(_) => (0.25, 11., "12a-branches", Growing(tree)),
                    Growing(_) => (0.48, 17., "12a-growing", Crown(tree)),
                    Crown(_) => (0.76, 23., "12a-crown", Mature(tree)),
                    _ => unreachable!(),
                };
                if progress < target {
                    return wait;
                }
                assert!(progress < 1.);
                assert!(scene(w).entity_id(&format!("village-fruit-{tree}")).is_none());
                if matches!(step, Growing(_)) && !visible_hint(w, "% grown\nKeep holding") {
                    self.missed_cues.push("held oak missing live growth progress");
                }
                assert!(!revisit::visible(w, |s| s == "Hearth acorn"));
                oak_view(w, tree, distance);
                oak_shot(w, tree, name);
                next
            }
            Mature(tree) => {
                assert_eq!(c.button, Some(MouseButton::Left));
                let world = scene(w);
                let village = world.village_snapshot();
                assert_eq!(village.latest(), tree, "holding still planted a second tree");
                if village.progress(tree) < 1. {
                    return wait;
                }
                Grown(tree)
            }
            Grown(tree) => {
                if self.frames < 2 {
                    return wait;
                }
                assert_eq!(c.button, Some(MouseButton::Left));
                let world = scene(w);
                assert_eq!(world.village_snapshot().latest(), tree);
                let acorn = world.entity_id(&format!("village-fruit-{tree}")).expect("oak dropped food");
                assert_eq!(world.island_food(acorn).unwrap().visible_variety(), alife_world::FoodVariety::HearthAcorn);
                let harvest = Acorn { tree, id: acorn, key: world.entity(acorn).unwrap().tracking_key };
                if !visible_hint(w, "Acorn dropped / Release") {
                    self.missed_cues.push("mature oak dropped an acorn without a harvest and release hint");
                }
                if !revisit::visible(w, |s| s == "Hearth acorn") {
                    self.missed_cues.push("no visible landing marker for the fresh acorn");
                }
                eprintln!("held Grow through maturity for oak {tree}, food {acorn:?}");
                oak_shot(w, tree, "12b-acorn");
                c.button = None;
                ReleaseOak(harvest)
            }
            ReleaseOak(acorn) => {
                if self.frames < 2 {
                    return wait;
                }
                assert!(w.resource::<shaper::Tray>().active() && c.button.is_none());
                if !revisit::visible(w, |s| s.contains("Esc") && s.contains("drag")) {
                    self.missed_cues.push("released oak missing Esc and drag instructions");
                }
                acorn_tip(w, acorn.id);
                shot(w, "12c-acorn-release");
                c.click(c.at);
                DriftFromRoot(acorn)
            }
            DriftFromRoot(acorn) => {
                let village = scene(w).village_snapshot();
                assert_eq!(village.pieces, self.before.as_ref().unwrap().pieces, "tending turned into painting");
                assert_eq!(scene(w).entity(acorn.id).unwrap().tracking_key, acorn.key);
                if self.frames == 0 {
                    // Move far enough to start a second paint dab and let go
                    // on the grass. The original press still belongs to tending.
                    let oak = &village.pieces[&acorn.tree];
                    let x = [4., -4., 3., -3.]
                        .map(|dx| oak.x + dx)
                        .into_iter()
                        .find(|&x| village.pieces.values().all(|p| !p.plant() || p.distance(x, oak.z) > 1.))
                        .expect("a clear patch near the oak");
                    c.at = position(w, ground(w, x, oak.z));
                } else if self.frames == 3 {
                    assert!(visible_hint(w, "Release to finish tending"));
                    c.button = None;
                }
                if self.frames < 6 {
                    return wait;
                }
                eprintln!("dragged off a tended root and released on grass without planting");
                // Change cards to clear all handoff state, then find the same
                // loose acorn by pointing at the mature oak, without a click.
                c.click(button(w, "Silver birch"));
                RevisitOak(acorn)
            }
            RevisitOak(acorn) => {
                c.button = None;
                if self.frames < 2 {
                    return wait;
                }
                let village = scene(w).village_snapshot();
                let oak = &village.pieces[&acorn.tree];
                if self.frames == 2 {
                    assert!(!revisit::visible(w, |s| s == "Hearth acorn"));
                    c.at = position(w, ground(w, oak.x, oak.z));
                    return wait;
                }
                if self.frames < 5 {
                    return wait;
                }
                assert_eq!(village.latest(), acorn.tree);
                assert!(hand.is_none());
                assert_eq!(scene(w).entity(acorn.id).unwrap().tracking_key, acorn.key);
                assert!(visible_hint(w, "Hearth oak / Fully grown") && !visible_hint(w, "Acorn dropped"));
                acorn_tip(w, acorn.id);
                shot(w, "12c-acorn-revisited");
                c.tap(KeyCode::Escape);
                FindAcorn(acorn)
            }
            FindAcorn(acorn) => {
                if self.frames < 2 {
                    return wait;
                }
                assert!(
                    paused(w)
                        && !w.resource::<shaper::Tray>().active()
                        && !menu::is_open(w.resource::<menu::MenuState>())
                );
                assert_eq!(scene(w).entity_id(&format!("village-fruit-{}", acorn.tree)), Some(acorn.id));
                c.at = acorn_tip(w, acorn.id);
                if self.frames == 2 {
                    return wait;
                }
                assert_eq!(hover, Some(acorn.id), "landing tip did not pick its acorn");
                shot(w, "12d-acorn-hand");
                c.click(c.at);
                LiftAcorn(acorn)
            }
            LiftAcorn(acorn) => {
                if hand.is_none() {
                    return wait;
                }
                assert_eq!(hand, Some(acorn.id));
                assert_eq!(w.resource::<god_hand::HandInteraction>().held, hand);
                DragAcorn(acorn)
            }
            DragAcorn(acorn) => {
                assert_eq!(c.button, Some(MouseButton::Left));
                assert_eq!(hand, Some(acorn.id));
                if self.frames < 3 {
                    if self.frames == 1 {
                        assert!(!revisit::visible(w, |s| s == "Hearth acorn"), "marker survived pickup");
                        c.at = acorn_spot(w);
                    }
                    return wait;
                }
                let grip = w.resource::<god_hand::HandInteraction>();
                assert_eq!(grip.placement_valid, Some(true), "invalid acorn preview at {:?}", grip.ground);
                let hit = grip.ground.unwrap();
                assert!(hit.x < 82. && hit.xz().distance(feet(w, acorn.id).xz()) < 0.12);
                shot(w, "12e-acorn-drag");
                let pose = feet(w, acorn.id).to_array().map(f32::to_bits);
                let aim = c.at.to_array().map(f32::to_bits);
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id);
                c.focus_change = Some(false);
                InterruptedAcorn(acorn, pose, aim, selected)
            }
            InterruptedAcorn(acorn, pose, aim, selected) => {
                assert!(paused(w) && scene(w).tick().raw() == self.entered);
                assert_eq!(hand, Some(acorn.id), "focus or late release dropped the harvest");
                assert_eq!(w.resource::<god_hand::HandInteraction>().held, hand);
                assert_eq!(scene(w).entity(acorn.id).unwrap().tracking_key, acorn.key);
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id),
                    selected
                );
                if self.frames <= 6 {
                    assert_eq!(feet(w, acorn.id).to_array().map(f32::to_bits), pose, "refocus moved the harvest");
                }
                let landing = Vec2::from_array(aim.map(f32::from_bits));
                match self.frames {
                    0 => {
                        c.at = landing + Vec2::X * 64.;
                        c.focus_change = Some(true);
                    }
                    1 => {
                        let scale =
                            w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                        let icon =
                            w.query_filtered::<&bevy::ui::UiGlobalTransform, With<satchel::Bag>>().single(w).unwrap();
                        c.at = icon.affine().transform_point2(Vec2::ZERO) / scale;
                    }
                    4 => {
                        assert!(w.resource::<State>().captured && c.button == Some(MouseButton::Left));
                        c.button = None; // delayed mouse-up over the bag
                    }
                    6 => {
                        assert!(!dressing.satchel.contains_key(&acorn.id.raw()));
                        assert!(!w.resource::<State>().drawer.open);
                        shot(w, "12e-acorn-refocus");
                        c.at = landing;
                    }
                    9 => {
                        let grip = w.resource::<god_hand::HandInteraction>();
                        assert_eq!(grip.placement_valid, Some(true));
                        assert!(grip.ground.unwrap().xz().distance(feet(w, acorn.id).xz()) < 0.12);
                        c.tap(KeyCode::F9);
                    }
                    12 => {
                        assert!(!w.resource::<shaper::Tray>().active());
                        assert!(
                            revisit::visible(w, |s| s == "Shaper needs a free hand. Click clear ground to set down.")
                        );
                        shot(w, "12e-free-hand");
                        c.click(landing);
                        c.release_in_frame = true;
                        return Stage::Garden(Dropped(acorn, selected));
                    }
                    _ => {}
                }
                return wait;
            }
            Dropped(acorn, selected) => {
                c.button = None;
                let p = check_harvest(w, acorn);
                // Landing is still under the cursor before any request to frame it.
                assert!(position(w, p).distance(c.at) < 2., "unexpected focus or bad set-down at {p:?}");
                assert_eq!(scene(w).entity_id(&format!("village-picked-{}", acorn.tree)), Some(acorn.id));
                if self.frames < 2 {
                    return wait;
                }
                assert!(!revisit::visible(w, |s| s == "Hearth acorn"));
                assert_eq!(w.resource::<State>().last_gift, Some(acorn.id));
                assert!(w.resource::<State>().framing.is_none() && w.resource::<State>().hand_focus.is_none());
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id),
                    selected
                );
                assert!(!w.resource::<shaper::Tray>().active());
                assert!(!revisit::visible(w, |s| s.starts_with("Shaper needs a free hand.")));
                assert!(revisit::visible(w, |s| s == "Hearth acorn set down. Resume to watch."));
                assert!(revisit::visible(w, |s| s == "Find acorn"));
                shot(w, "12f-acorn-down");
                click_hud(w, c, status_hud::Control::FindOffer(acorn.id));
                FocusCrop(acorn, p.to_array().map(f32::to_bits), selected)
            }
            FocusCrop(acorn, landing, selected) => {
                c.button = None;
                let p = check_harvest(w, acorn);
                assert_eq!(p.to_array().map(f32::to_bits), landing);
                assert!(paused(w));
                assert_eq!(
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.and_then(|s| s.stable_id),
                    selected
                );
                if self.frames == 0 {
                    return wait;
                }
                let (target, age) = w.resource::<State>().framing.expect("find follows the hand-placed acorn");
                assert_eq!(target.gift, Some(acorn.id));
                if age < 0.85 || self.frames < 3 {
                    return wait;
                }
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                assert!(position(w, p).distance(size * 0.5) < size.y * 0.16, "acorn out of frame");
                assert!(revisit::visible(w, |s| s.contains("Hearth acorn")
                    && s.contains("Fresh")
                    && s.contains("satchel")));
                assert!(!revisit::visible(w, |s| s == "Find acorn"));
                shot(w, "12g-found-acorn");
                c.tap(KeyCode::F9);
                UndoTree(acorn, landing)
            }
            UndoTree(acorn, landing) => {
                let tree = acorn.tree;
                assert!(w.resource::<shaper::Tray>().active());
                if self.frames == 0 {
                    assert_eq!(scene(w).village_snapshot().pieces[&tree].kind, "hearth_oak");
                    assert!(scene(w).entity_id(&format!("village-{tree}")).is_some());
                    c.tap(KeyCode::ControlLeft);
                    c.tap(KeyCode::KeyZ);
                    return wait;
                }
                let village = scene(w).village_snapshot();
                assert_eq!(village.latest(), self.building);
                assert!(!village.pieces.contains_key(&tree));
                if self.frames < 3 {
                    return wait;
                }
                assert!(!revisit::visible(w, |s| s == "Hearth acorn"));
                assert!(scene(w).entity_id(&format!("village-fruit-{tree}")).is_none());
                assert!(scene(w).entity_id(&format!("village-{tree}")).is_none());
                assert!(scene(w).entity_id(&format!("village-picked-{tree}")).is_none());
                assert_eq!(scene(w).entity_id(&format!("harvest-{}", acorn.id.raw())), Some(acorn.id));
                assert_eq!(check_harvest(w, acorn).to_array().map(f32::to_bits), landing);
                let pear = self.fruit.unwrap();
                assert_eq!(scene(w).island_dressing_state().unwrap().satchel[&pear.raw()].object.id, pear);
                assert_eq!(village.pieces[&self.building].kind, "wind_chime_arch");
                assert_eq!(finish(w, 92.), Some(1));
                assert!(ground(w, 91., 191.).y > self.height);
                c.tap(KeyCode::Escape);
                path_view(w);
                return Stage::Workshop(workshop::Step::Studio);
            }
        };
        Stage::Garden(next)
    }
}

#[test]
fn inventory_interrupts_planting_and_orchard_camera_travel() {
    let mut app = crate::production_voxel_renderer::care_dock::tests::input_app();
    let focus = HandFocus::bed(VoxelTileCoord::new(98, 182));
    let mut dock = app.world_mut().resource_mut::<State>();
    dock.garden_armed = true;
    dock.hand_focus = Some(focus);
    dock.framing = Some((focus, 0.4));
    app.world_mut().resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyX);
    app.update();
    let dock = app.world().resource::<State>();
    assert!(dock.drawer.open && !dock.garden_armed && !dock.garden_ground_click);
    assert!(dock.hand_focus.is_none() && dock.framing.is_none());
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

    let post = orchard::selected_soil(VoxelTileCoord::new(98, 182));
    assert!(matches!(orchard::plan(&world, Some(post)), orchard::Plan::Choose));
    let cursor = orchard::starting_soil(&world, Some(post));
    assert!(cursor.is_some());
    assert_eq!(orchard::marker_tile(&world, false, Some(post), cursor), cursor);
    for miss in [Some(post), None, Some(creature_ref)] {
        assert_eq!(orchard::marker_tile(&world, true, miss, cursor), None);
    }
    let mut aiming = false;
    assert_eq!(orchard::aim(&mut aiming, true, false, None), None);
    assert!(aiming);
    assert_eq!(orchard::aim(&mut aiming, false, true, None), None);
    assert!(aiming, "a miss should allow a retry");

    // Selecting clear unplanted nursery soil yields Plan::Soil(tile, Sow) and
    // sows a new bed without colliding with the Shaper zone (z >= 189).
    let tile = sowable_plot(&world, released);
    assert!(tile.z <= 187, "selected soil {tile:?} overlaps Shaper zone");
    assert!(matches!(
        orchard::plan(&world, Some(orchard::selected_soil(tile))),
        orchard::Plan::Soil(t, OrchardGesture::Sow) if t == tile
    ));
    let actual = orchard::marker_tile(&world, true, Some(orchard::selected_soil(tile)), cursor);
    assert_eq!(orchard::aim(&mut aiming, false, true, actual), Some(tile));
    assert!(!aiming);
    let mut armed = false;
    assert_eq!(orchard::aim(&mut armed, true, false, Some(tile)), Some(tile));
    assert!(!armed);
    assert_eq!(world.tend_orchard(tile).unwrap(), alife_world::orchard::OrchardReceipt::Sown);
    assert_eq!(world.ecology().orchard_beds.len(), before + 1);
    let bed = world.ecology().orchard_beds.iter().copied().find(|b| b.tile == tile).unwrap();
    assert!(!bed.watered && bed.last_fruit.is_none());
}

#[test]
fn pickup_aim_cancels_active_hand_focus_framing_and_keeps_fruit_stable() {
    use std::time::Duration;

    let bed = VoxelTileCoord::new(98, 182);
    let fruit = Vec3::new(98.5, 9.95, 183.5);
    let focus = HandFocus::bed(bed);

    let mut app = App::new();
    app.init_resource::<Time>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .add_message::<bevy::input::mouse::MouseWheel>()
        .insert_resource(Fvr03ProductionVoxelSelectionResource {
            selected: Some(orchard::selected_soil(bed)),
            hovered: None,
        })
        .insert_resource(Fvr04ProductionCreatureFollowResource { enabled: false, target_stable_id: None })
        .insert_resource(Fvr03ProductionVoxelSceneResource {
            schema: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA,
            schema_version: FVR03_PRODUCTION_VOXEL_RENDERER_SCHEMA_VERSION,
            snapshot_schema: "CPU orchard framing fixture".into(),
            profile_id: ProductionFrontendProfileId::Balanced1080p,
            population: 1,
            renderer_profile: String::new(),
            backend_id: FVR10_RENDERER_BACKEND_ID,
            uses_internal_voxel_terrain_mesh: false,
            visible_chunk_count: 0,
            resident_chunk_count: 0,
            tile_mesh_count: 0,
            creature_render_count: 0,
            creature_material_bucket_count: 0,
            creature_lod: Fvr04CreatureLod::CompactVoxel,
            creature_root_count: 0,
            creature_part_entity_count: 0,
            creature_join_cover_count: 0,
            creature_part_family_count: 0,
            creature_mixed_assembly_count: 0,
            creature_shared_mesh_handle_count: 0,
            selection_ref_count: 0,
            dirty_chunk_count: 0,
            estimated_resident_bytes: 0,
            draw_radius_chunks: 0,
            target_fps: 30,
            performance_artifact_path: None,
            material_counts: BTreeMap::new(),
            average_resource_bias: 0.,
            average_hazard_pressure: 0.,
            production_dressing_count: 0,
            production_vfx_marker_count: 0,
            production_gpu_vfx_emitter_count: 0,
            production_vfx_budget_state: "CPU fixture",
            production_visuals_display_only: true,
            production_vfx_uses_hanabi_gpu_particles: false,
            mesh_stats: Fvr09TerrainMeshStats {
                mode: Fvr09MesherMode::LayeredGridQuads,
                visible_voxels: 0,
                naive_visible_faces: 0,
                emitted_quads: 0,
                face_reduction_ratio: 0.,
                remesh_time_micros: 0,
                dirty_chunks: 0,
                cached_chunks: 0,
                skipped_chunks: 0,
                remesh_budget_chunks_per_frame: 0,
                material_palette_version: "fixture",
                vertex_color_face_variation: false,
                top_side_color_separation: false,
                variation_bucket_count: 0,
                cache_key: String::new(),
            },
            visible_tiles: BTreeSet::new(),
            visible_chunks: BTreeSet::new(),
            tile_summaries_by_tile: BTreeMap::new(),
            creature_refs_by_tile: BTreeMap::new(),
            selection_positions_by_raw_id: BTreeMap::new(),
        })
        .insert_resource(crate::bevy_shell::LastCommittedIslandClimate(None))
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes([], 9.95))
        .insert_resource(State { framing: Some((focus, 0.72)), ..default() })
        .add_systems(Update, orchard::fx::frame_hand_focus);

    let offset = Vec3::new(0.4, 3., 3.8);
    let staged = Transform::from_translation(fruit + offset).looking_at(fruit, Vec3::Y);
    let cam = app
        .world_mut()
        .spawn((
            Fvr03ProductionVoxelCamera { mode: Fvr03ProductionVoxelCameraMode::Orbit },
            staged,
            Projection::Perspective(PerspectiveProjection { fov: WORKSHOP_FOV, near: 0.08, far: 2600., ..default() }),
        ))
        .id();

    let step_frame = |app: &mut App| {
        app.world_mut().resource_mut::<Time>().advance_by(Duration::from_millis(50));
        app.update();
    };

    // The bed stays selected while the simulation worker owns the live world.
    // A camera glide should still advance without a round trip to that worker.
    step_frame(&mut app);
    step_frame(&mut app);
    let drifted = app.world().get::<Transform>(cam).unwrap().translation;
    assert!((0.1..20.0).contains(&drifted.distance(staged.translation)), "expected a local glide, got {drifted:?}");

    // Re-arm an in-flight hand_focus/framing and confirm aim() cancels both so
    // the camera remains fixed across PickUp frames 0..3 and Store frame 0.
    {
        let mut dock = app.world_mut().resource_mut::<State>();
        dock.hand_focus = Some(focus);
        dock.framing = Some((focus, 0.72));
    }
    aim(app.world_mut(), fruit, offset);
    {
        let dock = app.world().resource::<State>();
        assert!(dock.hand_focus.is_none() && dock.framing.is_none());
    }
    for _ in 0..4 {
        step_frame(&mut app);
        let pose = *app.world().get::<Transform>(cam).unwrap();
        assert_eq!(pose, staged);
    }
}
