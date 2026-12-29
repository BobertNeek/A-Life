//! Plant a second tree species (Autumn maple) via normal Shaper replay while
//! paused, freeze it at 40-55% once Shaper closes, verify matched pre-save and
//! fresh-process Continue renders plus exact saved growth and prior chime arch,
//! then observe ordinary resumed growth without Shaper open.
use super::*;
use std::path::Path;

const SPECIES: &str = "autumn_maple";
const SPECIES_CARD: &str = "Autumn maple";
const GROWTH_MIN: f32 = 0.40;
const GROWTH_RELEASE: f32 = 0.42;
const GROWTH_MAX: f32 = 0.55;
const VIEW_DISTANCE: f32 = 15.0;
const VIEW_OFFSET: Vec3 = Vec3::new(0.04, 0.52, 0.85);
const VIEW_LIFT: f32 = 0.13;
const RECEIPT_FILE: &str = "sapling-receipt.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Open,
    Tab,
    SelectMaple,
    ShrinkBrush,
    Plant,
    Hold(u64),
    Close(u64),
    CapturePreSave { tree: u64, frozen_bits: u32 },
    RestoreNewborn { tree: u64, frozen_bits: u32 },
    InspectReloaded,
    ReturnAfterReload,
    PrepareResumed,
    ObserveResumed { start_bits: u32 },
    ReturnAfterResumed,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(super) struct Receipt {
    pub(super) arch_id: u64,
    pub(super) arch_piece: alife_world::Piece,
    pub(super) tree_id: u64,
    pub(super) tree_piece: alife_world::Piece,
    pub(super) growth_bits: u32,
    pub(super) growth: f32,
    pub(super) wood_max_y_bits: u32,
    pub(super) wood_max_y: f32,
    pub(super) open_sprays: usize,
    pub(super) total_sprays: usize,
    pub(super) has_seedling: bool,
}

#[derive(Default)]
pub(super) struct Probe {
    arch: Option<(u64, alife_world::Piece)>,
    site: Option<Vec2>,
    pub(super) receipt: Option<Receipt>,
}

impl Probe {
    fn load_receipt(&mut self, folder: &Path) -> Receipt {
        self.receipt.get_or_insert_with(|| read_receipt(folder)).clone()
    }
}

fn verify_portrait_restored(w: &mut World, expected_id: Option<WorldEntityId>, label: &str) -> WorldEntityId {
    let selected = w
        .resource::<Fvr03ProductionVoxelSelectionResource>()
        .selected
        .and_then(|r| r.stable_id)
        .unwrap_or_else(|| panic!("{label}: missing selected resident"));
    if let Some(expected) = expected_id {
        assert_eq!(selected, expected, "{label}: lost selected newborn");
    }
    let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
    assert!(follow.enabled && follow.target_stable_id == Some(selected), "{label}: portrait did not restore follow");
    let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
    let at = position(w, feet(w, selected) + Vec3::Y * 0.45);
    assert!(at.distance(size * 0.5) < size.y * 0.20, "{label}: newborn off center at {at:?}");
    selected
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MeshStats {
    wood_max_y: f32,
    open_sprays: usize,
    total_sprays: usize,
    has_seedling: bool,
}

fn segment_distance(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= 1e-8 {
        return a.distance(p);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0., 1.);
    (a + ab * t).distance(p)
}

// Stay in the open sunlit meadow south of the brick path, far from the later
// Studio site (x85..93, z189..193), chime arch rolling lane, later canopy pair
// (x78..97, z199..203 and its 15.4m hold brush), acorn drop, nursery beds,
// creatures, and authored trees/props along both root and camera sightline.
fn find_clear_site_in_world(world: &HeadlessWorld) -> Vec2 {
    let terrain = world.terrain().unwrap();
    let surface = terrain.surface();
    let village = world.village_snapshot();
    let objects = world.object_snapshot_map();
    let beds = &world.ecology().orchard_beds;
    let props = alife_world::island_dressing::island_dressing();
    let ray_span = VIEW_OFFSET.xz() * (VIEW_DISTANCE * 1.25);

    let mut best: Option<(f32, Vec2)> = None;
    for x in 72..=96 {
        for z in 200..=224 {
            let (xf, zf) = (x as f32, z as f32);
            if (83.0..=95.5).contains(&xf) && (187.0..=197.0).contains(&zf) {
                continue;
            }
            // Keep outside canopy::plot's willow/cypress sites (x78..97, z199..203)
            // and its 15.4 m hold brush centered around the willow at (92..97, 199..203).
            let near_willow_x = xf.clamp(92.0, 97.0);
            let near_willow_z = zf.clamp(199.0, 203.0);
            if (xf - near_willow_x).hypot(zf - near_willow_z) < 17.5 {
                continue;
            }
            let near_cypress_x = xf.clamp(78.0, 83.0);
            let near_cypress_z = zf.clamp(199.0, 203.0);
            if (xf - near_cypress_x).hypot(zf - near_cypress_z) < 6.0 {
                continue;
            }
            let surround = [(0., 0.), (2., 0.), (-2., 0.), (0., 2.), (0., -2.)];
            if !surround.into_iter().all(|(dx, dz)| {
                terrain.walkable(xf + dx, zf + dz)
                    && world.island_water_at(xf + dx, zf + dz).is_none()
                    && surface.height(xf + dx, zf + dz).is_some()
            }) {
                continue;
            }
            if village.terrain.finish.contains_key(&alife_world::shaping::at(xf, zf)) {
                continue;
            }
            let origin = Vec2::new(xf, zf);
            let cam_xz = origin + ray_span;
            if !village
                .pieces
                .values()
                .all(|p| p.distance(xf, zf) >= 4.0 && segment_distance(origin, cam_xz, Vec2::new(p.x, p.z)) >= 4.5)
            {
                continue;
            }
            if !beds.iter().all(|b| (b.tile.x as f32 + 0.5 - xf).hypot(b.tile.z as f32 + 0.5 - zf) >= 5.0) {
                continue;
            }
            if !objects.values().all(|o| o.consumed || (o.position.x - xf).hypot(o.position.z - zf) > o.radius + 3.5) {
                continue;
            }
            let mut min_clearance = f32::INFINITY;
            let mut blocked = false;
            for (i, row) in props.iter().enumerate() {
                if !village.includes_row(i) {
                    continue;
                }
                let p = Vec2::new(row.position[0], row.position[2]);
                let d_tree = origin.distance(p);
                let d_ray = segment_distance(origin, cam_xz, p);
                if d_tree < 7.0 || d_ray < 5.5 {
                    blocked = true;
                    break;
                }
                min_clearance = min_clearance.min(d_tree).min(d_ray);
            }
            if blocked {
                continue;
            }
            let h0 = surface.height(xf, zf).unwrap();
            let slope = [(2., 0.), (-2., 0.), (0., 2.), (0., -2.)]
                .into_iter()
                .map(|(dx, dz)| (surface.height(xf + dx, zf + dz).unwrap() - h0).abs())
                .fold(0.0_f32, f32::max);
            let score = min_clearance - slope * 2.0;
            if best.is_none_or(|(best_score, _)| score > best_score) {
                best = Some((score, origin));
            }
        }
    }
    best.map(|(_, at)| at)
        .expect("no open sunlit meadow site for Autumn maple away from Studio, canopy pair, and props")
}

fn sapling_view(w: &mut World, x: f32, z: f32, scale: f32) -> Vec3 {
    let root = ground(w, x, z);
    let distance = VIEW_DISTANCE * scale;
    let focus = root + Vec3::Y * (VIEW_LIFT * distance);
    aim(w, focus, VIEW_OFFSET * distance);
    focus
}

fn try_inspect_tree(w: &mut World, tree: u64, expect_growing: bool) -> Option<MeshStats> {
    let village = scene(w).village_snapshot();
    let piece = village.pieces.get(&tree).expect("sapling piece missing from village");
    assert_eq!(piece.kind, SPECIES);
    let expected_ground = ground(w, piece.x, piece.z).y;

    let (root, root_scale, root_y) = {
        let mut roots = w.query::<(Entity, &Name, &Transform)>();
        roots.iter(w).find_map(|(e, label, pose)| {
            (label.as_str() == SPECIES && pose.translation.xz().distance(Vec2::new(piece.x, piece.z)) < 0.01)
                .then_some((e, pose.scale, pose.translation.y))
        })?
    };
    assert_eq!(root_scale, Vec3::splat(piece.scale), "scaled the whole tree instead of growing it");
    assert!((root_y - expected_ground).abs() < 0.05, "sapling root y={root_y} drifted from ground y={expected_ground}");

    let mut todo = vec![root];
    let mut has_seedling = false;
    let mut wood = None;
    let mut canopy = None;
    let mut gltf_parts = 0usize;
    while let Some(e) = todo.pop() {
        if let Some(children) = w.get::<Children>(e) {
            todo.extend(children.iter());
        }
        if !w.get::<InheritedVisibility>(e).is_some_and(|vis| vis.get()) {
            continue;
        }
        let Some(mesh) = w.get::<Mesh3d>(e) else { continue };
        if w.get::<Name>(e).is_some_and(|n| n.as_str() == "Seedling") {
            has_seedling = true;
        }
        if let Some(gltf_name) = w.get::<bevy::gltf::GltfMeshName>(e) {
            gltf_parts += 1;
            if expect_growing {
                assert!(
                    mesh.0.path().is_none(),
                    "mature adult mesh {:?} shown before growth completed on {}",
                    mesh.0.path(),
                    gltf_name.0
                );
            }
            if gltf_name.0.starts_with("Canopy_") {
                canopy = Some(mesh.0.clone());
            } else if gltf_name.0.starts_with("Wood_") {
                wood = Some(mesh.0.clone());
            }
        }
    }

    let wood_handle = wood?;
    let canopy_handle = canopy?;
    assert!(gltf_parts >= 2, "expected procedural wood and canopy parts, found {gltf_parts}");

    let meshes = w.resource::<Assets<Mesh>>();
    let wood_mesh = meshes.get(&wood_handle)?;
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(wood_pts)) = wood_mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("sapling wood mesh missing Float32x3 positions");
    };
    let wood_max_y = wood_pts.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    assert!(wood_max_y.is_finite() && wood_max_y > 1.5, "sapling wood height unexpected: {wood_max_y}");

    let canopy_mesh = meshes.get(&canopy_handle)?;
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(canopy_pts)) =
        canopy_mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        panic!("sapling canopy mesh missing Float32x3 positions");
    };
    assert_eq!(canopy_pts.len() % 7, 0, "unexpected maple canopy spray vertex layout: {}", canopy_pts.len());
    let total_sprays = canopy_pts.len() / 7;
    let open_sprays = canopy_pts.as_chunks::<7>().0.iter().filter(|p| p[0] != p[1]).count();
    if expect_growing {
        assert!(
            wood_max_y < 8.5,
            "sapling wood height {wood_max_y} already matches full adult height while still growing"
        );
        assert!(
            open_sprays > 0 && open_sprays < total_sprays,
            "expected partly opened canopy sprays (0 < {open_sprays} < {total_sprays})"
        );
    } else {
        assert!(
            !has_seedling && canopy_handle.path().is_some(),
            "mature sapling did not restore original adult canopy"
        );
    }

    Some(MeshStats { wood_max_y, open_sprays, total_sprays, has_seedling })
}

fn validate_village(village: &alife_world::Village, receipt: &Receipt) {
    assert_eq!(receipt.arch_piece.kind, "wind_chime_arch");
    assert_eq!(receipt.tree_piece.kind, SPECIES);
    assert!(
        receipt.arch_id < receipt.tree_id,
        "prior arch id {} not before tree id {}",
        receipt.arch_id,
        receipt.tree_id
    );
    assert_eq!(village.pieces.get(&receipt.arch_id), Some(&receipt.arch_piece), "prior chime arch missing or altered");
    assert!(!village.forming.contains_key(&receipt.arch_id), "prior chime arch is still forming");
    assert_eq!(village.pieces.get(&receipt.tree_id), Some(&receipt.tree_piece), "saved sapling missing or altered");
    let growth = village.growth.get(&receipt.tree_id).copied().expect("saved sapling lost its active growth entry");
    assert!((GROWTH_MIN..=GROWTH_MAX).contains(&growth), "saved sapling growth {growth:.4} outside 40-55%");
    assert_eq!(
        growth.to_bits(),
        receipt.growth_bits,
        "saved sapling growth drifted from {} ({:#010x}) to {growth} ({:#010x})",
        receipt.growth,
        receipt.growth_bits,
        growth.to_bits()
    );
}

pub(super) fn read_receipt(folder: &Path) -> Receipt {
    serde_json::from_slice(&std::fs::read(folder.join(RECEIPT_FILE)).expect("missing sapling receipt"))
        .expect("invalid sapling receipt")
}

pub(super) fn write_receipt(w: &World, folder: &Path, receipt: &Receipt) {
    let village = scene(w).village_snapshot();
    validate_village(&village, receipt);
    std::fs::write(folder.join(RECEIPT_FILE), serde_json::to_vec_pretty(receipt).unwrap()).unwrap();
}

pub(super) fn verify_checkpoint(w: &World, village: &alife_world::Village) {
    let receipt = read_receipt(&w.resource::<Run>().folder);
    validate_village(village, &receipt);
}

impl Walk {
    pub(super) fn sapling(&mut self, step: Step, w: &mut World, c: &mut Controls, tick: u64, elapsed: f64) -> Stage {
        use Step::*;
        let wait = self.stage;
        let next = match step {
            Open => {
                assert!(paused(w) && tick == self.entered);
                assert!(!w.resource::<shaper::Tray>().active());
                let village = scene(w).village_snapshot();
                let arch_id = self.building;
                let arch_piece = village.pieces.get(&arch_id).expect("built chime arch missing").clone();
                assert_eq!(arch_piece.kind, "wind_chime_arch");
                assert!(!village.forming.contains_key(&arch_id));
                let site = find_clear_site_in_world(scene(w));
                self.sapling.arch = Some((arch_id, arch_piece));
                self.sapling.site = Some(site);
                sapling_view(w, site.x, site.y, 1.0);
                c.tap(KeyCode::F9);
                Tab
            }
            Tab => {
                assert!(paused(w) && tick == self.entered);
                if self.frames < 4 || !w.resource::<shaper::Tray>().active() {
                    return wait;
                }
                c.click(button(w, "Grow"));
                SelectMaple
            }
            SelectMaple => {
                c.button = None;
                assert!(paused(w) && tick == self.entered && w.resource::<shaper::Tray>().active());
                if self.frames < 3 {
                    return wait;
                }
                c.click(button(w, SPECIES_CARD));
                ShrinkBrush
            }
            ShrinkBrush => {
                c.button = None;
                assert!(paused(w) && tick == self.entered && w.resource::<shaper::Tray>().active());
                // Grow reports full width, including the 0.75 m minimum radius.
                // Use the smallest brush regardless of the last Paths setting.
                if self.frames >= 2 && revisit::visible(w, |s| s == "1.5 m") {
                    return Stage::Sapling(Plant);
                }
                assert!(self.frames < 24, "could not narrow the Grow brush to its 1.5 m minimum width");
                if self.frames.is_multiple_of(2) {
                    c.tap(KeyCode::BracketLeft);
                }
                return wait;
            }
            Plant => {
                assert!(paused(w) && tick == self.entered && w.resource::<shaper::Tray>().active());
                let site = self.sapling.site.expect("chosen sapling site");
                let pixel = position(w, ground(w, site.x, site.y));
                c.at = pixel;
                if self.frames < 3 {
                    return wait;
                }
                let next_tree = scene(w).village_snapshot().latest() + 1;
                assert!(revisit::visible(w, |s| s.contains("Click to plant") && s.contains(SPECIES_CARD)));
                c.click(pixel);
                Hold(next_tree)
            }
            Hold(tree) => {
                assert!(paused(w) && tick == self.entered && w.resource::<shaper::Tray>().active());
                assert_eq!(c.button, Some(MouseButton::Left));
                let village = scene(w).village_snapshot();
                assert_eq!(village.latest(), tree, "Grow planted more than one sapling");
                assert_eq!(village.pieces[&tree].kind, SPECIES);
                assert!(village.growth.contains_key(&tree), "sapling finished growing before release");
                let progress = village.progress(tree);
                if progress < GROWTH_RELEASE {
                    return wait;
                }
                assert!(
                    (GROWTH_MIN..=GROWTH_MAX).contains(&progress),
                    "held sapling progress {progress:.4} left 40-55% band"
                );
                c.button = None;
                Close(tree)
            }
            Close(tree) => {
                assert!(paused(w) && tick == self.entered && c.button.is_none());
                if self.frames == 0 {
                    return wait;
                }
                if self.frames == 1 {
                    assert!(w.resource::<shaper::Tray>().active());
                    c.tap(KeyCode::Escape);
                    return wait;
                }
                if w.resource::<shaper::Tray>().active() {
                    assert!(self.frames < 12, "Escape did not close Shaper");
                    return wait;
                }
                assert!(!menu::is_open(w.resource::<menu::MenuState>()));
                let village = scene(w).village_snapshot();
                assert_eq!(village.latest(), tree);
                let piece = &village.pieces[&tree];
                assert_eq!(piece.kind, SPECIES);
                let growth =
                    village.growth.get(&tree).copied().expect("sapling lost active growth when closing Shaper");
                assert!(
                    (GROWTH_MIN..=GROWTH_MAX).contains(&growth),
                    "closed sapling progress {growth:.4} left 40-55% band"
                );
                sapling_view(w, piece.x, piece.z, piece.scale);
                CapturePreSave { tree, frozen_bits: growth.to_bits() }
            }
            CapturePreSave { tree, frozen_bits } => {
                assert!(paused(w) && tick == self.entered && !w.resource::<shaper::Tray>().active());
                if self.frames == 0 {
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                }
                let village = scene(w).village_snapshot();
                assert_eq!(
                    village.growth.get(&tree).copied().map(f32::to_bits),
                    Some(frozen_bits),
                    "paused sapling drifted outside Shaper before save"
                );
                if self.frames < 6 {
                    return wait;
                }
                let Some(stats) = try_inspect_tree(w, tree, true) else {
                    assert!(self.frames < 120, "sapling growing mesh did not appear before save");
                    return wait;
                };
                let piece = village.pieces[&tree].clone();
                let focus = ground(w, piece.x, piece.z) + Vec3::Y * (VIEW_LIFT * VIEW_DISTANCE * piece.scale);
                navigate::check_view(w, "sapling pre-save view", focus, 0.35);
                let (arch_id, arch_piece) = self.sapling.arch.as_ref().unwrap().clone();
                let growth = f32::from_bits(frozen_bits);
                let receipt = Receipt {
                    arch_id,
                    arch_piece,
                    tree_id: tree,
                    tree_piece: piece,
                    growth_bits: frozen_bits,
                    growth,
                    wood_max_y_bits: stats.wood_max_y.to_bits(),
                    wood_max_y: stats.wood_max_y,
                    open_sprays: stats.open_sprays,
                    total_sprays: stats.total_sprays,
                    has_seedling: stats.has_seedling,
                };
                validate_village(&village, &receipt);
                eprintln!(
                    "21c-sapling-saved: {SPECIES} {tree} at {:.2}% grown (bits={frozen_bits:#010x}), wood_y={:.3}, sprays={}/{}, seedling={}",
                    growth * 100.,
                    stats.wood_max_y,
                    stats.open_sprays,
                    stats.total_sprays,
                    stats.has_seedling
                );
                self.sapling.receipt = Some(receipt);
                shot(w, "21c-sapling-saved");
                let selected = w
                    .resource::<Fvr03ProductionVoxelSelectionResource>()
                    .selected
                    .and_then(|r| r.stable_id)
                    .expect("planting sapling lost the selected resident");
                if let Some(birth) = self.birth {
                    let child = scene(w).organism_registry().get(birth).unwrap().world_entity_id();
                    assert_eq!(selected, child, "planting sapling lost the selected newborn");
                    if w.contains_resource::<WorkshopCard>() {
                        assert_eq!(scene(w).entity(child).unwrap().label, workshop::NEWBORN_NAME);
                    }
                }
                click_portrait(w, c);
                RestoreNewborn { tree, frozen_bits }
            }
            RestoreNewborn { tree, frozen_bits } => {
                c.button = None;
                assert!(paused(w) && tick == self.entered && !w.resource::<shaper::Tray>().active());
                if self.frames == 1 {
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                }
                assert_eq!(
                    scene(w).village_snapshot().growth.get(&tree).copied().map(f32::to_bits),
                    Some(frozen_bits),
                    "paused sapling drifted outside Shaper while restoring newborn view"
                );
                if self.frames < 12 || elapsed < 0.9 {
                    return wait;
                }
                let expected =
                    self.birth.map(|birth| scene(w).organism_registry().get(birth).unwrap().world_entity_id());
                let selected = verify_portrait_restored(w, expected, "before save");
                if w.contains_resource::<WorkshopCard>() {
                    assert_eq!(scene(w).entity(selected).unwrap().label, workshop::NEWBORN_NAME);
                }
                let ux = w.resource::<Fvr05ProductionUxStateResource>();
                assert_eq!(ux.settings.selected_stable_id, Some(selected.raw()));
                assert!(ux.settings.follow_selection);
                return Stage::Save;
            }
            InspectReloaded => {
                assert!(paused(w) && tick == self.entered && !w.resource::<shaper::Tray>().active());
                let folder = w.resource::<Run>().folder.clone();
                let receipt = self.sapling.load_receipt(&folder);
                let village = scene(w).village_snapshot();
                validate_village(&village, &receipt);
                if self.frames == 0 {
                    sapling_view(w, receipt.tree_piece.x, receipt.tree_piece.z, receipt.tree_piece.scale);
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                    return wait;
                }
                if self.frames < 6 {
                    return wait;
                }
                let Some(stats) = try_inspect_tree(w, receipt.tree_id, true) else {
                    assert!(self.frames < 120, "reloaded sapling growing mesh did not appear");
                    return wait;
                };
                assert_eq!(
                    stats.wood_max_y.to_bits(),
                    receipt.wood_max_y_bits,
                    "reloaded sapling wood height {} differed from saved {}",
                    stats.wood_max_y,
                    receipt.wood_max_y
                );
                assert_eq!(stats.open_sprays, receipt.open_sprays, "reloaded sapling open sprays differed");
                assert_eq!(stats.total_sprays, receipt.total_sprays, "reloaded sapling total sprays differed");
                assert_eq!(stats.has_seedling, receipt.has_seedling, "reloaded sapling seedling differed");
                let focus = ground(w, receipt.tree_piece.x, receipt.tree_piece.z)
                    + Vec3::Y * (VIEW_LIFT * VIEW_DISTANCE * receipt.tree_piece.scale);
                navigate::check_view(w, "sapling restored view", focus, 0.35);
                eprintln!(
                    "22b-sapling-restored: {SPECIES} {} matched {:.2}% grown (bits={:#010x}), wood_y={:.3}, sprays={}/{}, seedling={}",
                    receipt.tree_id,
                    receipt.growth * 100.,
                    receipt.growth_bits,
                    stats.wood_max_y,
                    stats.open_sprays,
                    stats.total_sprays,
                    stats.has_seedling
                );
                shot(w, "22b-sapling-restored");
                let selected = w
                    .resource::<Fvr03ProductionVoxelSelectionResource>()
                    .selected
                    .and_then(|r| r.stable_id)
                    .expect("resident remained selected after sapling reload check");
                if w.contains_resource::<WorkshopCard>() {
                    assert_eq!(scene(w).entity(selected).unwrap().label, workshop::NEWBORN_NAME);
                }
                click_portrait(w, c);
                ReturnAfterReload
            }
            ReturnAfterReload => {
                c.button = None;
                assert!(paused(w) && tick == self.entered && !w.resource::<shaper::Tray>().active());
                if self.frames == 1 {
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                }
                let folder = w.resource::<Run>().folder.clone();
                let receipt = self.sapling.load_receipt(&folder);
                let village = scene(w).village_snapshot();
                validate_village(&village, &receipt);
                if self.frames < 12 || elapsed < 0.9 {
                    return wait;
                }
                let _ = verify_portrait_restored(w, None, "after reload return");
                c.click(button(w, "Resume"));
                return Stage::Resume;
            }
            PrepareResumed => {
                c.button = None;
                assert!(!paused(w) && !w.resource::<shaper::Tray>().active());
                assert!(!menu::is_open(w.resource::<menu::MenuState>()));
                let folder = w.resource::<Run>().folder.clone();
                let receipt = self.sapling.load_receipt(&folder);
                let start = scene(w).village_snapshot().progress(receipt.tree_id);
                assert!(
                    start < 1.0,
                    "sapling {} already reached natural maturity before resumed progress check",
                    receipt.tree_id
                );
                sapling_view(w, receipt.tree_piece.x, receipt.tree_piece.z, receipt.tree_piece.scale);
                c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                ObserveResumed { start_bits: start.to_bits() }
            }
            ObserveResumed { start_bits } => {
                assert!(!paused(w) && !w.resource::<shaper::Tray>().active());
                let folder = w.resource::<Run>().folder.clone();
                let receipt = self.sapling.load_receipt(&folder);
                let village = scene(w).village_snapshot();
                assert_eq!(village.pieces.get(&receipt.arch_id), Some(&receipt.arch_piece));
                assert_eq!(village.pieces.get(&receipt.tree_id), Some(&receipt.tree_piece));
                let start = f32::from_bits(start_bits);
                let progress = village.progress(receipt.tree_id);
                let target = (start.max(receipt.growth) + 0.025).min(0.95);
                if progress < target || tick < self.entered + 5 || self.frames < 6 {
                    return wait;
                }
                assert!(
                    progress < 1.0,
                    "ordinary resumed play reached maturity before sampling in-progress growth ({progress:.4})"
                );
                let Some(stats) = try_inspect_tree(w, receipt.tree_id, true) else {
                    assert!(self.frames < 120, "resumed sapling mesh did not appear");
                    return wait;
                };
                assert!(
                    progress > receipt.growth,
                    "ordinary resumed play did not grow sapling beyond saved {:.4} (got {progress:.4})",
                    receipt.growth
                );
                assert!(
                    progress > start,
                    "ordinary resumed play did not advance sapling past {start:.4} (got {progress:.4})"
                );
                assert!(
                    stats.wood_max_y > receipt.wood_max_y,
                    "resumed sapling wood did not grow taller ({} <= {})",
                    stats.wood_max_y,
                    receipt.wood_max_y
                );
                assert!(
                    stats.open_sprays >= receipt.open_sprays,
                    "resumed sapling lost open leaf sprays ({} < {})",
                    stats.open_sprays,
                    receipt.open_sprays
                );
                eprintln!(
                    "23b-sapling-resumed: {SPECIES} {} grew {:.2}% -> {:.2}% during ordinary resumed play (wood_y {:.3} -> {:.3}, sprays {} -> {}/{})",
                    receipt.tree_id,
                    receipt.growth * 100.,
                    progress * 100.,
                    receipt.wood_max_y,
                    stats.wood_max_y,
                    receipt.open_sprays,
                    stats.open_sprays,
                    stats.total_sprays
                );
                shot(w, "23b-sapling-resumed");
                authority(w);
                c.tap(KeyCode::Space);
                click_portrait(w, c);
                ReturnAfterResumed
            }
            ReturnAfterResumed => {
                c.button = None;
                assert!(!w.resource::<shaper::Tray>().active());
                if self.frames == 1 {
                    c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                }
                if !paused(w) || self.frames < 12 || elapsed < 0.9 {
                    return wait;
                }
                let _ = verify_portrait_restored(w, None, "after resumed sapling");
                return Stage::Serve(serve::Step::Find);
            }
        };
        Stage::Sapling(next)
    }
}

#[test]
fn sapling_receipt_roundtrip_and_village_validation_enforce_arch_tree_and_exact_growth() {
    let mut world = HeadlessWorld::new(SEED);
    world.enable_island_v2_for_new_game().unwrap();
    let arch_plan = (83..=94)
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
    world.shape_island(alife_world::Shape::Place(arch_plan, None)).unwrap();
    let arch_id = world.village_snapshot().latest();
    world.advance_shaping(3.0, Some(arch_id), None).unwrap();
    let arch_piece = world.village_snapshot().pieces[&arch_id].clone();

    let site = find_clear_site_in_world(&world);
    assert!(!(85.0..=93.0).contains(&site.x) || !(189.0..=193.0).contains(&site.y));
    assert!((site.x - site.x.clamp(92.0, 97.0)).hypot(site.y - site.y.clamp(199.0, 203.0)) >= 17.5);
    assert!(world.terrain().unwrap().walkable(site.x, site.y));
    assert!(world.island_water_at(site.x, site.y).is_none());

    world
        .shape_island(alife_world::Shape::Grow {
            kind: SPECIES.into(),
            center: [site.x, site.y],
            radius: 0.9,
            density: 0.72,
            erase: false,
        })
        .unwrap();
    let tree_id = world.village_snapshot().latest();
    assert!(arch_id < tree_id);
    assert_ne!(world.village_snapshot().latest(), arch_id);
    world.advance_shaping(0.72, None, Some(([site.x, site.y], 0.9))).unwrap();

    let village = world.village_snapshot();
    let tree_piece = village.pieces[&tree_id].clone();
    let growth = village.growth[&tree_id];
    let wood_max_y = f32::from_bits(0x4088_51ec);
    let receipt = Receipt {
        arch_id,
        arch_piece,
        tree_id,
        tree_piece,
        growth_bits: growth.to_bits(),
        growth,
        wood_max_y_bits: wood_max_y.to_bits(),
        wood_max_y,
        open_sprays: 64,
        total_sprays: 1176,
        has_seedling: true,
    };
    let parsed: Receipt = serde_json::from_slice(&serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
    assert_eq!(parsed, receipt);
    validate_village(&village, &parsed);

    // Later plantings (e.g., canopy trees) leave both the prior arch and sapling verifiable.
    world
        .shape_island(alife_world::Shape::Grow {
            kind: "river_willow".into(),
            center: [92., 199.],
            radius: 0.9,
            density: 0.72,
            erase: false,
        })
        .unwrap();
    let later = world.village_snapshot();
    assert!(later.latest() > tree_id);
    validate_village(&later, &parsed);

    let mut drifted = parsed.clone();
    drifted.growth_bits ^= 1;
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| validate_village(&village, &drifted))).is_err());

    let mut wrong_arch = parsed;
    wrong_arch.arch_piece.x += 0.5;
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| validate_village(&village, &wrong_arch))).is_err());
}
