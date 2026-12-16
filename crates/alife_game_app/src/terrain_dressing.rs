//! Deterministic biome-aware dressing for the display-only terrain layer.
use crate::{Fvr03ProductionVoxelMaterialKind as M, Fvr07ProductionDressingKind as K};
use alife_world::VoxelTileCoord;
use bevy::{
    asset::RenderAssetUsages,
    color::LinearRgba,
    mesh::Indices,
    prelude::{App, Assets, Color, Handle, Mesh, StandardMaterial, Vec3},
    render::render_resource::PrimitiveTopology,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    f32::consts::{FRAC_PI_2, FRAC_PI_4, TAU},
};

pub(crate) const PRODUCTION_DRESSING_KINDS: [K; 13] = [
    K::LeafPatch,
    K::MushroomCluster,
    K::PebbleCluster,
    K::NestMarker,
    K::FoodResource,
    K::FlowerPatch,
    K::ReedCluster,
    K::LichenRock,
    K::HazardFungus,
    K::DeadLeafPatch,
    K::AlienFern,
    K::CrimsonSpire,
    K::GlowBulbCluster,
];
const MINIMUM_CLUSTER_PRIORITY: [K; 17] = [
    K::ReedCluster,
    K::HazardFungus,
    K::LichenRock,
    K::FlowerPatch,
    K::DeadLeafPatch,
    K::AlienFern,
    K::CrimsonSpire,
    K::GlowBulbCluster,
    K::HazardFungus,
    K::LeafPatch,
    K::FlowerPatch,
    K::MushroomCluster,
    K::FoodResource,
    K::PebbleCluster,
    K::NestMarker,
    K::LeafPatch,
    K::HazardFungus,
];
const COMFORT_CLUSTER_PRIORITY: [K; 33] = [
    K::ReedCluster,
    K::HazardFungus,
    K::LichenRock,
    K::FlowerPatch,
    K::DeadLeafPatch,
    K::HazardFungus,
    K::CrimsonSpire,
    K::GlowBulbCluster,
    K::AlienFern,
    K::CrimsonSpire,
    K::GlowBulbCluster,
    K::AlienFern,
    K::LeafPatch,
    K::FlowerPatch,
    K::FoodResource,
    K::MushroomCluster,
    K::PebbleCluster,
    K::NestMarker,
    K::HazardFungus,
    K::HazardFungus,
    K::HazardFungus,
    K::LeafPatch,
    K::LeafPatch,
    K::LeafPatch,
    K::FlowerPatch,
    K::FlowerPatch,
    K::FoodResource,
    K::MushroomCluster,
    K::ReedCluster,
    K::ReedCluster,
    K::LichenRock,
    K::DeadLeafPatch,
    K::FlowerPatch,
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TerrainDressingTile {
    pub tile: VoxelTileCoord,
    pub material: M,
    pub height: f32,
    pub resource_bias: f32,
    pub hazard_pressure: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProductionTerrainDressingSpawn {
    pub kind: K,
    pub tile: VoxelTileCoord,
    pub translation: Vec3,
    pub scale: Vec3,
    pub yaw_radians: f32,
    pub cluster_id: u32,
    pub display_only: bool,
}

pub(crate) struct TerrainDressingLibrary {
    meshes: BTreeMap<K, Handle<Mesh>>,
    materials: BTreeMap<K, Handle<StandardMaterial>>,
}
impl TerrainDressingLibrary {
    pub fn mesh(&self, kind: K) -> Handle<Mesh> {
        self.meshes.get(&kind).unwrap_or_else(|| panic!("missing terrain dressing mesh {kind:?}")).clone()
    }
    pub fn material(&self, kind: K) -> Handle<StandardMaterial> {
        self.materials.get(&kind).unwrap_or_else(|| panic!("missing terrain dressing material {kind:?}")).clone()
    }
}

fn spec(kind: K) -> (u32, [f32; 3], f32, [f32; 3], f32, [f32; 3]) {
    match kind {
        K::LeafPatch => (2, [1.38, 1.58, 1.34], 0.035, [0.54, 0.70, 0.46], 0.86, [0.0; 3]),
        K::MushroomCluster => (2, [1.26, 1.46, 1.26], 0.035, [0.82, 0.76, 0.86], 0.76, [0.0; 3]),
        K::PebbleCluster => (1, [1.00, 0.82, 1.00], 0.02, [0.70, 0.74, 0.66], 0.92, [0.0; 3]),
        K::NestMarker => (1, [1.08, 0.76, 1.08], 0.02, [0.74, 0.60, 0.42], 0.86, [0.0; 3]),
        K::FoodResource => (2, [1.28, 1.50, 1.28], 0.035, [0.76, 0.84, 0.62], 0.76, [0.0; 3]),
        K::FlowerPatch => (2, [1.32, 1.62, 1.32], 0.035, [0.88, 0.90, 0.82], 0.86, [0.0; 3]),
        K::ReedCluster => (2, [1.24, 1.72, 1.24], 0.0, [0.64, 0.76, 0.54], 0.86, [0.0; 3]),
        K::LichenRock => (1, [1.12, 0.96, 1.12], 0.02, [0.70, 0.74, 0.66], 0.92, [0.0; 3]),
        K::HazardFungus => (2, [1.32, 1.58, 1.32], 0.035, [1.00, 0.62, 0.52], 0.68, [0.08, 0.012, 0.018]),
        K::DeadLeafPatch => (2, [1.18, 0.76, 1.18], 0.02, [0.84, 0.70, 0.52], 0.86, [0.0; 3]),
        K::AlienFern => (2, [1.44, 1.42, 1.30], 0.035, [0.64, 0.82, 0.54], 0.86, [0.0; 3]),
        K::CrimsonSpire => (2, [1.05, 1.68, 1.05], 0.035, [0.92, 0.52, 0.46], 0.76, [0.0; 3]),
        K::GlowBulbCluster => (2, [1.16, 1.30, 1.16], 0.035, [0.62, 0.78, 0.92], 0.70, [0.018, 0.035, 0.055]),
    }
}

pub(crate) fn plan_production_terrain_dressing(
    tiles: &BTreeMap<VoxelTileCoord, TerrainDressingTile>,
    occupied: &BTreeSet<VoxelTileCoord>,
    cap: usize,
    tile_stride: u16,
    minimum_floor: bool,
) -> Vec<ProductionTerrainDressingSpawn> {
    if cap == 0 || tiles.is_empty() {
        return Vec::new();
    }
    let (stride, bsz) = (i32::from(tile_stride.max(1)), i32::from(tile_stride.max(1)) * 2);
    let mut cands: Vec<_> = tiles.values().filter(|t| !occupied.contains(&t.tile)).copied().collect();
    cands.sort_by_key(|t| {
        (
            occupied
                .iter()
                .map(|o| i64::from(t.tile.x - o.x).pow(2) + i64::from(t.tile.z - o.z).pow(2))
                .min()
                .unwrap_or_default(),
            dressing_hash(t.tile),
            t.tile.x,
            t.tile.z,
        )
    });
    let (mut anchors, mut spawns, mut cid) = (BTreeSet::new(), Vec::with_capacity(cap), 1_u32);
    let bucket = |t: VoxelTileCoord| (t.x.div_euclid(bsz), t.z.div_euclid(bsz));
    let prio = if minimum_floor { MINIMUM_CLUSTER_PRIORITY.as_slice() } else { COMFORT_CLUSTER_PRIORITY.as_slice() };
    for &kind in prio {
        if let Some(tile) = cands
            .iter()
            .copied()
            .find(|t| kind_is_compatible(kind, t, tiles, stride) && !anchors.contains(&bucket(t.tile)))
        {
            anchors.insert(bucket(tile.tile));
            append_cluster(&mut spawns, cap, kind, &tile, (tile_stride, minimum_floor), cid, occupied);
            cid += 1;
        }
    }
    for tile in cands {
        if spawns.len() >= cap {
            break;
        }
        let (b, kind) = (bucket(tile.tile), biome_dressing_kind(tile));
        if anchors.contains(&b) || !kind_is_compatible(kind, &tile, tiles, stride) {
            continue;
        }
        anchors.insert(b);
        append_cluster(&mut spawns, cap, kind, &tile, (tile_stride, minimum_floor), cid, occupied);
        cid += 1;
    }
    spawns
}

pub(crate) fn create_terrain_dressing_library(app: &mut App) -> TerrainDressingLibrary {
    let meshes = PRODUCTION_DRESSING_KINDS
        .into_iter()
        .map(|k| (k, app.world_mut().resource_mut::<Assets<Mesh>>().add(build_mesh(k))))
        .collect();
    let materials = PRODUCTION_DRESSING_KINDS
        .into_iter()
        .map(|k| {
            let (_, _, _, c, r, e) = spec(k);
            (
                k,
                app.world_mut().resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
                    base_color: Color::srgb(c[0], c[1], c[2]),
                    perceptual_roughness: r,
                    metallic: 0.0,
                    emissive: LinearRgba::rgb(e[0], e[1], e[2]),
                    cull_mode: None,
                    unlit: false,
                    ..Default::default()
                }),
            )
        })
        .collect();
    TerrainDressingLibrary { meshes, materials }
}

fn append_cluster(
    spawns: &mut Vec<ProductionTerrainDressingSpawn>,
    cap: usize,
    kind: K,
    tile: &TerrainDressingTile,
    (stride, min_floor): (u16, bool),
    cluster_id: u32,
    occupied: &BTreeSet<VoxelTileCoord>,
) {
    let (children, sc, y_off, ..) = spec(kind);
    let (fp, hash) = (f32::from(stride.max(1)), dressing_hash(tile.tile));
    for c in 0..children {
        if spawns.len() >= cap {
            break;
        }
        let angle = ((hash.rotate_left(c * 5) & 0xffff) as f32 / 65535.0 + c as f32 * 0.618_034) * TAU;
        let rad = if children == 1 { 0.0 } else { fp * (0.15 + 0.105 * f32::from((c % 3) as u8)) };
        let j = f32::from(((hash.rotate_right(c * 3) >> 8) & 0x3) as u8) * 0.012;
        let sil = if c % 2 == 0 {
            Vec3::new(1.16 + j, 0.96, 0.86 - j * 0.5)
        } else {
            Vec3::new(0.86 - j * 0.5, 1.08, 1.16 + j)
        };
        let translation = Vec3::new(
            tile.tile.x as f32 + 0.5 + angle.cos() * rad,
            tile.height + y_off,
            tile.tile.z as f32 + 0.5 + angle.sin() * rad,
        );
        if !clears_occupied(translation, occupied) {
            continue;
        }
        let scale = Vec3::from_array(sc)
            * if min_floor { 0.92 } else { 1.0 }
            * (0.91 + f32::from(((hash >> (c % 12)) & 0x7) as u8) * 0.025)
            * sil;
        spawns.push(ProductionTerrainDressingSpawn {
            kind,
            tile: tile.tile,
            translation,
            scale,
            yaw_radians: angle + f32::from((hash & 0xff) as u8) / 255.0,
            cluster_id,
            display_only: true,
        });
    }
}

fn kind_is_compatible(
    kind: K,
    t: &TerrainDressingTile,
    tiles: &BTreeMap<VoxelTileCoord, TerrainDressingTile>,
    s: i32,
) -> bool {
    match kind {
        K::LeafPatch | K::FlowerPatch => matches!(t.material, M::SafeGrass | M::Resource),
        K::MushroomCluster => matches!(t.material, M::Resource | M::Decay),
        K::FoodResource => t.material == M::Resource || t.resource_bias >= 0.38,
        K::PebbleCluster => matches!(t.material, M::Stone | M::Sand | M::Soil),
        K::NestMarker => matches!(t.material, M::SafeGrass | M::Resource | M::Soil),
        K::ReedCluster => {
            t.material == M::Water
                || [(0, -s), (s, 0), (0, s), (-s, 0)].into_iter().any(|(dx, dz)| {
                    tiles
                        .get(&VoxelTileCoord::new(t.tile.x + dx, t.tile.z + dz))
                        .is_some_and(|n| n.material == M::Water)
                })
        }
        K::LichenRock => t.material == M::Stone,
        K::HazardFungus => t.material == M::Hazard || t.hazard_pressure >= 0.38,
        K::DeadLeafPatch => matches!(t.material, M::Decay | M::Soil | M::Sand),
        K::AlienFern => matches!(t.material, M::SafeGrass | M::Resource | M::Decay),
        K::CrimsonSpire => matches!(t.material, M::SafeGrass | M::Resource | M::Hazard),
        K::GlowBulbCluster => matches!(t.material, M::Resource | M::Decay | M::Hazard),
    }
}

fn biome_dressing_kind(t: TerrainDressingTile) -> K {
    let h = dressing_hash(t.tile);
    match t.material {
        M::SafeGrass => {
            [K::FlowerPatch, K::AlienFern, K::CrimsonSpire, K::LeafPatch, K::LeafPatch, K::LeafPatch][(h % 6) as usize]
        }
        M::Resource => {
            [K::FoodResource, K::FlowerPatch, K::MushroomCluster, K::AlienFern, K::GlowBulbCluster, K::CrimsonSpire]
                [(h % 6) as usize]
        }
        M::Hazard => [K::GlowBulbCluster, K::CrimsonSpire, K::HazardFungus, K::HazardFungus][(h % 4) as usize],
        M::Decay => [K::MushroomCluster, K::GlowBulbCluster, K::AlienFern, K::DeadLeafPatch][(h % 4) as usize],
        M::Stone => K::LichenRock,
        M::Water => K::ReedCluster,
        M::Soil | M::Sand => {
            if h.is_multiple_of(4) {
                K::DeadLeafPatch
            } else {
                K::PebbleCluster
            }
        }
        _ => K::LeafPatch,
    }
}

fn clears_occupied(p: Vec3, occ: &BTreeSet<VoxelTileCoord>) -> bool {
    occ.iter().all(|o| (p.x - (o.x as f32 + 0.5)).powi(2) + (p.z - (o.z as f32 + 0.5)).powi(2) >= 0.7225)
}
fn dressing_hash(t: VoxelTileCoord) -> u32 {
    let mut v = (t.x as u32).wrapping_mul(0x9e37_79b9) ^ (t.z as u32).wrapping_mul(0x85eb_ca6b) ^ 0xf711_5eed;
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^ (v >> 15)
}

#[derive(Default)]
struct Builder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl Builder {
    fn quad(&mut self, q: [Vec3; 4], c: [f32; 4]) {
        let (n, b) = ((q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero().to_array(), self.positions.len() as u32);
        self.positions.extend(q.map(|v| v.to_array()));
        self.normals.extend([n; 4]);
        self.uvs.extend([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]);
        self.colors.extend([c; 4]);
        self.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    fn tri(&mut self, t: [Vec3; 3], c: [f32; 4]) {
        let (n, b) = ((t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero().to_array(), self.positions.len() as u32);
        self.positions.extend(t.map(|v| v.to_array()));
        self.normals.extend([n; 3]);
        self.uvs.extend([[0.5, 1.], [0., 0.], [1., 0.]]);
        self.colors.extend([c; 3]);
        self.indices.extend([b, b + 1, b + 2]);
    }
    fn prism(&mut self, center: Vec3, h: f32, r0: f32, r1: f32, c: [f32; 4]) {
        let ring = |r: f32, y: f32| {
            std::array::from_fn::<_, 4, _>(|i| {
                let a = FRAC_PI_4 + i as f32 * FRAC_PI_2;
                center + Vec3::new(a.cos() * r, y, a.sin() * r)
            })
        };
        let (bot, top) = (ring(r0, 0.0), ring(r1, h));
        for i in 0..4 {
            let n = (i + 1) % 4;
            self.quad([bot[n], bot[i], top[i], top[n]], c);
            self.tri([center + Vec3::Y * h, top[i], top[n]], c);
        }
    }
    fn blade(&mut self, center: Vec3, h: f32, w: f32, yaw: f32, c: [f32; 4]) {
        let dir = Vec3::new(yaw.sin(), 0., yaw.cos());
        let side = Vec3::new(dir.z, 0., -dir.x);
        let top = center + dir * h * 0.12 + Vec3::Y * h;
        self.quad([center - side * w, center + side * w, top + side * w * 0.12, top - side * w * 0.12], c);
    }
    fn leaf(&mut self, center: Vec3, len: f32, w: f32, yaw: f32, rise: f32, c: [f32; 4]) {
        let dir = Vec3::new(yaw.sin(), 0., yaw.cos());
        let side = Vec3::new(dir.z, 0., -dir.x);
        let (root, left, right, ridge, tip) = (
            center - dir * len * 0.45,
            center - side * w,
            center + side * w,
            center + dir * len * 0.08 + Vec3::Y * rise * 0.72,
            center + dir * len * 0.55 + Vec3::Y * rise,
        );
        for t in [[root, left, ridge], [root, ridge, right], [left, tip, ridge], [ridge, tip, right]] {
            self.tri(t, c);
        }
    }
    fn mushroom(&mut self, center: Vec3, h: f32, r: f32, stem: [f32; 4], cap: [f32; 4]) {
        self.prism(center, h, r * 0.22, r * 0.14, stem);
        let (top, under) = (center + Vec3::Y * (h + r * 0.24), center + Vec3::Y * (h - r * 0.06));
        let ring = std::array::from_fn::<_, 8, _>(|i| {
            let a = i as f32 * TAU / 8.;
            center + Vec3::new(a.cos() * r, h, a.sin() * r)
        });
        for i in 0..8 {
            let n = (i + 1) % 8;
            self.tri([top, ring[i], ring[n]], cap);
            self.tri([under, ring[n], ring[i]], stem);
        }
    }
    fn rock(&mut self, center: Vec3, r: f32, h: f32, c: [f32; 4], lichen: Option<[f32; 4]>) {
        let ring = std::array::from_fn::<_, 6, _>(|i| {
            let (a, v) = (i as f32 * TAU / 6., 0.86 + (i % 3) as f32 * 0.07);
            center + Vec3::new(a.cos() * r * v, 0., a.sin() * r / v)
        });
        let top = ring.map(|p| center + (p - center) * 0.66 + Vec3::Y * h);
        for i in 0..6 {
            let n = (i + 1) % 6;
            self.quad([ring[n], ring[i], top[i], top[n]], c);
            self.tri([center + Vec3::Y * (h * 1.08), top[i], top[n]], lichen.unwrap_or(c));
        }
    }
    fn finish(self) -> Mesh {
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
            .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
            .with_inserted_indices(Indices::U32(self.indices))
    }
}

fn build_mesh(kind: K) -> Mesh {
    let mut b = Builder::default();
    let rp = |a: f32, r: f32, y: f32| Vec3::new(a.cos() * r, y, a.sin() * r);
    match kind {
        K::LeafPatch => {
            for i in 0..8 {
                let a = i as f32 * TAU / 8. + 0.18;
                b.leaf(
                    rp(a, 0.10, 0.02),
                    0.60 - (i % 2) as f32 * 0.055,
                    0.20,
                    a,
                    0.14 + (i % 3) as f32 * 0.018,
                    [[0.26, 0.62, 0.08, 1.], [0.40, 0.74, 0.12, 1.]][i % 2],
                );
            }
            for i in 0..6 {
                let a = i as f32 * TAU / 6. + 0.70;
                b.leaf(
                    rp(a, 0.08, 0.10),
                    0.47 - (i % 2) as f32 * 0.04,
                    0.16,
                    a,
                    0.24 + (i % 3) as f32 * 0.025,
                    [[0.18, 0.50, 0.05, 1.], [0.50, 0.80, 0.16, 1.]][i % 2],
                );
            }
            for i in 0..4 {
                let a = i as f32 * FRAC_PI_2 + 0.42;
                b.blade(
                    rp(a, 0.13, 0.02),
                    0.38 + (i % 2) as f32 * 0.06,
                    0.028,
                    a + 0.32,
                    [[0.72, 0.16, 0.08, 1.], [0.56, 0.10, 0.22, 1.]][i % 2],
                );
            }
        }
        K::FlowerPatch => {
            for i in 0..8 {
                let a = i as f32 * TAU / 8. + 0.12;
                b.leaf(
                    rp(a, 0.08, 0.018),
                    0.42 - (i % 2) as f32 * 0.045,
                    0.13,
                    a,
                    0.12 + (i % 3) as f32 * 0.015,
                    [[0.22, 0.56, 0.07, 1.], [0.42, 0.70, 0.12, 1.]][i % 2],
                );
            }
            let petals = [[1., 0.32, 0.72, 1.], [0.90, 0.92, 1., 1.], [0.48, 0.58, 1., 1.]];
            for i in 0..5 {
                let (a, h) = (i as f32 * TAU / 5. + 0.35, 0.30 + (i % 3) as f32 * 0.055);
                let c = rp(a, 0.10 + (i % 3) as f32 * 0.075, 0.);
                b.prism(c, h, 0.030, 0.014, [0.30, 0.66, 0.10, 1.]);
                for p in 0..5 {
                    b.leaf(c + Vec3::Y * h, 0.14, 0.052, p as f32 * TAU / 5., 0.012, petals[i % 3]);
                }
                b.rock(c + Vec3::Y * h, 0.034, 0.020, [1., 0.82, 0.18, 1.], None);
            }
        }
        K::MushroomCluster | K::HazardFungus => {
            let haz = kind == K::HazardFungus;
            let stem = if haz { [0.58, 0.05, 0.06, 1.] } else { [0.86, 0.70, 0.48, 1.] };
            for (i, (x, z, h, r)) in [
                (-0.22, -0.08, 0.38, 0.20),
                (0.08, 0.16, 0.54, 0.25),
                (0.28, -0.18, 0.32, 0.17),
                (-0.05, -0.28, 0.26, 0.14),
            ]
            .into_iter()
            .enumerate()
            {
                b.mushroom(
                    Vec3::new(x, 0., z),
                    h,
                    r,
                    stem,
                    if haz { [[1., 0.03, 0.04, 1.], [1., 0.28, 0.02, 1.]][i % 2] } else { [0.72, 0.34, 0.92, 1.] },
                );
            }
        }
        K::PebbleCluster | K::LichenRock => {
            let lichen = (kind == K::LichenRock).then_some([0.38, 0.56, 0.12, 1.]);
            for (x, z, r, h) in [
                (-0.24, -0.10, 0.22, 0.16),
                (0.08, 0.12, 0.28, 0.22),
                (0.30, -0.18, 0.17, 0.13),
                (-0.04, -0.30, 0.19, 0.14),
            ] {
                b.rock(Vec3::new(x, 0., z), r, h, [0.26, 0.29, 0.25, 1.], lichen);
            }
        }
        K::ReedCluster => {
            for i in 0..8 {
                let a = i as f32 * 0.88;
                let c = rp(a, 0.10 + (i % 3) as f32 * 0.08, 0.);
                b.blade(c, 0.58 + (i % 4) as f32 * 0.10, 0.045, a + 0.2, [0.32, 0.68, 0.20, 1.]);
                if i % 2 == 0 {
                    b.prism(c + Vec3::Y * (0.48 + (i % 4) as f32 * 0.10), 0.20, 0.045, 0.025, [0.72, 0.38, 0.12, 1.]);
                }
            }
        }
        K::DeadLeafPatch => {
            for i in 0..8 {
                let a = i as f32 * 0.83;
                b.leaf(
                    rp(a, 0.10 + (i % 4) as f32 * 0.08, 0.02 + (i % 2) as f32 * 0.008),
                    0.32,
                    0.11,
                    a,
                    0.02,
                    if i % 3 == 0 { [0.78, 0.38, 0.10, 1.] } else { [0.50, 0.28, 0.08, 1.] },
                );
            }
        }
        K::NestMarker => {
            for i in 0..10 {
                b.rock(
                    rp(i as f32 * TAU / 10., 0.30, 0.),
                    0.15,
                    0.10 + (i % 2) as f32 * 0.04,
                    [0.56, 0.32, 0.10, 1.],
                    None,
                );
            }
        }
        K::FoodResource => {
            b.prism(Vec3::ZERO, 0.58, 0.055, 0.025, [0.30, 0.64, 0.12, 1.]);
            for i in 0..6 {
                let a = i as f32 * TAU / 6.;
                b.leaf(Vec3::Y * (0.34 + (i % 2) as f32 * 0.10), 0.38, 0.13, a, 0.10, [0.58, 0.82, 0.16, 1.]);
                b.rock(rp(a, 0.22, 0.56 + (i % 2) as f32 * 0.08), 0.09, 0.11, [1., 0.68, 0.10, 1.], None);
            }
        }
        K::AlienFern => {
            for f in 0..5 {
                let a = f as f32 * TAU / 5. + 0.22;
                let dir = Vec3::new(a.sin(), 0., a.cos());
                let root = dir * (0.06 + (f % 2) as f32 * 0.04);
                b.blade(root, 0.48 + (f % 3) as f32 * 0.08, 0.035, a, [0.16, 0.42, 0.05, 1.]);
                for t in 0..3 {
                    let (c, pos) = (
                        [[0.24, 0.62, 0.08, 1.], [0.42, 0.76, 0.12, 1.]][(f + t) % 2],
                        root + dir * (t as f32 * 0.035) + Vec3::Y * (0.13 + t as f32 * 0.12),
                    );
                    for side in [-1.0_f32, 1.] {
                        b.leaf(pos, 0.28 - t as f32 * 0.045, 0.075, a + side * 1.02, 0.055 + t as f32 * 0.012, c);
                    }
                }
            }
        }
        K::CrimsonSpire => {
            let tc = [[0.72, 0.08, 0.04, 1.], [0.90, 0.16, 0.045, 1.], [1., 0.38, 0.08, 1.]];
            for i in 0..3 {
                let (a, h) = (i as f32 * TAU / 3. + 0.38, 0.54 + i as f32 * 0.085);
                let c = rp(a, 0.08 + i as f32 * 0.055, 0.);
                b.prism(c, h, 0.072, 0.026, [[0.54, 0.045, 0.055, 1.], [0.72, 0.075, 0.035, 1.]][i % 2]);
                for (t, color) in tc.into_iter().enumerate() {
                    for s in [-1.0_f32, 1.] {
                        b.leaf(
                            c + Vec3::Y * (h * (0.34 + t as f32 * 0.22)),
                            0.30 - t as f32 * 0.045,
                            0.092,
                            a + s * (0.82 + t as f32 * 0.12),
                            0.090,
                            color,
                        );
                    }
                }
            }
        }
        K::GlowBulbCluster => {
            for i in 0..6 {
                let a = i as f32 * TAU / 6. + 0.16;
                b.leaf(
                    rp(a, 0.07, 0.018),
                    0.34 - (i % 2) as f32 * 0.035,
                    0.105,
                    a,
                    0.090,
                    [[0.12, 0.48, 0.42, 1.], [0.20, 0.62, 0.54, 1.]][i % 2],
                );
            }
            let bulbs = [[0.20, 0.86, 0.96, 1.], [0.60, 0.38, 0.96, 1.], [1., 0.62, 0.12, 1.]];
            for i in 0..3 {
                let (a, h) = (i as f32 * TAU / 3. + 0.42, 0.28 + i as f32 * 0.060);
                let c = rp(a, 0.07 + i as f32 * 0.055, 0.);
                b.prism(c, h, 0.034, 0.016, [0.18, 0.48, 0.42, 1.]);
                b.rock(c + Vec3::Y * h, 0.105 + i as f32 * 0.010, 0.13, bulbs[i % 3], None);
            }
        }
    }
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_cluster_plan_is_deterministic_bounded_and_unoccupied() {
        let mats = [M::SafeGrass, M::Resource, M::Stone, M::Water, M::Hazard, M::Decay, M::Soil, M::Sand];
        let mut tiles = BTreeMap::new();
        for z in 0..6 {
            for x in 0..6 {
                let (tile, m) = (VoxelTileCoord::new(x * 2, z * 2), mats[(x + z * 3) as usize % mats.len()]);
                tiles.insert(
                    tile,
                    TerrainDressingTile {
                        tile,
                        material: m,
                        height: 0.75 + ((x + z) % 3) as f32 * 0.25,
                        resource_bias: if m == M::Resource { 0.8 } else { 0.2 },
                        hazard_pressure: if m == M::Hazard { 0.8 } else { 0.1 },
                    },
                );
            }
        }
        let occ: BTreeSet<_> = [VoxelTileCoord::new(0, 0), VoxelTileCoord::new(4, 4)].into_iter().collect();
        let first = plan_production_terrain_dressing(&tiles, &occ, 64, 2, false);
        assert!(
            first == plan_production_terrain_dressing(&tiles, &occ, 64, 2, false)
                && !first.is_empty()
                && first.len() <= 64
        );
        assert!(first.iter().all(|s| !occ.contains(&s.tile) && clears_occupied(s.translation, &occ) && s.display_only));
        let kinds: BTreeSet<_> = first.iter().map(|s| s.kind).collect();
        for req in [
            K::ReedCluster,
            K::HazardFungus,
            K::LichenRock,
            K::FlowerPatch,
            K::DeadLeafPatch,
            K::AlienFern,
            K::CrimsonSpire,
            K::GlowBulbCluster,
        ] {
            assert!(kinds.contains(&req));
        }
        let clusters = |k| first.iter().filter(|s| s.kind == k).map(|s| s.cluster_id).collect::<BTreeSet<_>>().len();
        assert!(
            clusters(K::HazardFungus) >= 2
                && clusters(K::LeafPatch)
                    + clusters(K::FlowerPatch)
                    + clusters(K::AlienFern)
                    + clusters(K::CrimsonSpire)
                    + clusters(K::GlowBulbCluster)
                    >= 3
                && first.iter().any(|s| s.scale.y >= 1.45)
        );
    }
}
