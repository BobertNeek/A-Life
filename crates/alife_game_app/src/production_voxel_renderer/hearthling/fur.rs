//! Shared coat materials. Only the mesh instance tag varies as a creature gets wet.
use super::*;
use bevy::{
    image::ImageLoaderSettings,
    light::NotShadowCaster,
    material::OpaqueRendererMethod,
    mesh::{MeshTag, MeshVertexBufferLayoutRef},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline, MaterialPlugin},
    render::render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    shader::{ShaderDefVal, ShaderRef},
};

pub(super) type Coat = ExtendedMaterial<StandardMaterial, HearthlingFurExtension>;
pub(super) type Vibrissa = ExtendedMaterial<StandardMaterial, Whisker>;

#[rustfmt::skip]
const COAT_FAMILIES: [[[u8; 3]; 2]; 16] = [
    [[211, 146, 41], [255, 221, 138]], [[190, 106, 44], [254, 205, 129]], [[214, 85, 28], [255, 190, 82]],   [[153, 65, 35], [247, 139, 67]],
    [[183, 48, 38], [255, 149, 72]],   [[191, 60, 76], [255, 167, 122]],  [[138, 43, 85], [251, 120, 147]],  [[169, 57, 113], [255, 146, 145]],
    [[125, 70, 155], [248, 153, 208]], [[89, 74, 157], [191, 176, 255]],  [[55, 88, 166], [97, 209, 237]],   [[67, 122, 178], [164, 221, 255]],
    [[34, 137, 156], [116, 233, 204]], [[26, 115, 115], [121, 222, 173]], [[51, 128, 90], [177, 214, 115]],  [[112, 140, 60], [246, 218, 98]],
];

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct HearthlingFurExtension {
    #[texture(100)]
    #[sampler(101)]
    flow: Handle<Image>,
    #[texture(102)]
    #[sampler(103)]
    ear_thinness: Handle<Image>,
    #[uniform(104)]
    coat: Vec4,
    #[uniform(105)]
    families: [Vec4; 32],
}
fn normalize_fur_fragment_shader_defs(shader_defs: &mut Vec<ShaderDefVal>) {
    // Keep soft penumbrae where a single shadow texel covers a strip of ear or cheek,
    // and drop projection/shadow defs that hearthling_fur.wesl ignores so both camera
    // projections share one ShaderCache module entry.
    shader_defs.retain(|def| {
        !matches!(
            def,
            ShaderDefVal::Bool(name, _)
                if matches!(
                    name.as_ref(),
                    "SHADOW_FILTER_METHOD_HARDWARE_2X2"
                        | "SHADOW_FILTER_METHOD_GAUSSIAN"
                        | "VIEW_PROJECTION_PERSPECTIVE"
                        | "VIEW_PROJECTION_ORTHOGRAPHIC"
                        | "VIEW_PROJECTION_NONSTANDARD"
                )
        )
    });
    shader_defs.push("SHADOW_FILTER_METHOD_GAUSSIAN".into());
}

impl MaterialExtension for HearthlingFurExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/hearthling_fur.wesl".into()
    }

    fn specialize(
        _: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if let Some(fragment) = &mut descriptor.fragment {
            normalize_fur_fragment_shader_defs(&mut fragment.shader_defs);
        }
        Ok(())
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct Whisker {
    #[uniform(100)]
    tint: Vec4,
}
impl MaterialExtension for Whisker {
    fn vertex_shader() -> ShaderRef {
        "shaders/hearthling_whisker.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        Self::vertex_shader()
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

#[derive(Resource)]
pub(super) struct CoatAssets {
    pub(super) whiskers: Handle<Vibrissa>,
    flow: Handle<Image>,
    ear_thinness: Handle<Image>,
    materials: BTreeMap<(bevy::asset::AssetId<StandardMaterial>, bool, bool, bool), Handle<Coat>>,
    pending_mips: BTreeMap<bevy::asset::AssetId<Image>, Handle<Image>>,
    filtered: BTreeSet<bevy::asset::AssetId<Image>>,
}

pub(super) fn install(app: &mut App) {
    app.add_plugins((MaterialPlugin::<Coat>::default(), MaterialPlugin::<Vibrissa>::default()));
    let whiskers = app.world_mut().resource_mut::<Assets<Vibrissa>>().add(Vibrissa {
        base: StandardMaterial {
            alpha_mode: bevy::material::AlphaMode::Blend,
            double_sided: true,
            cull_mode: None,
            ..default()
        },
        extension: Whisker { tint: Vec4::new(0.64, 0.52, 0.44, 1.) },
    });
    let server = app.world().resource::<AssetServer>();
    let load_lin = |p| server.load_builder().with_settings(|s: &mut ImageLoaderSettings| s.is_srgb = false).load(p);
    let (flow, ear_thinness) =
        (load_lin("creatures/hearthling/groom/fur-flow.png"), load_lin("creatures/hearthling/groom/ear-sss.png"));
    super::shells::install(app, flow.clone(), ear_thinness.clone());
    app.insert_resource(CoatAssets {
        whiskers,
        pending_mips: [flow.clone(), ear_thinness.clone()].into_iter().map(|i| (i.id(), i)).collect(),
        flow,
        ear_thinness,
        materials: default(),
        filtered: default(),
    })
    .add_systems(PostUpdate, (filter_images, update_wetness).chain());
}

fn filter_images(
    mut coats: ResMut<CoatAssets>,
    mut images: ResMut<Assets<Image>>,
    gfx: Option<Res<super::super::settings_runtime::GraphicsQualityRuntime>>,
) {
    if coats.pending_mips.is_empty() {
        return;
    }
    let aniso = gfx.as_deref().map_or(8, |g| g.anisotropy_clamp);
    let coats = &mut *coats;
    coats.pending_mips.retain(|id, h| {
        let Some(mut img) = images.get_mut(h) else { return true };
        island::materials::filter_terrain_texture_with_anisotropy(&mut img, aniso);
        coats.filtered.insert(*id);
        false
    });
}

pub(super) fn role(name: &str) -> Option<bool> {
    match name.strip_suffix(" - elder").unwrap_or(name) {
        "Norn Panda | Furred skin" => Some(false),
        "Norn Panda | Masked fur" => Some(true),
        _ => None,
    }
}

impl CoatAssets {
    pub(super) fn coat(
        &mut self,
        base: &Handle<StandardMaterial>,
        hero: bool,
        guard_hairs: bool,
        cornea: bool,
        standard: &Assets<StandardMaterial>,
        materials: &mut Assets<Coat>,
    ) -> Option<Handle<Coat>> {
        let key = (base.id(), hero, guard_hairs, cornea);
        if let Some(h) = self.materials.get(&key) {
            return Some(h.clone());
        }
        let mut base = standard.get(base)?.clone();
        for img in [
            &base.base_color_texture,
            &base.normal_map_texture,
            &base.metallic_roughness_texture,
            &base.occlusion_texture,
        ]
        .into_iter()
        .flatten()
        {
            if !self.filtered.contains(&img.id()) {
                self.pending_mips.entry(img.id()).or_insert_with(|| img.clone());
            }
        }
        base.opaque_render_method = OpaqueRendererMethod::Forward;
        base.anisotropy_strength = 0.0;
        if !hero {
            base.normal_map_texture = None;
            base.metallic_roughness_texture = None;
            base.occlusion_texture = None;
            base.perceptual_roughness = 0.83;
        }
        if guard_hairs {
            base.alpha_mode = bevy::material::AlphaMode::Blend;
            base.double_sided = true;
            base.cull_mode = None;
        }
        let handle = materials.add(Coat {
            base,
            extension: HearthlingFurExtension {
                flow: self.flow.clone(),
                ear_thinness: self.ear_thinness.clone(),
                families: std::array::from_fn(|i| {
                    let [r, g, b] = COAT_FAMILIES[i / 2][i % 2];
                    let c = Color::srgb_u8(r, g, b).to_linear();
                    Vec4::new(c.red, c.green, c.blue, 1.)
                }),
                coat: Vec4::new(f32::from(hero), f32::from(guard_hairs), f32::from(cornea), 0.),
            },
        });
        self.materials.insert(key, handle.clone());
        Some(handle)
    }
}

#[derive(Component, Default)]
pub(in crate::production_voxel_renderer) struct CoatWetness {
    pigments: u32,
    displayed: f32,
    last_authority: Option<(alife_core::Tick, f32)>,
    wading: bool,
    was_exposed: bool,
    shake_pending: bool,
    shake_cooldown: f32,
}

impl CoatWetness {
    pub(super) fn new(a: CreatureAppearanceGenome) -> Self {
        let mut p = 0;
        for (i, ax) in [a.palette_family, a.fur_pattern, a.marking_density, a.accessory_trait, a.tail_trait]
            .into_iter()
            .enumerate()
        {
            p |= u32::from(ax.min(15)) << (8 + 4 * i);
        }
        if matches!(a.sex(), alife_world::AppearanceSex::Male) {
            p |= 1 << 28;
        }
        Self { pigments: p | (u32::from(a.ear_muzzle_trait.min(15) >> 1) << 29), ..default() }
    }
    pub(super) fn tag(&self) -> MeshTag {
        MeshTag::new(self.pigments | (self.displayed * 255.).round() as u32)
    }
    pub(super) fn take_wet_shake_trigger(&mut self) -> bool {
        std::mem::take(&mut self.shake_pending)
    }
    fn sample(&mut self, tick: alife_core::Tick, wetness: f32, rain_exposed: bool, drying_rate: f32, delta: f32) {
        match self.last_authority {
            None => self.displayed = wetness,
            Some((pt, pw)) if pt != tick => self.wading = !rain_exposed && (wetness > pw + 0.0001 || wetness >= 0.9999),
            _ => {}
        }
        self.last_authority = Some((tick, wetness));
        let exposed = rain_exposed || self.wading;
        self.shake_cooldown = (self.shake_cooldown - delta.max(0.0)).max(0.0);
        if self.was_exposed && !exposed && self.displayed >= 0.45 && self.shake_cooldown <= 0.0 {
            self.shake_pending = true;
            self.shake_cooldown = 8.0;
        }
        self.was_exposed = exposed;
        let (target, rate) = if exposed { (wetness.max(0.86), 1.8) } else { (wetness, drying_rate) };
        self.displayed += (target - self.displayed) * (1. - (-delta * rate).exp());
    }
}

pub(super) fn update_wetness(world: &mut World) {
    let Some(climate) = island::atmosphere::world_climate(world) else { return };
    let delta = world.resource::<Time>().delta_secs().min(0.1);
    let sun = matches!(climate.phase(), alife_world::DayPhase::Day)
        && matches!(climate.weather, alife_world::IslandWeather::Clear | alife_world::IslandWeather::Breeze);
    let roots: Vec<_> = world
        .query_filtered::<(Entity, &Fvr04ProductionCreatureVisualMarker, &Transform), With<CoatWetness>>()
        .iter(world)
        .map(|(e, m, p)| (e, m.stable_id, p.translation.xz()))
        .collect();
    let mut changed = Vec::new();
    #[cfg(feature = "gpu-runtime")]
    let pavilion = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .map_or(alife_world::sanctuary::PAVILION_XZ, |r| r.runtime.world().pavilion_xz());
    #[cfg(not(feature = "gpu-runtime"))]
    let pavilion = alife_world::sanctuary::PAVILION_XZ;
    for (entity, stable_id, xz) in roots {
        let Some((tick, vitals)) = world
            .get_resource::<LiveBrainPresentationFrameResource>()
            .and_then(|f| Some((f.current.authoritative_world_tick, f.current.organism(stable_id)?.island_vitals?)))
        else {
            continue;
        };
        let heat = xz.distance(Vec2::from_array(pavilion) - Vec2::Y * 2.01) < 5.5
            || xz.distance(Vec2::from_array(alife_world::sanctuary::EMBERSTONE_XZ)) < 4.;
        let dry = if heat {
            1.25
        } else if sun {
            0.25
        } else {
            0.10
        };
        let exposed = climate.weather == alife_world::IslandWeather::Rain && vitals.shelter.is_none();
        let mut coat = world.get_mut::<CoatWetness>(entity).unwrap();
        let before = coat.tag();
        coat.sample(tick, vitals.wetness, exposed, dry, delta);
        let tag = coat.tag();
        if before != tag {
            changed.push((entity, tag));
        }
    }
    if changed.is_empty() {
        return;
    }
    let mut desc = world.query::<&Children>();
    for (root, tag) in changed {
        let meshes: Vec<_> = desc
            .query(world)
            .iter_descendants(root)
            .filter(|c| world.get::<MeshMaterial3d<Coat>>(*c).is_some())
            .collect();
        for child in meshes {
            if let Some(mut installed) = world.get_mut::<MeshTag>(child) {
                installed.set_if_neq(MeshTag::new(tag.value));
            }
        }
    }
}

pub(super) fn guard_hair_lighting(commands: &mut Commands, entity: Entity) {
    commands.entity(entity).insert(NotShadowCaster);
}

#[cfg(test)]
#[test]
fn coat_materials_pigment_tags_wetness_and_shake_work() {
    use alife_core::Tick;
    use bevy::material::AlphaMode;
    let mut assets = CoatAssets {
        whiskers: default(),
        flow: default(),
        ear_thinness: default(),
        materials: default(),
        pending_mips: default(),
        filtered: default(),
    };
    let mut std_m = Assets::<StandardMaterial>::default();
    let base = std_m.add(StandardMaterial::default());
    let mut coats = Assets::<Coat>::default();
    let skin = assets.coat(&base, true, false, false, &std_m, &mut coats).unwrap();
    let hair = assets.coat(&base, true, true, false, &std_m, &mut coats).unwrap();
    assert!(
        assets.coat(&base, true, true, false, &std_m, &mut coats).unwrap() == hair
            && coats.get(&skin).unwrap().base.alpha_mode == AlphaMode::Opaque
            && coats.get(&hair).unwrap().base.alpha_mode == AlphaMode::Blend
            && !Whisker::enable_prepass()
            && !Whisker::enable_shadows()
    );
    let (mut app_g, mut unique) = (CreatureAppearanceGenome::default(), BTreeSet::new());
    for g in 0..16 {
        app_g.palette_family = g;
        let mut c = CoatWetness::new(app_g);
        let p = c.tag().value >> 8;
        assert!(unique.insert(p) && c.tag().value & 255 == 0);
        c.sample(Tick::ZERO, 0., true, 0.1, 1.);
        assert!(c.tag().value >> 8 == p && c.tag().value & 255 != 0);
    }
    let mut ret = CoatWetness::default();
    ret.sample(Tick::ZERO, 1., true, 0.25, 0.1);
    for f in 0..600 {
        ret.sample(Tick::new(1 + f / 4), 0.82, false, 0.25, 1. / 60.);
    }
    assert!((0.82..0.84).contains(&ret.displayed));
    let (mut exp, mut sh) = (CoatWetness::default(), CoatWetness::default());
    exp.sample(Tick::ZERO, 0., true, 0.10, 1.);
    sh.sample(Tick::ZERO, 0., false, 0.10, 1.);
    assert!(exp.displayed > 0.6 && sh.displayed == 0.);
    let b = exp.displayed;
    exp.sample(Tick::new(1), 0., false, 1.25, 1.);
    assert!(exp.displayed < b * 0.4);
    let mut w = CoatWetness::default();
    w.sample(Tick::ZERO, 0., false, 0.25, 0.1);
    w.sample(Tick::new(1), 0.003, false, 0.25, 0.1);
    assert!(w.wading && w.tag().value > 0);
    let prev = w.displayed;
    w.sample(Tick::new(2), 0.002, false, 0.25, 0.1);
    assert!(!w.wading && w.displayed < prev);
    w.sample(Tick::new(3), 1., false, 0.25, 0.1);
    w.sample(Tick::new(4), 1., false, 0.25, 0.1);
    assert!(w.wading);
    let mut sk = CoatWetness::default();
    sk.sample(Tick::ZERO, 0.60, true, 0.25, 0.5);
    assert!(!sk.take_wet_shake_trigger());
    sk.sample(Tick::new(1), 0.58, false, 0.25, 0.1);
    assert!(sk.take_wet_shake_trigger() && !sk.take_wet_shake_trigger());
    sk.sample(Tick::new(2), 0.60, true, 0.25, 0.1);
    sk.sample(Tick::new(3), 0.58, false, 0.25, 0.1);
    assert!(!sk.take_wet_shake_trigger());

    let mut persp = vec![
        ShaderDefVal::from("DISTANCE_FOG"),
        ShaderDefVal::from("VIEW_PROJECTION_PERSPECTIVE"),
        ShaderDefVal::from("SHADOW_FILTER_METHOD_HARDWARE_2X2"),
        ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3),
    ];
    let mut ortho = vec![
        ShaderDefVal::from("DISTANCE_FOG"),
        ShaderDefVal::from("VIEW_PROJECTION_ORTHOGRAPHIC"),
        ShaderDefVal::from("SHADOW_FILTER_METHOD_GAUSSIAN"),
        ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3),
    ];
    normalize_fur_fragment_shader_defs(&mut persp);
    normalize_fur_fragment_shader_defs(&mut ortho);
    assert_eq!(persp, ortho);
    assert_eq!(
        persp,
        vec![
            ShaderDefVal::from("DISTANCE_FOG"),
            ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3),
            ShaderDefVal::from("SHADOW_FILTER_METHOD_GAUSSIAN"),
        ]
    );
    let mut ultra_persp =
        vec![ShaderDefVal::from("VIEW_PROJECTION_PERSPECTIVE"), ShaderDefVal::from("SHADOW_FILTER_METHOD_TEMPORAL")];
    let mut ultra_ortho =
        vec![ShaderDefVal::from("VIEW_PROJECTION_ORTHOGRAPHIC"), ShaderDefVal::from("SHADOW_FILTER_METHOD_TEMPORAL")];
    normalize_fur_fragment_shader_defs(&mut ultra_persp);
    normalize_fur_fragment_shader_defs(&mut ultra_ortho);
    assert_eq!(ultra_persp, ultra_ortho);
    assert_eq!(
        ultra_persp,
        vec![ShaderDefVal::from("SHADOW_FILTER_METHOD_TEMPORAL"), ShaderDefVal::from("SHADOW_FILTER_METHOD_GAUSSIAN")]
    );
    let mut nonstandard = vec![
        ShaderDefVal::from("DISTANCE_FOG"),
        ShaderDefVal::from("VIEW_PROJECTION_NONSTANDARD"),
        ShaderDefVal::UInt("MATERIAL_BIND_GROUP".into(), 3),
    ];
    normalize_fur_fragment_shader_defs(&mut nonstandard);
    assert_eq!(nonstandard, persp);
}
