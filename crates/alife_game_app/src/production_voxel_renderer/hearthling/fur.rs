//! Shared coat materials. Only the mesh instance tag varies as a creature gets wet.
use super::*;
use bevy::{
    image::ImageLoaderSettings,
    light::NotShadowCaster,
    mesh::MeshTag,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin, OpaqueRendererMethod},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

pub(super) type Coat = ExtendedMaterial<StandardMaterial, HearthlingFurExtension>;

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct HearthlingFurExtension {
    #[texture(100)]
    #[sampler(101)]
    flow: Handle<Image>,
    #[texture(102)]
    #[sampler(103)]
    ear_thinness: Handle<Image>,
    #[uniform(104)]
    // x: hero detail, y: alpha-cutout guard hair, z: clear cornea
    coat: Vec4,
}

impl MaterialExtension for HearthlingFurExtension {
    fn fragment_shader() -> ShaderRef {
        "shaders/hearthling_fur.wgsl".into()
    }
}

#[derive(Resource)]
pub(super) struct CoatAssets {
    flow: Handle<Image>,
    ear_thinness: Handle<Image>,
    materials: BTreeMap<(bevy::asset::AssetId<StandardMaterial>, bool, bool, bool), Handle<Coat>>,
    pending_mips: BTreeMap<bevy::asset::AssetId<Image>, Handle<Image>>,
    filtered: BTreeSet<bevy::asset::AssetId<Image>>,
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<Coat>::default());
    let server = app.world().resource::<AssetServer>();
    let flow = server.load_with_settings(
        "creatures/hearthling/groom/fur-flow.png",
        |settings: &mut ImageLoaderSettings| settings.is_srgb = false,
    );
    let ear_thinness = server.load_with_settings(
        "creatures/hearthling/groom/ear-sss.png",
        |settings: &mut ImageLoaderSettings| settings.is_srgb = false,
    );
    super::shells::install(app, flow.clone(), ear_thinness.clone());
    app.insert_resource(CoatAssets {
        pending_mips: [flow.clone(), ear_thinness.clone()]
            .into_iter()
            .map(|image| (image.id(), image))
            .collect(),
        flow,
        ear_thinness,
        materials: BTreeMap::new(),
        filtered: BTreeSet::new(),
    });
    app.add_systems(PostUpdate, (filter_images, update_wetness).chain());
}

fn filter_images(
    mut coats: ResMut<CoatAssets>,
    mut images: ResMut<Assets<Image>>,
    gfx: Option<Res<super::super::settings_runtime::GraphicsQualityRuntime>>,
) {
    let aniso = gfx.as_deref().map_or(8, |g| g.anisotropy_clamp);
    let coats = &mut *coats;
    coats.pending_mips.retain(|id, handle| {
        let Some(image) = images.get_mut(handle) else {
            return true;
        };
        island::materials::filter_terrain_texture_with_anisotropy(image, aniso);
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
        if let Some(handle) = self.materials.get(&key) {
            return Some(handle.clone());
        }
        let mut base = standard.get(base)?.clone();
        for image in [
            &base.base_color_texture,
            &base.normal_map_texture,
            &base.metallic_roughness_texture,
            &base.occlusion_texture,
        ]
        .into_iter()
        .flatten()
        {
            if !self.filtered.contains(&image.id()) {
                self.pending_mips
                    .entry(image.id())
                    .or_insert_with(|| image.clone());
            }
        }
        base.opaque_render_method = OpaqueRendererMethod::Forward;
        // The flow map drives the custom sheen instead of glTF's single anisotropy lobe.
        base.anisotropy_strength = 0.0;
        if !hero {
            base.normal_map_texture = None;
            base.metallic_roughness_texture = None;
            base.occlusion_texture = None;
            base.perceptual_roughness = 0.83;
        }
        if guard_hairs {
            if !matches!(base.alpha_mode, bevy::render::alpha::AlphaMode::Mask(_)) {
                base.alpha_mode = bevy::render::alpha::AlphaMode::Mask(0.27);
            }
            base.double_sided = true;
            base.cull_mode = None;
        }
        let handle = materials.add(Coat {
            base,
            extension: HearthlingFurExtension {
                flow: self.flow.clone(),
                ear_thinness: self.ear_thinness.clone(),
                coat: Vec4::new(
                    f32::from(hero),
                    f32::from(guard_hairs),
                    f32::from(cornea),
                    0.,
                ),
            },
        });
        self.materials.insert(key, handle.clone());
        Some(handle)
    }
}

#[derive(Component, Default)]
pub(super) struct CoatWetness {
    pigments: u32,
    displayed: f32,
    last_authority: Option<(alife_core::Tick, f32)>,
    wading: bool,
}

impl CoatWetness {
    pub(super) fn new(appearance: CreatureAppearanceGenome) -> Self {
        let mut pigments = 0;
        for (index, axis) in [
            appearance.palette_family,
            appearance.fur_pattern,
            appearance.marking_density,
            appearance.accessory_trait,
            appearance.tail_trait,
        ]
        .into_iter()
        .enumerate()
        {
            pigments |= u32::from(axis.min(15)) << (8 + 4 * index);
        }
        if matches!(appearance.sex(), alife_world::AppearanceSex::Male) {
            pigments |= 1 << 28;
        }
        Self {
            pigments,
            ..default()
        }
    }

    pub(super) fn tag(&self) -> MeshTag {
        MeshTag(self.pigments | (self.displayed * 255.).round() as u32)
    }

    fn sample(
        &mut self,
        tick: alife_core::Tick,
        wetness: f32,
        rain_exposed: bool,
        drying_rate: f32,
        delta: f32,
    ) {
        match self.last_authority {
            None => self.displayed = wetness,
            Some((previous_tick, previous_wetness)) if previous_tick != tick => {
                // The world has already checked water depth, bridge decks and shelter.
                self.wading =
                    !rain_exposed && (wetness > previous_wetness + 0.0001 || wetness >= 0.9999);
            }
            _ => {}
        }
        self.last_authority = Some((tick, wetness));
        let exposed = rain_exposed || self.wading;
        let target = if exposed { wetness.max(0.86) } else { 0. };
        let rate = if exposed { 1.8 } else { drying_rate };
        self.displayed += (target - self.displayed) * (1. - (-delta * rate).exp());
    }
}

pub(super) fn update_wetness(world: &mut World) {
    let Some(climate) = island::atmosphere::world_climate(world) else {
        return;
    };
    let delta = world.resource::<Time>().delta_secs().min(0.1);
    let sun = matches!(climate.phase(), alife_world::DayPhase::Day)
        && matches!(
            climate.weather,
            alife_world::IslandWeather::Clear | alife_world::IslandWeather::Breeze
        );
    let roots: Vec<_> = world
        .query_filtered::<(Entity, &Fvr04ProductionCreatureVisualMarker, &Transform), With<CoatWetness>>()
        .iter(world)
        .map(|(entity, marker, pose)| (entity, marker.stable_id, pose.translation.xz()))
        .collect();
    let mut changed = Vec::new();
    for (entity, stable_id, xz) in roots {
        let Some((tick, vitals)) = world
            .get_resource::<LiveBrainPresentationFrameResource>()
            .and_then(|frame| {
                Some((
                    frame.current.authoritative_world_tick,
                    frame.current.organism(stable_id)?.island_vitals?,
                ))
            })
        else {
            continue;
        };
        let heat = xz
            .distance(Vec2::from_array(alife_world::sanctuary::PAVILION_XZ) - Vec2::Y * 2.01)
            < 5.5
            || xz.distance(Vec2::from_array(alife_world::sanctuary::EMBERSTONE_XZ)) < 4.;
        let dry = if heat {
            1.25
        } else if sun {
            0.25
        } else {
            0.10
        };
        let exposed =
            climate.weather == alife_world::IslandWeather::Rain && vitals.shelter.is_none();
        let mut coat = world.get_mut::<CoatWetness>(entity).unwrap();
        let before = coat.tag();
        coat.sample(tick, vitals.wetness, exposed, dry, delta);
        let tag = coat.tag();
        if before != tag {
            changed.push((entity, tag));
        }
    }
    let mut descendants = world.query::<&Children>();
    for (root, tag) in changed {
        let meshes: Vec<_> = descendants
            .query(world)
            .iter_descendants(root)
            .filter(|child| world.get::<MeshMaterial3d<Coat>>(*child).is_some())
            .collect();
        for child in meshes {
            if let Some(mut installed) = world.get_mut::<MeshTag>(child) {
                installed.set_if_neq(MeshTag(tag.0));
            }
        }
    }
}

pub(super) fn guard_hair_lighting(commands: &mut Commands, entity: Entity) {
    commands.entity(entity).insert(NotShadowCaster);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alife_core::Tick;

    #[test]
    fn pigment_variation_is_per_instance_and_survives_wetting() {
        let mut appearance = CreatureAppearanceGenome::default();
        let mut unique = BTreeSet::new();
        for gene in 0..16 {
            appearance.palette_family = gene;
            let mut coat = CoatWetness::new(appearance);
            let pigment = coat.tag().0 >> 8;
            assert!(unique.insert(pigment));
            assert_eq!(coat.tag().0 & 255, 0);
            coat.sample(Tick::ZERO, 0., true, 0.1, 1.);
            assert_eq!(coat.tag().0 >> 8, pigment);
            assert_ne!(coat.tag().0 & 255, 0);
        }
    }

    #[test]
    fn rainy_coat_drips_while_sheltered_coat_keeps_drying() {
        let mut exposed = CoatWetness::default();
        let mut sheltered = CoatWetness::default();
        exposed.sample(Tick::ZERO, 0., true, 0.10, 1.);
        sheltered.sample(Tick::ZERO, 0., false, 0.10, 1.);
        assert!(exposed.displayed > 0.6);
        assert_eq!(sheltered.displayed, 0.);
        let before = exposed.displayed;
        exposed.sample(Tick::new(1), 0., false, 1.25, 1.);
        assert!(exposed.displayed < before * 0.4);
    }

    #[test]
    fn rising_dry_weather_wetness_marks_wading_and_the_coat_smooths_away() {
        let mut coat = CoatWetness::default();
        coat.sample(Tick::ZERO, 0., false, 0.25, 0.1);
        coat.sample(Tick::new(1), 0.003, false, 0.25, 0.1);
        assert!(coat.wading && coat.tag().0 > 0);
        let previous = coat.displayed;
        coat.sample(Tick::new(2), 0.002, false, 0.25, 0.1);
        assert!(!coat.wading && coat.displayed < previous);
        coat.sample(Tick::new(3), 1., false, 0.25, 0.1);
        coat.sample(Tick::new(4), 1., false, 0.25, 0.1);
        assert!(coat.wading);
    }
}
