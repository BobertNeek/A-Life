//! Shared PBR materials for the eyes, wet nose, oral ivory, and whiskers.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    color::LinearRgba,
    light::NotShadowCaster,
    render::{
        alpha::AlphaMode,
        render_resource::{Extent3d, TextureDimension, TextureFormat},
    },
};

pub(super) const NOSE: &str = "Norn Panda | Nasal leather";
pub(super) const CORNEA: &str = "Norn Panda | Iris and sclera";
const MOUTH_AND_PAWS: &str = "Norn Panda | Mouth and ivory";
const WHISKERS: &str = "Norn Panda | Whiskers";
const WET_ROUGHNESS: f32 = 0.34;

#[derive(Clone, Copy)]
pub(super) enum Detail {
    Nose,
    MouthAndPaws,
    Iris,
    Whiskers,
}

impl Detail {
    pub(super) fn named(name: &str) -> Option<Self> {
        match name.strip_suffix(" - elder").unwrap_or(name) {
            NOSE => Some(Self::Nose),
            MOUTH_AND_PAWS => Some(Self::MouthAndPaws),
            CORNEA => Some(Self::Iris),
            WHISKERS => Some(Self::Whiskers),
            _ => None,
        }
    }
    pub(super) fn visibility(self) -> Option<Visibility> {
        None
    }
    pub(super) fn disable_shadows(self) -> bool {
        matches!(self, Self::Whiskers)
    }
}

pub(super) fn apply_detail_entity_flags(commands: &mut Commands, entity: Entity, detail: Detail) {
    if detail.disable_shadows() {
        commands.entity(entity).insert(NotShadowCaster);
    }
}

pub(super) fn roughness_map() -> Image {
    let rows = (0..16).flat_map(|row| [255, if row < 12 { 112 } else { 56 }, 0, 255]).collect();
    Image::new(
        Extent3d { width: 1, height: 16, depth_or_array_layers: 1 },
        TextureDimension::D2,
        rows,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    )
}

#[derive(Default)]
pub(super) struct DetailAssets {
    pub(super) roughness: Option<Handle<Image>>,
    materials: BTreeMap<bevy::asset::AssetId<StandardMaterial>, Handle<StandardMaterial>>,
}

impl DetailAssets {
    pub(super) fn material(
        &mut self,
        detail: Detail,
        base: &Handle<StandardMaterial>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Handle<StandardMaterial> {
        if let Some(handle) = self.materials.get(&base.id()) {
            return handle.clone();
        }
        let Some(mut m) = materials.get(base).cloned() else { return base.clone() };
        m.emissive = LinearRgba::BLACK;
        m.emissive_texture = None;
        match detail {
            Detail::Nose => {
                m.perceptual_roughness = WET_ROUGHNESS;
                m.reflectance = 0.38;
            }
            Detail::MouthAndPaws => {
                m.perceptual_roughness = 0.38;
                m.reflectance = 0.45;
            }
            Detail::Iris => {
                m.base_color = Color::srgb(1.08, 1.05, 1.02);
                m.alpha_mode = AlphaMode::Opaque;
                m.specular_transmission = 0.0;
                m.diffuse_transmission = 0.0;
                m.reflectance = 0.5;
                m.clearcoat = 1.0;
                m.clearcoat_perceptual_roughness = 0.035;
                m.perceptual_roughness = 0.04;
            }
            Detail::Whiskers => {
                m.perceptual_roughness = 0.45;
                m.reflectance = 0.35;
            }
        }
        let handle = materials.add(m);
        self.materials.insert(base.id(), handle.clone());
        handle
    }
}

#[cfg(test)]
#[test]
fn detail_albedo_and_pbr_materials_keep_authored_textures_without_emissive() {
    use image::GenericImageView;
    for bytes in [
        &include_bytes!("../../../assets/creatures/hearthling/groom/albedo.png")[..],
        &include_bytes!("../../../assets/creatures/hearthling/groom/elder-albedo.png")[..],
    ] {
        let albedo = image::load_from_memory(bytes).unwrap();
        assert_eq!(albedo.dimensions(), (2048, 2048));
        let [r, g, b, _] = albedo.get_pixel(1660, 1920).0;
        assert!(r.max(g).max(b) < 75, "rhinarium must stay dark charcoal, got [{r}, {g}, {b}]");
    }
    let mut materials = Assets::<StandardMaterial>::default();
    let texture = Assets::<Image>::default().add(Image::default());
    let mut details = DetailAssets::default();
    for (name, rough) in [(NOSE, WET_ROUGHNESS), (MOUTH_AND_PAWS, 0.38)] {
        let base = materials.add(StandardMaterial {
            base_color_texture: Some(texture.clone()),
            emissive: LinearRgba::rgb(0.12, 0.095, 0.025),
            emissive_texture: Some(texture.clone()),
            ..default()
        });
        let role = Detail::named(name).unwrap();
        let h = details.material(role, &base, &mut materials);
        let m = materials.get(&h).unwrap();
        assert_eq!(m.base_color_texture.as_ref(), Some(&texture));
        assert_eq!(m.emissive, LinearRgba::BLACK);
        assert!(m.emissive_texture.is_none() && m.perceptual_roughness == rough);
        assert_eq!(details.material(role, &base, &mut materials), h);
    }
    let iris_base = materials.add(StandardMaterial {
        base_color_texture: Some(texture.clone()),
        emissive: LinearRgba::rgb(0.18, 0.18, 0.18),
        alpha_mode: AlphaMode::Blend,
        specular_transmission: 0.8,
        diffuse_transmission: 0.4,
        ..default()
    });
    let iris = Detail::named("Norn Panda | Iris and sclera - elder").unwrap();
    let handle = details.material(iris, &iris_base, &mut materials);
    let m = materials.get(&handle).unwrap();
    assert!(m.base_color_texture.as_ref() == Some(&texture) && m.emissive == LinearRgba::BLACK);
    assert!(m.alpha_mode == AlphaMode::Opaque && m.specular_transmission == 0.0 && m.diffuse_transmission == 0.0);
    assert!(
        m.reflectance == 0.5
            && m.clearcoat == 1.0
            && m.clearcoat_perceptual_roughness == 0.035
            && m.perceptual_roughness == 0.04
    );
    assert!(iris.visibility().is_none());
}
