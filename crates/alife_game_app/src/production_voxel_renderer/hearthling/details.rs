//! Shared PBR materials for the eyes and unfurred anatomy.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    color::LinearRgba,
    render::{
        alpha::AlphaMode,
        render_resource::{Extent3d, TextureDimension, TextureFormat},
    },
};

pub(super) const NOSE: &str = "Hearthling | brows and tuft shadows";
pub(super) const CORNEA: &str = "Hearthling | cornea";
const MOUTH_AND_PAWS: &str = "Hearthling | mouth and nose";
const IRIS: &str = "Hearthling | spherical eyes";
const WET_ROUGHNESS: f32 = 0.22;

#[derive(Clone, Copy)]
pub(super) enum Detail {
    Nose,
    MouthAndPaws,
    Iris,
    Cornea,
}

impl Detail {
    pub(super) fn named(name: &str) -> Option<Self> {
        match name.strip_suffix(" - elder").unwrap_or(name) {
            NOSE => Some(Self::Nose),
            MOUTH_AND_PAWS => Some(Self::MouthAndPaws),
            IRIS => Some(Self::Iris),
            CORNEA => Some(Self::Cornea),
            _ => None,
        }
    }

    pub(super) fn visibility(self) -> Option<Visibility> {
        matches!(self, Self::Cornea).then_some(Visibility::Hidden)
    }
}

// One primitive shares the smile, claws and pads. The groom atlas places
// the paws at v < .635 and the smile at v > .78125, with a gap for filtering.
pub(super) fn roughness_map() -> Image {
    let rows = (0..16).flat_map(|row| [255, if row < 12 { 201 } else { 56 }, 0, 255]);
    Image::new(
        Extent3d {
            width: 1,
            height: 16,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rows.collect(),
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
        let Some(mut material) = materials.get(base).cloned() else {
            return base.clone();
        };
        material.emissive = LinearRgba::BLACK;
        material.emissive_texture = None;
        match detail {
            Detail::Nose => material.perceptual_roughness = WET_ROUGHNESS,
            Detail::MouthAndPaws => {
                if let Some(roughness) = &self.roughness {
                    material.metallic_roughness_texture = Some(roughness.clone());
                    material.perceptual_roughness = 1.0;
                }
            }
            Detail::Iris => {
                material.base_color = Color::srgb(1.18, 1.12, 1.04);
                material.alpha_mode = AlphaMode::Opaque;
                material.specular_transmission = 0.0;
                material.diffuse_transmission = 0.0;
                material.reflectance = 0.5;
                material.clearcoat = 1.0;
                material.clearcoat_perceptual_roughness = 0.035;
                material.perceptual_roughness = 0.04;
            }
            Detail::Cornea => return base.clone(),
        }
        let handle = materials.add(material);
        self.materials.insert(base.id(), handle.clone());
        handle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nose_smile_and_paws_keep_authored_albedo_without_emissive() {
        use image::GenericImageView;

        for bytes in [
            &include_bytes!("../../../assets/creatures/hearthling/groom/albedo.png")[..],
            &include_bytes!("../../../assets/creatures/hearthling/groom/elder-albedo.png")[..],
        ] {
            let albedo = image::load_from_memory(bytes).unwrap();
            for (x, y) in [(1160, 1440), (1150, 1700), (1430, 1220)] {
                let [r, g, b, _] = albedo.get_pixel(x, y).0;
                assert!(r.max(g).max(b) < 75 && r > g && r.abs_diff(b) < 30);
            }
        }

        let mut materials = Assets::<StandardMaterial>::default();
        let mut images = Assets::<Image>::default();
        let texture = images.add(Image::default());
        let roughness = images.add(roughness_map());
        let mut details = DetailAssets {
            roughness: Some(roughness.clone()),
            ..default()
        };
        for (name, roughness_factor) in [(NOSE, WET_ROUGHNESS), (MOUTH_AND_PAWS, 1.0)] {
            let base = materials.add(StandardMaterial {
                base_color_texture: Some(texture.clone()),
                emissive: LinearRgba::rgb(0.12, 0.095, 0.025),
                emissive_texture: Some(texture.clone()),
                ..default()
            });
            let role = Detail::named(name).unwrap();
            let handle = details.material(role, &base, &mut materials);
            let material = materials.get(&handle).unwrap();
            assert_eq!(material.base_color_texture.as_ref(), Some(&texture));
            assert_eq!(material.emissive, LinearRgba::BLACK);
            assert!(material.emissive_texture.is_none());
            assert_eq!(material.perceptual_roughness, roughness_factor);
            assert_eq!(
                material.metallic_roughness_texture.as_ref(),
                (name == MOUTH_AND_PAWS).then_some(&roughness),
            );
            assert_eq!(details.material(role, &base, &mut materials), handle);
        }
        let map = images.get(&roughness).unwrap().data.as_ref().unwrap();
        assert!(map
            .chunks_exact(4)
            .take(11)
            .all(|row| row[1] == 201 && row[2] == 0));
        assert!(map
            .chunks_exact(4)
            .skip(12)
            .all(|row| row[1] == 56 && row[2] == 0));
    }

    #[test]
    fn glossy_iris_preserves_amber_texture_with_no_cornea_draw_or_transmission() {
        let mut materials = Assets::<StandardMaterial>::default();
        let texture = Assets::<Image>::default().add(Image::default());
        let base = materials.add(StandardMaterial {
            base_color_texture: Some(texture.clone()),
            alpha_mode: AlphaMode::Blend,
            specular_transmission: 0.8,
            diffuse_transmission: 0.4,
            ..default()
        });
        let mut details = DetailAssets::default();
        let iris = Detail::named("Hearthling | spherical eyes - elder").unwrap();
        let handle = details.material(iris, &base, &mut materials);
        let material = materials.get(&handle).unwrap();
        assert_eq!(material.base_color_texture.as_ref(), Some(&texture));
        assert_eq!(material.alpha_mode, AlphaMode::Opaque);
        assert_eq!(material.specular_transmission, 0.0);
        assert_eq!(material.diffuse_transmission, 0.0);
        assert_eq!(material.reflectance, 0.5);
        assert_eq!(material.clearcoat, 1.0);
        assert_eq!(material.clearcoat_perceptual_roughness, 0.035);
        assert_eq!(material.perceptual_roughness, 0.04);
        assert!(iris.visibility().is_none());
        assert_eq!(
            Detail::named(CORNEA).unwrap().visibility(),
            Some(Visibility::Hidden)
        );
    }
}
