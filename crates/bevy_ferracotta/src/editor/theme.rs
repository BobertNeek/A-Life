//! Presentation settings for the editor. Independent of creature pigments,
//! saved documents, the host's cameras and the runtime-only feature set.
use super::*;
use serde::{Deserialize, Serialize};

pub(super) type Rgb = [u8; 3];

/// Built-in fallback for any pictogram a host has not supplied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IconSet {
    #[default]
    Kilnivore,
    Neutral,
}

/// Insert or replace this resource at any time. Colors are 8-bit sRGB triples.
/// A JSON document can omit fields to inherit the kiln palette.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StudioTheme {
    /// Can be overridden independently by [`StudioIcons`].
    pub icons: IconSet,
    pub text: Rgb,
    pub muted: Rgb,
    pub ink: Rgb,
    pub panel: Rgb,
    pub rim: Rgb,
    pub button: Rgb,
    pub recess: Rgb,
    pub border: Rgb,
    pub accent: Rgb,
    pub highlight: Rgb,
    pub active: Rgb,
    pub hover: Rgb,
    pub warning: Rgb,
    /// Opacity of the soft halo on selected controls. Zero disables it.
    pub glow: u8,
    /// Intensity of the brick relief on the studio wall. Zero removes it.
    pub brickwork: u8,
    pub backdrop: Rgb,
    pub halo: Rgb,
    pub floor: Rgb,
    pub plinth: Rgb,
    pub trim: Rgb,
    pub arena: Rgb,
    pub water: Rgb,
    pub ramp: Rgb,
}

impl Default for StudioTheme {
    fn default() -> Self {
        Self::kiln()
    }
}

impl StudioTheme {
    /// Smoked stone, warm copper edges and kiln light.
    pub const fn kiln() -> Self {
        Self {
            icons: IconSet::Kilnivore,
            text: [255, 237, 201],
            muted: [207, 183, 164],
            ink: [19, 15, 18],
            panel: [46, 34, 33],
            rim: [185, 106, 67],
            button: [58, 44, 41],
            recess: [22, 18, 19],
            border: [112, 71, 53],
            accent: [255, 161, 66],
            highlight: [255, 215, 134],
            active: [136, 60, 22],
            hover: [93, 55, 36],
            warning: [255, 135, 115],
            glow: 94,
            brickwork: 82,
            backdrop: [20, 15, 21],
            halo: [108, 78, 82],
            floor: [73, 50, 50],
            plinth: [38, 27, 29],
            trim: [255, 128, 38],
            arena: [75, 53, 48],
            water: [43, 124, 140],
            ramp: [154, 92, 60],
        }
    }

    /// Unbranded studio with a plain graphite backdrop and cool accents.
    pub const fn neutral() -> Self {
        Self {
            icons: IconSet::Neutral,
            text: [238, 243, 249],
            muted: [182, 193, 210],
            ink: [16, 20, 27],
            panel: [38, 45, 55],
            rim: [94, 109, 127],
            button: [51, 60, 74],
            recess: [25, 30, 40],
            border: [75, 88, 106],
            accent: [127, 195, 255],
            highlight: [180, 220, 255],
            active: [43, 91, 144],
            hover: [59, 74, 95],
            warning: [255, 149, 128],
            glow: 0,
            brickwork: 0,
            backdrop: [17, 22, 31],
            halo: [101, 115, 137],
            floor: [55, 69, 87],
            plinth: [29, 34, 43],
            trim: [140, 180, 211],
            arena: [64, 77, 93],
            water: [50, 145, 187],
            ramp: [126, 137, 151],
        }
    }
}

pub(super) fn rgb([r, g, b]: Rgb) -> Color {
    Color::srgb_u8(r, g, b)
}
pub(super) fn v(c: Rgb) -> Vec3 {
    Vec3::from_array(c.map(f32::from))
}
pub(super) fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    v(a).lerp(v(b), t).to_array().map(|v| v.round() as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn themes_are_portable_and_strict() {
        for theme in [StudioTheme::kiln(), StudioTheme::neutral()] {
            let json = serde_json::to_string(&theme).unwrap();
            assert_eq!(theme, serde_json::from_str(&json).unwrap());
        }
        let partial: StudioTheme = serde_json::from_str(r#"{"brickwork":0,"icons":"neutral"}"#).unwrap();
        assert_eq!(partial.icons, IconSet::Neutral);
        assert_eq!(partial.rim, StudioTheme::kiln().rim);
        assert!(serde_json::from_str::<StudioTheme>(r#"{"glow":256}"#).is_err());
        assert!(serde_json::from_str::<StudioTheme>(r#"{"accnet":[0,0,0]}"#).is_err());
    }
}
