//! Creature-stage camera and atmosphere.

use alife_world::VoxelTileCoord;
use bevy::{
    camera::{visibility::RenderLayers, ScalingMode},
    core_pipeline::tonemapping::Tonemapping,
    light::ShadowFilteringMethod,
    prelude::{
        default, AmbientLight, App, Camera, Camera3d, ClearColorConfig, Color, Component, DistanceFog, FogFalloff,
        Name, OrthographicProjection, Projection, Transform, Vec3,
    },
    render::view::{ColorGrading, Msaa},
};

use crate::{
    Fvr03ProductionVoxelCamera, Fvr03ProductionVoxelCameraMode as Mode, Fvr03ProductionVoxelRendererSettings,
    ProductionFrontendProfileId as Profile,
};

pub(crate) fn player_view_layers() -> RenderLayers {
    RenderLayers::from_layers(&[0, 1])
}
pub(crate) fn player_guide_layer() -> RenderLayers {
    RenderLayers::layer(1)
}

pub(crate) const PRODUCTION_CAMERA_MAX_ZOOM: f32 = 3.5;
pub(crate) const PRODUCTION_SHADOW_MINIMUM_DISTANCE: f32 = 0.1;
const PRODUCTION_SHADOW_RELIEF_HEIGHT: f32 = 2.0;
const PRODUCTION_SHADOW_DEPTH_MARGIN: f32 = 0.25;
const PRODUCTION_CAMERA_FOCUS: Vec3 = Vec3::new(2.5, 0.45, 0.75);

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr11ProductionTerrainLightingMarker {
    pub tonemapping: &'static str,
    pub directional_shadows: bool,
    pub shadow_cascades: u8,
    pub distance_fog: bool,
    pub cool_ambient_fill: bool,
    pub contact_grounding: bool,
    pub display_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Component)]
pub struct Fvr11ProductionContactShadow {
    pub source_kind: &'static str,
    pub tile: VoxelTileCoord,
    pub stable_id: Option<alife_core::WorldEntityId>,
    pub display_only: bool,
}

pub(crate) fn production_shadow_cascade_count(s: &Fvr03ProductionVoxelRendererSettings) -> usize {
    match s.shadow_quality {
        "low" => 0,
        "high" => 2,
        _ => 1,
    }
}

pub(crate) fn production_shadow_maximum_distance(s: &Fvr03ProductionVoxelRendererSettings) -> f32 {
    let base: f32 = match s.shadow_quality {
        "high" => 90.0,
        "medium" | "adaptive" => 72.0,
        _ => 56.0,
    };
    let extent = production_camera_extent(s.profile_id);
    let mut max_d = base;
    for mode in [Mode::OrthographicIsometric, Mode::Orbit] {
        for (tf, focus) in [
            (initial_transform(mode, extent), PRODUCTION_CAMERA_FOCUS),
            (follow_transform_raw(mode, extent, Vec3::Y * 0.70), Vec3::Y * 0.70),
        ] {
            let backoff = shadow_backoff(tf, focus, extent);
            let mut safe = tf;
            safe.translation -= (safe.rotation * Vec3::NEG_Z) * backoff;
            let far = receiver_depth(
                safe,
                focus.y - PRODUCTION_SHADOW_RELIEF_HEIGHT,
                extent * PRODUCTION_CAMERA_MAX_ZOOM * 0.5,
            );
            max_d = max_d.max((base + backoff).max(far));
        }
    }
    max_d
}

pub(crate) fn spawn_production_terrain_camera(app: &mut App, settings: &Fvr03ProductionVoxelRendererSettings) {
    let extent = production_camera_extent(settings.profile_id);
    let cascades = production_shadow_cascade_count(settings);
    let (fog_a, fog_s, fog_e) = if settings.minimum_floor { (0.10, 44.0, 98.0) } else { (0.22, 38.0, 92.0) };
    app.world_mut().spawn((
        Name::new("A-Life FVR11 creature-stage terrain camera"),
        Camera3d::default(),
        player_view_layers(),
        Camera { order: 0, clear_color: ClearColorConfig::Custom(Color::srgb(0.52, 0.72, 0.82)), ..default() },
        Projection::from(OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical { viewport_height: extent },
            scale: 1.0,
            near: -200.0,
            far: 500.0,
            ..OrthographicProjection::default_3d()
        }),
        (
            Tonemapping::TonyMcMapface,
            ColorGrading::default(),
            ShadowFilteringMethod::Gaussian,
            Msaa::Off,
            bevy::anti_alias::fxaa::Fxaa { enabled: !settings.minimum_floor, ..default() },
            bevy::anti_alias::contrast_adaptive_sharpening::ContrastAdaptiveSharpening {
                enabled: false,
                sharpening_strength: 0.25,
                denoise: false,
            },
        ),
        AmbientLight {
            color: Color::srgb(0.72, 0.81, 0.92),
            brightness: if settings.minimum_floor { 520.0 } else { 760.0 },
            affects_lightmapped_meshes: true,
        },
        DistanceFog {
            color: Color::srgba(0.22, 0.34, 0.25, fog_a),
            directional_light_color: Color::srgba(1.0, 0.74, 0.42, 0.28),
            directional_light_exponent: 14.0,
            falloff: FogFalloff::Linear { start: fog_s, end: fog_e },
        },
        production_camera_transform(Mode::OrthographicIsometric, extent),
        Fvr03ProductionVoxelCamera { mode: Mode::OrthographicIsometric },
        Fvr11ProductionTerrainLightingMarker {
            tonemapping: "tony-mc-mapface",
            directional_shadows: cascades > 0,
            shadow_cascades: cascades as u8,
            distance_fog: true,
            cool_ambient_fill: true,
            contact_grounding: true,
            display_only: true,
        },
    ));
}

pub(crate) fn production_camera_transform(mode: Mode, extent: f32) -> Transform {
    shadow_safe(initial_transform(mode, extent), PRODUCTION_CAMERA_FOCUS, extent)
}

pub(crate) fn production_follow_camera_transform(mode: Mode, extent: f32, target: Vec3) -> Transform {
    let focus = target + Vec3::Y * 0.70;
    shadow_safe(follow_transform_raw(mode, extent, focus), focus, extent)
}

fn initial_transform(mode: Mode, e: f32) -> Transform {
    let p = match mode {
        Mode::OrthographicIsometric => Vec3::new(e * 0.50, e * 0.72, e * 0.84),
        Mode::Orbit => Vec3::new(e * 0.70, e * 0.55, e * 0.92),
    };
    Transform::from_translation(p).looking_at(PRODUCTION_CAMERA_FOCUS, Vec3::Y)
}

fn follow_transform_raw(mode: Mode, e: f32, focus: Vec3) -> Transform {
    let off = match mode {
        Mode::OrthographicIsometric => Vec3::new(e * 0.44, e * 0.38, e * 0.72),
        Mode::Orbit => Vec3::new(e * 0.72, e * 0.52, e * 0.94),
    };
    Transform::from_translation(focus + off).looking_at(focus, Vec3::Y)
}

fn shadow_safe(mut tf: Transform, focus: Vec3, extent: f32) -> Transform {
    tf.translation -= (tf.rotation * Vec3::NEG_Z) * shadow_backoff(tf, focus, extent);
    tf
}

fn shadow_backoff(tf: Transform, focus: Vec3, extent: f32) -> f32 {
    let fwd = tf.rotation * Vec3::NEG_Z;
    if fwd.y >= -f32::EPSILON {
        return 0.0;
    }
    let up = tf.rotation * Vec3::Y;
    let nearest = (focus.y + PRODUCTION_SHADOW_RELIEF_HEIGHT - tf.translation.y
        + up.y * extent * PRODUCTION_CAMERA_MAX_ZOOM * 0.5)
        / fwd.y;
    (PRODUCTION_SHADOW_MINIMUM_DISTANCE + PRODUCTION_SHADOW_DEPTH_MARGIN - nearest).max(0.0)
}

fn receiver_depth(tf: Transform, receiver_y: f32, screen_y: f32) -> f32 {
    (receiver_y - tf.translation.y - (tf.rotation * Vec3::Y).y * screen_y) / (tf.rotation * Vec3::NEG_Z).y
}

pub(crate) fn production_camera_extent(profile_id: Profile) -> f32 {
    match profile_id {
        Profile::MinimumSettings30x30 => 17.2,
        Profile::MinSpecComfort1080p => 9.8,
        Profile::Balanced1080p => 30.0,
        Profile::HighSpecScaleUp => 40.0,
        Profile::ResearchScale => 34.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_safe_camera_backoff_covers_zoom_limits_without_changing_view_plane() {
        let follow_target = Vec3::new(4.0, 0.0, -3.0);
        for profile_id in Profile::all() {
            let settings = Fvr03ProductionVoxelRendererSettings::for_profile(*profile_id);
            let extent = production_camera_extent(settings.profile_id);
            let max_dist = production_shadow_maximum_distance(&settings);
            for mode in [Mode::OrthographicIsometric, Mode::Orbit] {
                let follow_focus = follow_target + Vec3::Y * 0.70;
                for (before, after, focus) in [
                    (
                        initial_transform(mode, extent),
                        production_camera_transform(mode, extent),
                        PRODUCTION_CAMERA_FOCUS,
                    ),
                    (
                        follow_transform_raw(mode, extent, follow_focus),
                        production_follow_camera_transform(mode, extent, follow_target),
                        follow_focus,
                    ),
                ] {
                    assert_eq!(before.rotation, after.rotation);
                    let bv = before.rotation.conjugate() * (focus - before.translation);
                    let av = after.rotation.conjugate() * (focus - after.translation);
                    assert!((bv.x - av.x).abs() < 1e-5 && (bv.y - av.y).abs() < 1e-5);
                    for scale in [0.35, PRODUCTION_CAMERA_MAX_ZOOM] {
                        let hh = extent * scale * 0.5;
                        assert!(
                            receiver_depth(after, focus.y + PRODUCTION_SHADOW_RELIEF_HEIGHT, -hh)
                                >= PRODUCTION_SHADOW_MINIMUM_DISTANCE - 1e-5
                        );
                        assert!(
                            receiver_depth(after, focus.y - PRODUCTION_SHADOW_RELIEF_HEIGHT, hh) <= max_dist + 1e-5
                        );
                    }
                }
            }
        }
    }
}
