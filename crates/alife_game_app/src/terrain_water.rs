//! Bounded display-only animation for the shared water material.

use bevy::{
    math::{Affine2, Vec2},
    prelude::{App, Assets, Color, Handle, Res, ResMut, Resource, StandardMaterial, Time, Update},
};

use crate::Fvr05ProductionUxStateResource;

#[derive(Debug, Clone, Resource)]
pub(crate) struct Fvr11AnimatedWaterMaterial {
    pub handle: Handle<StandardMaterial>,
    pub phase: f32,
}

#[derive(Debug, Clone, Copy)]
struct WaterMotion {
    uv_translation: Vec2,
    tint_scale: f32,
}

pub(crate) fn install_animated_water_material(app: &mut App, handle: Handle<StandardMaterial>) {
    app.insert_resource(Fvr11AnimatedWaterMaterial { handle, phase: 0.0 });
    app.add_systems(Update, animate_water_material);
}

fn animate_water_material(
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut water: ResMut<Fvr11AnimatedWaterMaterial>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
    let speed = ux.as_ref().map(|ux| ux.animation_speed).unwrap_or(1.0);
    water.phase = advance_water_phase(water.phase, time.delta_secs(), speed, paused);
    if paused {
        return;
    }
    let motion = water_motion_at_phase(water.phase);
    if let Some(material) = materials.get_mut(&water.handle) {
        material.uv_transform = Affine2::from_translation(motion.uv_translation);
        material.base_color = Color::srgba(
            (0.94 * motion.tint_scale).clamp(0.0, 1.0),
            (0.99 * motion.tint_scale).clamp(0.0, 1.0),
            (1.00 * motion.tint_scale).clamp(0.0, 1.0),
            0.78,
        );
    }
}

fn advance_water_phase(current: f32, delta_seconds: f32, speed: f32, paused: bool) -> f32 {
    if paused {
        return current;
    }
    (current + delta_seconds.max(0.0) * speed.max(0.0) * 0.32) % std::f32::consts::TAU
}

fn water_motion_at_phase(phase: f32) -> WaterMotion {
    WaterMotion {
        uv_translation: Vec2::new(phase.sin() * 0.002, (phase * 2.0 + 0.7).sin() * 0.002),
        tint_scale: 1.0 + (phase + 1.3).sin() * 0.02,
    }
}
