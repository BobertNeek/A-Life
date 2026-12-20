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
    if ux.as_ref().is_some_and(|u| u.settings.paused) {
        return;
    }
    let speed = ux.as_ref().map_or(1.0, |u| u.animation_speed).max(0.0);
    water.phase = (water.phase + time.delta_secs().max(0.0) * speed * 0.32) % std::f32::consts::TAU;
    let p = water.phase;
    let tint = 1.0 + (p + 1.3).sin() * 0.02;
    if let Some(mut mat) = materials.get_mut(&water.handle) {
        mat.uv_transform = Affine2::from_translation(Vec2::new(p.sin() * 0.002, (p * 2.0 + 0.7).sin() * 0.002));
        mat.base_color =
            Color::srgba((0.94 * tint).clamp(0.0, 1.0), (0.99 * tint).clamp(0.0, 1.0), tint.clamp(0.0, 1.0), 0.78);
    }
}
