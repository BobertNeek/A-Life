//! Creature coat wetness tracking for wet-shake triggers.
use super::*;
use bevy::prelude::*;

#[derive(Component, Default)]
pub(in crate::production_voxel_renderer) struct CoatWetness {
    displayed: f32,
    last_authority: Option<(alife_core::Tick, f32)>,
    wading: bool,
    was_exposed: bool,
    shake_pending: bool,
    shake_cooldown: f32,
}

impl CoatWetness {
    pub(super) fn new(_appearance: CreatureAppearanceGenome) -> Self {
        Self::default()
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

pub(super) fn install(app: &mut App) {
    app.add_systems(Update, update_wetness.in_set(ProductionVoxelPresentationSet::RootReaders));
}

fn update_wetness(
    time: Res<Time>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] view_climate: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut coats: Query<(&Fvr04ProductionCreatureVisualMarker, &Transform, &mut CoatWetness)>,
) {
    #[cfg(feature = "gpu-runtime")]
    let climate = view_climate.as_deref().and_then(|c| c.0).or_else(|| runtime.as_ref()?.runtime.world().island_climate());
    #[cfg(not(feature = "gpu-runtime"))]
    let climate: Option<alife_world::IslandClimate> = None;
    let (Some(climate), Some(frame)) = (climate, frame) else { return };
    let delta = time.delta_secs().min(0.1);
    let sun = matches!(climate.phase(), alife_world::DayPhase::Day)
        && matches!(climate.weather, alife_world::IslandWeather::Clear | alife_world::IslandWeather::Breeze);
    #[cfg(feature = "gpu-runtime")]
    let pavilion = runtime.as_ref().map_or(alife_world::sanctuary::PAVILION_XZ, |r| r.runtime.world().pavilion_xz());
    #[cfg(not(feature = "gpu-runtime"))]
    let pavilion = alife_world::sanctuary::PAVILION_XZ;
    let tick = frame.current.authoritative_world_tick;
    for (marker, tf, mut coat) in &mut coats {
        let Some(vitals) = frame.current.organism(marker.stable_id).and_then(|row| row.island_vitals) else {
            continue;
        };
        let xz = tf.translation.xz();
        let heat = xz.distance(Vec2::from_array(pavilion) - Vec2::Y * 2.01) < 5.5
            || xz.distance(Vec2::from_array(alife_world::sanctuary::EMBERSTONE_XZ)) < 4.;
        let dry = if heat { 1.25 } else if sun { 0.25 } else { 0.10 };
        let exposed = climate.weather == alife_world::IslandWeather::Rain && vitals.shelter.is_none();
        coat.sample(tick, vitals.wetness, exposed, dry, delta);
    }
}

#[cfg(test)]
#[test]
fn coat_wetness_triggers_wet_shake_after_leaving_rain() {
    let mut w = CoatWetness::default();
    for i in 1..=6 {
        w.sample(alife_core::Tick::new(i), 0.8, true, 0.1, 0.25);
    }
    assert!(!w.take_wet_shake_trigger());
    w.sample(alife_core::Tick::new(7), 0.7, false, 0.25, 0.1);
    assert!(w.take_wet_shake_trigger());
    assert!(!w.take_wet_shake_trigger());
}
