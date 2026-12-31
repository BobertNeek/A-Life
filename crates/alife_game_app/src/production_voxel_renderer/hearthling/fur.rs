//! Creature coat wetness tracking for wet-shake triggers.
use super::*;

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
    fn is_dry_idle(&self, tick: alife_core::Tick, rain: bool) -> bool {
        !rain
            && !self.wading
            && !self.was_exposed
            && self.displayed == 0.0
            && self.shake_cooldown <= 0.0
            && self.last_authority.is_some_and(|(pt, pw)| pt == tick && pw == 0.0)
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
        if (target - self.displayed).abs() > 1e-5 {
            self.displayed += (target - self.displayed) * (1. - (-delta * rate).exp());
        } else {
            self.displayed = target;
        }
    }
}

pub(super) fn install(app: &mut App) {
    app.add_systems(Update, update_wetness.in_set(PresentationSet::RootReaders));
}

fn update_wetness(
    time: Res<Time>,
    frame: Option<Res<PresentationFrames>>,
    view_climate: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    runtime: Option<NonSend<BrainRuntime>>,
    mut coats: Query<(&CreatureVisualMarker, &Transform, &mut CoatWetness)>,
) {
    let climate =
        view_climate.as_deref().and_then(|c| c.0).or_else(|| runtime.as_ref()?.runtime.world().island_climate());

    let (Some(climate), Some(frame)) = (climate, frame) else { return };
    let delta = time.delta_secs().min(0.1);
    let rain = climate.weather == alife_world::IslandWeather::Rain;
    let sun = matches!(climate.phase(), alife_world::DayPhase::Day)
        && matches!(climate.weather, alife_world::IslandWeather::Clear | alife_world::IslandWeather::Breeze);
    let pavilion = runtime.as_ref().map_or(alife_world::sanctuary::PAVILION_XZ, |r| r.runtime.world().pavilion_xz());

    let hearth = Vec2::from_array(pavilion) - Vec2::Y * 2.01;
    let ember = Vec2::from_array(alife_world::sanctuary::EMBERSTONE_XZ);
    let tick = frame.current.authoritative_world_tick;
    for (marker, tf, mut coat) in &mut coats {
        if coat.is_dry_idle(tick, rain) {
            continue;
        }
        let Some(vitals) = frame.current.organism(marker.stable_id).and_then(|row| row.island_vitals) else {
            continue;
        };
        let xz = tf.translation.xz();
        let heat = xz.distance_squared(hearth) < 30.25 || xz.distance_squared(ember) < 16.;
        let dry = if heat {
            1.25
        } else if sun {
            0.25
        } else {
            0.10
        };
        let exposed = rain && vitals.shelter.is_none();
        coat.sample(tick, vitals.wetness, exposed, dry, delta);
    }
}
