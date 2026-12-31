//! Creature visual presentation state, locomotion, body language, and Ferracotta binding.
use super::*;
use bevy::prelude::*;

#[cfg(feature = "production-voxel-frontend")]
pub(super) mod ferracotta;
mod fur;
mod motion;

pub(super) fn install_fur(app: &mut App) {
    #[cfg(feature = "production-voxel-frontend")]
    ferracotta::install(app);
    fur::install(app);
}

pub(super) const LOCAL_BOUNDS: CreatureVisualBounds =
    CreatureVisualBounds::new([-0.45, 0.0, -0.35], [0.45, 1.05, 0.45]);
const INGESTION_FEEDBACK_SECONDS: f32 = 0.60;
const SPEECH_FEEDBACK_SECONDS: f32 = 0.45;
const CARE_FEEDBACK_SECONDS: f32 = 0.60;
const RECOIL_HOP_SECONDS: f32 = 0.38;
const WET_SHAKE_SECONDS: f32 = 0.70;
const YAWN_SECONDS: f32 = 1.80;
const YAWN_COOLDOWN_SECONDS: f32 = 10.5;
const YAWN_RESET_MIN_COOLDOWN_SECONDS: f32 = 2.5;

pub(super) fn stage_scale_for(stage: &str) -> f32 {
    match stage {
        "Baby" => 0.56,
        "Child" => 0.68,
        "Adolescent" => 0.86,
        "Elder" => 0.99,
        _ => 1.0,
    }
}

pub(super) fn stage_name(row: &WorldOrganismPresentationRow, tick: alife_core::Tick) -> Option<&'static str> {
    use alife_core::DevelopmentStage::*;
    Some(match row.visible_life_stage(tick)? {
        Hatchling => "Baby",
        Juvenile => "Child",
        Adolescent => "Adolescent",
        Adult => "Adult",
        Elder => "Elder",
    })
}

fn gestation_progress(due: Option<alife_core::Tick>, tick: alife_core::Tick) -> f32 {
    due.map_or(0.0, |d| {
        alife_world::GESTATION_TICKS.saturating_sub(d.raw().saturating_sub(tick.raw())) as f32
            / alife_world::GESTATION_TICKS as f32
    })
}

fn fatigue_intensity_from_drives(fatigue: f32, sleep_pressure: f32, pain: f32, fear: f32) -> f32 {
    let raw_fatigue = ((fatigue.clamp(0.0, 1.0) - 0.45) / 0.45)
        .clamp(0.0, 1.0)
        .max(((sleep_pressure.clamp(0.0, 1.0) - 0.50) / 0.42).clamp(0.0, 1.0));
    let threat_alert = ((pain.clamp(0.0, 1.0) - 0.35) / 0.25)
        .clamp(0.0, 1.0)
        .max(((fear.clamp(0.0, 1.0) - 0.35) / 0.25).clamp(0.0, 1.0));
    raw_fatigue * (1.0 - threat_alert)
}

#[derive(Default, Clone, Copy)]
struct BodyLanguage {
    clock: f32,
    cold_intensity: f32,
    heat_intensity: f32,
    limp_intensity: f32,
    fatigue_intensity: f32,
    last_pain: Option<f32>,
    recoil_remaining: f32,
    wet_shake_remaining: f32,
    wet_shake_just_started: bool,
    yawn_remaining: f32,
    yawn_cooldown: f32,
    pet_stroke_active: bool,
    carried_by_hand: bool,
}

impl BodyLanguage {
    fn with_staggered_yawn(seed: u64) -> Self {
        let mixed = (seed ^ (seed >> 17)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let frac = ((mixed >> 32) % 100) as f32 / 100.0;
        Self { yawn_cooldown: YAWN_RESET_MIN_COOLDOWN_SECONDS + frac * 7.0, ..Self::default() }
    }
    fn yawn_arc(&self) -> f32 {
        if self.yawn_remaining <= 0.0 {
            0.0
        } else {
            (std::f32::consts::PI * (1.0 - (self.yawn_remaining / YAWN_SECONDS).clamp(0.0, 1.0))).sin()
        }
    }
    #[cfg(feature = "production-voxel-frontend")]
    fn drowsiness_for(&self, anim: CreatureAnimationState) -> f32 {
        if anim == CreatureAnimationState::Sleeping { 0.0 } else { self.fatigue_intensity }
    }
    #[cfg(feature = "production-voxel-frontend")]
    fn yawn_arc_for(&self, anim: CreatureAnimationState) -> f32 {
        if anim == CreatureAnimationState::Sleeping { 0.0 } else { self.yawn_arc() }
    }
    #[cfg(feature = "production-voxel-frontend")]
    /// Grounded body-language posture for Ferracotta creatures (including Kilnkin):
    /// preserves hops, shivers, slouches, yawns, and limp rolls without pushing feet below ground.
    fn terracotta_pose(&self, anim: CreatureAnimationState, moving: bool, stride_phase: f32) -> (Vec3, Quat) {
        let (mut off, rot) = self.model_pose(anim, moving, stride_phase);
        off.y = off.y.max(0.0);
        (off, rot)
    }
    fn observe_row(&mut self, row: &WorldOrganismPresentationRow) {
        let d = &row.biochemistry.homeostasis.drives;
        let h = &row.biochemistry.homeostasis.hormones;
        let (ts, pain, fear, hp) = (
            d.temperature_stress.clamp(0.0, 1.0),
            d.pain.clamp(0.0, 1.0),
            d.fear.clamp(0.0, 1.0),
            row.body.health.clamp(0.0, 1.0),
        );
        if let Some(v) = row.island_vitals {
            let w = v.warmth.clamp(0.0, 1.0);
            self.cold_intensity = ((0.44 - w) / 0.32).clamp(0.0, 1.0).max(if w < 0.50 { ts } else { 0.0 });
            self.heat_intensity = ((w - 0.78) / 0.22).clamp(0.0, 1.0).max(if w > 0.72 { ts } else { 0.0 });
        } else {
            self.cold_intensity = 0.0;
            self.heat_intensity = 0.0;
        }
        self.limp_intensity = ((0.55 - hp) / 0.45).clamp(0.0, 1.0).max(((pain - 0.35) / 0.50).clamp(0.0, 1.0));
        self.fatigue_intensity = fatigue_intensity_from_drives(d.fatigue, h.sleep_pressure, pain, fear);
        if self.last_pain.is_some_and(|p| pain - p >= 0.14) {
            self.recoil_remaining = RECOIL_HOP_SECONDS;
        }
        self.last_pain = Some(pain);
    }
    fn clear_observations(&mut self) {
        self.cold_intensity = 0.0;
        self.heat_intensity = 0.0;
        self.limp_intensity = 0.0;
        self.fatigue_intensity = 0.0;
        self.yawn_remaining = 0.0;
        self.last_pain = None;
    }
    fn advance(&mut self, dt: f32, paused: bool, start_wet_shake: bool, awake_and_grounded: bool) {
        self.wet_shake_just_started = false;
        if paused || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let step = dt.min(0.1);
        self.clock = (self.clock + step).rem_euclid(std::f32::consts::TAU * 64.0);
        self.recoil_remaining = (self.recoil_remaining - step).max(0.0);
        self.wet_shake_remaining = (self.wet_shake_remaining - step).max(0.0);
        if start_wet_shake && awake_and_grounded && self.wet_shake_remaining <= 0.0 {
            self.wet_shake_remaining = WET_SHAKE_SECONDS;
            self.wet_shake_just_started = true;
        }
    }
    fn advance_yawn(&mut self, dt: f32, paused: bool, eligible: bool) {
        if paused || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let step = dt.min(0.1);
        if !eligible || self.fatigue_intensity < 0.45 {
            self.yawn_remaining = 0.0;
            self.yawn_cooldown = self.yawn_cooldown.max(YAWN_RESET_MIN_COOLDOWN_SECONDS);
            return;
        }
        if self.yawn_remaining > 0.0 {
            self.yawn_remaining = (self.yawn_remaining - step).max(0.0);
        } else if self.yawn_cooldown > 0.0 {
            self.yawn_cooldown = (self.yawn_cooldown - step).max(0.0);
        } else {
            self.yawn_remaining = YAWN_SECONDS;
            self.yawn_cooldown = YAWN_COOLDOWN_SECONDS;
        }
    }
    fn model_pose(&self, anim: CreatureAnimationState, moving: bool, stride_phase: f32) -> (Vec3, Quat) {
        if self.carried_by_hand {
            return (
                Vec3::new(0.0, 0.04 + (self.clock * 4.4).cos() * 0.015, 0.0),
                Quat::from_rotation_z((self.clock * 2.2).sin() * 0.09) * Quat::from_rotation_x(0.16),
            );
        }
        let (mut off, mut pitch, mut roll) = (Vec3::ZERO, 0.0_f32, 0.0_f32);
        if self.recoil_remaining > 0.0 {
            let arc =
                (std::f32::consts::PI * (1.0 - (self.recoil_remaining / RECOIL_HOP_SECONDS).clamp(0.0, 1.0))).sin();
            off.y += 0.22 * arc;
            pitch -= 0.14 * arc;
        }
        if anim == CreatureAnimationState::Sleeping {
            if self.cold_intensity > 0.1 {
                off.x += (self.clock * 88.0).sin() * 0.008 * self.cold_intensity;
            }
            return (off, Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll));
        }
        if self.wet_shake_remaining > 0.0 {
            let env =
                (std::f32::consts::PI * (1.0 - (self.wet_shake_remaining / WET_SHAKE_SECONDS).clamp(0.0, 1.0))).sin();
            roll += (self.clock * 69.0).sin() * 0.26 * env;
            off.y += 0.015 * env;
        }
        if self.cold_intensity > 0.05 {
            let tr = (self.clock * 94.0).sin() * self.cold_intensity;
            off.x += tr * 0.011;
            pitch += 0.08 * self.cold_intensity;
            roll += tr * 0.018;
        }
        if self.heat_intensity > 0.05 && !moving {
            off.y -= 0.045 * self.heat_intensity;
            pitch += 0.06 * self.heat_intensity;
        }
        if self.fatigue_intensity > 0.05 {
            let yawn = if moving { 0.0 } else { self.yawn_arc() };
            if moving {
                pitch += 0.045 * self.fatigue_intensity;
            } else {
                let extra_sag = (0.026 * self.fatigue_intensity - 0.045 * self.heat_intensity).max(0.0);
                off.y -= extra_sag * (1.0 - yawn);
                pitch += (0.055 * self.fatigue_intensity + (self.clock * 1.9).sin() * 0.012 * self.fatigue_intensity)
                    * (1.0 - yawn)
                    - 0.10 * yawn;
            }
        }
        if moving && self.limp_intensity > 0.05 {
            let s = (stride_phase * std::f32::consts::TAU).sin().max(0.0);
            roll += s * 0.085 * self.limp_intensity;
            off.y -= s * 0.032 * self.limp_intensity;
        }
        (off, Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll))
    }
}

#[derive(Default)]
struct OutcomeFeedback {
    last_ingestion_tick: Option<u64>,
    last_utterance_id: Option<u64>,
    last_care_tick: Option<u64>,
    last_care_kind: Option<alife_world::PlayerCareKind>,
    ingestion_remaining: f32,
    speech_remaining: f32,
    care_remaining: f32,
}
impl OutcomeFeedback {
    fn cancel_active_care(&mut self) {
        self.care_remaining = 0.0;
        self.last_care_kind = None;
    }
    fn advance(&mut self, secs: f32, paused: bool) {
        if !paused {
            self.ingestion_remaining = (self.ingestion_remaining - secs).max(0.0);
            self.speech_remaining = (self.speech_remaining - secs).max(0.0);
            self.care_remaining = (self.care_remaining - secs).max(0.0);
        }
    }
    fn observe(&mut self, ing: Option<u64>, utt: Option<u64>, care: Option<(u64, alife_world::PlayerCareKind)>) {
        if let Some(t) = ing.filter(|t| self.last_ingestion_tick.is_none_or(|l| *t > l)) {
            self.last_ingestion_tick = Some(t);
            self.ingestion_remaining = INGESTION_FEEDBACK_SECONDS;
        }
        if let Some(id) = utt.filter(|id| self.last_utterance_id.is_none_or(|l| *id > l)) {
            self.last_utterance_id = Some(id);
            self.speech_remaining = SPEECH_FEEDBACK_SECONDS;
        }
        match care {
            None => self.cancel_active_care(),
            Some((t, _)) if self.last_care_tick.is_some_and(|l| t < l) => self.cancel_active_care(),
            Some((t, k)) if self.last_care_tick.is_none_or(|l| t > l) => {
                self.last_care_tick = Some(t);
                self.last_care_kind = Some(k);
                self.care_remaining = CARE_FEEDBACK_SECONDS;
            }
            Some(_) => {}
        }
    }
}

fn confirmed_ingestion_tick(s: &LiveBrainTickSummary, org: OrganismId, tick: u64) -> Option<u64> {
    (s.organism_id == org
        && s.patch_sealed
        && s.world_tick_after.raw() <= tick
        && s.motor_execution.as_ref().is_some_and(|tr| {
            tr.channel_receipts.iter().any(|r| {
                r.command.channel == alife_core::MotorChannel::Manipulation
                    && r.command.primitive == alife_world::HeadlessActionIds::EAT
                    && r.physical.contact == alife_core::PhysicalContactKind::Consumed
            })
        }))
    .then_some(s.world_tick_after.raw())
}

fn emitted_utterance_id(utterances: &[alife_world::AudibleUtterance], org: OrganismId, tick: u64) -> Option<u64> {
    utterances
        .iter()
        .filter(|u| {
            u.source_kind == alife_core::UtteranceSourceKind::Creature
                && u.speaker_id == Some(org)
                && u.emitted_tick.raw() <= tick
                && u.expires_after_tick.raw() >= tick
                && !u.tokens.is_empty()
        })
        .map(|u| u.utterance_id.raw())
        .max()
}

fn dimorphism(a: CreatureAppearanceGenome) -> f32 {
    match a.sex() {
        alife_world::AppearanceSex::Male => 1.0,
        alife_world::AppearanceSex::Female => -1.0,
    }
}

#[derive(Component)]
pub(super) struct HearthlingVisual {
    appearance: CreatureAppearanceGenome,
    motion: motion::Locomotion,
    carrying: bool,
    feedback: OutcomeFeedback,
    body_language: BodyLanguage,
    familiarity: Option<f32>,
    stage: &'static str,
    gestation: f32,
}

impl HearthlingVisual {
    fn stage_scale(&self) -> f32 {
        stage_scale_for(self.stage)
    }
    pub(super) fn contact_radius(&self, root: &Transform) -> f32 {
        0.20 * root.scale.x.abs() * self.stage_scale()
    }
    #[cfg(feature = "gpu-runtime")]
    pub(super) fn wet_shake_started(&self) -> bool {
        self.body_language.wet_shake_just_started
    }
    #[cfg(test)]
    pub(super) fn new(appearance: CreatureAppearanceGenome) -> Self {
        Self::with_yawn_seed(appearance, u64::from(appearance.palette_family))
    }
    pub(super) fn with_yawn_seed(appearance: CreatureAppearanceGenome, seed: u64) -> Self {
        Self {
            appearance,
            motion: default(),
            carrying: false,
            feedback: default(),
            body_language: BodyLanguage::with_staggered_yawn(seed),
            familiarity: None,
            stage: "Adult",
            gestation: 0.0,
        }
    }
    pub(super) fn portrait_scale(&self) -> f32 {
        match self.stage {
            "Baby" => 0.58,
            "Child" => 0.68,
            "Adolescent" => 0.88,
            "Elder" => 0.99,
            _ => 1.0,
        }
    }
    pub(super) fn capture_feedback(&self) -> serde_json::Value {
        serde_json::json!({
            "sex": format!("{:?}", self.appearance.sex()), "appearance": self.appearance, "stage": self.stage, "gestation": self.gestation,
            "last_confirmed_ingestion_tick": self.feedback.last_ingestion_tick, "last_emitted_utterance_id": self.feedback.last_utterance_id,
            "last_care_tick": self.feedback.last_care_tick, "last_care_kind": self.feedback.last_care_kind.map(|k| format!("{k:?}")),
            "familiarity": self.familiarity, "ingestion_remaining_seconds": self.feedback.ingestion_remaining,
            "speech_remaining_seconds": self.feedback.speech_remaining, "care_remaining_seconds": self.feedback.care_remaining,
            "ingestion_duration_seconds": INGESTION_FEEDBACK_SECONDS, "speech_duration_seconds": SPEECH_FEEDBACK_SECONDS,
            "care_duration_seconds": CARE_FEEDBACK_SECONDS, "ingestion_source": "sealed_matching_organism_manipulation_eat_consumed_receipt",
            "speech_source": "active_nonempty_creature_audible_utterance_matching_speaker", "care_source": "observed_player_care_receipt_on_matching_organism_row",
        })
    }
}

pub(super) fn spawn(world: &mut World, root: Entity, appearance: CreatureAppearanceGenome) {
    #[cfg(feature = "production-voxel-frontend")]
    let _ = ferracotta::attach(world, root, appearance);
    #[cfg(not(feature = "production-voxel-frontend"))]
    let _ = (world, root, appearance);
}

pub(super) fn body_rotation(world_yaw: f32) -> Quat {
    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - world_yaw)
}

pub(super) fn scale(a: CreatureAppearanceGenome) -> Vec3 {
    let (m, s) =
        (f32::from(a.body_mass_trait) / f32::from(alife_world::CREATURE_APPEARANCE_GENE_BUCKETS - 1), dimorphism(a));
    Vec3::new(1.15 + m * 0.22 + s * 0.041, 1.22 + m * 0.16 + s * 0.018, 1.16 + m * 0.19 + s * 0.026)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn animate(
    mut clock: Local<motion_clock::MotionClock>,
    hand: Option<Res<god_hand::HandInteraction>>,
    time: Res<Time>,
    ux: Res<Fvr05ProductionUxStateResource>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut transforms: Query<(
        &mut Transform,
        &mut HearthlingVisual,
        &Fvr04ProductionCreatureVisualMarker,
        Option<&mut fur::CoatWetness>,
    )>,
) {
    let (new_frame, paused) = (frame.as_ref().is_some_and(|f| f.is_changed()), ux.settings.paused);
    let dt = if paused { 0.0 } else { time.delta_secs() };
    let step = clock.advance(frame.as_ref().map_or(0, |f| f.current.authoritative_world_tick.raw()), dt, paused);
    let carriers: BTreeSet<_> = if new_frame {
        frame
            .iter()
            .flat_map(|f| f.current.objects())
            .filter(|o| !o.consumed)
            .filter_map(|o| o.carried_by.map(|id| id.raw()))
            .collect()
    } else {
        BTreeSet::new()
    };
    #[cfg(feature = "gpu-runtime")]
    let utterances =
        if new_frame { runtime.as_ref().map_or_else(Vec::new, |r| r.runtime.active_utterances()) } else { Vec::new() };
    #[cfg(not(feature = "gpu-runtime"))]
    let utterances = Vec::new();

    for (mut transform, mut visual, marker, mut coat) in &mut transforms {
        visual.feedback.advance(time.delta_secs(), paused);
        if new_frame {
            visual.gestation = 0.0;
            visual.carrying = carriers.contains(&marker.organism_id.raw());
            let valid = frame.as_ref().and_then(|f| {
                let row = f.current.organism(marker.stable_id)?;
                (row.world_entity_id == marker.stable_id
                    && row.organism_id == marker.organism_id
                    && row.object.id == marker.stable_id
                    && row.object.organism_id == Some(marker.organism_id)
                    && row.object.kind == WorldObjectKind::Agent
                    && !row.object.consumed
                    && row.lifecycle.is_alive())
                .then_some((f, row))
            });
            if let Some((f, row)) = valid {
                let auth = f.current.authoritative_world_tick;
                visual.body_language.observe_row(row);
                visual.gestation = gestation_progress(row.pregnancy_due, auth);
                if let Some(st) = stage_name(row, auth) {
                    visual.stage = st;
                }
                let ing = f
                    .current
                    .tick_summaries
                    .iter()
                    .filter_map(|s| confirmed_ingestion_tick(s, marker.organism_id, auth.raw()))
                    .max();
                let utt = emitted_utterance_id(&utterances, marker.organism_id, auth.raw());
                let care = match &row.last_player_care {
                    alife_world::PresentationEvidence::Observed { value, .. } => {
                        value.display_kind().map(|k| (value.applied_tick.raw(), k))
                    }
                    _ => None,
                };
                visual.feedback.observe(ing, utt, care);
                visual.familiarity = match &row.familiarity {
                    alife_world::PresentationEvidence::Observed { value, .. } => Some(value.value),
                    _ => None,
                };
            } else {
                visual.feedback.cancel_active_care();
                visual.body_language.clear_observations();
                visual.familiarity = None;
            }
        } else if frame.is_none() {
            visual.gestation = 0.0;
            visual.feedback.cancel_active_care();
            visual.body_language.clear_observations();
            visual.familiarity = None;
        }
        let held = hand.as_ref().is_some_and(|h| h.held == Some(marker.stable_id));
        let led = hand.as_ref().is_some_and(|h| h.leading == Some(marker.stable_id));
        visual.body_language.carried_by_hand = held;
        visual.body_language.pet_stroke_active =
            !held && hand.as_ref().is_some_and(|h| h.is_stroking(marker.stable_id));
        let shake = coat.as_deref_mut().is_some_and(fur::CoatWetness::take_wet_shake_trigger);
        visual.body_language.advance(dt, paused, shake, !held && marker.animation != CreatureAnimationState::Sleeping);
        visual.present(marker, &mut transform, step, dt, held);
        let yawn_eligible = !held
            && !led
            && !visual.carrying
            && visual.motion.gait.is_none()
            && visual.feedback.ingestion_remaining <= 0.0
            && visual.feedback.speech_remaining <= 0.0
            && visual.body_language.recoil_remaining <= 0.0
            && visual.body_language.wet_shake_remaining <= 0.0
            && matches!(marker.animation, CreatureAnimationState::Idle | CreatureAnimationState::Resting)
            && !matches!(
                marker.expression,
                CreatureExpressionState::Afraid | CreatureExpressionState::Pained | CreatureExpressionState::Curious
            );
        visual.body_language.advance_yawn(dt, paused, yawn_eligible);
    }
}

#[cfg(test)]
#[test]
fn gestation_heading_and_body_language_behave_as_authored() {
    use alife_core::Tick;
    use CreatureAnimationState::{Idle, Moving};
    let d = alife_world::GESTATION_TICKS;
    let due = Some(Tick::new(d + 10));
    assert_eq!(gestation_progress(due, Tick::new(10 + d / 2)), 0.5);
    for yaw in [0.0, 0.7, -1.2, std::f32::consts::PI] {
        let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        assert!((body_rotation(yaw) * Vec3::Z).abs_diff_eq(dir, 1e-6));
    }
    assert_eq!(fatigue_intensity_from_drives(0.20, 0.20, 0.0, 0.0), 0.0);
    assert!(fatigue_intensity_from_drives(0.85, 0.20, 0.0, 0.0) > 0.8);
    assert_eq!(fatigue_intensity_from_drives(0.95, 0.95, 0.70, 0.0), 0.0);
    let mut b = BodyLanguage { fatigue_intensity: 0.85, ..default() };
    assert!(b.model_pose(Idle, false, 0.0).0.y < 0.0);
    assert_eq!(b.model_pose(Moving, true, 0.25).0.y, 0.0);
    b.advance_yawn(0.05, false, true);
    assert!(b.yawn_remaining > 0.0);
}
