//! Approved Blender character, projected onto existing organism identities.
use super::*;
use bevy::{
    camera::primitives::Aabb,
    gltf::Gltf,
    prelude::*,
    world_serialization::{WorldInstance, WorldInstanceReady},
};

mod details;
#[cfg(feature = "production-voxel-frontend")]
pub(super) mod ferracotta;
mod fur;
mod motion;
mod pregnancy;
mod shells;
mod spring_fur;

pub(super) fn install_fur(app: &mut App) {
    #[cfg(feature = "production-voxel-frontend")]
    ferracotta::install(app);
    fur::install(app);
    spring_fur::install(app);
    pregnancy::install(app);
    app.add_systems(PostUpdate, relax_eyelids.after(bevy::app::AnimationSystems));
    app.init_resource::<SharedHearthlingAssets>();
    let world = app.world_mut();
    let roughness = world.resource_mut::<Assets<Image>>().add(details::roughness_map());
    world.resource_mut::<SharedHearthlingAssets>().details.roughness = Some(roughness);
}

const PATH: &str = "creatures/hearthling/hearthling.glb";
const LOD_PATHS: [&str; 4] = [
    PATH,
    "creatures/hearthling/hearthling_lod1.glb",
    "creatures/hearthling/hearthling_lod2.glb",
    "creatures/hearthling/hearthling_elder.glb",
];
const SKINNED_BOUND_HALF_EXTENT: f32 = 3.0;
pub(super) const LOCAL_BOUNDS: CreatureVisualBounds =
    CreatureVisualBounds::new([-0.45, 0.0, -0.35], [0.45, 1.05, 0.45]);
const CLIP_NAMES: [&str; 18] = [
    "Easy breathing",
    "Walk",
    "Sleep curled",
    "Joy",
    "Fear",
    "Sadness",
    "Fatigue",
    "Eat and chew",
    "Drink",
    "Disgust",
    "Wave right",
    "Celebrate",
    "Swim freestyle",
    "Affection",
    "Curiosity",
    "Run",
    "Carry walk",
    "Pick up with both paws",
];
const INGESTION_FEEDBACK_SECONDS: f32 = 0.60;
const SPEECH_FEEDBACK_SECONDS: f32 = 0.45;
const CARE_FEEDBACK_SECONDS: f32 = 0.60;
const CARE_NOD_HEAD: f32 = 0.15;
const CARE_FLINCH_HEAD: f32 = -0.10;
const CARE_FLINCH_EAR: f32 = -0.15;
const FAMILIARITY_HEAD_MAX: f32 = 0.08;
const FAMILIARITY_EAR_MAX: f32 = 0.08;
const HUNGRY_EAR_ANGLE: f32 = 0.15;
const HUNGRY_EAR_BLEND_SECONDS: f32 = 0.25;
const RECOIL_HOP_SECONDS: f32 = 0.38;
const WET_SHAKE_SECONDS: f32 = 0.70;
const YAWN_SECONDS: f32 = 1.80;
const YAWN_COOLDOWN_SECONDS: f32 = 10.5;
const YAWN_RESET_MIN_COOLDOWN_SECONDS: f32 = 2.5;
#[cfg(test)]
const COAT_MATERIAL_NAMES: [&str; 2] = ["Norn Panda | Furred skin", "Norn Panda | Masked fur"];

#[derive(serde::Deserialize)]
struct StageProfile {
    scale: f32,
    head: [f32; 3],
    ears: [f32; 3],
    ear_roll_deg: f32,
    spine: Option<[f32; 3]>,
}
#[derive(serde::Deserialize)]
struct StageArt {
    lod_switch_distance_m: [f32; 2],
    stages: BTreeMap<String, StageProfile>,
}

fn stage_art() -> &'static StageArt {
    static ART: std::sync::OnceLock<StageArt> = std::sync::OnceLock::new();
    ART.get_or_init(|| {
        serde_json::from_str(include_str!("../../assets/creatures/hearthling/life-stages.json"))
            .expect("bundled Hearthling stages")
    })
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
        if anim == CreatureAnimationState::Sleeping {
            0.0
        } else {
            self.fatigue_intensity
        }
    }
    #[cfg(feature = "production-voxel-frontend")]
    fn yawn_arc_for(&self, anim: CreatureAnimationState) -> f32 {
        if anim == CreatureAnimationState::Sleeping {
            0.0
        } else {
            self.yawn_arc()
        }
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
                // Keep feet grounded in motion: lean slightly forward without sinking vertically.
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
    fn bone_rotation(&self, sampled: Quat, part: ExpressionBone, anim: CreatureAnimationState) -> Quat {
        if anim == CreatureAnimationState::Sleeping {
            return sampled;
        }
        let mut out = sampled;
        if self.carried_by_hand {
            match part {
                ExpressionBone::Head => {
                    out *= Quat::from_rotation_z((self.clock * 1.9).sin() * 0.16) * Quat::from_rotation_x(-0.08)
                }
                ExpressionBone::Ear(s) => out *= Quat::from_rotation_z(s * 0.14),
                ExpressionBone::Lid(_) => {}
            }
            return out;
        }
        if self.wet_shake_remaining > 0.0 {
            let whip = (self.clock * 69.0 + 0.9).sin()
                * (std::f32::consts::PI * (1.0 - (self.wet_shake_remaining / WET_SHAKE_SECONDS).clamp(0.0, 1.0))).sin();
            match part {
                ExpressionBone::Head => out *= Quat::from_rotation_y(whip * 0.34),
                ExpressionBone::Ear(s) => out *= Quat::from_rotation_z(s * whip * 0.42),
                _ => {}
            }
        }
        if self.pet_stroke_active {
            match part {
                ExpressionBone::Head => {
                    out *= Quat::from_rotation_x(0.11) * Quat::from_rotation_y((self.clock * 5.2).sin() * 0.05)
                }
                ExpressionBone::Ear(s) => {
                    out *= Quat::from_rotation_z(s * 0.10 + (self.clock * 18.0 + s * 1.2).sin() * 0.19)
                        * Quat::from_rotation_x(0.12)
                }
                _ => {}
            }
        }
        if self.cold_intensity > 0.05 {
            match part {
                ExpressionBone::Head => {
                    out *= Quat::from_rotation_x(0.12 * self.cold_intensity)
                        * Quat::from_rotation_y((self.clock * 94.0).sin() * 0.025 * self.cold_intensity)
                }
                ExpressionBone::Ear(_) => out *= Quat::from_rotation_x(-0.18 * self.cold_intensity),
                _ => {}
            }
        }
        if self.heat_intensity > 0.05 {
            match part {
                ExpressionBone::Head => {
                    out *= Quat::from_rotation_x(
                        0.08 * self.heat_intensity + (self.clock * 15.0).sin() * 0.065 * self.heat_intensity,
                    )
                }
                ExpressionBone::Ear(s) => out *= Quat::from_rotation_z(s * 0.24 * self.heat_intensity),
                _ => {}
            }
        }
        if self.fatigue_intensity > 0.05 {
            let yawn = self.yawn_arc();
            match part {
                ExpressionBone::Head => {
                    out *= Quat::from_rotation_x(0.11 * self.fatigue_intensity * (1.0 - yawn) - 0.20 * yawn);
                }
                ExpressionBone::Ear(s) => {
                    out *= Quat::from_rotation_z(s * 0.16 * self.fatigue_intensity * (1.0 - 0.7 * yawn))
                        * Quat::from_rotation_x(-0.10 * self.fatigue_intensity * (1.0 - yawn) + 0.12 * yawn);
                }
                _ => {}
            }
        }
        if self.recoil_remaining > 0.0 {
            let arc =
                (std::f32::consts::PI * (1.0 - (self.recoil_remaining / RECOIL_HOP_SECONDS).clamp(0.0, 1.0))).sin();
            match part {
                ExpressionBone::Head => out *= Quat::from_rotation_x(-0.18 * arc),
                ExpressionBone::Ear(_) => out *= Quat::from_rotation_x(-0.28 * arc),
                _ => {}
            }
        }
        out
    }
}

#[derive(Default)]
struct HungryEars {
    blend: f32,
}
impl HungryEars {
    fn eligible(e: CreatureExpressionState, a: CreatureAnimationState, held: bool, moved: bool) -> bool {
        a == CreatureAnimationState::Idle
            && matches!(e, CreatureExpressionState::Hungry | CreatureExpressionState::Neutral)
            && !held
            && !moved
    }
    fn advance(&mut self, secs: f32, paused: bool, hungry_idle: bool) {
        if paused || !secs.is_finite() || secs <= 0.0 {
            return;
        }
        let s = secs.min(0.1) / HUNGRY_EAR_BLEND_SECONDS;
        self.blend = if hungry_idle { (self.blend + s).min(1.0) } else { (self.blend - s).max(0.0) };
    }
    fn rotation(&self, sampled: Quat, part: ExpressionBone, eligible: bool) -> Quat {
        if eligible && matches!(part, ExpressionBone::Ear(_)) {
            sampled * Quat::from_rotation_x(HUNGRY_EAR_ANGLE * self.blend)
        } else {
            sampled
        }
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

#[derive(Resource, Default)]
struct SharedHearthlingAssets {
    graphs: BTreeMap<bevy::asset::AssetId<Gltf>, (Handle<AnimationGraph>, Vec<AnimationNodeIndex>)>,
    details: details::DetailAssets,
}

fn gene(v: u8) -> f32 {
    f32::from(v.min(15)) / 15.0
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
    hungry_ears: HungryEars,
    hungry_ears_eligible: bool,
    stage: &'static str,
    gestation: f32,
    clip_phase: Option<(usize, f32)>,
}

impl HearthlingVisual {
    fn stage_scale(&self) -> f32 {
        stage_art().stages[self.stage].scale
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
            hungry_ears: default(),
            hungry_ears_eligible: false,
            stage: "Adult",
            gestation: 0.0,
            clip_phase: None,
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

#[derive(Component)]
pub(super) struct HearthlingPlayer {
    root: Entity,
    clips: Vec<AnimationNodeIndex>,
    state: usize,
}
#[derive(Component)]
pub(super) struct HearthlingModel {
    gltf: Handle<Gltf>,
    model: usize,
    elder: bool,
    stage: &'static str,
}
impl HearthlingModel {
    pub(super) fn lod(&self) -> usize {
        if self.model == 3 {
            0
        } else {
            self.model
        }
    }
}

pub(super) fn spawn(world: &mut World, root: Entity, appearance: CreatureAppearanceGenome) {
    #[cfg(feature = "production-voxel-frontend")]
    if ferracotta::attach(world, root, appearance) {
        return;
    }
    world.init_resource::<SharedHearthlingAssets>();
    let Some(server) = world.get_resource::<AssetServer>() else { return };
    let gltf: Handle<Gltf> = server.load(PATH);
    let yawn_seed = world
        .get::<Fvr04ProductionCreatureVisualMarker>(root)
        .map_or(u64::from(appearance.palette_family), |m| m.organism_id.raw());
    world
        .entity_mut(root)
        .insert((HearthlingVisual::with_yawn_seed(appearance, yawn_seed), fur::CoatWetness::new(appearance)));
    world
        .spawn((
            Name::new("Approved Hearthling skinned scene"),
            HearthlingModel { gltf, model: 0, elder: false, stage: "Adult" },
            spring_fur::NornFur::default(),
            Transform::default(),
            ChildOf(root),
        ))
        .observe(ready);
}

fn projected_distance(span: f32, viewport_height: f32, size: f32) -> f32 {
    span * (1080. / viewport_height) / (0.60 * size)
}
fn model_lod(distance: f32, current: usize, [mid, far]: [f32; 2]) -> usize {
    let (near_cut, far_cut) =
        (mid + if current == 0 { 1.5 } else { -1.5 }, far + if current == 2 { -1.5 } else { 1.5 });
    if distance >= far_cut {
        2
    } else if distance >= near_cut {
        1
    } else {
        0
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent system parameters and query filters."
)]
pub(super) fn update_models(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    spawner: Option<Res<bevy::world_serialization::WorldInstanceSpawner>>,
    mut handles: Local<Option<[Handle<Gltf>; 4]>>,
    mut warmup: Local<Option<(Entity, u8)>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    scenes: Option<Res<Assets<WorldAsset>>>,
    mut pbr: GltfMaterials,
    materials: Option<Res<Assets<StandardMaterial>>>,
    cameras: Query<(&Transform, &Projection, &Camera), (With<Fvr03ProductionVoxelCamera>, Without<HearthlingModel>)>,
    roots: Query<(&Transform, &HearthlingVisual, &Fvr04ProductionCreatureVisualMarker), Without<HearthlingModel>>,
    mut models: Query<(
        Entity,
        &ChildOf,
        Option<&WorldInstance>,
        &mut HearthlingModel,
        Option<&mut WorldAssetRoot>,
        &mut Transform,
    )>,
) {
    let (Some(server), Some(camera), Some(gltfs), Some(scenes), Some(materials)) =
        (server, cameras.iter().next(), gltfs, scenes, materials)
    else {
        return;
    };
    #[cfg(feature = "production-voxel-frontend")]
    if models.is_empty() {
        return;
    }
    let handles = handles.get_or_insert_with(|| LOD_PATHS.map(|p| server.load(p)));
    let ready = handles.each_ref().map(|h| {
        let g = gltfs.get(h)?;
        let s = g.scenes.first()?;
        (scenes.contains(s) && g.materials.iter().all(|m| materials.contains(pbr.standard(m)))).then_some(s)
    });
    let viewport_height = camera.2.physical_viewport_size().map_or(1080, |s| s.y);
    if viewport_height == 0 {
        return;
    }
    let (eye, forward) = (camera.0.translation, camera.0.forward());
    let (slope, fixed) = match camera.1 {
        Projection::Perspective(p) => (2. * (0.5 * p.fov).tan(), None),
        Projection::Orthographic(p) => {
            let h = match p.scaling_mode {
                bevy::camera::ScalingMode::FixedVertical { viewport_height } => viewport_height * p.scale,
                _ => p.area.height(),
            };
            if h <= 0. {
                return;
            }
            (0., Some(h))
        }
        Projection::Custom(_) => (0.60, None),
    };
    let art = stage_art();
    if warmup.is_none() {
        *warmup = models
            .iter()
            .filter_map(|(e, parent, ..)| {
                let off = roots.get(parent.parent()).ok()?.0.translation - eye;
                let depth = off.dot(*forward);
                (depth > 0.).then(|| (e, (off - *forward * depth).length_squared()))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(e, _)| (e, 120));
    }
    for (entity, parent, instance, mut model, scene, mut pose) in &mut models {
        let Ok((root, visual, marker)) = roots.get(parent.parent()) else { continue };
        let (stage, elder) = (visual.stage, visual.stage == "Elder");
        let size = art.stages[stage].scale;
        let span = fixed.unwrap_or_else(|| {
            let o = root.translation - eye;
            let d = o.dot(*forward).max(0.);
            slope * d.max(o.length() - 0.2 * d)
        });
        let mut target_lod =
            model_lod(projected_distance(span, viewport_height as f32, size), model.lod(), art.lod_switch_distance_m);
        if let Some((chosen, rem)) = warmup.as_mut() {
            if entity == *chosen && *rem > 0 && ready[if elder { 3 } else { 0 }].is_some() {
                target_lod = 0;
                if model.lod() == 0 && instance.is_some() {
                    *rem -= 1;
                }
            }
        }
        let target = if target_lod == 0 && elder { 3 } else { target_lod };
        let (off, rot) = visual.body_language.model_pose(
            marker.animation,
            visual.motion.gait.is_some(),
            visual.motion.stride_phase(),
        );
        pose.set_if_neq(Transform { translation: off, rotation: rot, scale: Vec3::splat(size) });
        if scene.is_none() || (model.model, model.elder) != (target, elder) {
            let Some(next) = ready[target] else { continue };
            if let Some(mut scene) = scene {
                if !spawner.as_ref().zip(instance).is_some_and(|(s, id)| s.instance_is_ready(**id)) {
                    continue;
                }
                scene.0 = next.clone();
            } else {
                commands.entity(entity).insert(WorldAssetRoot(next.clone()));
            }
            model.gltf = handles[target].clone();
            model.model = target;
            model.elder = elder;
            model.stage = stage;
        } else if model.stage != stage {
            model.stage = stage;
        }
    }
}

#[derive(Component)]
pub(super) struct InheritedBoneScale {
    inherited: Vec3,
    stage_bone: StageBone,
    root: Entity,
}
#[derive(Clone, Copy)]
enum StageBone {
    Head,
    Ear,
    Spine,
    Mantle,
    Other,
}
#[derive(Component)]
pub(super) struct HearthlingPoseBone {
    root: Entity,
    part: ExpressionBone,
    bind_rotation: Quat,
}
impl HearthlingPoseBone {
    pub(super) fn capture_root(&self) -> Entity {
        self.root
    }
    pub(super) fn capture_bind_rotation(&self) -> [f32; 4] {
        self.bind_rotation.to_array()
    }
}
#[derive(Clone, Copy)]
enum ExpressionBone {
    Head,
    Ear(f32),
    #[allow(dead_code)]
    Lid(f32),
}

fn expression_rotation(
    sampled: Quat,
    bind: Quat,
    part: ExpressionBone,
    expr: CreatureExpressionState,
    anim: CreatureAnimationState,
) -> Quat {
    if anim == CreatureAnimationState::Sleeping {
        return sampled;
    }
    match (part, expr) {
        (ExpressionBone::Lid(closed), CreatureExpressionState::Tired) => {
            let rel = bind.inverse() * sampled;
            let min = closed * 0.28;
            if 2.0 * rel.x.atan2(rel.w) * closed.signum() >= min.abs() {
                sampled
            } else {
                bind * Quat::from_rotation_x(min)
            }
        }
        (ExpressionBone::Head, CreatureExpressionState::Tired) => sampled * Quat::from_rotation_x(0.10),
        (ExpressionBone::Head, CreatureExpressionState::Pained) => sampled * Quat::from_rotation_x(0.18),
        (ExpressionBone::Head, CreatureExpressionState::Afraid) => sampled * Quat::from_rotation_x(-0.10),
        (ExpressionBone::Ear(_), CreatureExpressionState::Afraid) => sampled * Quat::from_rotation_x(-0.35),
        (ExpressionBone::Ear(s), CreatureExpressionState::Pained) => sampled * Quat::from_rotation_z(s * 0.22),
        _ => sampled,
    }
}

fn outcome_rotation(
    sampled: Quat,
    part: ExpressionBone,
    fb: &OutcomeFeedback,
    fam: Option<f32>,
    anim: CreatureAnimationState,
) -> Quat {
    if anim == CreatureAnimationState::Sleeping {
        return sampled;
    }
    let pulse = |r: f32, d: f32| if r <= 0.0 || r >= d { 0.0 } else { (std::f32::consts::PI * r / d).sin() };
    let (ate, spoke, care) = (
        pulse(fb.ingestion_remaining, INGESTION_FEEDBACK_SECONDS),
        pulse(fb.speech_remaining, SPEECH_FEEDBACK_SECONDS),
        pulse(fb.care_remaining, CARE_FEEDBACK_SECONDS),
    );
    let (rh, re) = fam.map_or((0.0, 0.0), |v| (v * FAMILIARITY_HEAD_MAX, v * FAMILIARITY_EAR_MAX));
    if ate == 0.0 && spoke == 0.0 && care == 0.0 && rh == 0.0 && re == 0.0 {
        return sampled;
    }
    let (ch, ce) = match fb.last_care_kind {
        Some(k) if k.is_negative() => (CARE_FLINCH_HEAD, CARE_FLINCH_EAR),
        _ => (CARE_NOD_HEAD, 0.0),
    };
    match part {
        ExpressionBone::Head => sampled * Quat::from_rotation_x(0.20 * ate - 0.08 * spoke + ch * care + rh),
        ExpressionBone::Ear(_) => sampled * Quat::from_rotation_x(0.10 * spoke + ce * care + re),
        ExpressionBone::Lid(_) => sampled,
    }
}

pub(super) fn body_rotation(world_yaw: f32) -> Quat {
    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - world_yaw)
}
fn head_rotation(sampled: Quat, bind: Quat, yaw: f32) -> Quat {
    let pose = bind.inverse() * sampled;
    let f = pose * Vec3::Y;
    bind * Quat::from_rotation_z(yaw - (-f.x).atan2(f.y)) * pose
}

#[derive(Component)]
struct HearthlingEyelids(Entity);

fn resting_lid_weight(s: f32, a: CreatureAnimationState, e: CreatureExpressionState) -> f32 {
    use CreatureAnimationState::{Idle, Moving, Resting};
    match (a, e) {
        (Idle | Moving | Resting, CreatureExpressionState::Tired) => s.max(0.20),
        (Idle | Moving | Resting, CreatureExpressionState::Neutral) => s.max(0.11),
        _ => s,
    }
}

fn drowsy_lid_weight(
    s: f32,
    a: CreatureAnimationState,
    e: CreatureExpressionState,
    fatigue: f32,
    yawn_arc: f32,
) -> f32 {
    use CreatureAnimationState::{Idle, Moving, Resting};
    let base = resting_lid_weight(s, a, e);
    if !matches!(a, Idle | Moving | Resting)
        || matches!(
            e,
            CreatureExpressionState::Afraid | CreatureExpressionState::Pained | CreatureExpressionState::Curious
        )
    {
        return base;
    }
    let fatigue_lid = if fatigue > 0.05 { 0.11 + 0.27 * fatigue.clamp(0.0, 1.0) } else { 0.0 };
    let yawn_lid = if yawn_arc > 0.0 { 0.20 + 0.42 * yawn_arc.clamp(0.0, 1.0) } else { 0.0 };
    base.max(fatigue_lid).max(yawn_lid)
}

fn relax_eyelids(
    roots: Query<(&Fvr04ProductionCreatureVisualMarker, Option<&HearthlingVisual>)>,
    mut lids: Query<(&HearthlingEyelids, &mut bevy::mesh::morph::MorphWeights)>,
) {
    for (lids, mut weights) in &mut lids {
        if let Ok((m, visual)) = roots.get(lids.0) {
            let (fatigue, yawn_arc) =
                visual.map_or((0.0, 0.0), |v| (v.body_language.fatigue_intensity, v.body_language.yawn_arc()));
            for w in weights.weights_mut() {
                *w = drowsy_lid_weight(*w, m.animation, m.expression, fatigue, yawn_arc);
            }
        }
    }
}

pub(super) fn apply_head_direction(
    roots: Query<(&Fvr04ProductionCreatureVisualMarker, &HearthlingVisual)>,
    mut bones: Query<(&mut Transform, &HearthlingPoseBone)>,
) {
    for (mut tf, bone) in &mut bones {
        let Ok((m, v)) = roots.get(bone.root) else { continue };
        let sampled = match bone.part {
            ExpressionBone::Head => head_rotation(tf.rotation, bone.bind_rotation, v.motion.head_yaw()),
            ExpressionBone::Ear(s) => {
                let spread = (gene(v.appearance.ear_muzzle_trait) - 0.5) * 0.38 - dimorphism(v.appearance) * 0.044;
                tf.rotation
                    * Quat::from_rotation_z(s * (stage_art().stages[v.stage].ear_roll_deg.to_radians() + spread))
            }
            _ => tf.rotation,
        };
        let r = expression_rotation(sampled, bone.bind_rotation, bone.part, m.expression, m.animation);
        let r = v.hungry_ears.rotation(r, bone.part, v.hungry_ears_eligible);
        let r = outcome_rotation(r, bone.part, &v.feedback, v.familiarity, m.animation);
        tf.rotation = v.body_language.bone_rotation(r, bone.part, m.animation);
    }
}

fn forelock(a: CreatureAppearanceGenome, side: f32) -> (Vec3, Quat) {
    let sweep = if a.part_sources.head.0 & 1 == 0 { 1.0 } else { -1.0 };
    let (w, d, h, roll, pitch) = match a.accessory_trait >> 2 {
        0 => (0.78, 0.92, 0.46, 0.05 * sweep, 0.06),
        1 if side == sweep => (1.11, 1.15, 0.90, -0.34 * sweep, 0.24),
        1 => (0.76, 1.02, 0.60, -0.23 * sweep, 0.12),
        2 => (0.83, 1.02, 1.04, -0.16 * side, -0.18),
        _ if side == sweep => (0.88, 1.08, 1.29, 0.34 * sweep, -0.15),
        _ => (0.83, 0.94, 0.81, 0.22 * sweep, -0.12),
    };
    (
        Vec3::new(w, d, h + f32::from(a.accessory_trait & 3) * 0.055),
        Quat::from_rotation_y(roll) * Quat::from_rotation_x(pitch),
    )
}

fn neck_fur(male: bool, stage: &str) -> Vec3 {
    if male && stage == "Adult" {
        Vec3::new(1.14, 1.09, 1.09)
    } else {
        Vec3::new(0.73, 0.69, 0.38)
    }
}

pub(super) fn apply_inherited_proportions(
    mut bones: Query<(&mut Transform, &InheritedBoneScale)>,
    roots: Query<&HearthlingVisual>,
) {
    for (mut tf, scale) in &mut bones {
        if matches!(scale.stage_bone, StageBone::Mantle) {
            if let Ok(v) = roots.get(scale.root) {
                let target = neck_fur(v.appearance.sex() == alife_world::AppearanceSex::Male, v.stage);
                if tf.scale != target {
                    tf.scale = target;
                }
            }
            continue;
        }
        let stage = roots.get(scale.root).ok().map_or(Vec3::ONE, |v| {
            let p = &stage_art().stages[v.stage];
            Vec3::from_array(match scale.stage_bone {
                StageBone::Head => p.head,
                StageBone::Ear => p.ears,
                StageBone::Spine => p.spine.unwrap_or([1.; 3]),
                _ => [1.; 3],
            })
        });
        tf.scale *= scale.inherited * stage;
    }
}

pub(super) fn scale(a: CreatureAppearanceGenome) -> Vec3 {
    let (m, s) =
        (f32::from(a.body_mass_trait) / f32::from(alife_world::CREATURE_APPEARANCE_GENE_BUCKETS - 1), dimorphism(a));
    Vec3::new(1.15 + m * 0.22 + s * 0.041, 1.22 + m * 0.16 + s * 0.018, 1.16 + m * 0.19 + s * 0.026)
}

pub(super) fn hand_scale(a: CreatureAppearanceGenome) -> Vec3 {
    match a.part_sources.arms.0 {
        3 | 5 | 11 => Vec3::new(0.95, 0.94, 0.98),
        0 | 7 | 9 | 10 => Vec3::new(1.07, 1.02, 1.06),
        _ => Vec3::ONE,
    }
}

#[allow(clippy::too_many_arguments)]
fn ready(
    event: On<WorldInstanceReady>,
    mut commands: Commands,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    roots: Query<(&HearthlingVisual, &Fvr04ProductionCreatureVisualMarker, &fur::CoatWetness)>,
    models: Query<(&HearthlingModel, &WorldInstance)>,
    (gltfs, mut pbr): (Res<Assets<Gltf>>, GltfMaterials),
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut shared: ResMut<SharedHearthlingAssets>,
    mut players: Query<&mut AnimationPlayer>,
    mesh_materials: Query<(&MeshMaterial3d<StandardMaterial>, &Mesh3d)>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut coats: Option<ResMut<fur::CoatAssets>>,
    mut coat_material_assets: Option<ResMut<Assets<fur::Coat>>>,
) {
    let Ok(parent) = parents.get(event.entity) else { return };
    let root = parent.parent();
    let (Ok((visual, marker, damp)), Ok((model, instance))) = (roots.get(root), models.get(event.entity)) else {
        return;
    };
    if **instance != event.instance_id {
        return;
    }
    let Some(gltf) = gltfs.get(&model.gltf) else { return };
    let (graph, clips) = shared
        .graphs
        .entry(model.gltf.id())
        .or_insert_with(|| {
            let (g, c) = AnimationGraph::from_clips(CLIP_NAMES.map(|n| gltf.named_animations[n].clone()));
            (graphs.add(g), c)
        })
        .clone();
    let default_clip = if marker.animation == CreatureAnimationState::Sleeping { 2 } else { 0 };
    let (state, seek) =
        visual.clip_phase.filter(|(i, _)| *i < clips.len()).unwrap_or((default_clip, marker.phase % 3.0));
    let hero = model.lod() == 0;
    let mut mesh_for = |name| {
        let h = pbr.standard(gltf.named_materials.get(name).filter(|_| hero)?);
        children.iter_descendants(event.entity).find_map(|e| {
            let (m, mesh) = mesh_materials.get(e).ok()?;
            (&m.0 == h).then(|| mesh.0.clone())
        })
    };
    let face = shells::FaceMeshes { nose: mesh_for(details::NOSE), corneas: mesh_for(details::CORNEA) };
    let a = visual.appearance;
    let (hands, ear, tail, mass, sex, tuft) = (
        hand_scale(a) * Vec3::new(1.02, 1.06, 1.08),
        gene(a.ear_muzzle_trait),
        gene(a.tail_trait),
        gene(a.body_mass_trait),
        dimorphism(a),
        gene(a.accessory_trait),
    );
    let (mut mesh_count, mut fur_count) = (0, 0);
    for entity in children.iter_descendants(event.entity) {
        if let Ok(name) = names.get(entity) {
            let n = name.as_str();
            if let Some(arm) = pregnancy::Shoulder::named(root, n) {
                commands.entity(entity).insert(arm);
            }
            if matches!(n, "Locks.L" | "Locks.R") {
                if let Ok(bind) = transforms.get(entity) {
                    let (scale, rotation) = forelock(a, if n == "Locks.L" { 1. } else { -1. });
                    commands.entity(entity).insert(Transform { scale, rotation, ..*bind });
                }
                continue;
            }
            if n == "Norn Panda | Eyelids" {
                commands.entity(entity).insert(HearthlingEyelids(root));
            }
            let part = match n {
                "Head" => Some(ExpressionBone::Head),
                "Ear.L" => Some(ExpressionBone::Ear(1.0)),
                "Ear.R" => Some(ExpressionBone::Ear(-1.0)),
                _ => None,
            };
            if let (Some(part), Ok(t)) = (part, transforms.get(entity)) {
                commands.entity(entity).insert(HearthlingPoseBone { root, part, bind_rotation: t.rotation });
            }
            let bone_scale = match n {
                "Ear.L" | "Ear.R" => {
                    Some((Vec3::new(0.85 + 0.25 * tuft, 0.90 + 0.17 * ear, 0.80 + 0.43 * ear), StageBone::Ear))
                }
                "Head" => Some((
                    Vec3::new(0.962 + 0.09 * mass - 0.009 * sex, 1.036 - 0.034 * ear, 0.903 + 0.04 * ear),
                    StageBone::Head,
                )),
                "Tail.01" => {
                    Some((Vec3::new(0.86 + 0.30 * tail, 0.86 + 0.30 * tail, 0.86 + 0.32 * tail), StageBone::Other))
                }
                "Mantle" => Some((Vec3::ONE, StageBone::Mantle)),
                "Spine" => Some((Vec3::new(0.936 + 0.054 * mass + 0.039 * sex, 0.966, 1.094), StageBone::Spine)),
                "Palm.L" | "Palm.R" if hands != Vec3::ONE => Some((hands, StageBone::Other)),
                _ => None,
            };
            if let Some((inherited, stage_bone)) = bone_scale {
                commands.entity(entity).insert(InheritedBoneScale { inherited, root, stage_bone });
            }
        }
        if let Ok(mut player) = players.get_mut(entity) {
            player.play(clips[state]).repeat().set_seek_time(seek).set_speed(0.0);
            commands
                .entity(entity)
                .insert((AnimationGraphHandle(graph.clone()), HearthlingPlayer { root, clips: clips.clone(), state }));
        }
        if let Ok((handle, _)) = mesh_materials.get(entity) {
            mesh_count += 1;
            commands.entity(entity).insert(Aabb::from_min_max(
                Vec3::splat(-SKINNED_BOUND_HALF_EXTENT),
                Vec3::splat(SKINNED_BOUND_HALF_EXTENT),
            ));
            let elder_var =
                (visual.stage == "Elder" && !hero && gltf.materials.len() >= 2 && gltf.materials.len() % 2 == 0)
                    .then(|| {
                        let half = gltf.materials.len() / 2;
                        gltf.materials[..half]
                            .iter()
                            .position(|s| pbr.standard(s) == &handle.0)
                            .map(|i| pbr.standard(&gltf.materials[i + half]).clone())
                    })
                    .flatten();
            let name =
                gltf.named_materials.iter().find_map(|(n, m)| (pbr.standard(m) == &handle.0).then_some(n.as_ref()));
            if name.is_some_and(pregnancy::accepts) {
                commands.entity(entity).insert(pregnancy::Body::new(root));
            }
            let mut base = elder_var.unwrap_or_else(|| handle.0.clone());
            if let Some(detail) = name.and_then(details::Detail::named) {
                details::apply_detail_entity_flags(&mut commands, entity, detail);
                if let (details::Detail::Whiskers, Some(coats)) = (detail, coats.as_deref()) {
                    commands
                        .entity(entity)
                        .remove::<MeshMaterial3d<StandardMaterial>>()
                        .insert(MeshMaterial3d(coats.whiskers.clone()));
                    continue;
                }
                if let Some(vis) = detail.visibility() {
                    commands.entity(entity).insert(vis);
                    continue;
                }
                base = shared.details.material(detail, &base, &mut materials);
            }
            let cornea = name == Some(details::CORNEA);
            let role = name.and_then(fur::role).or(cornea.then_some(false));
            if let (Some(hairs), Some(coats), Some(ext)) =
                (role, coats.as_deref_mut(), coat_material_assets.as_deref_mut())
            {
                if let Some(mat) = coats.coat(&base, hero, hairs, cornea, &materials, ext) {
                    fur_count += usize::from(!cornea);
                    commands
                        .entity(entity)
                        .remove::<MeshMaterial3d<StandardMaterial>>()
                        .insert((MeshMaterial3d(mat), damp.tag()));
                    if hairs {
                        fur::guard_hair_lighting(&mut commands, entity);
                    } else if name.is_some_and(|n| shells::accepts_primitive(model.lod(), n)) {
                        commands.entity(entity).insert(shells::Source::new(root, base, face.clone()));
                    }
                    continue;
                }
            }
            if base != handle.0 {
                commands.entity(entity).insert(MeshMaterial3d(base));
            }
        }
    }
    commands.queue(move |world: &mut World| {
        if let Some(mut r) = world.get_resource_mut::<Fvr04ProductionCreatureSceneResource>() {
            r.creature_part_entity_count += mesh_count;
            r.mesh_pool_count = mesh_count;
            r.creature_shared_mesh_handle_count = mesh_count;
        }
    });
    info!(
        "Hearthling ready: stable {}, stage {}, LOD {}, palette {}, state {}, fur primitives {}",
        marker.stable_id.raw(),
        model.stage,
        model.lod(),
        a.palette_family,
        state,
        fur_count
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn animate(
    mut clock: Local<motion_clock::MotionClock>,
    hand: Option<Res<god_hand::HandInteraction>>,
    time: Res<Time>,
    ux: Res<Fvr05ProductionUxStateResource>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut players: Query<(&mut AnimationPlayer, &mut HearthlingPlayer)>,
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
        visual.hungry_ears_eligible = HungryEars::eligible(
            marker.expression,
            marker.animation,
            held,
            visual.motion.gait.is_some() || visual.carrying,
        );
        let hungry_idle = visual.hungry_ears_eligible && marker.expression == CreatureExpressionState::Hungry;
        visual.hungry_ears.advance(dt, paused, hungry_idle);
    }

    for (mut player, mut model) in &mut players {
        let Ok((_, mut v, m, _)) = transforms.get_mut(model.root) else { continue };
        let next = if hand.as_ref().is_some_and(|h| h.held == Some(m.stable_id)) {
            0
        } else if paused && !step.reset {
            model.state
        } else if let Some(gait) = v.motion.gait {
            gait
        } else if m.animation == CreatureAnimationState::Sleeping {
            2
        } else if v.carrying {
            motion::HOLD
        } else if m.animation == CreatureAnimationState::Moving {
            0
        } else if v.feedback.ingestion_remaining > 0.0 {
            7
        } else if v.feedback.care_remaining > 0.0 {
            if v.feedback.last_care_kind.is_some_and(|k| k.is_negative()) {
                4
            } else {
                11
            }
        } else if v.feedback.speech_remaining > 0.0 {
            10
        } else {
            match m.expression {
                CreatureExpressionState::Afraid => 4,
                CreatureExpressionState::Pained => 5,
                CreatureExpressionState::Tired => 6,
                CreatureExpressionState::Hungry => 0,
                CreatureExpressionState::Curious => 14,
                CreatureExpressionState::Energized => 3,
                CreatureExpressionState::Neutral => {
                    if v.familiarity.is_some_and(|x| x > 0.45) {
                        13
                    } else {
                        0
                    }
                }
            }
        };
        let next = if next < model.clips.len() { next } else { 0 };
        v.hungry_ears_eligible &= next == 0;
        let seek = v.motion.play(&mut player, &mut model, next, dt, m.phase);
        v.clip_phase = Some((next, seek));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipping_clips_resample_hand_and_other_inherited_bone_scales() {
        let glb = include_bytes!("../../assets/creatures/hearthling/hearthling.glb");
        let n = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + n]).unwrap();
        for clip_name in CLIP_NAMES {
            let anim = gltf["animations"].as_array().unwrap().iter().find(|a| a["name"] == clip_name).unwrap();
            let scaled: BTreeSet<_> = anim["channels"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| c["target"]["path"] == "scale")
                .map(|c| gltf["nodes"][c["target"]["node"].as_u64().unwrap() as usize]["name"].as_str().unwrap())
                .collect();
            for bone in ["Head", "Ear.L", "Ear.R", "Tail.01", "Palm.L", "Palm.R"] {
                assert!(scaled.contains(bone), "{clip_name}: {bone}");
            }
        }
    }

    #[test]
    fn gestation_lod_mane_lids_heading_preflight_and_body_language_behave_as_authored() {
        use alife_core::Tick;
        use CreatureAnimationState::{Curious, Idle, Moving, Sleeping};
        use CreatureExpressionState::{Afraid, Neutral, Tired};
        let d = alife_world::GESTATION_TICKS;
        let due = Some(Tick::new(d + 10));
        assert_eq!(
            (
                gestation_progress(due, Tick::new(10)),
                gestation_progress(due, Tick::new(10 + d / 2)),
                gestation_progress(due, Tick::new(20 + d)),
                gestation_progress(None, Tick::new(20 + d))
            ),
            (0.0, 0.5, 1.0, 0.0)
        );
        let cuts = stage_art().lod_switch_distance_m;
        let lod = |span, height, size| model_lod(projected_distance(span, height, size), 1, cuts);
        assert_eq!(
            (
                lod(10., 1080., 1.),
                lod(10., 1080., 0.56),
                lod(5., 1080., 0.56),
                lod(20., 2160., 1.),
                lod(20., 1080., 1.),
                lod(40., 1080., 1.)
            ),
            (0, 1, 0, 0, 1, 2)
        );
        for (i, cut) in cuts.into_iter().enumerate() {
            assert_eq!((model_lod(cut + 1., i, cuts), model_lod(cut - 1., i + 1, cuts)), (i, i + 1));
        }
        for st in stage_art().stages.keys() {
            for m in [false, true] {
                let f = neck_fur(m, st);
                assert!(f.is_finite() && f.min_element() > 0. && (f.z >= 1.) == (m && st == "Adult"));
            }
        }
        let (rest, tired) = (resting_lid_weight(0., Idle, Neutral), resting_lid_weight(0., Idle, Tired));
        assert!(0. < rest && rest < tired && tired < 0.3 && resting_lid_weight(rest, Idle, Neutral) == rest);
        for s in [0., 0.06, 0.5, 1.] {
            assert_eq!(
                (
                    resting_lid_weight(s, Sleeping, Tired),
                    resting_lid_weight(s, Curious, Neutral),
                    resting_lid_weight(s, Idle, Afraid)
                ),
                (s, s, s)
            );
            if s >= tired {
                assert_eq!(resting_lid_weight(s, Idle, Tired), s);
            }
        }
        for yaw in [0.0, 0.7, -1.2, std::f32::consts::PI] {
            let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
            assert!((body_rotation(yaw) * Vec3::Z).abs_diff_eq(dir, 1e-6));
            let bind = Quat::from_rotation_x(0.05634);
            let chosen = head_rotation(bind * Quat::from_rotation_z(0.15), bind, yaw);
            assert!((body_rotation(0.0)
                * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
                * bind.inverse()
                * chosen
                * Vec3::Y)
                .abs_diff_eq(dir, 1e-6));
            let nr = Quat::from_rotation_x(0.35) * Quat::from_rotation_y(0.15);
            let once = head_rotation(bind * nr, bind, yaw);
            assert!(
                once.abs_diff_eq(bind * Quat::from_rotation_z(yaw) * nr, 1e-6)
                    && once.dot(head_rotation(once, bind, yaw)).abs() > 0.999999
            );
        }
        let mut world = World::new();
        let root = world.spawn(Transform::default()).id();
        spawn(&mut world, root, CreatureAppearanceGenome::default());
        assert!(world.get::<Transform>(root).is_some() && world.get::<HearthlingVisual>(root).is_none());

        let mut b = BodyLanguage::default();
        assert_eq!(b.model_pose(Idle, false, 0.0), (Vec3::ZERO, Quat::IDENTITY));
        b.cold_intensity = 0.85;
        b.advance(0.017, false, false, true);
        let (co, cr) = b.model_pose(Idle, false, 0.0);
        assert!(
            co.x.abs() > 0.0
                && cr != Quat::IDENTITY
                && b.bone_rotation(Quat::IDENTITY, ExpressionBone::Ear(1.0), Idle) != Quat::IDENTITY
        );
        b.cold_intensity = 0.0;
        b.heat_intensity = 0.9;
        b.advance(0.05, false, false, true);
        assert!(
            b.model_pose(Idle, false, 0.0).0.y < -0.02
                && b.bone_rotation(Quat::IDENTITY, ExpressionBone::Head, Idle) != Quat::IDENTITY
        );
        b.heat_intensity = 0.0;
        b.recoil_remaining = RECOIL_HOP_SECONDS * 0.5;
        b.limp_intensity = 0.8;
        assert!(b.model_pose(Moving, true, 0.25).0.y > 0.15);
        b.recoil_remaining = 0.0;
        let (lo, lr) = b.model_pose(Moving, true, 0.25);
        assert!(lo.y < 0.0 && lr != Quat::IDENTITY);
        b.limp_intensity = 0.0;
        b.advance(0.05, false, true, true);
        assert!(b.wet_shake_just_started && b.wet_shake_remaining > 0.0);
        let rem = b.wet_shake_remaining;
        b.advance(0.10, true, false, true);
        assert!(!b.wet_shake_just_started && b.wet_shake_remaining == rem);
        b.wet_shake_remaining = 0.0;
        b.pet_stroke_active = true;
        b.advance(0.05, false, false, true);
        assert_ne!(
            b.bone_rotation(Quat::IDENTITY, ExpressionBone::Ear(1.0), Idle),
            b.bone_rotation(Quat::IDENTITY, ExpressionBone::Ear(-1.0), Idle)
        );
        b.carried_by_hand = true;
        let (ho, hr) = b.model_pose(Idle, false, 0.0);
        assert!(ho.y > 0.0 && hr != Quat::IDENTITY);

        // Fatigue slouch, grounded fatigued walk, periodic idle yawn, and drowsy eyelids.
        assert_eq!(fatigue_intensity_from_drives(0.20, 0.20, 0.0, 0.0), 0.0);
        assert!(fatigue_intensity_from_drives(0.85, 0.20, 0.0, 0.0) > 0.8);
        assert!(fatigue_intensity_from_drives(0.20, 0.90, 0.0, 0.0) > 0.9);
        assert_eq!(
            fatigue_intensity_from_drives(0.95, 0.95, 0.70, 0.0),
            0.0,
            "acute pain must suppress sleepy posture"
        );
        assert_eq!(
            fatigue_intensity_from_drives(0.95, 0.95, 0.0, 0.70),
            0.0,
            "acute fear must suppress sleepy posture"
        );
        let mut tired_body = BodyLanguage { fatigue_intensity: 0.85, ..default() };
        let (idle_off, idle_rot) = tired_body.model_pose(Idle, false, 0.0);
        let (walk_off, walk_rot) = tired_body.model_pose(Moving, true, 0.25);
        assert!(idle_off.y < 0.0 && idle_rot != Quat::IDENTITY);
        assert_eq!(walk_off.y, 0.0, "fatigued walk must keep feet grounded");
        assert_ne!(walk_rot, Quat::IDENTITY);
        assert_ne!(tired_body.bone_rotation(Quat::IDENTITY, ExpressionBone::Head, Idle), Quat::IDENTITY);
        assert_ne!(tired_body.bone_rotation(Quat::IDENTITY, ExpressionBone::Ear(1.0), Idle), Quat::IDENTITY);

        // Yawn triggers when eligible, freezes on pause, and cancels if creature stops being idle.
        tired_body.advance_yawn(0.05, false, true);
        assert!(tired_body.yawn_remaining > 0.0 && tired_body.yawn_arc() >= 0.0);
        tired_body.advance_yawn(0.10, false, true);
        let mid_yawn = tired_body.yawn_remaining;
        let arc_before = tired_body.yawn_arc();
        assert!(arc_before > 0.0);
        tired_body.advance_yawn(0.10, true, true);
        assert_eq!(tired_body.yawn_remaining, mid_yawn, "yawn timer must pause cleanly");
        assert!(drowsy_lid_weight(0.0, Idle, Tired, 0.85, arc_before) > resting_lid_weight(0.0, Idle, Tired));
        assert_eq!(drowsy_lid_weight(0.0, Sleeping, Tired, 0.85, arc_before), 0.0);
        assert_eq!(drowsy_lid_weight(0.0, Idle, Afraid, 0.85, arc_before), 0.0);
        tired_body.advance_yawn(0.05, false, false);
        assert_eq!(tired_body.yawn_remaining, 0.0);
    }
}
