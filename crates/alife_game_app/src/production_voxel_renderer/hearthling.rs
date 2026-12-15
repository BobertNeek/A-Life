//! Approved Blender character, projected onto existing organism identities.
use super::*;
use bevy::{
    camera::primitives::Aabb,
    gltf::Gltf,
    prelude::*,
    scene::{SceneInstance, SceneInstanceReady},
};

mod details;
mod fur;
mod motion;
mod pregnancy;
mod shells;
mod spring_fur;

pub(super) fn install_fur(app: &mut App) {
    fur::install(app);
    spring_fur::install(app);
    pregnancy::install(app);
    app.add_systems(
        PostUpdate,
        relax_eyelids
            .after(bevy::app::AnimationSystems)
            .before(bevy::mesh::InheritWeightSystems),
    );
    app.init_resource::<SharedHearthlingAssets>();
    let world = app.world_mut();
    let roughness = world
        .resource_mut::<Assets<Image>>()
        .add(details::roughness_map());
    world
        .resource_mut::<SharedHearthlingAssets>()
        .details
        .roughness = Some(roughness);
}

const PATH: &str = "creatures/hearthling/hearthling.glb";
const LOD_PATHS: [&str; 4] = [
    PATH,
    "creatures/hearthling/hearthling_lod1.glb",
    "creatures/hearthling/hearthling_lod2.glb",
    "creatures/hearthling/hearthling_elder.glb",
];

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
        serde_json::from_str(include_str!(
            "../../assets/creatures/hearthling/life-stages.json"
        ))
        .expect("bundled Hearthling stages")
    })
}

pub(super) fn stage_name(
    row: &WorldOrganismPresentationRow,
    tick: alife_core::Tick,
) -> Option<&'static str> {
    use alife_core::DevelopmentStage::*;
    let stage = row.visible_life_stage(tick)?;
    Some(match stage {
        Hatchling => "Baby",
        Juvenile => "Child",
        Adolescent => "Adolescent",
        Adult => "Adult",
        Elder => "Elder",
    })
}

// Pregnancy overlays the mother's own age, proportions and animation.
fn gestation_progress(due: Option<alife_core::Tick>, tick: alife_core::Tick) -> f32 {
    let Some(due) = due else { return 0.0 };
    let remaining = due.raw().saturating_sub(tick.raw());
    alife_world::GESTATION_TICKS.saturating_sub(remaining) as f32
        / alife_world::GESTATION_TICKS as f32
}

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
// One smooth, bounded acknowledgement of a player-care dose, as short as
// the eating nod: the response is visibly tied to the moment the dose was
// felt, not a lingering label. Positive care nods; negative care flinches
// (head back, ears flattened), mirroring the afraid expression at a
// smaller amplitude.
const CARE_FEEDBACK_SECONDS: f32 = 0.60;
const CARE_NOD_HEAD: f32 = 0.15;
const CARE_FLINCH_HEAD: f32 = -0.10;
const CARE_FLINCH_EAR: f32 = -0.15;
// A creature that knows the player carries it in its resting pose: head
// forward and ears up when trusting, head back and ears flat when wary.
// About half the care pulse, so it reads as carriage rather than a
// reaction; the pulse still fires on top of it when a dose is felt.
const FAMILIARITY_HEAD_MAX: f32 = 0.08;
const FAMILIARITY_EAR_MAX: f32 = 0.08;
const HUNGRY_EAR_ANGLE: f32 = 0.15;
const HUNGRY_EAR_BLEND_SECONDS: f32 = 0.25;
const RECOIL_HOP_SECONDS: f32 = 0.38;
const WET_SHAKE_SECONDS: f32 = 0.70;

/// Presentation-only body-language state derived strictly from committed
/// neurochemical drives, island thermal vitals, coat wetness, and player hand contact.
#[derive(Default, Clone, Copy)]
struct BodyLanguage {
    clock: f32,
    cold_intensity: f32,
    heat_intensity: f32,
    limp_intensity: f32,
    last_pain: Option<f32>,
    recoil_remaining: f32,
    wet_shake_remaining: f32,
    wet_shake_just_started: bool,
    pet_stroke_active: bool,
    carried_by_hand: bool,
}

impl BodyLanguage {
    fn observe_row(&mut self, row: &WorldOrganismPresentationRow) {
        let drives = &row.biochemistry.homeostasis.drives;
        let temp_stress = drives.temperature_stress.clamp(0.0, 1.0);
        let pain = drives.pain.clamp(0.0, 1.0);
        let health = row.body.health.clamp(0.0, 1.0);
        if let Some(vitals) = row.island_vitals {
            let warmth = vitals.warmth.clamp(0.0, 1.0);
            let cold_deficit = ((0.44 - warmth) / 0.32).clamp(0.0, 1.0);
            let heat_excess = ((warmth - 0.78) / 0.22).clamp(0.0, 1.0);
            self.cold_intensity = cold_deficit.max(if warmth < 0.50 { temp_stress } else { 0.0 });
            self.heat_intensity = heat_excess.max(if warmth > 0.72 { temp_stress } else { 0.0 });
        } else {
            self.cold_intensity = 0.0;
            self.heat_intensity = 0.0;
        }
        let injury = ((0.55 - health) / 0.45).clamp(0.0, 1.0);
        let pain_limp = ((pain - 0.35) / 0.50).clamp(0.0, 1.0);
        self.limp_intensity = injury.max(pain_limp);
        if let Some(prev_pain) = self.last_pain {
            if pain - prev_pain >= 0.14 {
                self.recoil_remaining = RECOIL_HOP_SECONDS;
            }
        }
        self.last_pain = Some(pain);
    }

    fn clear_observations(&mut self) {
        self.cold_intensity = 0.0;
        self.heat_intensity = 0.0;
        self.limp_intensity = 0.0;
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

    /// Local offset and rotation applied to `HearthlingModel` so the parent root
    /// retains exact authoritative world ground position and heading.
    fn model_pose(
        &self,
        animation: CreatureAnimationState,
        moving: bool,
        stride_phase: f32,
    ) -> (Vec3, Quat) {
        if self.carried_by_hand {
            let sway = (self.clock * 2.2).sin() * 0.09;
            let bob = (self.clock * 4.4).cos() * 0.015;
            return (
                Vec3::new(0.0, 0.04 + bob, 0.0),
                Quat::from_rotation_z(sway) * Quat::from_rotation_x(0.16),
            );
        }
        let mut offset = Vec3::ZERO;
        let mut pitch = 0.0_f32;
        let mut roll = 0.0_f32;
        if self.recoil_remaining > 0.0 {
            let u = 1.0 - (self.recoil_remaining / RECOIL_HOP_SECONDS).clamp(0.0, 1.0);
            let arc = (std::f32::consts::PI * u).sin();
            offset.y += 0.22 * arc;
            pitch -= 0.14 * arc;
        }
        if animation == CreatureAnimationState::Sleeping {
            if self.cold_intensity > 0.1 {
                let shiver = (self.clock * 88.0).sin() * 0.008 * self.cold_intensity;
                offset.x += shiver;
            }
            return (
                offset,
                Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll),
            );
        }
        if self.wet_shake_remaining > 0.0 {
            let u = 1.0 - (self.wet_shake_remaining / WET_SHAKE_SECONDS).clamp(0.0, 1.0);
            let env = (std::f32::consts::PI * u).sin();
            roll += (self.clock * 69.0).sin() * 0.26 * env;
            offset.y += 0.015 * env;
        }
        if self.cold_intensity > 0.05 {
            let tremble = (self.clock * 94.0).sin() * self.cold_intensity;
            offset.x += tremble * 0.011;
            pitch += 0.08 * self.cold_intensity;
            roll += tremble * 0.018;
        }
        if self.heat_intensity > 0.05 && !moving {
            // Relaxed sprawled drop in heat while resting/idle.
            offset.y -= 0.045 * self.heat_intensity;
            pitch += 0.06 * self.heat_intensity;
        }
        if moving && self.limp_intensity > 0.05 {
            // Favoring limp: asymmetric dip and slight roll on one half of the stride.
            let step = (stride_phase * std::f32::consts::TAU).sin().max(0.0);
            roll += step * 0.085 * self.limp_intensity;
            offset.y -= step * 0.032 * self.limp_intensity;
        }
        (
            offset,
            Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll),
        )
    }

    fn bone_rotation(
        &self,
        sampled: Quat,
        part: ExpressionBone,
        animation: CreatureAnimationState,
    ) -> Quat {
        if animation == CreatureAnimationState::Sleeping {
            return sampled;
        }
        let mut out = sampled;
        if self.carried_by_hand {
            match part {
                ExpressionBone::Head => {
                    let look = (self.clock * 1.9).sin() * 0.16;
                    out *= Quat::from_rotation_z(look) * Quat::from_rotation_x(-0.08);
                }
                ExpressionBone::Ear(side) => {
                    out *= Quat::from_rotation_z(side * 0.14);
                }
                ExpressionBone::Lid(_) => {}
            }
            return out;
        }
        if self.wet_shake_remaining > 0.0 {
            let u = 1.0 - (self.wet_shake_remaining / WET_SHAKE_SECONDS).clamp(0.0, 1.0);
            let env = (std::f32::consts::PI * u).sin();
            let whip = (self.clock * 69.0 + 0.9).sin() * env;
            match part {
                ExpressionBone::Head => out *= Quat::from_rotation_y(whip * 0.34),
                ExpressionBone::Ear(side) => {
                    out *= Quat::from_rotation_z(side * whip * 0.42);
                }
                ExpressionBone::Lid(_) => {}
            }
        }
        if self.pet_stroke_active {
            match part {
                ExpressionBone::Head => {
                    let lean = (self.clock * 5.2).sin() * 0.05;
                    out *= Quat::from_rotation_x(0.11) * Quat::from_rotation_y(lean);
                }
                ExpressionBone::Ear(side) => {
                    // Alternating reactive ear wiggle while stroked.
                    let wiggle = (self.clock * 18.0 + side * 1.2).sin() * 0.19;
                    out *=
                        Quat::from_rotation_z(side * 0.10 + wiggle) * Quat::from_rotation_x(0.12);
                }
                ExpressionBone::Lid(_) => {}
            }
        }
        if self.cold_intensity > 0.05 {
            match part {
                ExpressionBone::Head => {
                    let tremor = (self.clock * 94.0).sin() * 0.025 * self.cold_intensity;
                    out *= Quat::from_rotation_x(0.12 * self.cold_intensity)
                        * Quat::from_rotation_y(tremor);
                }
                ExpressionBone::Ear(_) => {
                    out *= Quat::from_rotation_x(-0.18 * self.cold_intensity);
                }
                ExpressionBone::Lid(_) => {}
            }
        }
        if self.heat_intensity > 0.05 {
            match part {
                ExpressionBone::Head => {
                    let pant = (self.clock * 15.0).sin() * 0.065 * self.heat_intensity;
                    out *= Quat::from_rotation_x(0.08 * self.heat_intensity + pant);
                }
                ExpressionBone::Ear(side) => {
                    out *= Quat::from_rotation_z(side * 0.24 * self.heat_intensity);
                }
                ExpressionBone::Lid(_) => {}
            }
        }
        if self.recoil_remaining > 0.0 {
            let u = 1.0 - (self.recoil_remaining / RECOIL_HOP_SECONDS).clamp(0.0, 1.0);
            let arc = (std::f32::consts::PI * u).sin();
            match part {
                ExpressionBone::Head => out *= Quat::from_rotation_x(-0.18 * arc),
                ExpressionBone::Ear(_) => out *= Quat::from_rotation_x(-0.28 * arc),
                ExpressionBone::Lid(_) => {}
            }
        }
        out
    }
}

#[derive(Default)]
// Presentation-only weight. Each post-animation application starts from a fresh
// sampled rotation; this never stores an organism pose or changes live markers.
struct HungryEars {
    blend: f32,
}

impl HungryEars {
    fn eligible(
        expression: CreatureExpressionState,
        animation: CreatureAnimationState,
        held: bool,
        moved: bool,
    ) -> bool {
        // Neutral permits the outgoing fade; every other expression wins immediately.
        animation == CreatureAnimationState::Idle
            && matches!(
                expression,
                CreatureExpressionState::Hungry | CreatureExpressionState::Neutral
            )
            && !held
            && !moved
    }

    fn advance(&mut self, seconds: f32, paused: bool, hungry_idle: bool) {
        if paused || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let step = seconds.min(0.1) / HUNGRY_EAR_BLEND_SECONDS;
        self.blend = if hungry_idle {
            (self.blend + step).min(1.0)
        } else {
            (self.blend - step).max(0.0)
        };
    }

    fn rotation(&self, sampled: Quat, part: ExpressionBone, eligible: bool) -> Quat {
        if eligible && matches!(part, ExpressionBone::Ear(_)) {
            sampled * Quat::from_rotation_x(HUNGRY_EAR_ANGLE * self.blend)
        } else {
            sampled
        }
    }
}
#[cfg(test)]
const COAT_MATERIAL_NAMES: [&str; 2] = ["Norn Panda | Furred skin", "Norn Panda | Masked fur"];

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
        // Keep the watermark: a transient missing row, old loaded save, or
        // unknown receipt must not replay history on this visual identity.
    }

    fn advance(&mut self, seconds: f32, paused: bool) {
        if !paused {
            self.ingestion_remaining = (self.ingestion_remaining - seconds).max(0.0);
            self.speech_remaining = (self.speech_remaining - seconds).max(0.0);
            self.care_remaining = (self.care_remaining - seconds).max(0.0);
        }
    }

    fn observe(
        &mut self,
        ingestion_tick: Option<u64>,
        utterance_id: Option<u64>,
        care: Option<(u64, alife_world::PlayerCareKind)>,
    ) {
        if let Some(tick) =
            ingestion_tick.filter(|tick| self.last_ingestion_tick.is_none_or(|last| *tick > last))
        {
            self.last_ingestion_tick = Some(tick);
            self.ingestion_remaining = INGESTION_FEEDBACK_SECONDS;
        }
        if let Some(id) =
            utterance_id.filter(|id| self.last_utterance_id.is_none_or(|last| *id > last))
        {
            self.last_utterance_id = Some(id);
            self.speech_remaining = SPEECH_FEEDBACK_SECONDS;
        }
        // The receipt is the authority: a care pulse fires only for a newer
        // applied tick than the last one shown. No receipt means no pulse â€”
        // unknown is never rendered as a nod, a flinch, or a "nothing felt"
        // pose.
        match care {
            None => self.cancel_active_care(),
            Some((tick, _)) if self.last_care_tick.is_some_and(|last| tick < last) => {
                self.cancel_active_care();
            }
            Some((tick, kind)) if self.last_care_tick.is_none_or(|last| tick > last) => {
                self.last_care_tick = Some(tick);
                self.last_care_kind = Some(kind);
                self.care_remaining = CARE_FEEDBACK_SECONDS;
            }
            Some(_) => {}
        }
    }
}

fn confirmed_consumption(receipt: &alife_world::HeadlessMotorChannelReceipt) -> bool {
    receipt.command.channel == alife_core::MotorChannel::Manipulation
        && receipt.command.primitive == alife_world::HeadlessActionIds::EAT
        && receipt.physical.contact == alife_core::PhysicalContactKind::Consumed
}

fn confirmed_ingestion_tick(
    summary: &LiveBrainTickSummary,
    organism: OrganismId,
    current_tick: u64,
) -> Option<u64> {
    (summary.organism_id == organism
        && summary.patch_sealed
        && summary.world_tick_after.raw() <= current_tick
        && summary
            .motor_execution
            .as_ref()
            .is_some_and(|trace| trace.channel_receipts.iter().any(confirmed_consumption)))
    .then_some(summary.world_tick_after.raw())
}

fn emitted_utterance_id(
    utterances: &[alife_world::AudibleUtterance],
    organism: OrganismId,
    current_tick: u64,
) -> Option<u64> {
    utterances
        .iter()
        .filter(|utterance| {
            utterance.source_kind == alife_core::UtteranceSourceKind::Creature
                && utterance.speaker_id == Some(organism)
                && utterance.emitted_tick.raw() <= current_tick
                && utterance.expires_after_tick.raw() >= current_tick
                && !utterance.tokens.is_empty()
        })
        .map(|utterance| utterance.utterance_id.raw())
        .max()
}

#[derive(Resource, Default)]
struct SharedHearthlingAssets {
    graphs: BTreeMap<bevy::asset::AssetId<Gltf>, (Handle<AnimationGraph>, Vec<AnimationNodeIndex>)>,
    details: details::DetailAssets,
}

// All variants use the same skinned meshes and material handles. Anatomy
// is sampled from the saved visual genes in the rig's local axes.
fn gene(value: u8) -> f32 {
    f32::from(value.min(15)) / 15.0
}
fn dimorphism(appearance: CreatureAppearanceGenome) -> f32 {
    match appearance.sex() {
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
    /// Decayed familiarity value from the last frame sync, in [-1, 1].
    /// `None` means the row carries no record â€” unknown, so the creature
    /// stands in its default pose. A standing value, not an event: it is
    /// re-read every changed frame and never pulses or latches.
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

    pub(super) fn new(appearance: CreatureAppearanceGenome) -> Self {
        Self {
            appearance,
            motion: motion::Locomotion::default(),
            carrying: false,
            feedback: OutcomeFeedback::default(),
            body_language: BodyLanguage::default(),
            familiarity: None,
            hungry_ears: HungryEars::default(),
            hungry_ears_eligible: false,
            stage: "Adult",
            gestation: 0.0,
            clip_phase: None,
        }
    }

    pub(super) fn wet_shake_started(&self) -> bool {
        self.body_language.wet_shake_just_started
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
            "sex": format!("{:?}",self.appearance.sex()),
            "appearance": self.appearance,
            "stage": self.stage,
            "gestation": self.gestation,
            "last_confirmed_ingestion_tick": self.feedback.last_ingestion_tick,
            "last_emitted_utterance_id": self.feedback.last_utterance_id,
            "last_care_tick": self.feedback.last_care_tick,
            "last_care_kind": self.feedback.last_care_kind.map(|kind| format!("{kind:?}")),
            "familiarity": self.familiarity,
            "ingestion_remaining_seconds": self.feedback.ingestion_remaining,
            "speech_remaining_seconds": self.feedback.speech_remaining,
            "care_remaining_seconds": self.feedback.care_remaining,
            "ingestion_duration_seconds": INGESTION_FEEDBACK_SECONDS,
            "speech_duration_seconds": SPEECH_FEEDBACK_SECONDS,
            "care_duration_seconds": CARE_FEEDBACK_SECONDS,
            "ingestion_source": "sealed_matching_organism_manipulation_eat_consumed_receipt",
            "speech_source": "active_nonempty_creature_audible_utterance_matching_speaker",
            "care_source": "observed_player_care_receipt_on_matching_organism_row",
        })
    }
}

#[derive(Component)]
pub(super) struct HearthlingPlayer {
    root: Entity,
    clips: Vec<AnimationNodeIndex>,
    state: usize,
}

pub(super) fn spawn(world: &mut World, root: Entity, appearance: CreatureAppearanceGenome) {
    world.init_resource::<SharedHearthlingAssets>();
    // Headless preflight/continuity apps retain organism roots without loading scenes.
    let Some(server) = world.get_resource::<AssetServer>() else {
        return;
    };
    let gltf: Handle<Gltf> = server.load(PATH);
    world.entity_mut(root).insert((
        HearthlingVisual::new(appearance),
        fur::CoatWetness::new(appearance),
    ));
    world
        .spawn((
            Name::new("Approved Hearthling skinned scene"),
            HearthlingModel {
                gltf,
                model: 0,
                elder: false,
                stage: "Adult",
            },
            spring_fur::NornFur::default(),
            Transform::default(),
            ChildOf(root),
        ))
        .observe(ready);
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

// Convert the vertical span of the view to the equivalent distance in a
// portrait camera. At 1080p the authored 22/52 m cuts correspond to an
// adult about 82/35 pixels tall. A zoomed portrait keeps the fine groom
// even if the camera itself has not moved.
fn projected_distance(span: f32, viewport_height: f32, size: f32) -> f32 {
    span * (1080. / viewport_height) / (0.60 * size)
}

fn model_lod(distance: f32, current: usize, [mid, far]: [f32; 2]) -> usize {
    // Keep the 3 m band in reference-camera units so breathing and camera
    // movement near either cut do not continually respawn the armature.
    let near_cut = mid + if current == 0 { 1.5 } else { -1.5 };
    let far_cut = far + if current == 2 { -1.5 } else { 1.5 };
    if distance >= far_cut {
        2
    } else if distance >= near_cut {
        1
    } else {
        0
    }
}

pub(super) fn update_models(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    spawner: Option<Res<bevy::scene::SceneSpawner>>,
    mut handles: Local<Option<[Handle<Gltf>; 4]>>,
    mut warmup: Local<Option<(Entity, u8)>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    scenes: Option<Res<Assets<Scene>>>,
    materials: Option<Res<Assets<StandardMaterial>>>,
    cameras: Query<
        (&Transform, &Projection, &Camera),
        (With<Fvr03ProductionVoxelCamera>, Without<HearthlingModel>),
    >,
    roots: Query<
        (
            &Transform,
            &HearthlingVisual,
            &Fvr04ProductionCreatureVisualMarker,
        ),
        Without<HearthlingModel>,
    >,
    mut models: Query<(
        Entity,
        &ChildOf,
        Option<&SceneInstance>,
        &mut HearthlingModel,
        Option<&mut SceneRoot>,
        &mut Transform,
    )>,
) {
    let (Some(server), Some(camera), Some(gltfs), Some(scenes), Some(materials)) =
        (server, cameras.iter().next(), gltfs, scenes, materials)
    else {
        return;
    };
    // Load each file once. Resolve the exact scene owned by that GLTF rather
    // than racing a second, labelled load against the parent. The scene-ready
    // observer needs the animation table and source materials immediately.
    let handles = handles.get_or_insert_with(|| LOD_PATHS.map(|path| server.load(path)));
    let ready = handles.each_ref().map(|handle| {
        let gltf = gltfs.get(handle)?;
        let scene = gltf.scenes.first()?;
        (scenes.contains(scene) && gltf.materials.iter().all(|m| materials.contains(m)))
            .then_some(scene)
    });
    let viewport_height = camera.2.physical_viewport_size().map_or(1080, |s| s.y);
    if viewport_height == 0 {
        return;
    }
    // In map view the projection alone determines size. In perspective
    // use camera depth, with a radial bound for offscreen actors. Otherwise
    // turning away would promote an entire distant herd behind the camera.
    let eye = camera.0.translation;
    let forward = camera.0.forward();
    let (slope, fixed) = match camera.1 {
        Projection::Perspective(p) => (2. * (0.5 * p.fov).tan(), None),
        Projection::Orthographic(p) => {
            let height = match p.scaling_mode {
                bevy::camera::ScalingMode::FixedVertical { viewport_height } => {
                    viewport_height * p.scale
                }
                _ => p.area.height(),
            };
            if height <= 0. {
                return;
            }
            (0., Some(height))
        }
        Projection::Custom(_) => (0.60, None),
    };
    let art = stage_art();
    // First use of the detailed skin, eyes and morphs queues separate GPU
    // pipelines. Let one resident near the centre of the opening view draw
    // them during startup. Otherwise the first dolly can show just wisps
    // and eyes while the solid skin compiles. Never spawn a spare rig.
    if warmup.is_none() {
        *warmup = models
            .iter()
            .filter_map(|(entity, parent, ..)| {
                let (root, _, _) = roots.get(parent.parent()).ok()?;
                let offset = root.translation - eye;
                let depth = offset.dot(*forward);
                (depth > 0.).then(|| (entity, (offset - *forward * depth).length_squared()))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(entity, _)| (entity, 120));
    }
    for (entity, parent, instance, mut model, scene, mut pose) in &mut models {
        let Ok((root, visual, marker)) = roots.get(parent.parent()) else {
            continue;
        };
        let stage = visual.stage;
        let elder = stage == "Elder";
        let size = art.stages[stage].scale;
        let span = fixed.unwrap_or_else(|| {
            let offset = root.translation - eye;
            let depth = offset.dot(*forward).max(0.);
            // Continuous at the camera plane and at the edge of the view.
            slope * depth.max(offset.length() - 0.2 * depth)
        });
        let distance = projected_distance(span, viewport_height as f32, size);
        let mut target_lod = model_lod(distance, model.lod(), art.lod_switch_distance_m);
        if let Some((chosen, remaining)) = warmup.as_mut() {
            if entity == *chosen && *remaining > 0 && ready[if elder { 3 } else { 0 }].is_some() {
                target_lod = 0;
                if model.lod() == 0 && instance.is_some() {
                    *remaining -= 1;
                }
            }
        }
        let target = if target_lod == 0 && elder {
            3
        } else {
            target_lod
        };
        let scale = Vec3::splat(size);
        if pose.scale != scale {
            pose.scale = scale;
        }
        let (body_offset, body_rotation) = visual.body_language.model_pose(
            marker.animation,
            visual.motion.gait.is_some(),
            visual.motion.stride_phase(),
        );
        if pose.translation != body_offset {
            pose.translation = body_offset;
        }
        if pose.rotation != body_rotation {
            pose.rotation = body_rotation;
        }
        if scene.is_none() || (model.model, model.elder) != (target, elder) {
            let Some(next) = ready[target] else {
                continue;
            };
            // Bevy queues the spawn before the scene assets are ready. A
            // despawn of a pending instance cannot remove its future children.
            // Finish the current request first, then switch directly to the
            // latest requested age/LOD without leaving a second rig behind.
            if let Some(mut scene) = scene {
                if !spawner
                    .as_ref()
                    .zip(instance)
                    .is_some_and(|(spawner, id)| spawner.instance_is_ready(**id))
                {
                    continue;
                }
                scene.0 = next.clone();
            } else {
                // Spawn directly at the requested detail. A faraway crowd
                // should never need a full set of close-up rigs at startup.
                commands.entity(entity).insert(SceneRoot(next.clone()));
            }
            model.gltf = handles[target].clone();
            model.model = target;
            model.elder = elder;
            model.stage = stage;
        } else if model.stage != stage {
            // Non-Elder stage transitions share the exact same GLB; bone modifiers
            // read the root's stage on every sampled pose without respawning SceneRoot.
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
    expression: CreatureExpressionState,
    animation: CreatureAnimationState,
) -> Quat {
    // The seated sleep clip already closes the eyes and lowers the head/ears.
    if animation == CreatureAnimationState::Sleeping {
        return sampled;
    }
    match (part, expression) {
        (ExpressionBone::Lid(closed_angle), CreatureExpressionState::Tired) => {
            // Leave authored blinks intact. Set a minimum partial closure rather
            // than adding rotation, which would drive a blink through the globe.
            let relative = bind.inverse() * sampled;
            let angle = 2.0 * relative.x.atan2(relative.w);
            let minimum = closed_angle * 0.28;
            if angle * closed_angle.signum() >= minimum.abs() {
                sampled
            } else {
                bind * Quat::from_rotation_x(minimum)
            }
        }
        (ExpressionBone::Head, CreatureExpressionState::Tired) => {
            sampled * Quat::from_rotation_x(0.10)
        }
        (ExpressionBone::Head, CreatureExpressionState::Pained) => {
            sampled * Quat::from_rotation_x(0.18)
        }
        (ExpressionBone::Head, CreatureExpressionState::Afraid) => {
            sampled * Quat::from_rotation_x(-0.10)
        }
        (ExpressionBone::Ear(_), CreatureExpressionState::Afraid) => {
            sampled * Quat::from_rotation_x(-0.35)
        }
        (ExpressionBone::Ear(side), CreatureExpressionState::Pained) => {
            sampled * Quat::from_rotation_z(side * 0.22)
        }
        _ => sampled,
    }
}

fn outcome_rotation(
    sampled: Quat,
    part: ExpressionBone,
    feedback: &OutcomeFeedback,
    familiarity: Option<f32>,
    animation: CreatureAnimationState,
) -> Quat {
    if animation == CreatureAnimationState::Sleeping {
        return sampled;
    }
    // One smooth, bounded acknowledgment of a measured outcome, not chewing
    // or lip sync. The rig has no jaw or authored feeding/speech clip.
    let pulse = |remaining: f32, duration: f32| {
        if remaining <= 0.0 || remaining >= duration {
            0.0
        } else {
            (std::f32::consts::PI * remaining / duration).sin()
        }
    };
    let ate = pulse(feedback.ingestion_remaining, INGESTION_FEEDBACK_SECONDS);
    let spoke = pulse(feedback.speech_remaining, SPEECH_FEEDBACK_SECONDS);
    let care = pulse(feedback.care_remaining, CARE_FEEDBACK_SECONDS);
    // A creature that knows the player carries it in its resting pose:
    // head forward and ears up when trusting, head back and ears flat
    // when wary. Unknown means no history, so no offset â€” a stranger
    // stands as it stands. The pose is continuous and quiet, about half
    // the care pulse, so it reads as carriage rather than a reaction. It
    // composes with the pulse below: a fresh nod on a trusting creature
    // reads larger, a flinch on a wary one reads deeper, and both are
    // real signals, so their sum is honest.
    let (rest_head, rest_ear) = match familiarity {
        Some(value) => (value * FAMILIARITY_HEAD_MAX, value * FAMILIARITY_EAR_MAX),
        None => (0.0, 0.0),
    };
    if ate == 0.0 && spoke == 0.0 && care == 0.0 && rest_head == 0.0 && rest_ear == 0.0 {
        return sampled;
    }
    // The care pulse's direction is the receipt kind's valence: a nod for
    // praise/pet, a flinch for scold/slap. The word above the creature
    // (live_care_feedback) names what it thinks just happened; the posture
    // carries whether it was good or bad.
    let (care_head, care_ear) = match feedback.last_care_kind {
        Some(kind) if kind.is_negative() => (CARE_FLINCH_HEAD, CARE_FLINCH_EAR),
        _ => (CARE_NOD_HEAD, 0.0),
    };
    match part {
        ExpressionBone::Head => {
            sampled
                * Quat::from_rotation_x(0.20 * ate - 0.08 * spoke + care_head * care + rest_head)
        }
        ExpressionBone::Ear(_) => {
            sampled * Quat::from_rotation_x(0.10 * spoke + care_ear * care + rest_ear)
        }
        ExpressionBone::Lid(_) => sampled,
    }
}

pub(super) fn body_rotation(world_yaw: f32) -> Quat {
    // World yaw zero faces +X; the exported character faces +Z.
    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - world_yaw)
}

fn head_rotation(sampled: Quat, bind: Quat, world_head_yaw: f32) -> Quat {
    // The exported Head points along bone +Y, with -Z up. Rotate its
    // bind-relative muzzle direction, retaining the clip's nod and roll.
    let pose = bind.inverse() * sampled;
    let forward = pose * Vec3::Y;
    let authored = (-forward.x).atan2(forward.y);
    bind * Quat::from_rotation_z(world_head_yaw - authored) * pose
}

#[derive(Component)]
struct HearthlingEyelids(Entity);

fn resting_lid_weight(
    sampled: f32,
    animation: CreatureAnimationState,
    expression: CreatureExpressionState,
) -> f32 {
    use CreatureAnimationState::{Idle, Moving, Resting};
    match (animation, expression) {
        (Idle | Moving | Resting, CreatureExpressionState::Tired) => sampled.max(0.20),
        (Idle | Moving | Resting, CreatureExpressionState::Neutral) => sampled.max(0.11),
        _ => sampled,
    }
}

fn relax_eyelids(
    roots: Query<&Fvr04ProductionCreatureVisualMarker>,
    mut lids: Query<(&HearthlingEyelids, &mut bevy::mesh::morph::MorphWeights)>,
) {
    // The hero and elder clips sample Blink.L and Blink.R independently.
    // Apply a floor before Bevy copies those weights to the mesh primitives.
    for (lids, mut weights) in &mut lids {
        if let Ok(marker) = roots.get(lids.0) {
            for weight in weights.weights_mut() {
                *weight = resting_lid_weight(*weight, marker.animation, marker.expression);
            }
        }
    }
}

pub(super) fn apply_head_direction(
    roots: Query<(&Fvr04ProductionCreatureVisualMarker, &HearthlingVisual)>,
    mut bones: Query<(&mut Transform, &HearthlingPoseBone)>,
) {
    // Every authored clip samples these rotations, even while paused. Start
    // from that frame's pose so inherited gaze/expression never accumulates.
    for (mut transform, bone) in &mut bones {
        if let Ok((marker, visual)) = roots.get(bone.root) {
            let sampled = match bone.part {
                ExpressionBone::Head => head_rotation(
                    transform.rotation,
                    bone.bind_rotation,
                    visual.motion.head_yaw(),
                ),
                ExpressionBone::Ear(side) => {
                    let spread = (gene(visual.appearance.ear_muzzle_trait) - 0.5) * 0.38
                        - dimorphism(visual.appearance) * 0.044;
                    transform.rotation
                        * Quat::from_rotation_z(
                            side * (stage_art().stages[visual.stage].ear_roll_deg.to_radians()
                                + spread),
                        )
                }
                _ => transform.rotation,
            };
            let expression = expression_rotation(
                sampled,
                bone.bind_rotation,
                bone.part,
                marker.expression,
                marker.animation,
            );
            let expression =
                visual
                    .hungry_ears
                    .rotation(expression, bone.part, visual.hungry_ears_eligible);
            let expression = outcome_rotation(
                expression,
                bone.part,
                &visual.feedback,
                visual.familiarity,
                marker.animation,
            );
            let expression =
                visual
                    .body_language
                    .bone_rotation(expression, bone.part, marker.animation);
            transform.rotation = expression;
        }
    }
}

// The bind axes of both crown controls follow the skull: X crosses the
// face, Y points out of the forehead, -Z points up. Each inherits the
// head animation. Only its local proportions and parting are new.
fn forelock(a: CreatureAppearanceGenome, side: f32) -> (Vec3, Quat) {
    let sweep = if a.part_sources.head.0 & 1 == 0 {
        1.0
    } else {
        -1.0
    };
    let leading = side == sweep;
    let length = f32::from(a.accessory_trait & 3) * 0.055;
    let (width, depth, height, roll, pitch) = match a.accessory_trait >> 2 {
        // Close crop, swept fringe, divided crest, high asymmetric quiff.
        0 => (0.78, 0.92, 0.46, 0.05 * sweep, 0.06),
        1 if leading => (1.11, 1.15, 0.90, -0.34 * sweep, 0.24),
        1 => (0.76, 1.02, 0.60, -0.23 * sweep, 0.12),
        2 => (0.83, 1.02, 1.04, -0.16 * side, -0.18),
        _ if leading => (0.88, 1.08, 1.29, 0.34 * sweep, -0.15),
        _ => (0.83, 0.94, 0.81, 0.22 * sweep, -0.12),
    };
    (
        Vec3::new(width, depth, height + length),
        Quat::from_rotation_y(roll) * Quat::from_rotation_x(pitch),
    )
}

fn neck_fur(male: bool, stage: &str) -> Vec3 {
    if male && stage == "Adult" {
        Vec3::new(1.14, 1.09, 1.09)
    } else {
        // Draw the long beard up under the jaw and tuck the sides in.
        Vec3::new(0.73, 0.69, 0.38)
    }
}

pub(super) fn apply_inherited_proportions(
    mut bones: Query<(&mut Transform, &InheritedBoneScale)>,
    roots: Query<&HearthlingVisual>,
) {
    // All three authored clips sample scale on these bones, including at speed zero.
    // Apply the inherited multiplier after animation has restored the sampled scale.
    for (mut transform, scale) in &mut bones {
        if matches!(scale.stage_bone, StageBone::Mantle) {
            // These new controls have no scale keys. Set an absolute value
            // so a paused pose and a birthday both work without reloading.
            if let Ok(visual) = roots.get(scale.root) {
                let male = visual.appearance.sex() == alife_world::AppearanceSex::Male;
                let target = neck_fur(male, visual.stage);
                if transform.scale != target {
                    transform.scale = target;
                }
            }
            continue;
        }
        let profile = roots
            .get(scale.root)
            .ok()
            .map(|visual| &stage_art().stages[visual.stage]);
        let stage = profile.map_or(Vec3::ONE, |profile| {
            Vec3::from_array(match scale.stage_bone {
                StageBone::Head => profile.head,
                StageBone::Ear => profile.ears,
                StageBone::Spine => profile.spine.unwrap_or([1.; 3]),
                StageBone::Other | StageBone::Mantle => [1.; 3],
            })
        });
        transform.scale *= scale.inherited * stage;
    }
}

pub(super) fn scale(appearance: CreatureAppearanceGenome) -> Vec3 {
    let mass = f32::from(appearance.body_mass_trait)
        / f32::from(alife_world::CREATURE_APPEARANCE_GENE_BUCKETS - 1);
    // Norn Panda rest height is 1.000 m; scale adults into the cozy ~1.25..1.40 m world silhouette.
    let sex = dimorphism(appearance);
    Vec3::new(
        1.15 + mass * 0.22 + sex * 0.041,
        1.22 + mass * 0.16 + sex * 0.018,
        1.16 + mass * 0.19 + sex * 0.026,
    )
}

pub(super) fn hand_scale(appearance: CreatureAppearanceGenome) -> Vec3 {
    // Read the saved arms donor without changing genes or loading donor meshes.
    // Local Y follows the hand bone; X/Z change the rounded palm profile.
    match appearance.part_sources.arms.0 {
        3 | 5 | 11 => Vec3::new(0.95, 0.94, 0.98), // Compact Ettin families.
        0 | 7 | 9 | 10 => Vec3::new(1.07, 1.02, 1.06), // Broad Grendel families.
        // Norn families 1, 2, 4, 6, 8 and unknown future families stay neutral.
        _ => Vec3::ONE,
    }
}

fn clip(animation: CreatureAnimationState) -> usize {
    match animation {
        CreatureAnimationState::Sleeping => 2,
        _ => 0,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn ready(
    event: On<SceneInstanceReady>,
    mut commands: Commands,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    roots: Query<(
        &HearthlingVisual,
        &Fvr04ProductionCreatureVisualMarker,
        &fur::CoatWetness,
    )>,
    models: Query<(&HearthlingModel, &SceneInstance)>,
    gltfs: Res<Assets<Gltf>>,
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
    let Ok(parent) = parents.get(event.entity) else {
        return;
    };
    let root = parent.parent();
    let Ok((visual, marker, damp)) = roots.get(root) else {
        return;
    };
    let Ok((model, instance)) = models.get(event.entity) else {
        return;
    };
    if **instance != event.instance_id {
        return;
    }
    let Some(gltf) = gltfs.get(&model.gltf) else {
        return;
    };
    let (graph, clips) = shared
        .graphs
        .entry(model.gltf.id())
        .or_insert_with(|| {
            let (graph, clips) = AnimationGraph::from_clips(
                CLIP_NAMES.map(|name| gltf.named_animations[name].clone()),
            );
            (graphs.add(graph), clips)
        })
        .clone();
    let (state, seek) = visual
        .clip_phase
        .filter(|(idx, _)| *idx < clips.len())
        .unwrap_or((clip(marker.animation), marker.phase % 3.0));
    let hero = model.lod() == 0;
    let mesh_for_material = |name| {
        let handle = gltf.named_materials.get(name).filter(|_| hero)?;
        children.iter_descendants(event.entity).find_map(|entity| {
            let (material, mesh) = mesh_materials.get(entity).ok()?;
            (&material.0 == handle).then(|| mesh.0.clone())
        })
    };
    let face = shells::FaceMeshes {
        nose: mesh_for_material(details::NOSE),
        corneas: mesh_for_material(details::CORNEA),
    };
    let appearance = visual.appearance;
    let inherited_hands = hand_scale(appearance) * Vec3::new(1.02, 1.06, 1.08);
    let ear = gene(appearance.ear_muzzle_trait);
    let tail = gene(appearance.tail_trait);
    let mass = gene(appearance.body_mass_trait);
    let sex = dimorphism(appearance);
    let tuft = gene(appearance.accessory_trait);
    let mut mesh_count = 0;
    let mut fur_count = 0;
    for entity in children.iter_descendants(event.entity) {
        if let Ok(name) = names.get(entity) {
            if let Some(arm) = pregnancy::Shoulder::named(root, name.as_str()) {
                commands.entity(entity).insert(arm);
            }
            if matches!(name.as_str(), "Locks.L" | "Locks.R") {
                let side = if name.as_str() == "Locks.L" { 1. } else { -1. };
                if let Ok(bind) = transforms.get(entity) {
                    let (scale, rotation) = forelock(appearance, side);
                    commands.entity(entity).insert(Transform {
                        scale,
                        rotation,
                        ..*bind
                    });
                }
                continue;
            }
            if name.as_str() == "Norn Panda | Eyelids" {
                commands.entity(entity).insert(HearthlingEyelids(root));
            }
            let part = match name.as_str() {
                "Head" => Some(ExpressionBone::Head),
                "Ear.L" => Some(ExpressionBone::Ear(1.0)),
                "Ear.R" => Some(ExpressionBone::Ear(-1.0)),
                _ => None,
            };
            if let (Some(part), Ok(transform)) = (part, transforms.get(entity)) {
                commands.entity(entity).insert(HearthlingPoseBone {
                    root,
                    part,
                    bind_rotation: transform.rotation,
                });
            }
            let scale = match name.as_str() {
                "Ear.L" | "Ear.R" => Some(Vec3::new(
                    0.85 + 0.25 * tuft,
                    0.90 + 0.17 * ear,
                    0.80 + 0.43 * ear,
                )),
                "Head" => Some(Vec3::new(
                    0.962 + 0.09 * mass - 0.009 * sex,
                    1.036 - 0.034 * ear,
                    0.903 + 0.04 * ear,
                )),
                "Tail.01" => Some(Vec3::new(
                    0.86 + 0.30 * tail,
                    0.86 + 0.30 * tail,
                    0.86 + 0.32 * tail,
                )),
                "Mantle" => Some(Vec3::ONE),
                // Lift the shoulders and narrow the torso. Compensate the
                // inherited stretch above the neck to keep faces round.
                "Spine" => Some(Vec3::new(0.936 + 0.054 * mass + 0.039 * sex, 0.966, 1.094)),
                "Palm.L" | "Palm.R" if inherited_hands != Vec3::ONE => Some(inherited_hands),
                _ => None,
            };
            if let Some(scale) = scale {
                let stage_bone = match name.as_str() {
                    "Head" => StageBone::Head,
                    "Ear.L" | "Ear.R" => StageBone::Ear,
                    "Spine" => StageBone::Spine,
                    "Mantle" => StageBone::Mantle,
                    _ => StageBone::Other,
                };
                commands.entity(entity).insert(InheritedBoneScale {
                    inherited: scale,
                    root,
                    stage_bone,
                });
            }
        }
        if let Ok(mut player) = players.get_mut(entity) {
            player
                .play(clips[state])
                .repeat()
                .set_seek_time(seek)
                .set_speed(0.0);
            commands.entity(entity).insert((
                AnimationGraphHandle(graph.clone()),
                HearthlingPlayer {
                    root,
                    clips: clips.clone(),
                    state,
                },
            ));
        }
        if let Ok((handle, _)) = mesh_materials.get(entity) {
            mesh_count += 1;
            commands.entity(entity).insert(Aabb::from_min_max(
                Vec3::splat(-SKINNED_BOUND_HALF_EXTENT),
                Vec3::splat(SKINNED_BOUND_HALF_EXTENT),
            ));
            // LOD1 & LOD2 bundle regular materials followed by matching `- elder` variants.
            let elder_variant = (visual.stage == "Elder"
                && !hero
                && gltf.materials.len() >= 2
                && gltf.materials.len() % 2 == 0)
                .then(|| {
                    let half = gltf.materials.len() / 2;
                    gltf.materials[..half]
                        .iter()
                        .position(|source| source == &handle.0)
                        .map(|index| gltf.materials[index + half].clone())
                })
                .flatten();
            let name = gltf
                .named_materials
                .iter()
                .find_map(|(name, material)| (material == &handle.0).then_some(name.as_ref()));
            if name.is_some_and(pregnancy::accepts) {
                commands.entity(entity).insert(pregnancy::Body::new(root));
            }
            let mut base = elder_variant.unwrap_or_else(|| handle.0.clone());
            if let Some(detail) = name.and_then(details::Detail::named) {
                details::apply_detail_entity_flags(&mut commands, entity, detail);
                if let (details::Detail::Whiskers, Some(coats)) = (detail, coats.as_deref()) {
                    commands
                        .entity(entity)
                        .remove::<MeshMaterial3d<StandardMaterial>>()
                        .insert(MeshMaterial3d(coats.whiskers.clone()));
                    continue;
                }
                if let Some(visibility) = detail.visibility() {
                    commands.entity(entity).insert(visibility);
                    continue;
                }
                base = shared.details.material(detail, &base, &mut materials);
            }
            let cornea = name == Some(details::CORNEA);
            let role = name.and_then(fur::role).or(cornea.then_some(false));
            if let (Some(hairs), Some(coats), Some(extended)) = (
                role,
                coats.as_deref_mut(),
                coat_material_assets.as_deref_mut(),
            ) {
                if let Some(material) = coats.coat(&base, hero, hairs, cornea, &materials, extended)
                {
                    fur_count += usize::from(!cornea);
                    commands
                        .entity(entity)
                        .remove::<MeshMaterial3d<StandardMaterial>>()
                        .insert((MeshMaterial3d(material), damp.tag()));
                    if hairs {
                        fur::guard_hair_lighting(&mut commands, entity);
                    } else if name.is_some_and(|name| shells::accepts_primitive(model.lod(), name))
                    {
                        commands.entity(entity).insert(shells::Source::new(
                            root,
                            base,
                            face.clone(),
                        ));
                    }
                    continue;
                }
            }
            if base != handle.0 {
                commands.entity(entity).insert(MeshMaterial3d(base));
            }
        }
    }
    // Bevy creates a Mesh handle for each material primitive inside a glTF mesh.
    let shared_meshes = mesh_count;
    commands.queue(move |world: &mut World| {
        if let Some(mut receipt) = world.get_resource_mut::<Fvr04ProductionCreatureSceneResource>()
        {
            receipt.creature_part_entity_count += mesh_count;
            receipt.mesh_pool_count = shared_meshes;
            receipt.creature_shared_mesh_handle_count = shared_meshes;
        }
    });
    info!(
        "Hearthling ready: stable {}, stage {}, LOD {}, palette {}, state {}, fur primitives {}",
        marker.stable_id.raw(),
        model.stage,
        model.lod(),
        visual.appearance.palette_family,
        state,
        fur_count,
    );
}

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
    let new_frame = frame.as_ref().is_some_and(|frame| frame.is_changed());
    let paused = ux.settings.paused;
    let dt = if paused { 0.0 } else { time.delta_secs() };
    let tick = frame
        .as_ref()
        .map_or(0, |f| f.current.authoritative_world_tick.raw());
    let step = clock.advance(tick, dt, paused);
    // One pass per published snapshot, shared by all visible residents.
    let carriers: BTreeSet<_> = frame
        .iter()
        .filter(|_| new_frame)
        .flat_map(|f| f.current.objects())
        .filter(|object| !object.consumed)
        .filter_map(|object| object.carried_by.map(|id| id.raw()))
        .collect();
    // World speech is already CPU-side authoritative state. Read once per
    // changed frame, never from requested vocal commands or translated text.
    #[cfg(feature = "gpu-runtime")]
    let utterances = if new_frame {
        runtime
            .as_ref()
            .map_or_else(Vec::new, |runtime| runtime.runtime.active_utterances())
    } else {
        Vec::new()
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let utterances = Vec::new();
    for (mut transform, mut visual, marker, mut coat) in &mut transforms {
        visual
            .feedback
            .advance(time.delta_secs(), ux.settings.paused);
        if new_frame {
            visual.gestation = 0.0;
            visual.carrying = carriers.contains(&marker.organism_id.raw());
            if let Some(frame) = frame.as_ref().filter(|frame| {
                frame.current.organism(marker.stable_id).is_some_and(|row| {
                    row.world_entity_id == marker.stable_id
                        && row.organism_id == marker.organism_id
                        && row.object.id == marker.stable_id
                        && row.object.organism_id == Some(marker.organism_id)
                        && row.object.kind == WorldObjectKind::Agent
                        && !row.object.consumed
                        && row.lifecycle.is_alive()
                })
            }) {
                let tick = frame.current.authoritative_world_tick.raw();
                if let Some(row) = frame.current.organism(marker.stable_id) {
                    visual.body_language.observe_row(row);
                    visual.gestation = gestation_progress(
                        row.pregnancy_due,
                        frame.current.authoritative_world_tick,
                    );
                    if let Some(stage) = stage_name(row, frame.current.authoritative_world_tick) {
                        visual.stage = stage;
                    }
                }
                let ingestion = frame
                    .current
                    .tick_summaries
                    .iter()
                    .filter_map(|summary| {
                        confirmed_ingestion_tick(summary, marker.organism_id, tick)
                    })
                    .max();
                let utterance = emitted_utterance_id(&utterances, marker.organism_id, tick);
                // The receipt is the authority: the nod/flinch fires only
                // for a receipt this row actually carries. No receipt means
                // no pulse â€” unknown stays unrendered, never a "nothing
                // felt" pose. A multi-kind receipt pulses once, for its
                // display kind; the debug readout keeps the full set.
                let care = frame.current.organism(marker.stable_id).and_then(|row| {
                    match &row.last_player_care {
                        alife_world::PresentationEvidence::Observed { value, .. } => value
                            .display_kind()
                            .map(|kind| (value.applied_tick.raw(), kind)),
                        alife_world::PresentationEvidence::Unknown => None,
                    }
                });
                visual.feedback.observe(ingestion, utterance, care);
                visual.familiarity = frame.current.organism(marker.stable_id).and_then(|row| {
                    match &row.familiarity {
                        alife_world::PresentationEvidence::Observed { value, .. } => {
                            Some(value.value)
                        }
                        alife_world::PresentationEvidence::Unknown => None,
                    }
                });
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
        let held = hand
            .as_ref()
            .is_some_and(|h| h.held == Some(marker.stable_id));
        let stroking = hand
            .as_ref()
            .is_some_and(|h| h.is_stroking(marker.stable_id));
        visual.body_language.carried_by_hand = held;
        visual.body_language.pet_stroke_active = stroking && !held;
        let wet_shake = coat
            .as_deref_mut()
            .is_some_and(fur::CoatWetness::take_wet_shake_trigger);
        visual.body_language.advance(
            dt,
            paused,
            wet_shake,
            !held && marker.animation != CreatureAnimationState::Sleeping,
        );
        visual.present(marker, &mut transform, step, dt, held);
        visual.hungry_ears_eligible = HungryEars::eligible(
            marker.expression,
            marker.animation,
            held,
            visual.motion.gait.is_some() || visual.carrying,
        );
        let hungry_idle =
            visual.hungry_ears_eligible && marker.expression == CreatureExpressionState::Hungry;
        visual.hungry_ears.advance(dt, paused, hungry_idle);
    }
    for (mut player, mut model) in &mut players {
        let Ok((_, mut visual, marker, _)) = transforms.get_mut(model.root) else {
            continue;
        };
        let next = if hand
            .as_ref()
            .is_some_and(|h| h.held == Some(marker.stable_id))
        {
            0
        } else if paused && !step.reset {
            model.state
        } else if let Some(gait) = visual.motion.gait {
            gait
        } else if marker.animation == CreatureAnimationState::Sleeping {
            2
        } else if visual.carrying {
            motion::HOLD
        } else if marker.animation == CreatureAnimationState::Moving {
            // A blocked Move is not a walking pose, and inter-tick frames must
            // not restart idle while the displayed creature is still moving.
            0
        } else if visual.feedback.ingestion_remaining > 0.0 {
            7
        } else if visual.feedback.care_remaining > 0.0 {
            match visual.feedback.last_care_kind {
                Some(kind) if kind.is_negative() => 4,
                _ => 11,
            }
        } else if visual.feedback.speech_remaining > 0.0 {
            10
        } else {
            match marker.expression {
                CreatureExpressionState::Afraid => 4,
                CreatureExpressionState::Pained => 5,
                CreatureExpressionState::Tired => 6,
                CreatureExpressionState::Hungry => 0,
                CreatureExpressionState::Curious => 14,
                CreatureExpressionState::Energized => 3,
                CreatureExpressionState::Neutral => {
                    if visual.familiarity.is_some_and(|v| v > 0.45) {
                        13
                    } else {
                        0
                    }
                }
            }
        };
        let next = if next < model.clips.len() { next } else { 0 };
        // Pause can retain a walking clip after the marker has returned to Idle.
        // Only the ordinary idle clip may display this ear cue.
        visual.hungry_ears_eligible &= next == 0;
        let seek = visual
            .motion
            .play(&mut player, &mut model, next, dt, marker.phase);
        visual.clip_phase = Some((next, seek));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pregnancy_shape_follows_the_saved_clock_and_clears_at_delivery() {
        use alife_core::Tick;
        let duration = alife_world::GESTATION_TICKS;
        let due = Some(Tick::new(duration + 10));
        assert_eq!(gestation_progress(due, Tick::new(10)), 0.0);
        assert_eq!(gestation_progress(due, Tick::new(10 + duration / 2)), 0.5);
        let waiting = Tick::new(20 + duration);
        assert_eq!(gestation_progress(due, waiting), 1.0);
        assert_eq!(gestation_progress(None, waiting), 0.0);
    }

    #[test]
    fn coat_detail_tracks_pixel_height_and_retains_each_side_of_the_cut() {
        let cuts = stage_art().lod_switch_distance_m;
        let lod = |span, height, size| model_lod(projected_distance(span, height, size), 1, cuts);
        assert_eq!(lod(10., 1080., 1.), 0);
        assert_eq!(lod(10., 1080., 0.56), 1);
        assert_eq!(lod(5., 1080., 0.56), 0);
        assert_eq!(lod(20., 2160., 1.), 0);
        assert_eq!(lod(20., 1080., 1.), 1);
        assert_eq!(lod(40., 1080., 1.), 2);
        for (i, cut) in cuts.into_iter().enumerate() {
            assert_eq!(model_lod(cut + 1., i, cuts), i);
            assert_eq!(model_lod(cut - 1., i + 1, cuts), i + 1);
        }
    }

    #[test]
    fn mane_grows_only_on_adult_males() {
        for stage in stage_art().stages.keys() {
            for male in [false, true] {
                let fur = neck_fur(male, stage);
                assert!(fur.is_finite() && fur.min_element() > 0.);
                assert_eq!(fur.z >= 1., male && stage == "Adult");
            }
        }
    }

    #[test]
    fn relaxed_lids_preserve_blinks_sleep_and_alert_gaze() {
        use CreatureAnimationState::{Curious, Idle, Sleeping};
        use CreatureExpressionState::{Afraid, Neutral, Tired};
        let rest = resting_lid_weight(0., Idle, Neutral);
        let tired = resting_lid_weight(0., Idle, Tired);
        assert!(0. < rest && rest < tired && tired < 0.3);
        assert_eq!(resting_lid_weight(rest, Idle, Neutral), rest);
        for sampled in [0., 0.06, 0.5, 1.] {
            assert_eq!(resting_lid_weight(sampled, Sleeping, Tired), sampled);
            assert_eq!(resting_lid_weight(sampled, Curious, Neutral), sampled);
            assert_eq!(resting_lid_weight(sampled, Idle, Afraid), sampled);
            if sampled >= tired {
                assert_eq!(resting_lid_weight(sampled, Idle, Tired), sampled);
            }
        }
    }

    #[test]
    fn shipping_clips_resample_hand_and_other_inherited_bone_scales() {
        let glb = include_bytes!("../../assets/creatures/hearthling/hearthling.glb");
        let json_bytes = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_bytes]).unwrap();
        for clip_name in CLIP_NAMES {
            let animation = gltf["animations"]
                .as_array()
                .unwrap()
                .iter()
                .find(|animation| animation["name"] == clip_name)
                .unwrap();
            let scaled_bones = animation["channels"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|channel| channel["target"]["path"] == "scale")
                .map(|channel| {
                    let node = channel["target"]["node"].as_u64().unwrap() as usize;
                    gltf["nodes"][node]["name"].as_str().unwrap()
                })
                .collect::<BTreeSet<_>>();
            // A missing track would let the post-animation multiplier accumulate,
            // including while a paused player resamples its current pose.
            for bone in ["Head", "Ear.L", "Ear.R", "Tail.01", "Palm.L", "Palm.R"] {
                assert!(
                    scaled_bones.contains(bone),
                    "{clip_name} must resample {bone} scale"
                );
            }
        }
    }

    #[test]
    fn world_heading_and_chosen_gaze_replace_animation_yaw_without_drift() {
        for yaw in [0.0, 0.7, -1.2, std::f32::consts::PI] {
            let forward = body_rotation(yaw) * Vec3::Z;
            assert!(forward.abs_diff_eq(Vec3::new(yaw.cos(), 0.0, yaw.sin()), 1e-6));
            let bind = Quat::from_rotation_x(0.05634);
            let chosen = head_rotation(bind * Quat::from_rotation_z(0.15), bind, yaw);
            let neck = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * bind.inverse();
            let gaze = body_rotation(0.0) * neck * chosen * Vec3::Y;
            assert!(gaze.abs_diff_eq(Vec3::new(yaw.cos(), 0.0, yaw.sin()), 1e-6));
            let nod_and_roll = Quat::from_rotation_x(0.35) * Quat::from_rotation_y(0.15);
            let once = head_rotation(bind * nod_and_roll, bind, yaw);
            let twice = head_rotation(once, bind, yaw);
            let expected = bind * Quat::from_rotation_z(yaw) * nod_and_roll;
            assert!(once.abs_diff_eq(expected, 1e-6));
            assert!(once.dot(twice).abs() > 0.999999);
        }
    }

    #[test]
    fn renderless_preflight_retains_the_organism_root_without_an_asset_server() {
        let mut world = World::new();
        let root = world.spawn(Transform::default()).id();
        spawn(&mut world, root, CreatureAppearanceGenome::default());
        assert!(world.get::<Transform>(root).is_some());
        assert!(world.get::<HearthlingVisual>(root).is_none());
    }

    #[test]
    fn drive_body_language_responds_to_cold_heat_pain_wet_shake_pet_and_hand_carry() {
        let mut body = BodyLanguage::default();
        assert_eq!(
            body.model_pose(CreatureAnimationState::Idle, false, 0.0),
            (Vec3::ZERO, Quat::IDENTITY)
        );

        // Cold shiver tremor & hunched posture.
        body.cold_intensity = 0.85;
        body.advance(0.017, false, false, true);
        let (cold_offset, cold_rot) = body.model_pose(CreatureAnimationState::Idle, false, 0.0);
        assert!(cold_offset.x.abs() > 0.0 && cold_rot != Quat::IDENTITY);
        let cold_ear = body.bone_rotation(
            Quat::IDENTITY,
            ExpressionBone::Ear(1.0),
            CreatureAnimationState::Idle,
        );
        assert_ne!(cold_ear, Quat::IDENTITY);
        body.cold_intensity = 0.0;

        // Heat sprawled stance & panting head bob.
        body.heat_intensity = 0.9;
        body.advance(0.05, false, false, true);
        let (heat_offset, _) = body.model_pose(CreatureAnimationState::Idle, false, 0.0);
        assert!(heat_offset.y < -0.02);
        let heat_head = body.bone_rotation(
            Quat::IDENTITY,
            ExpressionBone::Head,
            CreatureAnimationState::Idle,
        );
        assert_ne!(heat_head, Quat::IDENTITY);
        body.heat_intensity = 0.0;

        // Pain recoil hop + favoring limp while moving.
        body.recoil_remaining = RECOIL_HOP_SECONDS * 0.5;
        body.limp_intensity = 0.8;
        let (hop_offset, _) = body.model_pose(CreatureAnimationState::Moving, true, 0.25);
        assert!(hop_offset.y > 0.15);
        body.recoil_remaining = 0.0;
        let (limp_offset, limp_rot) = body.model_pose(CreatureAnimationState::Moving, true, 0.25);
        assert!(limp_offset.y < 0.0 && limp_rot != Quat::IDENTITY);
        body.limp_intensity = 0.0;

        // Wet dog-shake starts once and stops advancing while paused.
        body.advance(0.05, false, true, true);
        assert!(body.wet_shake_just_started);
        assert!(body.wet_shake_remaining > 0.0);
        let remaining = body.wet_shake_remaining;
        body.advance(0.10, true, false, true);
        assert!(!body.wet_shake_just_started);
        assert_eq!(body.wet_shake_remaining, remaining);

        // Pet stroke triggers reactive ear-wiggle; hand carry tucks and sways.
        body.wet_shake_remaining = 0.0;
        body.pet_stroke_active = true;
        body.advance(0.05, false, false, true);
        let ear_l = body.bone_rotation(
            Quat::IDENTITY,
            ExpressionBone::Ear(1.0),
            CreatureAnimationState::Idle,
        );
        let ear_r = body.bone_rotation(
            Quat::IDENTITY,
            ExpressionBone::Ear(-1.0),
            CreatureAnimationState::Idle,
        );
        assert_ne!(ear_l, ear_r);

        body.carried_by_hand = true;
        let (carry_offset, carry_rot) = body.model_pose(CreatureAnimationState::Idle, false, 0.0);
        assert!(carry_offset.y > 0.0 && carry_rot != Quat::IDENTITY);
    }
}
