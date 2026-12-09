//! Approved Blender character, projected onto existing organism identities.
use super::*;
use bevy::{camera::primitives::Aabb, gltf::Gltf, prelude::*, scene::SceneInstanceReady};

const PATH: &str = "creatures/hearthling/hearthling.glb";
const SKINNED_BOUND_HALF_EXTENT: f32 = 3.0;
pub(super) const LOCAL_BOUNDS: CreatureVisualBounds =
    CreatureVisualBounds::new([-0.85, 0.0, -0.45], [0.85, 2.61, 0.9]);

// export_hearthling.py: each foot travels from -0.36 to +0.36 model units.
// Two steps cover 1.44 units per 24-frame cycle. The GLB contains three cycles,
// sampled at 24 fps starting at frame 1, rather than at time zero.
const WALK_CYCLE_DISTANCE: f32 = 1.44;
const WALK_CLIP_START: f32 = 1.0 / 24.0;
const WALK_CLIP_SECONDS: f32 = 3.0;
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
const COAT_TINTS: [[f32; 3]; 6] = [
    [1.0, 1.0, 1.0],
    [0.76, 1.06, 1.28],
    [1.18, 0.86, 0.76],
    [0.87, 0.86, 1.24],
    [0.86, 1.13, 0.83],
    [1.16, 1.03, 0.78],
];
const COAT_MATERIAL_NAMES: [&str; 2] = [
    "Hearthling | vertex-colored coat",
    "Hearthling | warm ochre",
];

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
        // applied tick than the last one shown. No receipt means no pulse —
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

fn advance_walk(distance: f32, forward_scale: f32, seconds: f32) -> f32 {
    (seconds + distance / (WALK_CYCLE_DISTANCE * forward_scale)).rem_euclid(WALK_CLIP_SECONDS)
}

#[derive(Resource, Default)]
struct SharedHearthlingAssets {
    graph: Option<(Handle<AnimationGraph>, Vec<AnimationNodeIndex>)>,
    coats: BTreeMap<(bevy::asset::AssetId<StandardMaterial>, usize), Handle<StandardMaterial>>,
}

impl SharedHearthlingAssets {
    fn coat(
        &mut self,
        source: &Handle<StandardMaterial>,
        palette_family: u8,
        materials: &mut Assets<StandardMaterial>,
    ) -> Handle<StandardMaterial> {
        let palette = usize::from(palette_family) % COAT_TINTS.len();
        if palette == 0 {
            return source.clone();
        }
        self.coats
            .entry((source.id(), palette))
            .or_insert_with(|| {
                let mut material = materials.get(source).expect("loaded glTF material").clone();
                let color = material.base_color.to_linear();
                let tint = COAT_TINTS[palette];
                material.base_color = Color::linear_rgba(
                    color.red * tint[0],
                    color.green * tint[1],
                    color.blue * tint[2],
                    color.alpha,
                );
                materials.add(material)
            })
            .clone()
    }
}

#[derive(Component)]
pub(super) struct HearthlingVisual {
    appearance: CreatureAppearanceGenome,
    previous_position: Vec3,
    walk_seconds: f32,
    moved: bool,
    feedback: OutcomeFeedback,
    /// Decayed familiarity value from the last frame sync, in [-1, 1].
    /// `None` means the row carries no record — unknown, so the creature
    /// stands in its default pose. A standing value, not an event: it is
    /// re-read every changed frame and never pulses or latches.
    familiarity: Option<f32>,
    hungry_ears: HungryEars,
    hungry_ears_eligible: bool,
}

impl HearthlingVisual {
    pub(super) fn capture_feedback(&self) -> serde_json::Value {
        serde_json::json!({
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
    let scene = server.load(GltfAssetLabel::Scene(0).from_asset(PATH));
    let gltf: Handle<Gltf> = server.load(PATH);
    let previous_position = world.get::<Transform>(root).unwrap().translation;
    world.entity_mut(root).insert((
        HearthlingVisual {
            appearance,
            previous_position,
            walk_seconds: 0.0,
            moved: false,
            feedback: OutcomeFeedback::default(),
            familiarity: None,
            hungry_ears: HungryEars::default(),
            hungry_ears_eligible: false,
        },
        HearthlingSource(gltf),
    ));
    world
        .spawn((
            Name::new("Approved Hearthling skinned scene"),
            SceneRoot(scene),
            Transform::default(),
            ChildOf(root),
        ))
        .observe(ready);
}

#[derive(Component)]
struct HearthlingSource(Handle<Gltf>);

#[derive(Component)]
pub(super) struct InheritedBoneScale(Vec3);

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
    // when wary. Unknown means no history, so no offset — a stranger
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

fn body_rotation(world_yaw: f32) -> Quat {
    // World yaw zero faces +X; the exported character faces +Z.
    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - world_yaw)
}

fn head_rotation(sampled: Quat, world_head_yaw: f32) -> Quat {
    // Keep the authored nod/roll, replacing its idle yaw with the chosen gaze.
    let twist = Quat::from_xyzw(0.0, sampled.y, 0.0, sampled.w).normalize();
    (sampled * twist.inverse()) * Quat::from_rotation_y(-world_head_yaw)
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
                ExpressionBone::Head => head_rotation(transform.rotation, marker.head_yaw),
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
            transform.rotation = outcome_rotation(
                expression,
                bone.part,
                &visual.feedback,
                visual.familiarity,
                marker.animation,
            );
        }
    }
}

pub(super) fn apply_inherited_proportions(mut bones: Query<(&mut Transform, &InheritedBoneScale)>) {
    // All three authored clips sample scale on these bones, including at speed zero.
    // Apply the inherited multiplier after animation has restored the sampled scale.
    for (mut transform, scale) in &mut bones {
        transform.scale *= scale.0;
    }
}

pub(super) fn scale(appearance: CreatureAppearanceGenome) -> Vec3 {
    let mass = f32::from(appearance.body_mass_trait)
        / f32::from(alife_world::CREATURE_APPEARANCE_GENE_BUCKETS - 1);
    Vec3::new(0.60 + mass * 0.14, 0.67 + mass * 0.08, 0.62 + mass * 0.10)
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
        CreatureAnimationState::Moving => 1,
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
        &HearthlingSource,
        &HearthlingVisual,
        &Fvr04ProductionCreatureVisualMarker,
    )>,
    gltfs: Res<Assets<Gltf>>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut shared: ResMut<SharedHearthlingAssets>,
    mut players: Query<&mut AnimationPlayer>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Ok(parent) = parents.get(event.entity) else {
        return;
    };
    let root = parent.parent();
    let Ok((source, visual, marker)) = roots.get(root) else {
        return;
    };
    let Some(gltf) = gltfs.get(&source.0) else {
        return;
    };
    let (graph, clips) = shared
        .graph
        .get_or_insert_with(|| {
            let (graph, clips) = AnimationGraph::from_clips(
                [
                    "Hearthling_CuriousIdle",
                    "Hearthling_Walk",
                    "Hearthling_Sleep",
                ]
                .map(|name| gltf.named_animations[name].clone()),
            );
            (graphs.add(graph), clips)
        })
        .clone();
    let state = clip(marker.animation);
    // Revision 9 reuses the historical brow slot for the polished nose.
    // Keep it, the eyes, mouth and tongue on their original shared materials.
    // Cream markings inside the coat's COLOR_0 still receive its existing tint.
    let coat_materials = COAT_MATERIAL_NAMES.map(|name| gltf.named_materials[name].id());
    let inherited_hands = hand_scale(visual.appearance);
    let mut mesh_count = 0;
    for entity in children.iter_descendants(event.entity) {
        if let Ok(name) = names.get(entity) {
            let part = match name.as_str() {
                "head" => Some(ExpressionBone::Head),
                "ear.L" => Some(ExpressionBone::Ear(1.0)),
                "ear.R" => Some(ExpressionBone::Ear(-1.0)),
                // Closure angles are authored in scripts/hearthling_eyes.py.
                "lid_upper.L" | "lid_upper.R" => Some(ExpressionBone::Lid(1.07)),
                "lid_lower.L" | "lid_lower.R" => Some(ExpressionBone::Lid(-1.02)),
                _ => None,
            };
            if let (Some(part), Ok(transform)) = (part, transforms.get(entity)) {
                commands.entity(entity).insert(HearthlingPoseBone {
                    root,
                    part,
                    bind_rotation: transform.rotation,
                });
            }
            let ear = f32::from(visual.appearance.ear_muzzle_trait) / 15.0;
            let tail = f32::from(visual.appearance.tail_trait) / 15.0;
            let scale = match name.as_str() {
                "ear.L" | "ear.R" => Some(Vec3::new(1.0, 0.85 + ear * 0.30, 1.0)),
                "head" => Some(Vec3::new(0.94 + ear * 0.12, 1.0, 1.0)),
                "tail.00" => Some(Vec3::splat(0.90 + tail * 0.20)),
                "hand.L" | "hand.R" if inherited_hands != Vec3::ONE => Some(inherited_hands),
                _ => None,
            };
            if let Some(scale) = scale {
                commands.entity(entity).insert(InheritedBoneScale(scale));
            }
        }
        if let Ok(mut player) = players.get_mut(entity) {
            player
                .play(clips[state])
                .repeat()
                .set_seek_time(marker.phase % 3.0)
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
        if let Ok(handle) = mesh_materials.get(entity) {
            mesh_count += 1;
            // Authored translation/scale limits plus inherited proportions bound
            // the skin within radius 2.815, even with unrestricted bone rotations.
            // Keep margin without the old oversized box; see test_hearthling_skin_bounds.py.
            commands.entity(entity).insert(Aabb::from_min_max(
                Vec3::splat(-SKINNED_BOUND_HALF_EXTENT),
                Vec3::splat(SKINNED_BOUND_HALF_EXTENT),
            ));
            if coat_materials.contains(&handle.0.id()) {
                let replacement =
                    shared.coat(&handle.0, visual.appearance.palette_family, &mut materials);
                commands.entity(entity).insert(MeshMaterial3d(replacement));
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
        "Hearthling ready: stable {}, palette {}, state {}",
        marker.stable_id.raw(),
        visual.appearance.palette_family,
        state
    );
}

pub(super) fn animate(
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
    )>,
) {
    let new_frame = frame.as_ref().is_some_and(|frame| frame.is_changed());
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
    for (mut transform, mut visual, marker) in &mut transforms {
        visual
            .feedback
            .advance(time.delta_secs(), ux.settings.paused);
        if new_frame {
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
                // no pulse — unknown stays unrendered, never a "nothing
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
                visual.familiarity = None;
            }
        } else if frame.is_none() {
            visual.feedback.cancel_active_care();
            visual.familiarity = None;
        }
        // World ticks supply targets; render frames supply the visible stride.
        // Only the display transform is smoothed, never the organism position.
        let target = marker.base_translation;
        let blend = 1.0 - (-30.0 * time.delta_secs().min(0.1)).exp();
        if !ux.settings.paused {
            transform.translation.x =
                visual.previous_position.x + (target.x - visual.previous_position.x) * blend;
            transform.translation.z =
                visual.previous_position.z + (target.z - visual.previous_position.z) * blend;
            if Vec2::new(
                target.x - transform.translation.x,
                target.z - transform.translation.z,
            )
            .length_squared()
                < 0.000001
            {
                transform.translation.x = target.x;
                transform.translation.z = target.z;
            }
        }
        let delta = transform.translation - visual.previous_position;
        visual.previous_position = transform.translation;
        let distance = Vec2::new(delta.x, delta.z).length();
        visual.moved = !ux.settings.paused
            && distance > f32::EPSILON
            && !hand
                .as_ref()
                .is_some_and(|h| h.held == Some(marker.stable_id));
        visual.hungry_ears_eligible = HungryEars::eligible(
            marker.expression,
            marker.animation,
            hand.as_ref()
                .is_some_and(|h| h.held == Some(marker.stable_id)),
            visual.moved,
        );
        let hungry_idle =
            visual.hungry_ears_eligible && marker.expression == CreatureExpressionState::Hungry;
        visual
            .hungry_ears
            .advance(time.delta_secs(), ux.settings.paused, hungry_idle);
        if visual.moved {
            visual.walk_seconds = advance_walk(
                distance,
                transform.scale.z.abs().max(f32::EPSILON),
                visual.walk_seconds,
            );
        }
        // Turning in place is a real action too. Heading must never be
        // inferred from displacement, which can be blocked or sideways.
        transform.rotation = body_rotation(marker.body_yaw);
    }
    for (mut player, mut model) in &mut players {
        let Ok((_, mut visual, marker)) = transforms.get_mut(model.root) else {
            continue;
        };
        // Actual displacement can outlast a selected Move action (or be blocked
        // despite it). Pose cadence follows the presented world displacement.
        let next = if hand
            .as_ref()
            .is_some_and(|h| h.held == Some(marker.stable_id))
        {
            0
        } else if ux.settings.paused {
            model.state
        } else if visual.moved {
            1
        } else if marker.animation == CreatureAnimationState::Moving {
            // A blocked Move is not a walking pose, and inter-tick frames must
            // not restart idle while the displayed creature is still moving.
            0
        } else {
            clip(marker.animation)
        };
        // Pause can retain a walking clip after the marker has returned to Idle.
        // Only the ordinary idle clip may display this ear cue.
        visual.hungry_ears_eligible &= next == 0;
        if next != model.state {
            player.stop_all();
            player
                .play(model.clips[next])
                .repeat()
                .set_seek_time(marker.phase % 3.0);
            model.state = next;
        }
        let speed = if ux.settings.paused {
            0.0
        } else {
            ux.animation_speed
        };
        for (_, active) in player.playing_animations_mut() {
            if next == 1 {
                // Seeking prevents clock time, frame rate, and simulation speed
                // from advancing the feet a second time after world movement.
                active
                    .set_speed(0.0)
                    .set_seek_time(WALK_CLIP_START + visual.walk_seconds);
            } else {
                active.set_speed(speed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_gene_buckets_reuse_a_bounded_material_pool_without_changing_sources() {
        let mut materials = Assets::<StandardMaterial>::default();
        let original = StandardMaterial {
            base_color: Color::linear_rgba(0.8, 0.6, 0.4, 0.9),
            perceptual_roughness: 0.72,
            ..default()
        };
        let sources = [
            materials.add(original.clone()),
            materials.add(original.clone()),
        ];
        let mut shared = SharedHearthlingAssets::default();
        let mut handles = BTreeMap::new();
        for _ in 0..64 {
            for gene in 0..alife_world::CREATURE_APPEARANCE_GENE_BUCKETS {
                for source in &sources {
                    let handle = shared.coat(source, gene, &mut materials);
                    let key = (source.id(), usize::from(gene) % COAT_TINTS.len());
                    if let Some(previous) = handles.insert(key, handle.clone()) {
                        assert_eq!(previous, handle);
                    }
                    if key.1 == 0 {
                        assert_eq!(&handle, source);
                    }
                    let tinted = materials.get(&handle).unwrap();
                    assert_eq!(tinted.perceptual_roughness, original.perceptual_roughness);
                    assert_eq!(tinted.base_color.to_linear().alpha, 0.9);
                }
            }
        }
        assert_eq!(shared.coats.len(), 2 * (COAT_TINTS.len() - 1));
        assert_eq!(materials.len(), 2 * COAT_TINTS.len());
        for source in sources {
            assert_eq!(
                materials.get(&source).unwrap().base_color,
                original.base_color
            );
        }
    }

    #[test]
    fn shipping_clips_resample_hand_and_other_inherited_bone_scales() {
        let glb = include_bytes!("../../assets/creatures/hearthling/hearthling.glb");
        let json_bytes = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let gltf: serde_json::Value = serde_json::from_slice(&glb[20..20 + json_bytes]).unwrap();
        for clip_name in [
            "Hearthling_CuriousIdle",
            "Hearthling_Walk",
            "Hearthling_Sleep",
        ] {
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
            for bone in ["head", "ear.L", "ear.R", "tail.00", "hand.L", "hand.R"] {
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
            let chosen = head_rotation(Quat::from_rotation_y(0.15), yaw);
            let gaze = body_rotation(0.0) * chosen * Vec3::Z;
            assert!(gaze.abs_diff_eq(Vec3::new(yaw.cos(), 0.0, yaw.sin()), 1e-6));
            let nod = Quat::from_rotation_x(0.35) * Quat::from_rotation_y(0.15);
            let once = head_rotation(nod, yaw);
            let twice = head_rotation(once, yaw);
            assert!(once.abs_diff_eq(twice, 1e-6));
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
}
