//! Saved visual families follow the authoritative organism and movement state.
use std::sync::Arc;
pub(in crate::production_voxel_renderer) mod birth;
pub(in crate::production_voxel_renderer) mod kiln;
mod muzzle;
mod stride;
use super::*;
use bevy_ferracotta::{
    ferracotta_core::{AnimationActivity, CreatureBlueprint, CreatureFormId as Form, SpineSdf},
    CreatureAnimationDriver as Driver, CreatureBlueprintComponent as Skin, CreatureExpression as Expression,
    FerracottaPresentation, RenderTier,
};
use std::{io::Read, path::Path};

const MAX_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Resource)]
struct Wardrobe(Vec<Family>);
#[derive(Clone)]
struct Family {
    adult: Arc<CreatureBlueprint>,
    scale: f32,
}
#[derive(Component)]
struct Dressed {
    family: Family,
    form: Form,
}

impl Family {
    fn new(mut adult: CreatureBlueprint) -> Result<Self, String> {
        adult.validate().map_err(|e| e.to_string())?;
        if adult.variants.is_none() {
            adult.auto_generate_variants();
        }
        adult.validate().map_err(|e| e.to_string())?;
        Ok(Self::from_forms(Arc::new(adult)))
    }
    fn from_forms(adult: Arc<CreatureBlueprint>) -> Self {
        // Fit the adult once. Keep the proportions the artist chose for the
        // other forms, including creatures with imported geometry.
        let sdf = SpineSdf::from_blueprint(&adult);
        let height = sdf.nodes().iter().map(|n| n.position[1] + n.radius * n.stretch[1]).fold(0.0_f32, f32::max);
        let relative = if adult.name == "Kilnkin" { 0.70 } else { 1.0 };
        Self { adult, scale: (1.05 / height.max(0.1)).clamp(0.40, 1.45) * relative }
    }
    fn form(&self, id: Form) -> CreatureBlueprint {
        let variants = self.adult.variants.as_ref().expect("five validated forms");
        let mut bp = match id {
            Form::AdultFemale => (*self.adult).clone(),
            Form::Baby => (*variants.baby).clone(),
            Form::AdultMale => (*variants.male).clone(),
            Form::Pregnant => (*variants.pregnant).clone(),
            Form::Elder => (*variants.elder).clone(),
        };
        bp.variants = None;
        bp
    }
}
fn choose(stage: &str, pregnant: bool, male: bool) -> Form {
    match stage {
        "Baby" | "Child" => Form::Baby,
        _ if pregnant => Form::Pregnant,
        "Elder" => Form::Elder,
        _ if male => Form::AdultMale,
        _ => Form::AdultFemale,
    }
}
fn load(path: &Path) -> Result<Wardrobe, String> {
    let preset = path.to_str().and_then(CreatureBlueprint::starter);
    if let Some(bp) = preset {
        return Ok(Wardrobe(vec![Family::new(bp)?]));
    }
    let mut paths = if path.is_dir() {
        // Preserve family indices in existing JSON libraries, including Studio
        // bundles that also contain a card and ordinary PNG previews.
        let (json, cards): (Vec<_>, Vec<_>) = std::fs::read_dir(path)
            .map_err(|e| e.to_string())?
            .flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("json") || ext.eq_ignore_ascii_case("png"))
            })
            .partition(|p| p.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("json")));
        if json.is_empty() {
            cards
        } else {
            json
        }
    } else {
        vec![path.to_owned()]
    };
    paths.sort();
    if paths.is_empty() || paths.len() > 32 {
        return Err("Choose 1 to 32 Ferracotta JSON blueprints or editable PNG cards".into());
    }
    let mut left = MAX_BYTES;
    let mut families = Vec::new();
    for file in paths {
        let f = std::fs::File::open(&file).map_err(|e| e.to_string())?;
        if !f.metadata().map_err(|e| e.to_string())?.is_file() {
            return Err("Expected a regular Ferracotta file".into());
        }
        let mut bytes = Vec::new();
        f.take(left + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        left = left.checked_sub(bytes.len() as u64).ok_or("Ferracotta skins exceed 128 MiB")?;
        let skin = Skin::from_bytes(&bytes).map_err(|e| format!("{} â€¢ {e}", file.display()))?;
        families.push(Family::new(skin.blueprint)?);
    }
    Ok(Wardrobe(families))
}
fn kilnkin() -> &'static CreatureBlueprint {
    static TEMPLATE: std::sync::OnceLock<CreatureBlueprint> = std::sync::OnceLock::new();
    TEMPLATE
        .get_or_init(|| Skin::from_bytes(include_bytes!("../../../assets/creatures/kilnkin.json")).unwrap().blueprint)
}

pub(super) fn install(app: &mut App) {
    let source = std::env::var_os("ALIFE_FERRACOTTA_SKIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("ALIFE_FORGE_SKIN").filter(|v| !v.is_empty()));
    let library = source.and_then(|source| load(Path::new(&source)).map_err(|e| warn!("{e}")).ok());
    app.insert_resource(library.unwrap_or_else(|| {
        let bp = kilnkin();
        Wardrobe(
            [
                ([202, 99, 53], [156, 73, 45], [255, 227, 179]),
                ([220, 182, 138], [155, 104, 75], [255, 240, 210]),
                ([143, 91, 73], [99, 61, 52], [243, 193, 146]),
                ([157, 151, 142], [96, 91, 91], [244, 226, 199]),
            ]
            .map(|(base, tips, belly)| {
                let mut variant = bp.clone();
                variant.coat.primary_rgb = base;
                variant.coat.secondary_rgb = tips;
                variant.coat.accent_rgb = belly;
                Family::new(variant).expect("bundled Kilnkin")
            })
            .into(),
        )
    }));
    kiln::install(app);
    birth::install(app);
    muzzle::install(app);
    app.add_systems(PostUpdate, project.after(super::animate).before(FerracottaPresentation))
        .add_systems(
            PostUpdate,
            hand_contact
                .after(FerracottaPresentation)
                .after(creature_grounding::ground_creatures)
                .before(god_hand::animate),
        )
        .add_systems(PostUpdate, prewarm_impending_forms.after(FerracottaPresentation).after(muzzle::MuzzleSystems));
}

const MAX_PREWARM_UPLOADS_PER_FRAME: usize = 2;
const MAX_PREWARM_READY_CHECKS_PER_FRAME: usize = 4;
const MAX_PREWARM_DIGEST_CACHE: usize = 256;
const MAX_PREWARM_DONE_CACHE: usize = 1024;
const GAMEPLAY_TIERS: [RenderTier; 3] = [RenderTier::Near, RenderTier::Mid, RenderTier::Far];

pub(in crate::production_voxel_renderer) fn clear_scene_cache(world: &mut World) {
    if let Some(mut cache) = world.get_resource_mut::<bevy_ferracotta::CreatureMeshCache>() {
        cache.clear();
    }
    if let Some(mut bound) = world.get_resource_mut::<muzzle::BoundMuzzles>() {
        bound.clear_cache();
    }
}

#[derive(Default)]
struct PrewarmState {
    generation: u64,
    // Maps live `Arc<CreatureBlueprint>` pointers to their full 5-form digest
    // (ABA-safe via `Weak::upgrade`) so loaded saves with separate `Arc`s for
    // identical coats deduplicate cleanly.
    digests: std::collections::HashMap<usize, (std::sync::Weak<CreatureBlueprint>, [u8; 32])>,
    done: std::collections::HashSet<([u8; 32], Form, RenderTier)>,
}

impl PrewarmState {
    fn sync_generation(&mut self, generation: u64) {
        if self.generation != generation {
            self.generation = generation;
            self.done.clear();
            self.digests.retain(|_, (weak, _)| weak.strong_count() > 0);
        }
    }

    fn family_digest(&mut self, adult: &Arc<CreatureBlueprint>) -> ([u8; 32], bool) {
        let ptr = Arc::as_ptr(adult) as usize;
        if let Some((_, digest)) =
            self.digests.get(&ptr).filter(|(weak, _)| weak.upgrade().is_some_and(|prev| Arc::ptr_eq(&prev, adult)))
        {
            return (*digest, false);
        }
        if self.digests.len() >= MAX_PREWARM_DIGEST_CACHE {
            self.digests.retain(|_, (weak, _)| weak.strong_count() > 0);
            if self.digests.len() >= MAX_PREWARM_DIGEST_CACHE {
                self.digests.clear();
            }
        }
        let digest = adult.digest();
        self.digests.insert(ptr, (Arc::downgrade(adult), digest));
        (digest, true)
    }

    fn is_done(&self, digest: [u8; 32], form: Form, tier: RenderTier) -> bool {
        self.done.contains(&(digest, form, tier))
    }

    fn mark_done(&mut self, digest: [u8; 32], form: Form, tier: RenderTier) {
        if self.done.len() >= MAX_PREWARM_DONE_CACHE {
            self.done.clear();
        }
        self.done.insert((digest, form, tier));
    }
}

fn impending_forms(form: Form, male: bool) -> &'static [Form] {
    match form {
        Form::Baby if male => &[Form::AdultMale],
        Form::Baby => &[Form::AdultFemale, Form::Pregnant],
        Form::AdultFemale => &[Form::Pregnant, Form::Elder],
        Form::AdultMale => &[Form::Elder],
        Form::Pregnant => &[Form::AdultFemale, Form::Elder],
        Form::Elder if male => &[],
        Form::Elder => &[Form::Pregnant],
    }
}

#[derive(bevy::ecs::system::SystemParam)]
struct PrewarmContext<'w, 's> {
    opening: Option<Res<'w, island::Opening>>,
    studio: Option<Res<'w, bevy_ferracotta::StudioSession>>,
    kiln: Option<Res<'w, kiln::Kiln>>,
    frame: Option<Res<'w, LiveBrainPresentationFrameResource>>,
    config: Option<Res<'w, bevy_ferracotta::CreatureRuntimeConfig>>,
    registry: Option<Res<'w, bevy_ferracotta::CreaturePartRegistry>>,
    cache: Option<ResMut<'w, bevy_ferracotta::CreatureMeshCache>>,
    meshes: ResMut<'w, Assets<Mesh>>,
    bound_muzzles: Option<ResMut<'w, muzzle::BoundMuzzles>>,
    state: Local<'s, PrewarmState>,
}

type PrewarmActor<'a> = (
    &'a Fvr04ProductionCreatureVisualMarker,
    &'a HearthlingVisual,
    &'a Dressed,
    &'a bevy_ferracotta::CreatureVisualRig,
    Option<&'a RenderTier>,
    Ref<'a, Skin>,
);

struct PrewarmStep<'a> {
    base_config: bevy_ferracotta::ferracotta_core::MeshConfig,
    catalog: &'a bevy_ferracotta::ferracotta_core::PartCatalog,
    cache: &'a mut bevy_ferracotta::CreatureMeshCache,
    meshes: &'a mut Assets<Mesh>,
    bound_muzzles: Option<&'a mut muzzle::BoundMuzzles>,
    state: &'a mut PrewarmState,
    uploads: usize,
    checks: usize,
}

impl PrewarmStep<'_> {
    fn try_target(&mut self, family: &Family, form: Form, tier: RenderTier) -> bool {
        let (digest, hashed) = self.state.family_digest(&family.adult);
        if self.state.is_done(digest, form, tier) {
            if hashed {
                self.checks += 1;
                return self.checks >= MAX_PREWARM_READY_CHECKS_PER_FRAME;
            }
            return false;
        }
        let bp = family.form(form);
        let settings = tier.mesh_config(self.base_config);
        match self.cache.prewarm_blueprint(&bp, settings, self.catalog) {
            bevy_ferracotta::PrewarmStatus::Ready => {
                let muzzle_ready = if let Some(bound) = self.bound_muzzles.as_deref_mut() {
                    let remaining = MAX_PREWARM_UPLOADS_PER_FRAME.saturating_sub(self.uploads);
                    let (added, done) = muzzle::prewarm_form(&bp, self.cache, bound, self.meshes, remaining);
                    self.uploads += added;
                    done
                } else {
                    true
                };
                if muzzle_ready {
                    self.state.mark_done(digest, form, tier);
                }
                self.checks += 1;
                !muzzle_ready
                    || self.uploads >= MAX_PREWARM_UPLOADS_PER_FRAME
                    || self.checks >= MAX_PREWARM_READY_CHECKS_PER_FRAME
            }
            bevy_ferracotta::PrewarmStatus::Skipped => {
                self.state.mark_done(digest, form, tier);
                self.checks += 1;
                self.checks >= MAX_PREWARM_READY_CHECKS_PER_FRAME
            }
            bevy_ferracotta::PrewarmStatus::Scheduled | bevy_ferracotta::PrewarmStatus::Busy => true,
        }
    }
}

fn prewarm_impending_forms(ctx: PrewarmContext, actors: Query<PrewarmActor<'_>>) {
    let PrewarmContext {
        opening,
        studio,
        kiln,
        frame,
        config,
        registry,
        cache,
        mut meshes,
        mut bound_muzzles,
        mut state,
    } = ctx;
    if registry.as_ref().is_some_and(|r| r.is_changed()) {
        state.done.clear();
    }
    if opening.is_some() {
        return;
    }
    if studio.as_deref().is_some_and(bevy_ferracotta::StudioSession::is_open)
        || kiln.as_deref().is_some_and(kiln::Kiln::active)
    {
        if let Some(mut cache) = cache.filter(|c| c.prewarm_busy()) {
            cache.clear_prewarm();
        }
        return;
    }
    let (Some(config), Some(registry), Some(mut cache)) = (config, registry, cache) else {
        return;
    };
    state.sync_generation(cache.generation());
    if actors.iter().any(|(.., skin)| skin.is_changed()) {
        return;
    }
    let uploads = cache.drain_prewarm(&mut meshes, MAX_PREWARM_UPLOADS_PER_FRAME);
    if uploads >= MAX_PREWARM_UPLOADS_PER_FRAME
        || cache.prewarm_busy()
        || bevy::tasks::AsyncComputeTaskPool::try_get().is_none()
    {
        return;
    }

    let mut living = Vec::new();
    for (marker, visual, dressed, rig, tier_comp, _) in &actors {
        if matches!(rig.tier, RenderTier::Studio | RenderTier::Interactive | RenderTier::Auto) {
            continue;
        }
        if let Some(frame) = frame.as_deref() {
            let alive = frame.current.organism(marker.stable_id).is_some_and(|row| {
                row.organism_id == marker.organism_id && row.lifecycle.is_alive() && !row.object.consumed
            });
            if !alive {
                continue;
            }
        }
        let male = visual.appearance.sex() == alife_world::AppearanceSex::Male;
        let is_auto = tier_comp.copied().unwrap_or_default() == RenderTier::Auto;
        living.push((&dressed.family, dressed.form, male, rig.tier, is_auto));
    }

    let mut step = PrewarmStep {
        base_config: config.mesh_config,
        catalog: &registry.catalog,
        cache: &mut cache,
        meshes: &mut meshes,
        bound_muzzles: bound_muzzles.as_deref_mut(),
        state: &mut state,
        uploads,
        checks: 0,
    };

    // Pass 1 & Pass 2: primary then secondary impending forms at each creature's current tier.
    for priority in 0..2 {
        for &(family, form, male, current_tier, _) in &living {
            let Some(&target_form) = impending_forms(form, male).get(priority) else { continue };
            if step.try_target(family, target_form, current_tier) {
                return;
            }
        }
    }

    // Pass 3: remaining gameplay tiers for `RenderTier::Auto` creatures while headroom allows.
    if !step.cache.has_tier_prewarm_headroom() {
        return;
    }
    for &(family, form, male, current_tier, is_auto) in &living {
        if !is_auto {
            continue;
        }
        for target_form in impending_forms(form, male).iter().copied().chain(std::iter::once(form)) {
            for alt_tier in GAMEPLAY_TIERS {
                if alt_tier == current_tier {
                    continue;
                }
                if step.try_target(family, target_form, alt_tier) {
                    return;
                }
                if !step.cache.has_tier_prewarm_headroom() {
                    return;
                }
            }
        }
    }
}

fn saved_family(world: &World, root: Entity) -> Option<Family> {
    let id = world.get::<Fvr04ProductionCreatureVisualMarker>(root)?.organism_id;
    let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>()?.runtime.world();
    let form = live.island_dressing_state()?.clay_forms.get(&id.raw())?;
    form.variants.as_ref().map(|_| Family::from_forms(form.clone()))
}

pub(super) fn attach(world: &mut World, root: Entity, appearance: CreatureAppearanceGenome) -> bool {
    let Some(family) = saved_family(world, root).or_else(|| {
        let library = world.get_resource::<Wardrobe>()?;
        Some(library.0[usize::from(appearance.species_archetype) % library.0.len()].clone())
    }) else {
        return false;
    };
    let form = choose("Adult", false, appearance.sex() == alife_world::AppearanceSex::Male);
    let bp = family.form(form);
    let marker = world.get::<Fvr04ProductionCreatureVisualMarker>(root);
    let phase = marker.map_or(0., |v| v.phase);
    let yawn_seed = marker.map_or(u64::from(appearance.palette_family), |v| v.organism_id.raw());
    let driver =
        Driver { time_sec: phase, visual_scale: family.scale, turntable_yaw: std::f32::consts::PI, ..default() };
    let mut visual = HearthlingVisual::with_yawn_seed(appearance, yawn_seed);
    visual.motion.authored_stride = stride::authored_stride(&bp).map(|d| d * driver.visual_scale);
    world.entity_mut(root).insert((
        visual,
        fur::CoatWetness::new(appearance),
        Dressed { family, form },
        Skin::new(bp),
        driver,
        RenderTier::Auto,
    ));
    true
}
fn expression(value: CreatureExpressionState) -> Expression {
    use CreatureExpressionState::*;
    match value {
        Neutral => Expression::Neutral,
        Hungry => Expression::Hungry,
        Tired => Expression::Tired,
        Afraid => Expression::Afraid,
        Pained => Expression::Pained,
        Curious => Expression::Curious,
        Energized => Expression::Energized,
    }
}
fn activity(value: CreatureAnimationState) -> AnimationActivity {
    use CreatureAnimationState::*;
    match value {
        Idle | Moving => AnimationActivity::Idle, // Actual displacement selects the walk cycle.
        Inspecting => AnimationActivity::Inspecting,
        Interacting => AnimationActivity::Interacting,
        Resting => AnimationActivity::Resting,
        Sleeping => AnimationActivity::Sleeping,
        Signaling => AnimationActivity::Signaling,
        Hurt => AnimationActivity::Hurt,
        Afraid => AnimationActivity::Afraid,
        Curious => AnimationActivity::Curious,
    }
}
#[allow(clippy::type_complexity)]
fn raised_wrist(pose: &bevy_ferracotta::ferracotta_core::SolvedCreaturePose) -> Option<Vec3> {
    use bevy_ferracotta::ferracotta_core::PartRole;
    let arm = pose
        .limbs
        .iter()
        .filter(|l| l.role == PartRole::ManipulatorLimb && l.joints.len() >= 2)
        .max_by(|a, b| a.joints[0][0].total_cmp(&b.joints[0][0]))?;
    let shoulder = Vec3::from_array(arm.joints[0]);
    let reach: f32 = arm.joints.windows(2).map(|p| Vec3::from_array(p[0]).distance(Vec3::from_array(p[1]))).sum();
    let side = if shoulder.x < 0. { -1. } else { 1. };
    Some(shoulder + Vec3::new(side * 0.55, 0.38, -0.63) * reach)
}

// Follow the posed spine, including a changed studio body and life stage.
// A wing or horn can extend above the grip without lifting the entire hand.
fn crown(skin: &Skin, pose: &bevy_ferracotta::ferracotta_core::SolvedCreaturePose) -> Option<Vec3> {
    use bevy_ferracotta::ferracotta_core::BodyCore;
    let BodyCore::SdfSpine { nodes, .. } = &skin.blueprint.core else { return None };
    nodes
        .iter()
        .zip(&pose.spine_positions)
        .map(|(n, p)| Vec3::from(*p) + Vec3::Y * n.radius * n.stretch[1] * 0.93)
        .max_by(|a, b| a.y.total_cmp(&b.y))
}

// Run after the walk cycle and surface contact have been solved. A short
// arm or the next footfall must not break contact with the Shaper.
type HandCameraFilter = (With<Fvr03ProductionVoxelCamera>, Without<Fvr04ProductionCreatureVisualMarker>);

fn hand_contact(
    hand: Option<ResMut<god_hand::HandInteraction>>,
    mut actors: Query<(
        &Fvr04ProductionCreatureVisualMarker,
        &bevy_ferracotta::CreatureVisualRig,
        &mut Transform,
        &Driver,
        &Skin,
    )>,
    transforms: Query<&Transform, Without<Fvr04ProductionCreatureVisualMarker>>,
    cameras: Query<(&Transform, &Projection), HandCameraFilter>,
    terrain: Option<Res<creature_grounding::RenderedTerrainSurface>>,
) {
    let Some(mut hand) = hand else { return };
    // Rub the actual posed crown, including on a baby or a Studio-edited body.
    // A simple click still uses the fingertip on the cursor's pick ray.
    let Some(id) = hand.leading.or(hand.held).or_else(|| hand.stroke_target()) else { return };
    let Some((marker, rig, mut body, driver, skin)) = actors.iter_mut().find(|(m, ..)| m.stable_id == id) else {
        return;
    };
    let (Some(pose), Ok(model)) = (rig.last_pose.as_ref(), transforms.get(rig.root)) else { return };
    let wrist = hand.leading.and(driver.target).and_then(|target| {
        pose.limbs
            .iter()
            .filter(|l| l.role == bevy_ferracotta::ferracotta_core::PartRole::ManipulatorLimb)
            .filter_map(|l| l.joints.last().copied().map(Vec3::from_array))
            .min_by(|a, b| a.distance_squared(target).total_cmp(&b.distance_squared(target)))
    });
    let Some(local) = wrist.or_else(|| crown(skin, pose)) else { return };
    let offset = body.rotation * (body.scale * model.transform_point(local));
    if hand.held == Some(id) {
        // Keep the grip in the viewport at portrait zoom. Only shorten the
        // displayed lift. The world still validates the same drop position.
        if let (Some(floor), Ok((camera, Projection::Perspective(lens)))) =
            (terrain.as_ref().and_then(|s| s.height(marker.base_translation)), cameras.single())
        {
            let feet = marker.base_translation.with_y(floor);
            let depth = (feet - camera.translation).dot(*camera.forward());
            let allowance = 0.62 * depth * (0.5 * lens.fov).tan();
            body.translation.y = marker.base_translation.y.min(floor + (allowance - offset.y).max(0.10));
        }
        hand.grip_radius = (offset.y * 0.057).clamp(0.018, 0.088);
    }
    hand.position = Some(body.translation + offset);
}

type DressedActor<'a> = (
    &'a Fvr04ProductionCreatureVisualMarker,
    &'a mut HearthlingVisual,
    &'a mut Dressed,
    &'a mut Skin,
    &'a mut Driver,
    &'a mut RenderTier,
    Option<&'a bevy_ferracotta::CreatureVisualRig>,
);

fn project(
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    hand: Option<Res<god_hand::HandInteraction>>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut actors: Query<DressedActor<'_>>,
) {
    for (marker, mut v, mut selection, mut skin, mut driver, mut tier, rig) in &mut actors {
        // A loaded scene can be prepared before the new runtime is installed.
        // Resolve its visual identity again against the committed world.
        let saved = runtime
            .as_ref()
            .and_then(|r| r.runtime.world().island_dressing_state())
            .and_then(|s| s.clay_forms.get(&marker.organism_id.raw()));
        let changed = saved.is_some_and(|bp| bp.variants.is_some() && !Arc::ptr_eq(bp, &selection.family.adult));
        if changed {
            selection.family = Family::from_forms(saved.unwrap().clone());
        }
        let family = selection.family.clone();
        let form = choose(v.stage, v.gestation > 0., v.appearance.sex() == alife_world::AppearanceSex::Male);
        let swapped = changed || selection.form != form;
        if swapped {
            selection.form = form;
            *skin = Skin::new(family.form(form));
        }
        let mut next = driver.clone();
        next.paused = ux.as_ref().is_some_and(|ux| ux.settings.paused);
        next.visual_scale = family.scale
            * match v.stage {
                "Child" => 1.12,
                "Adolescent" => 0.88,
                _ => 1.,
            };
        if swapped || driver.visual_scale != next.visual_scale {
            v.motion.authored_stride = stride::authored_stride(&skin.blueprint).map(|d| d * next.visual_scale);
        }
        next.expression = expression(marker.expression);
        next.gaze = Vec2::new(v.motion.head_yaw().clamp(-1., 1.), 0.);
        let led = hand.as_ref().is_some_and(|h| h.leading == Some(marker.stable_id));
        next.target = rig.filter(|_| led).and_then(|r| r.last_pose.as_ref()).and_then(raised_wrist);
        next.grip = if v.carrying || led { 1. } else { 0. };
        next.activity = if v.body_language.carried_by_hand {
            AnimationActivity::Idle
        } else if v.motion.gait.is_some() {
            AnimationActivity::Moving
        } else if led {
            AnimationActivity::Idle
        } else if v.feedback.ingestion_remaining > 0. || v.carrying {
            AnimationActivity::Interacting
        } else if v.feedback.speech_remaining > 0. {
            AnimationActivity::Signaling
        } else {
            activity(marker.animation)
        };
        if next.activity == AnimationActivity::Moving {
            // Run the leg cycle at the distance already travelled by the
            // interpolated game root. Disable the independent preview clock.
            set_stride(&mut next, &skin.blueprint, v.motion.stride_phase());
        }
        let (body_offset, body_rotation) = v.body_language.terracotta_pose(
            marker.animation,
            next.activity == AnimationActivity::Moving,
            v.motion.stride_phase(),
        );
        next.drowsiness = v.body_language.drowsiness_for(marker.animation);
        next.yawn = v.body_language.yawn_arc_for(marker.animation);
        next.body_offset = body_offset;
        next.body_rotation = body_rotation;
        driver.set_if_neq(next);
        tier.set_if_neq(match marker.lod {
            Fvr04CreatureLod::FullVoxel => RenderTier::Auto,
            Fvr04CreatureLod::CompactVoxel => RenderTier::Mid,
            Fvr04CreatureLod::ImpostorVoxel => RenderTier::Far,
        });
    }
}

fn set_stride(driver: &mut Driver, bp: &CreatureBlueprint, phase: f32) {
    // Bound legs were captured at unit speed. A procedural step at 0.75
    // would replay the beginning of that clip before the phase wraps.
    let period = bp.design.rig.as_ref().and_then(|rig| rig.walk_duration());
    driver.speed = if period.is_some() { 1. } else { 0.75 };
    driver.time_sec = phase * period.unwrap_or(std::f32::consts::TAU / (4.8 + driver.speed * 2.4));
    driver.paused = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_cards_preserve_forms_and_do_not_renumber_json_libraries() {
        let dir = std::env::temp_dir().join(format!("alife-skins-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let card = dir.join("Nova.PNG");
        let json = dir.join("Nova.json");
        std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("../ferracotta/assets/creatures/Nova.png"), &card)
            .unwrap();
        let original = Skin::from_file(&card).unwrap().blueprint;
        assert!(original.variants.is_some());
        let cards = load(&dir).unwrap();
        assert_eq!(*cards.0[0].adult, original);
        std::fs::write(&json, original.to_json_pretty().unwrap()).unwrap();
        std::fs::write(&card, b"\x89PNG\r\n\x1a\n").unwrap();
        let loaded = load(&dir).unwrap();
        assert_eq!(loaded.0.len(), 1);
        assert_eq!(*loaded.0[0].adult, original);
        std::fs::remove_file(json).unwrap();
        assert!(load(&dir).is_err());
        std::fs::remove_file(card).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn appearance_projection_follows_the_existing_root_without_rewriting_its_identity() {
        use bevy::ecs::system::RunSystemOnce;
        let mut world = World::default();
        world.insert_resource(load(Path::new("quadruped")).unwrap());
        let target = Transform::from_xyz(3., 2., 1.).with_rotation(Quat::from_rotation_y(1.7));
        let root = world
            .spawn((
                target,
                Fvr04ProductionCreatureVisualMarker {
                    stable_id: WorldEntityId(42),
                    organism_id: OrganismId(9),
                    tile: VoxelTileCoord::new(1, 2),
                    expression: CreatureExpressionState::Tired,
                    animation: CreatureAnimationState::Sleeping,
                    lod: Fvr04CreatureLod::CompactVoxel,
                    base_translation: target.translation,
                    local_offset: Vec3::ZERO,
                    base_scale: Vec3::ONE,
                    local_bounds: LOCAL_BOUNDS,
                    surface_height: 0.,
                    body_yaw: 1.7,
                    head_yaw: 0.,
                    phase: 0.15,
                },
            ))
            .id();
        let appearance = CreatureAppearanceGenome::default();
        assert!(attach(&mut world, root, appearance));
        world.get_mut::<HearthlingVisual>(root).unwrap().stage = "Baby";
        world.run_system_once(project).unwrap();
        let driver = world.get::<Driver>(root).unwrap();
        assert_eq!(driver.activity, AnimationActivity::Sleeping);
        assert_eq!(driver.expression, Expression::Tired);
        assert_eq!(*world.get::<RenderTier>(root).unwrap(), RenderTier::Mid);
        assert_eq!(world.get::<Dressed>(root).unwrap().form, Form::Baby);
        let baby = world.get::<Skin>(root).unwrap().blueprint.clone();
        {
            let mut visual = world.get_mut::<HearthlingVisual>(root).unwrap();
            visual.stage = "Adult";
            visual.gestation = 0.55;
            visual.carrying = true;
            visual.motion.gait = Some(1);
        }
        world.run_system_once(project).unwrap();
        let driver = world.get::<Driver>(root).unwrap();
        assert_eq!(driver.activity, AnimationActivity::Moving);
        assert!(driver.paused, "the game owns the stride clock");
        assert_eq!(driver.grip, 1.);
        assert_eq!(world.get::<Dressed>(root).unwrap().form, Form::Pregnant);
        assert_ne!(world.get::<Skin>(root).unwrap().blueprint, baby);
        world.get_mut::<Skin>(root).unwrap().dirty = false;
        world.get_mut::<HearthlingVisual>(root).unwrap().motion.gait = None;
        world.run_system_once(project).unwrap();
        let driver = world.get::<Driver>(root).unwrap();
        assert!(!driver.paused);
        assert_eq!(driver.activity, AnimationActivity::Interacting);
        assert!(!world.get::<Skin>(root).unwrap().dirty, "gripping does not rebuild the body");
        assert_eq!(world.get::<Transform>(root).unwrap(), &target);
        assert_eq!(world.get::<HearthlingVisual>(root).unwrap().appearance, appearance);
        let marker = world.get::<Fvr04ProductionCreatureVisualMarker>(root).unwrap();
        assert_eq!(marker.organism_id, OrganismId(9));
        assert_eq!(marker.stable_id, WorldEntityId(42));
        assert_eq!(marker.animation, CreatureAnimationState::Sleeping);
    }

    #[test]
    fn bundled_kilnkin_solved_feet_stay_grounded_across_slouch_yawn_limp_shiver_and_hop() {
        use bevy::asset::AssetPlugin;
        use bevy::mesh::skinning::SkinnedMeshInverseBindposes;
        use bevy_ferracotta::{
            ferracotta_core::{MeshConfig, PartRole},
            CreatureVisualRig, FerracottaRuntimePlugin,
        };

        let kilnkin = Skin::from_bytes(include_bytes!("../../../assets/creatures/kilnkin.json")).unwrap().blueprint;
        let family = Family::new(kilnkin).unwrap();
        let bp = family.form(Form::AdultFemale);
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<Mesh>()
            .init_asset::<SkinnedMeshInverseBindposes>()
            .init_asset::<Shader>()
            .init_asset::<StandardMaterial>()
            .init_asset::<Image>()
            .add_plugins(FerracottaRuntimePlugin { mesh_config: MeshConfig::INTERACTIVE });

        let actor = app
            .world_mut()
            .spawn((
                Skin::new(bp.clone()),
                Driver {
                    paused: true,
                    time_sec: 0.0,
                    visual_scale: family.scale,
                    turntable_yaw: std::f32::consts::PI,
                    ..default()
                },
                RenderTier::Near,
            ))
            .id();
        app.update();
        app.update();

        let lowest_foot_sole_y = |world: &World| -> f32 {
            let rig = world.get::<CreatureVisualRig>(actor).unwrap();
            let pose = rig.last_pose.as_ref().expect("solved Kilnkin pose");
            let root_tf = *world.get::<Transform>(rig.root).unwrap();
            let scale = root_tf.scale.y;
            let mut min_sole = f32::INFINITY;
            for limb in pose.limbs.iter().filter(|l| l.role == PartRole::LocomotionLimb) {
                let att = bp.attachments.iter().find(|a| a.id == limb.attachment_id).unwrap();
                let chain = att.limb_chain.as_ref().unwrap();
                let mean = (att.scale[0] + att.scale[1] + att.scale[2]) / 3.0;
                for (i, &joint) in limb.joints.iter().skip(1).enumerate() {
                    let r = chain.segments[i].end_radius * mean.clamp(0.15, 4.0) * scale;
                    let y = root_tf.transform_point(Vec3::from_array(joint)).y - r;
                    min_sole = min_sole.min(y);
                }
            }
            min_sole
        };

        let neutral_sole = lowest_foot_sole_y(app.world());
        assert!(
            (-1e-3..=0.02).contains(&neutral_sole),
            "neutral Kilnkin foot sole should rest on ground plane, got {neutral_sole}"
        );

        // Representative body-language poses: idle slouch, yawn stretch, cold shiver, moving limp, recoil hop.
        let slouch = BodyLanguage { fatigue_intensity: 0.90, ..default() };
        let yawn = BodyLanguage { fatigue_intensity: 0.90, yawn_remaining: YAWN_SECONDS * 0.5, ..default() };
        let shiver = BodyLanguage { cold_intensity: 1.0, clock: 0.5, ..default() };
        let limp = BodyLanguage { limp_intensity: 1.0, fatigue_intensity: 0.85, ..default() };
        let recoil = BodyLanguage { recoil_remaining: RECOIL_HOP_SECONDS * 0.5, ..default() };

        for (label, body, anim, moving, stride, is_hop) in [
            ("slouch", slouch, CreatureAnimationState::Idle, false, 0.0, false),
            ("yawn", yawn, CreatureAnimationState::Idle, false, 0.0, false),
            ("shiver", shiver, CreatureAnimationState::Idle, false, 0.0, false),
            ("limp-stride-a", limp, CreatureAnimationState::Moving, true, 0.25, false),
            ("limp-stride-b", limp, CreatureAnimationState::Moving, true, 0.75, false),
            ("recoil-hop", recoil, CreatureAnimationState::Idle, false, 0.0, true),
        ] {
            let activity = if moving { AnimationActivity::Moving } else { AnimationActivity::Idle };
            let time_sec = if moving { stride * std::f32::consts::TAU / (4.8 + 0.75 * 2.4) } else { 0.0 };
            // Measure exact unrotated baseline for this activity/stride first.
            {
                let mut d = app.world_mut().get_mut::<Driver>(actor).unwrap();
                d.activity = activity;
                d.time_sec = time_sec;
                d.drowsiness = 0.0;
                d.yawn = 0.0;
                d.body_offset = Vec3::ZERO;
                d.body_rotation = Quat::IDENTITY;
            }
            app.update();
            let baseline_sole = lowest_foot_sole_y(app.world());

            let (off, rot) = body.terracotta_pose(anim, moving, stride);
            {
                let mut d = app.world_mut().get_mut::<Driver>(actor).unwrap();
                d.activity = activity;
                d.time_sec = time_sec;
                d.drowsiness = body.drowsiness_for(anim);
                d.yawn = body.yawn_arc_for(anim);
                d.body_offset = off;
                d.body_rotation = rot;
            }
            app.update();
            let sole = lowest_foot_sole_y(app.world());
            if is_hop {
                assert!(
                    sole >= baseline_sole + 0.15,
                    "Kilnkin pose '{label}' lost recoil hop lift: sole {sole} vs baseline {baseline_sole}"
                );
            } else {
                assert!(
                    sole >= baseline_sole - 1e-3 && sole <= baseline_sole + 1e-3,
                    "Kilnkin pose '{label}' clipped or floated off ground: sole {sole} vs baseline {baseline_sole}"
                );
            }
        }
    }

}
