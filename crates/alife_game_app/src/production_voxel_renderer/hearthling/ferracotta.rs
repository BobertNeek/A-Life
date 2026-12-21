//! Opt-in visual projection. This module reads the existing presentation
//! marker and movement state. It never writes an organism, save or action.
use super::*;
use bevy_ferracotta::{
    ferracotta_core::{AnimationActivity, CreatureBlueprint, CreatureFormId as Form, SpineSdf},
    CreatureAnimationDriver as Driver, CreatureBlueprintComponent as Skin, CreatureExpression as Expression,
    FerracottaPresentation, FerracottaRuntimePlugin, RenderTier,
};
use std::{io::Read, path::Path};

const MAX_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Resource)]
struct Wardrobe(Vec<Family>);
struct Family {
    adult: CreatureBlueprint,
    scale: f32,
}
#[derive(Component)]
struct Dressed {
    family: usize,
    form: Form,
}

impl Family {
    fn new(mut adult: CreatureBlueprint) -> Result<Self, String> {
        adult.validate().map_err(|e| e.to_string())?;
        if adult.variants.is_none() {
            adult.auto_generate_variants();
        }
        adult.validate().map_err(|e| e.to_string())?;
        // Fit the adult once. Keep the proportions the artist chose for the
        // other forms, including creatures with imported geometry.
        let sdf = SpineSdf::from_blueprint(&adult);
        let height = sdf.nodes().iter().map(|n| n.position[1] + n.radius * n.stretch[1]).fold(0.0_f32, f32::max);
        Ok(Self { adult, scale: (1.05 / height.max(0.1)).clamp(0.40, 1.45) })
    }
    fn form(&self, id: Form) -> CreatureBlueprint {
        let variants = self.adult.variants.as_ref().expect("five validated forms");
        let mut bp = match id {
            Form::AdultFemale => self.adult.clone(),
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
        let skin = Skin::from_bytes(&bytes).map_err(|e| format!("{} • {e}", file.display()))?;
        families.push(Family::new(skin.blueprint)?);
    }
    Ok(Wardrobe(families))
}
pub(super) fn install(app: &mut App) {
    let Some(source) = std::env::var_os("ALIFE_FERRACOTTA_SKIN")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("ALIFE_FORGE_SKIN").filter(|v| !v.is_empty()))
    else {
        return;
    };
    let library = match load(Path::new(&source)) {
        Ok(skins) => skins,
        Err(e) => {
            warn!("Could not load Ferracotta skins. Using the standard character. {e}");
            return;
        }
    };
    if !app.is_plugin_added::<FerracottaRuntimePlugin>() {
        app.add_plugins(FerracottaRuntimePlugin::default());
    }
    app.insert_resource(library).add_systems(PostUpdate, project.after(super::animate).before(FerracottaPresentation));
}
pub(super) fn attach(world: &mut World, root: Entity, appearance: CreatureAppearanceGenome) -> bool {
    let Some(library) = world.get_resource::<Wardrobe>() else { return false };
    // The saved appearance genome already has a heritable family identifier.
    // Mapping it to the same sorted library also survives a save/reload.
    let family = usize::from(appearance.species_archetype) % library.0.len();
    let form = choose("Adult", false, appearance.sex() == alife_world::AppearanceSex::Male);
    let bp = library.0[family].form(form);
    let phase = world.get::<Fvr04ProductionCreatureVisualMarker>(root).map_or(0., |v| v.phase);
    let driver = Driver {
        time_sec: phase,
        visual_scale: library.0[family].scale,
        turntable_yaw: std::f32::consts::PI,
        ..default()
    };
    world.entity_mut(root).insert((
        HearthlingVisual::new(appearance),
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
fn project(
    library: Res<Wardrobe>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut actors: Query<(
        &Fvr04ProductionCreatureVisualMarker,
        &HearthlingVisual,
        &mut Dressed,
        &mut Skin,
        &mut Driver,
        &mut RenderTier,
    )>,
) {
    for (marker, v, mut selection, mut skin, mut driver, mut tier) in &mut actors {
        let family = &library.0[selection.family];
        let form = choose(v.stage, v.gestation > 0., v.appearance.sex() == alife_world::AppearanceSex::Male);
        if selection.form != form {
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
        next.expression = expression(marker.expression);
        next.gaze = Vec2::new(v.motion.head_yaw().clamp(-1., 1.), 0.);
        next.grip = if v.carrying { 1. } else { 0. };
        next.activity = if v.body_language.carried_by_hand {
            AnimationActivity::Idle
        } else if v.motion.gait.is_some() {
            AnimationActivity::Moving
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
            next.speed = 0.75;
            next.time_sec = v.motion.stride_phase() * std::f32::consts::TAU / (4.8 + next.speed * 2.4);
            next.paused = true;
        }
        driver.set_if_neq(next);
        tier.set_if_neq(match marker.lod {
            Fvr04CreatureLod::FullVoxel => RenderTier::Auto,
            Fvr04CreatureLod::CompactVoxel => RenderTier::Mid,
            Fvr04CreatureLod::ImpostorVoxel => RenderTier::Far,
        });
    }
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
        assert_eq!(cards.0[0].adult, original);
        std::fs::write(&json, original.to_json_pretty().unwrap()).unwrap();
        std::fs::write(&card, b"\x89PNG\r\n\x1a\n").unwrap();
        let loaded = load(&dir).unwrap();
        assert_eq!(loaded.0.len(), 1);
        assert_eq!(loaded.0[0].adult, original);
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
    fn switching_visual_forms_never_replaces_the_host_or_appearance() {
        let mut world = World::default();
        let root = world.spawn(Transform::from_xyz(3., 2., 1.)).id();
        let original = CreatureAppearanceGenome::default();
        assert!(!attach(&mut world, root, original));
        assert!(world.get::<Skin>(root).is_none());
        world.insert_resource(load(Path::new("biped")).unwrap());
        assert!(attach(&mut world, root, original));
        let family = &world.resource::<Wardrobe>().0[0];
        for (stage, male, pregnant, expected) in [
            ("Baby", false, false, Form::Baby),
            ("Child", true, false, Form::Baby),
            ("Adult", true, false, Form::AdultMale),
            ("Adult", false, false, Form::AdultFemale),
            ("Adult", false, true, Form::Pregnant),
            ("Elder", false, false, Form::Elder),
        ] {
            let id = choose(stage, pregnant, male);
            assert_eq!(id, expected);
            let form = family.form(id);
            form.validate().unwrap();
            assert!(form.variants.is_none());
        }
        assert_eq!(world.get::<HearthlingVisual>(root).unwrap().appearance, original);
        assert_eq!(world.get::<Transform>(root).unwrap().translation, Vec3::new(3., 2., 1.));
        assert_eq!(activity(CreatureAnimationState::Moving), AnimationActivity::Idle);
        assert_eq!(activity(CreatureAnimationState::Sleeping), AnimationActivity::Sleeping);
    }
}
