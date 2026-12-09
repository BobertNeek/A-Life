//! Fork exact ordinary portable lives for multi-resident disclosed trials.
//! Single-life Current validation stays on the existing stage path.
use super::{
    current::{materialize_current_training_life, read_current_training_checkpoint},
    qualia_lifecycle::{self, Cross, Founder, SimulatedBody},
    qualia_stage::PressureLink,
    Result,
};
use crate::{
    gpu_live_runtime::GpuLiveBrainRuntime, hot_weight_workbench::scenario::ScenarioSpawnPropSpec,
    GpuDurableSaveManifest,
};
use alife_core::{LanguageTokenId, OrganismId, TeacherPerceptionChannel, Vec3f, WorldEntityId};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuRuntimeProfile};
use alife_world::{
    persistence::AssetPresence, EcologyZoneId, HeadlessWorld, TerrainZone, TerrainZoneKind,
    WorldEditorSpawnSpec, WorldObjectKind, WorldOrganismRecord,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    #[serde(default)]
    controlled_gpu_time_ns: Option<u64>,
    actor: OrganismId,
    world_ticks: u16,
    #[serde(default)]
    peer: Option<Peer>,
    #[serde(default)]
    spawn_props: Vec<ScenarioSpawnPropSpec>,
    #[serde(default)]
    retire_props: Vec<String>,
    #[serde(default)]
    observe_props: Vec<String>,
    #[serde(default)]
    teacher_cues: Vec<TeacherCue>,
    #[serde(default)]
    player_query: Option<PlayerQuery>,
    #[serde(default)]
    scene_peer: Option<String>,
    #[serde(default)]
    separate_focal: bool,
    #[serde(default)]
    transparent_props: Vec<String>,
    disable_peer_hearing: Option<String>,
    #[serde(default)]
    managed_cross: Option<Cross>,
    #[serde(default)]
    pressure_links: Vec<PressureLink>,
    #[serde(default)]
    observe_planning: bool,
    #[serde(default)]
    enable_lookahead: bool,
    #[serde(default)]
    separate_residents: Vec<String>,
    #[serde(default)]
    inspection_panels: Vec<(String, [f32; 3])>,
    #[serde(default)]
    transplant: Option<SimulatedBody>,
    #[serde(default)]
    cohort: Vec<Peer>,
    #[serde(default)]
    lineage_monitor: bool,
    ecology: Option<PopulationEcology>,
    #[serde(default)]
    private_inventory: bool,
    #[serde(default)]
    verify_growth_anchors: bool,
    growth_anchor_reopen: Option<PathBuf>,
    #[serde(default)]
    growth_endpoint_reopen: Option<PathBuf>,
    #[serde(default)]
    activate_research_growth: bool,
    #[serde(default)]
    observe_neural_work: bool,
    #[serde(default)]
    rebuild_control: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PopulationEcology {
    habitat_pressure: f32,
    foods: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Peer {
    label: String,
    position: Vec3f,
    face: Option<Vec3f>,
    founder: Option<Founder>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TeacherCue {
    at: u16,
    tokens: Vec<u16>,
    position: Vec3f,
    demonstration_target: Option<String>,
    speaker: Option<String>,
    #[serde(default)]
    wrong_addressee: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlayerQuery {
    tokens: Vec<u16>,
    position: Vec3f,
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn copy_closed_life_inner(source: &Path, destination: &Path, allow_hardlink: bool) -> Result<()> {
    let asset_source = source
        .parent()
        .ok_or("portable save needs a parent")?
        .join("world-assets");
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(source, &asset_source)?;
    if !manifest
        .load_sleep_transaction_journal(&loaded)?
        .entries
        .is_empty()
    {
        return Err("multi-life stages fork a quiesced portable endpoint".into());
    }
    fs::create_dir(destination)?;
    let assets = destination.join("world-assets");
    fs::create_dir(&assets)?;
    for entry in &loaded.save.assets.entries {
        let from = asset_source.join(&entry.relative_path);
        let to = assets.join(&entry.relative_path);
        if !from.exists() && entry.presence != AssetPresence::Required {
            continue;
        }
        fs::create_dir_all(to.parent().ok_or("invalid asset destination")?)?;
        if allow_hardlink {
            if fs::hard_link(&from, &to).is_err() {
                fs::copy(&from, &to)?;
            }
        } else {
            alife_storage::write(&to, fs::read(&from)?)?;
        }
    }
    GpuDurableSaveManifest::publish_snapshot(destination.join("world.json"), assets, &loaded.save)?;
    Ok(())
}

fn relative(origin: Vec3f, yaw: f32, offset: Vec3f) -> Result<Vec3f> {
    offset.validate()?;
    if offset.x.hypot(offset.z).hypot(offset.y) > 32.0 {
        return Err("relative population prop outside fixture bounds".into());
    }
    let (sin, cos) = yaw.sin_cos();
    Ok(Vec3f::new(
        origin.x + offset.x * cos - offset.z * sin,
        origin.y + offset.y,
        origin.z + offset.x * sin + offset.z * cos,
    ))
}

fn admit_peer(
    world: &mut HeadlessWorld,
    actor: OrganismId,
    label: &str,
    position: Vec3f,
    face: Option<Vec3f>,
    founder: Option<&Founder>,
    development_prior: Option<alife_core::CompactDevelopmentPriorV1>,
) -> Result<(OrganismId, WorldEntityId)> {
    let source = world
        .organism_registry()
        .get(actor)
        .ok_or("missing population actor")?;
    let mut genome = if let Some(founder) = founder {
        qualia_lifecycle::founder_for(source.genome(), founder)?
    } else {
        source.genome().clone()
    };
    if let Some(prior) = development_prior {
        genome = genome.with_compact_development_prior(prior)?;
    }
    let phenotype = genome.express()?;
    let habitat = world
        .habitat_authority()
        .membership(actor)
        .ok_or("actor has no native habitat")?
        .habitat_id;
    let mut candidate = world.clone();
    let id = candidate.next_organism_id();
    let entity = candidate.spawn_social_agent(label, id, position, 0.0)?;
    let record = WorldOrganismRecord::newborn(id, entity, genome, phenotype, candidate.tick())?;
    candidate.register_organism_record(record)?;
    if let Some(face) = face {
        candidate.editor_face_newborn(id, face)?;
    }
    let mut authority = candidate.habitat_authority().clone();
    authority.register_creature(id, habitat, candidate.tick())?;
    candidate.replace_habitat_authority(authority)?;
    candidate.validate_organism_bindings()?;
    *world = candidate;
    Ok((id, entity))
}

fn bodies(world: &HeadlessWorld) -> Result<Vec<Value>> {
    world.organism_registry().iter().map(|record| {
        let id = record.organism_id();
        let entity = record.world_entity_id();
        let body = world.entity(entity).ok_or("missing resident body")?;
        let biology = record.biochemistry();
        Ok(json!({
            "id":id, "entity":entity, "birth":record.birth_tick(),
            "alive":record.lifecycle().is_alive(), "at":body.position, "yaw":body.body_yaw,
            "health":biology.body.health, "injury":biology.body.injury,
            "energy":biology.body.energy, "fear":biology.homeostasis.drives.fear,
            "hunger":biology.homeostasis.drives.hunger, "fatigue":biology.homeostasis.drives.fatigue,
            "adapter":record.embodiment().adapter_id(), "body_revision":record.embodiment().revision(),
            "hazard":if record.lifecycle().is_alive() { world.hazard_contact_at_body(id)? } else { None },
        }))
    }).collect()
}

fn decisions(runtime: &GpuLiveBrainRuntime, observe_planning: bool) -> Result<Vec<Value>> {
    runtime
        .last_sealed_patches()
        .iter()
        .map(|patch| {
            let header = patch.header();
            let perception = patch.pre_action().perception();
            let outcome = patch.outcome();
            let channels =
                outcome
                    .joint
                    .iter()
                    .flat_map(|j| &j.channel_outcomes)
                    .filter_map(|c| {
                        c.execution_evidence.map(|e| json!({
                "channel":c.channel, "action":e.primitive, "target":e.command_target,
                "succeeded":e.succeeded, "energy":c.physical.energy_cost,
                "contact":c.physical.contact, "displacement":c.physical.displacement,
                "damage":e.body_inputs.damage,
            }))
                    })
                    .collect::<Vec<_>>();
            let candidates = perception
                .candidates()
                .iter()
                .map(|c| (c.action_id, c.target.entity, c.candidate_index))
                .collect::<Vec<_>>();
            let planning = if observe_planning {
                let context = runtime.sealed_cognitive_context(header.organism_id, header.sequence_id);
                let uploaded = runtime.qualia_candidate_upload(header.organism_id, perception.frame_digest());
                Some(json!({ "native": context.and_then(|c| c.cognitive_projection.as_ref()),
                    "uploaded": uploaded.iter().map(|r| json!({
                        "index":r.candidate_index, "schema":r.schema_version,
                        "available":r.forecast_available, "values":r.values,
                    })).collect::<Vec<_>>(),
                }))
            } else { None };
            Ok(json!({
                "header":header, "digest":patch.causal_digest()?, "candidates":candidates,
                "heard":perception.sensory().language_context.heard_tokens,
                "auditory":perception.sensory().channels.auditory_acoustic,
                "social":perception.sensory().social_context.nearest_agents,
                "grounded":perception.grounded_object_slots(),
                "grounding":runtime.sealed_language_grounding(header.organism_id, header.sequence_id),
                "alias_similarity":runtime.observed_alias_similarity(perception),
                "planning":planning,
                "channels":channels, "pain":outcome.pain_delta, "outcome_tick":outcome.outcome_tick,
            }))
        })
        .collect()
}

fn nursery_cues(
    world: &mut HeadlessWorld,
    actor: OrganismId,
    stage_tick: u64,
    origin: Vec3f,
    yaw: f32,
    cues: &[TeacherCue],
    other_resident: Option<OrganismId>,
) -> Result<Vec<Value>> {
    if let Some(id) = world.entity_id("qualia nursery gesture") {
        world.editor_remove_object(id)?;
    }
    let mut delivered = Vec::new();
    for cue in cues.iter().filter(|c| u64::from(c.at) == stage_tick) {
        let tokens = cue
            .tokens
            .iter()
            .copied()
            .map(LanguageTokenId::new)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let position = relative(origin, yaw, cue.position)?;
        let addressee = if cue.wrong_addressee {
            other_resident.ok_or("a wrong addressee must be independently embodied")?
        } else {
            actor
        };
        let (teacher, utterance) = if let Some(speaker) = cue.speaker.as_ref() {
            let teacher = if let Some(id) = world.entity_id(speaker) {
                if world
                    .organism_registry()
                    .get_by_world_entity_id(id)
                    .is_some()
                {
                    return Err("a fixture speaker cannot control a resident".into());
                }
                world.editor_move_object(id, position)?;
                id
            } else {
                world.spawn_social_agent(speaker, world.next_organism_id(), position, 0.75)?
            };
            let utterance = world.grounded_teacher_actor(teacher)?.speak(
                world,
                Some(addressee),
                tokens,
                TeacherPerceptionChannel::Hearing,
            )?;
            (teacher, utterance)
        } else {
            let utterance =
                alife_school::LanguageNursery::speak_in_world(world, addressee, position, tokens)?;
            (
                world
                    .entity_id("nursery-teacher")
                    .ok_or("speech without nursery actor")?,
                utterance,
            )
        };
        let marker = if let Some(label) = cue.demonstration_target.as_ref() {
            let target = world.entity_id(label).ok_or("nursery target absent")?;
            let visual = world.grounded_teacher_actor(teacher)?.emit_perceptual_cue(
                world,
                "qualia nursery gesture",
                u32::from(cue.tokens[0]),
                TeacherPerceptionChannel::Gesture,
                Some(target),
            )?;
            Some((visual, target))
        } else {
            None
        };
        delivered.push(json!({"utterance":utterance, "teacher":teacher, "gesture":marker}));
    }
    Ok(delivered)
}

fn objects(world: &HeadlessWorld, ids: &[WorldEntityId]) -> Vec<Value> {
    ids.iter()
        .filter_map(|id| world.entity(*id))
        .map(|o| {
            json!({"id":o.id,"at":o.position,"carrier":o.carried_by,"consumed":o.consumed,
                "pain":o.hazard_pain, "kind":o.kind})
        })
        .collect()
}

pub fn run_qualia_population(source: &Path, output: &Path, bytes: &[u8]) -> Result<Value> {
    run_qualia_population_with_backend(None, source, output, bytes, false)
}

pub fn run_qualia_population_with_backend(
    precreated_backend: Option<GpuClosedLoopBackend>,
    source: &Path,
    output: &Path,
    bytes: &[u8],
    fast_metrics_only: bool,
) -> Result<Value> {
    let recipe: Recipe = serde_json::from_slice(bytes)?;
    if recipe.world_ticks > 256
        || (recipe.world_ticks == 0 && !recipe.rebuild_control)
        || (recipe.rebuild_control
            && (recipe.world_ticks != 0
                || recipe.activate_research_growth
                || !recipe.spawn_props.is_empty()
                || !recipe.retire_props.is_empty()))
        || recipe.spawn_props.len() > 10
        || recipe.retire_props.len() > 8
        || recipe.observe_props.len() > 10
        || recipe.transparent_props.len() > 4
        || recipe.pressure_links.len() > 2
        || recipe.inspection_panels.len() > 2
        || (recipe.disable_peer_hearing.is_some()
            && (recipe.peer.is_some() || recipe.lineage_monitor))
        || recipe.cohort.len() > 3
        || ((!recipe.cohort.is_empty() || recipe.ecology.is_some()) && !recipe.lineage_monitor)
        || (recipe.lineage_monitor
            && (recipe.managed_cross.is_some()
                || !recipe.teacher_cues.is_empty()
                || recipe.player_query.is_some()))
        || recipe.separate_residents.len() > 3
        || (recipe.separate_focal && recipe.scene_peer.is_none())
        || (recipe.activate_research_growth
            && !recipe.verify_growth_anchors
            && recipe.growth_anchor_reopen.is_none())
        || (recipe.growth_endpoint_reopen.is_some()
            && (!recipe.activate_research_growth || recipe.growth_anchor_reopen.is_none()))
        || (recipe.activate_research_growth
            && (recipe.peer.is_some() || recipe.lineage_monitor || recipe.managed_cross.is_some()))
        || recipe.teacher_cues.len() > 16
        || recipe.teacher_cues.windows(2).any(|c| c[0].at >= c[1].at)
        || recipe
            .teacher_cues
            .iter()
            .any(|c| c.at >= recipe.world_ticks || c.tokens.is_empty() || c.tokens.len() > 6)
    {
        return Err("invalid population fixture bounds".into());
    }
    let source = source.canonicalize()?;
    if fs::metadata(&source)?.len() > alife_training::MAX_CURRENT_CHECKPOINT_BYTES {
        return Err("population source exceeds the checkpoint bound".into());
    }
    let original = if fast_metrics_only {
        Vec::new()
    } else {
        fs::read(&source)?
    };
    fs::create_dir(output)?;
    let _budget = alife_storage::OutputBudget::register(output, 2 * 1024 * 1024 * 1024)?;
    let life = output.join("life");
    if source.extension().is_some_and(|v| v == "alife-checkpoint") {
        let current = read_current_training_checkpoint(&source)?;
        current.require_living_continuation()?;
        materialize_current_training_life(&current, &life)?;
    } else {
        copy_closed_life_inner(&source, &life, fast_metrics_only)?;
    }
    let save_path = life.join("world.json");
    let assets = life.join("world-assets");
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(&save_path, &assets)?;
    if loaded.save.creatures.len() > if recipe.lineage_monitor { 16 } else { 4 } {
        return Err("population fixture supports up to four resident lives".into());
    }
    let backend = match precreated_backend {
        Some(backend) => backend,
        None => GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1())?,
    };
    let hardware = serde_json::to_value(backend.hardware_receipt())?;
    let mut runtime =
        GpuLiveBrainRuntime::restore_qualia_population(backend, manifest, loaded.clone())
            .map_err(|error| format!("could not reopen native population: {error}"))?;
    let origin_sha256 = if fast_metrics_only {
        String::new()
    } else {
        sha256(&original)
    };
    let growth_anchor_audit =
        if recipe.verify_growth_anchors || recipe.growth_anchor_reopen.is_some() {
            Some(runtime.verify_qualia_growth_anchors(
                recipe.actor,
                &output.join("growth"),
                recipe.growth_anchor_reopen.as_deref(),
                recipe.activate_research_growth,
            )?)
        } else {
            None
        };
    let reopened_growth = recipe
        .growth_endpoint_reopen
        .as_ref()
        .map(|endpoint| {
            runtime.reopen_qualia_grown_life(recipe.actor, &loaded.save, &origin_sha256, endpoint)
        })
        .transpose()?;
    if recipe.lineage_monitor
        || recipe.peer.is_some()
        || recipe.managed_cross.is_some()
        || runtime.world().organism_registry().iter().count() > 1
    {
        qualia_lifecycle::attach_genetic_archive(&mut runtime, &output.join("lineage"))?;
    }
    if recipe.observe_planning {
        runtime.capture_qualia_candidate_uploads();
        runtime.set_saved_life_candidate_lookahead(recipe.enable_lookahead);
    }
    if runtime
        .semantic_prior_metrics()
        .is_some_and(|m| m.backend != "off")
    {
        return Err("population fixtures require a disabled semantic prior".into());
    }
    let development_prior = if recipe
        .peer
        .as_ref()
        .and_then(|p| p.founder.as_ref())
        .is_some_and(|f| f.learned_developmental_prior)
    {
        runtime.qualia_compact_development_prior(recipe.actor)?
    } else {
        None
    };
    let opening_private = if recipe.private_inventory && !recipe.lineage_monitor {
        Some(runtime.qualia_private_inventory(recipe.actor)?)
    } else {
        None
    };
    let world = runtime.world_mut();
    let focal = world
        .organism_registry()
        .get(recipe.actor)
        .or_else(|| {
            if recipe.lineage_monitor {
                world
                    .organism_registry()
                    .iter()
                    .find(|r| r.lifecycle().is_alive())
            } else {
                None
            }
        })
        .ok_or("population has no living scene anchor")?
        .world_entity_id();
    let anchor = if let Some(label) = recipe.scene_peer.as_ref() {
        world
            .entity_id(label)
            .filter(|id| {
                world
                    .organism_registry()
                    .get_by_world_entity_id(*id)
                    .is_some_and(|r| r.lifecycle().is_alive())
            })
            .ok_or("scene peer is not a live resident")?
    } else {
        focal
    };
    let body = world
        .entity(anchor)
        .ok_or("missing population scene body")?;
    let (origin, yaw) = (body.position, body.body_yaw);
    let transplant = recipe
        .transplant
        .as_ref()
        .map(|profile| qualia_lifecycle::replace_body(world, anchor, profile))
        .transpose()?;
    let hearing_control = recipe
        .disable_peer_hearing
        .as_deref()
        .map(|label| {
            use alife_core::SensorCapability;

            let target = world
                .entity_id(label)
                .ok_or("hearing control peer absent")?;
            let resident = world
                .organism_registry()
                .get_by_world_entity_id(target)
                .filter(|row| row.organism_id() != recipe.actor && row.lifecycle().is_alive())
                .ok_or("hearing control requires an independent live resident")?;
            let id = resident.organism_id();
            let mut body = resident.embodiment().clone();
            let before = body.sensor_gain(SensorCapability::Hearing);
            body.bind_simulated_adapter_without_sensor(
                0x5143_C190,
                world.tick(),
                SensorCapability::Hearing,
            )?;
            let after = body.sensor_gain(SensorCapability::Hearing);
            world.bind_simulated_embodiment(id, body)?;
            Ok::<_, Box<dyn std::error::Error>>(
                json!({"organism":id, "before":before, "after":after}),
            )
        })
        .transpose()?;
    if recipe.separate_focal {
        if focal == anchor {
            return Err("focal separation requires a different scene resident".into());
        }
        world.editor_move_object(focal, relative(origin, yaw, Vec3f::new(-16.0, 0.0, 0.0))?)?;
    }
    for (index, label) in recipe.separate_residents.iter().enumerate() {
        let target = world
            .entity_id(label)
            .filter(|id| {
                *id != anchor
                    && world
                        .organism_registry()
                        .get_by_world_entity_id(*id)
                        .is_some_and(|r| r.lifecycle().is_alive())
            })
            .ok_or("separated target is not an independent live resident")?;
        world.editor_move_object(
            target,
            relative(origin, yaw, Vec3f::new(-18.0, 0.0, 1.6 * index as f32))?,
        )?;
    }
    for label in &recipe.retire_props {
        let id = world
            .entity_id(label)
            .ok_or("retired population prop absent")?;
        if world
            .entity(id)
            .is_none_or(|o| o.kind == WorldObjectKind::Agent)
            || world.player_held_object() == Some(id)
        {
            return Err("only unreserved population props can be retired".into());
        }
        world.editor_remove_object(id)?;
    }
    let peer = recipe
        .peer
        .map(|peer| {
            admit_peer(
                world,
                recipe.actor,
                &peer.label,
                relative(origin, yaw, peer.position)?,
                peer.face
                    .map(|target| relative(origin, yaw, target))
                    .transpose()?,
                peer.founder.as_ref(),
                development_prior,
            )
        })
        .transpose()?;
    for peer in &recipe.cohort {
        admit_peer(
            world,
            recipe.actor,
            &peer.label,
            relative(origin, yaw, peer.position)?,
            peer.face.map(|p| relative(origin, yaw, p)).transpose()?,
            peer.founder.as_ref(),
            None,
        )?;
    }
    let mut props = Vec::new();
    for prop in &recipe.spawn_props {
        let kind = WorldObjectKind::from(prop.kind);
        if kind == WorldObjectKind::Agent {
            return Err("resident spawning requires the native admission path".into());
        }
        let id = world.editor_spawn_object(WorldEditorSpawnSpec {
            label: prop.label.clone(),
            kind,
            organism_id: None,
            position: relative(origin, yaw, prop.position)?,
            radius: prop.radius,
            nutrition: prop.nutrition,
            hazard_pain: prop.hazard_pain,
            token_id: prop.token_id,
        })?;
        prop.apply_surface_properties(world, id)?;
        props.push((&prop.label, id));
    }
    for label in &recipe.transparent_props {
        let id = props
            .iter()
            .find(|(name, _)| *name == label)
            .map(|(_, id)| *id)
            .ok_or("optical controls require a newly authored fixture prop")?;
        world.editor_set_optical_opacity(id, 0.0)?;
    }
    for link in &recipe.pressure_links {
        let plate = world
            .entity_id(&link.plate)
            .ok_or("population pressure plate absent")?;
        let gate = world
            .entity_id(&link.gate)
            .ok_or("population pressure gate absent")?;
        world.editor_link_pressure_gate_after(
            plate,
            gate,
            relative(origin, yaw, link.opens_at)?,
            link.minimum_load_radius,
            link.delay_ticks,
        )?;
    }
    for (label, material) in &recipe.inspection_panels {
        world.editor_cover_inspection_panel(
            world.entity_id(label).ok_or("population panel absent")?,
            *material,
        )?;
    }
    if let Some(ecology) = &recipe.ecology {
        if ecology.foods.is_empty()
            || ecology.foods.len() > 8
            || !(0.0..=0.8).contains(&ecology.habitat_pressure)
        {
            return Err("invalid bounded selection ecology".into());
        }
        let zone = EcologyZoneId(61_229);
        world.add_terrain_zone(TerrainZone::new(
            zone,
            "Qualia regrowth meadow",
            TerrainZoneKind::Meadow,
            origin,
            20.0,
            0.5,
            ecology.habitat_pressure,
        )?)?;
        for label in &ecology.foods {
            let id = world.entity_id(label).ok_or("selection food not present")?;
            world.track_resource_lifecycle(id, zone, 12, 128)?;
        }
    }
    let player_query = recipe
        .player_query
        .map(|query| -> Result<_> {
            let tokens = query
                .tokens
                .into_iter()
                .map(LanguageTokenId::new)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(world.emit_player_tokens(
                Some(recipe.actor),
                relative(origin, yaw, query.position)?,
                tokens,
            )?)
        })
        .transpose()?;
    let observed = recipe
        .observe_props
        .iter()
        .map(|label| {
            world
                .entity_id(label)
                .ok_or("observed population prop absent")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    runtime.reconcile_population()?;
    let admitted_private = if recipe.private_inventory {
        peer.map(|(id, _)| runtime.qualia_private_inventory(id))
            .transpose()?
    } else {
        None
    };
    let birth = recipe
        .managed_cross
        .as_ref()
        .map(|cross| qualia_lifecycle::cross(&mut runtime, recipe.actor, cross))
        .transpose()?;
    let start = runtime.world().tick().raw();
    let opening_lineage = recipe
        .lineage_monitor
        .then(|| qualia_lifecycle::lineage_census(runtime.world()));
    let end = start
        .checked_add(u64::from(recipe.world_ticks))
        .ok_or("population tick overflow")?;
    let deadline = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs() + 590;
    let mut trace = if fast_metrics_only {
        None
    } else {
        Some(BufWriter::new(File::create(
            output.join("population.jsonl"),
        )?))
    };
    let mut trace_sha = Sha256::new();
    let mut fast_paid_meals: u64 = 0;
    let mut fast_held_food_decisions: u64 = 0;
    let mut fast_offered_eat_held_food: u64 = 0;
    let mut fast_chose_eat_held_food: u64 = 0;
    let mut fast_death_tick: Option<u64> = None;
    let mut nursery_tick = None;
    let mut observed_tick = None;
    let mut nursery_events = Vec::new();
    let other_resident = runtime
        .world()
        .organism_registry()
        .iter()
        .find(|record| record.organism_id() != recipe.actor && record.lifecycle().is_alive())
        .map(WorldOrganismRecord::organism_id);
    let mut activation_readbacks = 0;
    while runtime.world().tick().raw() < end {
        if SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs() >= deadline {
            return Err("population runtime did not reach the declared endpoint".into());
        }
        let tick = runtime.world().tick().raw();
        if observed_tick != Some(tick) {
            runtime.clear_qualia_candidate_uploads();
            observed_tick = Some(tick);
        }
        if nursery_tick != Some(tick) && !recipe.teacher_cues.is_empty() {
            nursery_events = nursery_cues(
                runtime.world_mut(),
                recipe.actor,
                tick - start,
                origin,
                yaw,
                &recipe.teacher_cues,
                other_resident,
            )?;
            nursery_tick = Some(tick);
        }
        let (before, props_before, focal_alive_before, held_food_ids) = if fast_metrics_only {
            let alive_b = runtime
                .world()
                .organism_registry()
                .get(recipe.actor)
                .is_some_and(|r| r.lifecycle().is_alive());
            let held: std::collections::BTreeSet<u64> = observed
                .iter()
                .filter_map(|id| runtime.world().entity(*id))
                .filter(|o| {
                    o.kind == WorldObjectKind::Food
                        && o.carried_by == Some(recipe.actor)
                        && !o.consumed
                })
                .map(|o| o.id.raw())
                .collect();
            (Vec::new(), Vec::new(), alive_b, held)
        } else {
            (
                bodies(runtime.world())?,
                objects(runtime.world(), &observed),
                false,
                std::collections::BTreeSet::new(),
            )
        };
        if let Some(ns) = recipe.controlled_gpu_time_ns {
            runtime.set_stage_gpu_time(ns);
        }
        runtime
            .tick()
            .map_err(|error| format!("native population tick {tick}: {error}"))?;
        if runtime.world().tick().raw() == tick {
            std::thread::yield_now();
            continue;
        }
        if runtime.world().tick().raw() != tick + 1 {
            return Err("discontinuous population interval".into());
        }
        if fast_metrics_only {
            let alive_a = runtime
                .world()
                .organism_registry()
                .get(recipe.actor)
                .is_some_and(|r| r.lifecycle().is_alive());
            if focal_alive_before && !alive_a && fast_death_tick.is_none() {
                fast_death_tick = Some(tick + 1);
            }
            for patch in runtime.last_sealed_patches() {
                let header = patch.header();
                if header.world_tick.raw() != tick || header.organism_id != recipe.actor {
                    continue;
                }
                let outcome = patch.outcome();
                if !held_food_ids.is_empty() {
                    fast_held_food_decisions += 1;
                    if patch
                        .pre_action()
                        .perception()
                        .candidates()
                        .iter()
                        .any(|c| {
                            c.action_id.raw() == 210
                                && c.target
                                    .entity
                                    .is_some_and(|e| held_food_ids.contains(&e.raw()))
                        })
                    {
                        fast_offered_eat_held_food += 1;
                    }
                    for c in outcome.joint.iter().flat_map(|j| &j.channel_outcomes) {
                        if let Some(ev) = c.execution_evidence {
                            if ev.primitive.raw() == 210
                                && ev
                                    .command_target
                                    .is_some_and(|t| held_food_ids.contains(&t.raw()))
                            {
                                fast_chose_eat_held_food += 1;
                            }
                        }
                    }
                }
                for c in outcome.joint.iter().flat_map(|j| &j.channel_outcomes) {
                    if c.physical.energy_cost.0 > 0.0
                        && c.execution_evidence.is_some_and(|ev| ev.succeeded)
                        && c.physical.contact == alife_core::PhysicalContactKind::Consumed
                    {
                        fast_paid_meals += 1;
                    }
                }
            }
            continue;
        }
        let activation_anchors = if recipe.observe_neural_work
            && activation_readbacks < 32
            && runtime
                .last_activity_work_receipts()
                .iter()
                .any(|work| work.organism_id_raw == recipe.actor.raw() && work.tick == tick)
        {
            activation_readbacks += 1;
            Some(runtime.qualia_activation_anchor_readback(recipe.actor)?)
        } else {
            None
        };
        let mut row = serde_json::to_vec(&json!({
            "tick":tick, "before":before, "after":bodies(runtime.world())?,
            "props_before":props_before, "props_after":objects(runtime.world(), &observed),
            "events":decisions(&runtime, recipe.observe_planning)?, "utterances":runtime.world().audible_utterances(),
            "pressure_gates":runtime.world().pressure_gates().collect::<Vec<_>>(),
            "lineage":recipe.lineage_monitor.then(|| qualia_lifecycle::lineage_census(runtime.world())),
            "ecology":recipe.lineage_monitor.then(|| runtime.world().ecology_metrics()),
            "neural_work":recipe.observe_neural_work.then(|| runtime.last_activity_work_receipts()),
            "activation_anchors":activation_anchors,
            "teacher_emissions":nursery_events,
        }))?;
        row.push(b'\n');
        if let Some(t) = trace.as_mut() {
            t.write_all(&row)?;
        }
        trace_sha.update(&row);
    }
    if !recipe.teacher_cues.is_empty() {
        let labels: std::collections::BTreeSet<_> = ["qualia nursery gesture", "nursery-teacher"]
            .into_iter()
            .chain(
                recipe
                    .teacher_cues
                    .iter()
                    .filter_map(|cue| cue.speaker.as_deref()),
            )
            .collect();
        for label in labels {
            if let Some(id) = runtime.world().entity_id(label) {
                runtime.world_mut().editor_remove_object(id)?;
            }
        }
    }
    if let Some(mut t) = trace {
        t.flush()?;
        t.get_ref().sync_all()?;
    }
    runtime
        .quiesce_live_foundation_checkpoint(deadline + 120)
        .map_err(|error| {
            format!("could not drain population persistence at tick {end}: {error}")
        })?;
    let (endpoint, closed_creatures, growth_end) = if recipe.activate_research_growth {
        let growth = runtime.publish_grown_life(
            recipe.actor,
            &loaded.save,
            &origin_sha256,
            &output.join("growth"),
        )?;
        ("growth/grown-life.json", None, Some(growth))
    } else {
        let exact = runtime.capture_portable_checkpoint().map_err(|error| {
            format!("could not capture native population at tick {end}: {error}")
        })?;
        let published = GpuDurableSaveManifest::publish_snapshot(&save_path, &assets, &exact)
            .map_err(|error| {
                format!("could not publish native population at tick {end}: {error}")
            })?;
        if published.save != exact {
            return Err("portable population boundary changed during publication".into());
        }
        (
            "life/world.json",
            Some(qualia_lifecycle::census(&exact)),
            None,
        )
    };
    if (!fast_metrics_only && fs::read(&source)? != original) || runtime.world().tick().raw() != end
    {
        return Err("population checkpoint boundary changed during publication".into());
    }
    let focal_alive_at_end = runtime
        .world()
        .organism_registry()
        .get(recipe.actor)
        .is_some_and(|r| r.lifecycle().is_alive());
    let fast_metrics = fast_metrics_only.then(|| {
        json!({
            "paid_meals": fast_paid_meals,
            "held_food_decisions": fast_held_food_decisions,
            "offered_eat_held_food": fast_offered_eat_held_food,
            "chose_eat_held_food": fast_chose_eat_held_food,
            "death_tick": fast_death_tick,
            "focal_alive_at_end": focal_alive_at_end,
        })
    });
    let receipt = json!({
        "schema":1, "kind":"qualia-v3-population-stage", "hardware":hardware,
        "source_sha256":origin_sha256, "recipe_sha256":sha256(bytes),
        "opening_tick":start, "end_tick":end, "actor":recipe.actor, "peer":peer, "props":props,
        "scene_anchor":{"origin":origin,"yaw":yaw,"entity":anchor},
        "player_query":player_query,
        "hearing_control":hearing_control,
        "managed_cross":birth, "transplant":transplant, "opened_creatures":qualia_lifecycle::census(&loaded.save),
        "opening_lineage":opening_lineage,
        "development_prior":development_prior.map(|prior| prior.canonical_bytes()),
        "private_opening":opening_private, "private_admitted":admitted_private,
        "growth_anchor_audit":growth_anchor_audit,"growth_endpoint":growth_end,
        "reopened_growth_endpoint":reopened_growth,
        "closed_creatures":closed_creatures,
        "endpoint":endpoint,
        "endpoint_sha256":if fast_metrics_only { String::new() } else { sha256(&fs::read(output.join(endpoint))?) },
        "trace_sha256":format!("{:x}", trace_sha.finalize()),
        "prior":runtime.semantic_prior_metrics(),
        "fast_metrics":fast_metrics,
    });
    if !fast_metrics_only {
        alife_storage::write(
            output.join("population.receipt.json"),
            serde_json::to_vec_pretty(&receipt)?,
        )?;
    }
    Ok(receipt)
}
