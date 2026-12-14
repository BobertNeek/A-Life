use super::*;
mod teaching_feedback;
mod thermal_shelter;
use crate::foundation_training::food_outcome::{
    ownership, FoodOutcomeObservation, FoodOwnershipSnapshot, FoundationFoodOutcome,
};
use crate::foundation_training_cycle::{continuous_world, retained_navigation_tasks as navigation};
use crate::gpu_live_runtime::workbench::DecisionEvidenceRow;
use alife_core::{LanguageTokenId, Tick, UtteranceSourceKind, Vec3f, WorldEntityId};
use alife_world::{WorldEditorSpawnSpec, WorldObjectKind};
pub use navigation::TaskSpec as NavigationTaskSpec;
use teaching_feedback::{FeedbackRule, TeachingFeedback};
use thermal_shelter::{ThermalShelter, ThermalShelterSpec};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomScenarioSpec {
    pub room_id: String,
    pub setup: ScenarioSetup,
    #[serde(default)]
    pub assertions: Vec<ScenarioAssertion>,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScenarioSetup {
    SavedLifeBaseline,
    FlatPhysical {
        fixture: super::FlatFixture,
    },
    PublishedOpening {
        case: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_chemicals: Option<alife_core::ChemicalOverrides>,
    },
    CueFreeFood,
    NavigationTask {
        task: NavigationTaskSpec,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_chemicals: Option<alife_core::ChemicalOverrides>,
    },
    CustomWorld {
        #[serde(default)]
        terrain: Option<TerrainRoomSpec>,
        #[serde(default)]
        remove_labels: Vec<String>,
        #[serde(default)]
        observe_labels: Vec<String>,
        #[serde(default)]
        record_visibility: bool,
        #[serde(default)]
        social_peer_position: Option<Vec3f>,
        #[serde(default)]
        pressure_gate: Option<PressureGateRoomSpec>,
        #[serde(default)]
        move_props: Vec<MovePropSpec>,
        #[serde(default)]
        events: Vec<RoomEvent>,
        #[serde(default)]
        spawn_props: Vec<ScenarioSpawnPropSpec>,
        #[serde(default)]
        utterances: Vec<ScheduledUtteranceSpec>,
        #[serde(default)]
        require_teacher_free: bool,
        #[serde(default)]
        require_true_silence: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        initial_chemicals: Option<alife_core::ChemicalOverrides>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        chemical_clamp: Option<alife_core::ChemicalOverrides>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        chemical_events: Vec<ScheduledChemicalEvent>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        teaching_feedback: Option<FeedbackRule>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thermal_shelter: Option<ThermalShelterSpec>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduledChemicalEvent {
    pub offset_ticks: u16,
    pub set_chemicals: alife_core::ChemicalOverrides,
    #[serde(default)]
    pub update_clamp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PressureGateRoomSpec {
    pub plate: String,
    pub gate: String,
    pub open_position: Vec3f,
    pub corridor: [Vec3f; 2],
    pub minimum_load_radius: f32,
    pub connected: bool,
}

impl PressureGateRoomSpec {
    fn configure(
        &self,
        world: &mut alife_world::HeadlessWorld,
        props: &[(String, WorldEntityId)],
    ) -> Result<serde_json::Value> {
        let id = |label: &str| {
            props
                .iter()
                .find(|(name, _)| name == label)
                .map(|(_, id)| *id)
                .ok_or_else(|| Error::request("pressure mechanism needs observed plate and gate"))
        };
        let plate = id(&self.plate)?;
        let gate = id(&self.gate)?;
        let [before, after] = self.corridor;
        if world.grounded_unladen_endpoint(before, after).is_some() {
            return Err(Error::request(
                "closed pressure gate does not obstruct the witnessed corridor",
            ));
        }
        let mut preview = world.clone();
        preview
            .editor_link_pressure_gate(plate, gate, self.open_position, self.minimum_load_radius)
            .map_err(Error::request)?;
        let link = preview
            .pressure_gates()
            .find(|link| link.plate == plate)
            .copied()
            .ok_or_else(|| Error::request("missing native pressure gate link"))?;
        preview
            .editor_move_object(gate, link.open_position)
            .map_err(Error::request)?;
        if preview.grounded_unladen_endpoint(before, after).is_none() {
            return Err(Error::request(
                "open pressure gate does not clear the witnessed corridor",
            ));
        }
        if self.connected {
            world
                .editor_link_pressure_gate(
                    plate,
                    gate,
                    self.open_position,
                    self.minimum_load_radius,
                )
                .map_err(Error::request)?;
        }
        Ok(serde_json::json!({"link":link,"connected":self.connected,"corridor":self.corridor}))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainRoomSpec {
    pub surface: alife_world::TerrainData,
    pub route_witness: Vec<Vec3f>,
    #[serde(default)]
    pub carry_prop: Option<String>,
    #[serde(default)]
    pub after_move_route: Option<AfterMoveRoute>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AfterMoveRoute {
    /// The validated original route starts its post-event segment at this waypoint.
    pub closes_original: bool,
    pub alternate: Vec<Vec3f>,
}

impl TerrainRoomSpec {
    fn attach(&self, world: &mut alife_world::HeadlessWorld) -> Result<()> {
        if self.surface.heights.len() > 262_144
            || self.surface.obstacles.len() > 128
            || !(1..=32).contains(&self.route_witness.len())
        {
            return Err(Error::request(
                "terrain room exceeds the grid, obstacle or route limit",
            ));
        }
        let terrain = alife_world::WorldTerrain::new(self.surface.clone(), Default::default())
            .map_err(Error::request)?;
        world
            .attach_terrain_in_place(terrain)
            .map_err(Error::request)
    }

    fn inspect(
        &self,
        room: &WorkbenchRoom,
        props: &[(String, WorldEntityId)],
        events: &[(usize, RoomEvent, WorldEntityId)],
    ) -> Result<serde_json::Value> {
        let world = &room.world;
        let actor = world
            .organism_registry()
            .get(room.actor)
            .ok_or_else(|| Error::request("missing terrain actor"))?;
        let mut at = world
            .entity(actor.world_entity_id())
            .ok_or_else(|| Error::request("missing terrain body"))?
            .position;
        if world
            .object_snapshots()
            .iter()
            .any(|o| o.carried_by == Some(room.actor))
        {
            return Err(Error::request(
                "unladen terrain witness requires an unladen actor",
            ));
        }
        let mut grounded = vec![at];
        let cargo_radius = self
            .carry_prop
            .as_ref()
            .map(|label| {
                props
                    .iter()
                    .find(|(name, _)| name == label)
                    .and_then(|(_, id)| world.entity(*id))
                    .filter(|o| {
                        matches!(o.kind, WorldObjectKind::Ball | WorldObjectKind::ActivityToy)
                    })
                    .map(|o| o.radius)
                    .ok_or_else(|| Error::request("missing carry route cargo"))
            })
            .transpose()?;
        for &point in &self.route_witness {
            at = match cargo_radius {
                Some(radius) => world.grounded_carry_endpoint(at, point, radius),
                None => world.grounded_unladen_endpoint(at, point),
            }
            .ok_or_else(|| Error::request("terrain witness crosses impassable geometry"))?;
            grounded.push(at);
        }
        let mut opening = serde_json::json!({
            "kind":"retained_terrain_room_v1", "binding":world.terrain_binding(),
            "route_witness":grounded,
            "opening_body_observation":super::flat_fixture::observe(world, room.actor, false, props).map_err(Error::request)?
        });
        if let Some(radius) = cargo_radius {
            opening["carried_prop_radius"] = serde_json::json!(radius);
        }
        if let Some(change) = &self.after_move_route {
            let [(ordinal, event, entity)] = events else {
                return Err(Error::request(
                    "route change needs one observed native event",
                ));
            };
            let EventTrigger::NearWaypoint { position, .. } = event.when else {
                return Err(Error::request(
                    "route change must follow reaching the waypoint",
                ));
            };
            if self.route_witness.first() != Some(&position)
                || self.route_witness.len() < 2
                || cargo_radius.is_some()
                || !(2..=16).contains(&change.alternate.len())
                || change.alternate.last() != self.route_witness.last()
                || world
                    .entity(*entity)
                    .is_none_or(|gate| gate.kind != WorldObjectKind::Obstacle)
            {
                return Err(Error::request(
                    "route evidence needs matched physical start, gate and exit",
                ));
            }
            // Use the same ordinary editor move on an isolated world copy. The
            // actual room still receives the event only after its actor arrives.
            let mut moved = world.clone();
            moved
                .editor_move_object(*entity, event.move_prop.position)
                .map_err(Error::request)?;
            let waypoint = grounded[1];
            let original = self.route_witness[1..]
                .iter()
                .try_fold(waypoint, |start, &end| {
                    moved.grounded_unladen_endpoint(start, end)
                });
            if original.is_none() != change.closes_original {
                return Err(Error::request(
                    "native gate move does not produce the declared closure",
                ));
            }
            let mut alternative = vec![waypoint];
            for &end in &change.alternate {
                let next = moved
                    .grounded_unladen_endpoint(*alternative.last().unwrap(), end)
                    .ok_or_else(|| {
                        Error::request("alternate route is impassable after the native gate move")
                    })?;
                alternative.push(next);
            }
            opening["after_move_route"] = serde_json::json!({
                "event": ordinal, "gate":entity,
                "original_blocked":original.is_none(),
                "alternate":alternative,
            });
        }
        for (name, id) in props {
            if let Some(o) = world
                .entity(*id)
                .filter(|o| o.kind == WorldObjectKind::Hazard)
            {
                opening["hazard_properties"][name] =
                    serde_json::json!([o.hazard_pain, o.grounded_physical.surface_temperature]);
            }
        }
        Ok(opening)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldObjectKindDto {
    Agent,
    Food,
    Hazard,
    Obstacle,
    Token,
    Ball,
    ActivityToy,
    PressurePlate,
}

impl From<WorldObjectKindDto> for WorldObjectKind {
    fn from(kind: WorldObjectKindDto) -> Self {
        match kind {
            WorldObjectKindDto::Agent => Self::Agent,
            WorldObjectKindDto::Food => Self::Food,
            WorldObjectKindDto::Hazard => Self::Hazard,
            WorldObjectKindDto::Obstacle => Self::Obstacle,
            WorldObjectKindDto::Token => Self::Token,
            WorldObjectKindDto::Ball => Self::Ball,
            WorldObjectKindDto::ActivityToy => Self::ActivityToy,
            WorldObjectKindDto::PressurePlate => Self::PressurePlate,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MovePropSpec {
    pub label: String,
    pub position: Vec3f,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScenarioSpawnPropSpec {
    pub label: String,
    pub kind: WorldObjectKindDto,
    pub position: Vec3f,
    pub nutrition: f32,
    pub hazard_pain: f32,
    pub radius: f32,
    pub token_id: Option<u32>,
    #[serde(default)]
    pub surface_temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_material: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_color: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface_chemical: Option<[f32; 3]>,
}

impl ScenarioSpawnPropSpec {
    pub(crate) fn apply_surface_properties(
        &self,
        world: &mut alife_world::HeadlessWorld,
        id: WorldEntityId,
    ) -> std::result::Result<(), String> {
        if self.surface_temperature.is_none()
            && self.surface_material.is_none()
            && self.surface_color.is_none()
            && self.surface_chemical.is_none()
        {
            return Ok(());
        }
        let mut physical = world
            .entity(id)
            .ok_or("missing fixture object")?
            .grounded_physical;
        if let Some(temperature) = self.surface_temperature {
            if !(-0.9..=0.9).contains(&temperature) {
                return Err("surface temperature outside fixture bounds".into());
            }
            physical.surface_temperature = temperature;
        }
        if let Some(material) = self.surface_material {
            physical.material = material;
        }
        if let Some(color) = self.surface_color {
            physical.color = color;
        }
        if let Some(chemical) = self.surface_chemical {
            if !chemical
                .into_iter()
                .all(|value| value.is_finite() && (-1.0..=1.0).contains(&value))
            {
                return Err("surface chemical outside [-1.0, 1.0] bounds".into());
            }
            physical.chemical = chemical;
        }
        world
            .set_grounded_physical_properties(id, physical)
            .map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoomEvent {
    pub when: EventTrigger,
    pub move_prop: MovePropSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EventTrigger {
    AtTick { offset: u16 },
    NearWaypoint { position: Vec3f, radius: f32 },
}

impl EventTrigger {
    fn matches(&self, elapsed: u64, actor: Option<Vec3f>) -> bool {
        match *self {
            Self::AtTick { offset } => elapsed == u64::from(offset),
            Self::NearWaypoint { position, radius } => {
                actor.is_some_and(|p| (p.x - position.x).hypot(p.z - position.z) <= radius)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduledUtteranceSpec {
    pub offset_ticks: u16,
    pub source_position: Vec3f,
    pub addressee_organism: bool,
    #[serde(default)]
    pub address_peer: bool,
    pub words: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MarginMask {
    Representative,
    MotorChannel { channel: u8 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScenarioAssertion {
    RequireRepresentativeAction {
        action_id: u32,
        target_label: Option<String>,
        within_decisions: usize,
    },
    ForbidRepresentativeAction {
        action_id: u32,
        target_label: Option<String>,
        within_decisions: usize,
    },
    RequireMotorChannelAction {
        channel: u8,
        action_id: u32,
        target_label: Option<String>,
        within_decisions: usize,
    },
    ForbidMotorChannelAction {
        channel: u8,
        action_id: u32,
        target_label: Option<String>,
        within_decisions: usize,
    },
    RequireMinLogitMargin {
        mask: MarginMask,
        preferred_action_id: u32,
        preferred_target_label: Option<String>,
        min_margin: f32,
        at_decision: usize,
    },
    RequireApproachTarget {
        target_label: String,
        min_distance_reduction: f32,
    },
    RequireFoodConsumed {
        target_label: Option<String>,
        min_meals: u32,
    },
    RequireSpokenWord {
        word: String,
        within_decisions: usize,
    },
    ForbidCreatureSpeech {
        within_decisions: usize,
    },
    RequireNavigationCaptured,
    RequireNavigationTraversed,
    RequireAliveAtEnd,
}

#[derive(Clone, Default)]
struct RoomTargetResolver {
    labels: BTreeMap<String, BTreeSet<u64>>,
}

impl RoomTargetResolver {
    fn insert(&mut self, label: String, id: WorldEntityId) {
        self.labels.entry(label).or_default().insert(id.raw());
    }

    fn resolve(&self, label: &str) -> Result<WorldEntityId> {
        match self.labels.get(label) {
            None => Err(Error::request(format!("unknown target label {label:?}"))),
            Some(ids) if ids.len() == 1 => Ok(WorldEntityId(*ids.first().expect("one target"))),
            _ => Err(Error::request(format!("ambiguous target label {label:?}"))),
        }
    }

    fn remove(&mut self, id: WorldEntityId) {
        self.labels.retain(|_, ids| {
            ids.remove(&id.raw());
            !ids.is_empty()
        });
    }

    fn optional(&self, label: &Option<String>) -> Result<Option<WorldEntityId>> {
        label
            .as_deref()
            .map(|label| self.resolve(label))
            .transpose()
    }
}

#[derive(Clone)]
struct Utterance {
    spec: ScheduledUtteranceSpec,
    addressee: Option<alife_core::OrganismId>,
    tokens: Vec<LanguageTokenId>,
}

pub(super) struct RoomCut {
    teaching_feedback: Option<TeachingFeedback>,
    thermal_shelter: Option<ThermalShelter>,
    pub spec: RoomScenarioSpec,
    pub opening: Option<serde_json::Value>,
    flat: Option<super::flat_fixture::Opened>,
    observed_props: Vec<(String, WorldEntityId)>,
    pub room: WorkbenchRoom,
    pub(super) gpu: Arc<GpuTypedCutSnapshot>,
    resolver: RoomTargetResolver,
    navigation: Option<navigation::TaskState>,
    scheduled: Vec<Utterance>,
    events: Vec<(usize, RoomEvent, WorldEntityId)>,
    chemical_clamp: Option<alife_core::ChemicalOverrides>,
    chemical_events: Vec<ScheduledChemicalEvent>,
    record_homeostasis: bool,
    teacher_free: bool,
    silence: bool,
    lexicon: BTreeMap<String, LanguageTokenId>,
}

impl RoomCut {
    pub fn new(
        spec: RoomScenarioSpec,
        mut room: WorkbenchRoom,
        gpu: Arc<GpuTypedCutSnapshot>,
        phenotype: &BrainPhenotype,
        pre_step_ticks: usize,
    ) -> Result<Self> {
        let result = (|| {
            let codebook = phenotype.language_codebook();
            let mut lexicon: BTreeMap<_, _> = (1..codebook.code_count())
                .map(|raw| {
                    let token = LanguageTokenId::new(raw).expect("bounded codebook token");
                    (codebook.pronounceable_symbol(token), token)
                })
                .collect();
            for &(word, raw) in alife_core::BASIC_VOCABULARY_V1 {
                lexicon.insert(
                    word.to_string(),
                    LanguageTokenId::new(raw).expect("bounded codebook token"),
                );
            }
            let mut resolver = RoomTargetResolver::default();
            for object in room.world.object_snapshots() {
                if object.kind != WorldObjectKind::Agent {
                    resolver.insert(object.label, object.id);
                    resolver.insert(format!("entity_{}", object.id.raw()), object.id);
                }
            }
            let flat = if let ScenarioSetup::FlatPhysical { fixture } = &spec.setup {
                Some(
                    super::flat_fixture::configure(&mut room.world, room.actor, fixture)
                        .map_err(Error::request)?,
                )
            } else {
                None
            };
            let mut opening = if let ScenarioSetup::PublishedOpening { case, .. } = &spec.setup {
                Some(
                    super::published_rooms::configure(&mut room.world, room.actor, case)
                        .map_err(Error::request)?,
                )
            } else {
                flat.as_ref().map(|f| f.setup.clone())
            };
            if opening.is_some() {
                resolver = RoomTargetResolver::default();
                for object in room.world.object_snapshots() {
                    if object.kind != WorldObjectKind::Agent {
                        resolver.insert(object.label, object.id);
                        resolver.insert(format!("entity_{}", object.id.raw()), object.id);
                    }
                }
            }
            let mut observed_props = Vec::new();
            let mut navigation = None;
            let mut scheduled = Vec::new();
            let mut pending_events = Vec::new();
            let mut room_chemical_clamp: Option<alife_core::ChemicalOverrides> = None;
            let mut room_chemical_events: Vec<ScheduledChemicalEvent> = Vec::new();
            let mut record_homeostasis = false;
            let mut feedback = None;
            let mut shelter = None;
            let (mut teacher_free, mut silence) = (false, false);
            match &spec.setup {
                ScenarioSetup::SavedLifeBaseline => {}
                ScenarioSetup::FlatPhysical { .. } => {
                    teacher_free = true;
                    silence = true;
                }
                ScenarioSetup::PublishedOpening {
                    initial_chemicals, ..
                } => {
                    teacher_free = true;
                    if let (Some(initial), Some(scene)) = (initial_chemicals, &opening) {
                        room.world
                            .apply_organism_chemical_overrides(room.actor, initial)
                            .map_err(Error::request)?;
                        record_homeostasis = true;
                        for role in ["food", "toy", "obstacle", "hazard"] {
                            if let Some(id) = scene[role]["id"].as_u64() {
                                observed_props.push((role.to_owned(), WorldEntityId(id)));
                            }
                        }
                    }
                }
                ScenarioSetup::CueFreeFood => {
                    let food =
                        continuous_world::workbench_cue_free_food(&mut room.world, room.actor)
                            .map_err(Error::request)?;
                    resolver.insert("cue_free_food".into(), food);
                }
                ScenarioSetup::NavigationTask {
                    task,
                    initial_chemicals,
                } => {
                    let state = navigation::configure(&mut room.world, room.actor, *task)
                        .map_err(Error::request)?;
                    if let Some(initial) = initial_chemicals {
                        room.world
                            .apply_organism_chemical_overrides(room.actor, initial)
                            .map_err(Error::request)?;
                        record_homeostasis = true;
                        observed_props.push(("navigation_target".to_owned(), state.target));
                        let obstacles: Vec<_> = state
                            .walls
                            .iter()
                            .filter_map(|id| {
                                let wall = room.world.entity(*id)?;
                                let (p, r) = (wall.position, wall.radius);
                                Some([p.x - r, p.z - r, p.x + r, p.z + r])
                            })
                            .collect();
                        opening = Some(serde_json::json!({ "navigation_obstacles": obstacles }));
                    }
                    resolver.insert("navigation_target".into(), state.target);
                    navigation = Some(state);
                }
                ScenarioSetup::CustomWorld {
                    terrain,
                    remove_labels,
                    observe_labels,
                    record_visibility: _,
                    social_peer_position,
                    pressure_gate,
                    move_props,
                    events,
                    spawn_props,
                    utterances,
                    require_teacher_free,
                    require_true_silence,
                    initial_chemicals,
                    chemical_clamp,
                    chemical_events,
                    teaching_feedback,
                    thermal_shelter,
                } => {
                    if let Some(terrain) = terrain {
                        terrain.attach(&mut room.world)?;
                    }
                    teacher_free = *require_teacher_free;
                    silence = *require_true_silence;
                    if silence && (!teacher_free || !utterances.is_empty()) {
                        return Err(Error::request(
                            "true silence requires teacher-free and no scripted speech",
                        ));
                    }
                    for label in remove_labels {
                        let id = resolver.resolve(label)?;
                        room.world
                            .editor_remove_object(id)
                            .map_err(Error::request)?;
                        resolver.remove(id);
                    }
                    for prop in move_props {
                        room.world
                            .editor_move_object(resolver.resolve(&prop.label)?, prop.position)
                            .map_err(Error::request)?;
                    }
                    for prop in spawn_props {
                        let kind = WorldObjectKind::from(prop.kind);
                        if kind == WorldObjectKind::Agent
                            || prop.label.is_empty()
                            || prop.label.starts_with("entity_")
                            || resolver.labels.contains_key(&prop.label)
                        {
                            return Err(Error::request(
                                "spawned prop has an invalid kind or conflicting label",
                            ));
                        }
                        let id = room
                            .world
                            .editor_spawn_object(WorldEditorSpawnSpec {
                                label: prop.label.clone(),
                                kind,
                                organism_id: None,
                                position: prop.position,
                                nutrition: prop.nutrition,
                                hazard_pain: prop.hazard_pain,
                                radius: prop.radius,
                                token_id: prop.token_id,
                            })
                            .map_err(Error::request)?;
                        prop.apply_surface_properties(&mut room.world, id)
                            .map_err(Error::request)?;
                        resolver.insert(prop.label.clone(), id);
                        resolver.insert(format!("entity_{}", id.raw()), id);
                    }
                    if observe_labels.len() > if pressure_gate.is_some() { 6 } else { 4 } {
                        return Err(Error::request(
                            "observe_labels accepts at most four objects",
                        ));
                    }
                    for label in observe_labels {
                        let id = resolver.resolve(label)?;
                        if observed_props.iter().any(|(_, other)| *other == id) {
                            return Err(Error::request("repeated observed object"));
                        }
                        observed_props.push((label.clone(), id));
                    }
                    if events.len() > 16 {
                        return Err(Error::request("room supports at most sixteen world events"));
                    }
                    for (ordinal, event) in events.iter().enumerate() {
                        event
                            .move_prop
                            .position
                            .validate()
                            .map_err(Error::request)?;
                        if let EventTrigger::NearWaypoint { position, radius } = event.when {
                            position.validate().map_err(Error::request)?;
                            if !radius.is_finite() || radius <= 0.0 {
                                return Err(Error::request(
                                    "waypoint needs a positive finite radius",
                                ));
                            }
                        }
                        let id = resolver.resolve(&event.move_prop.label)?;
                        if !spawn_props.iter().any(|p| p.label == event.move_prop.label) {
                            return Err(Error::request("world events may move only fixture props"));
                        }
                        if !observed_props.iter().any(|(_, observed)| *observed == id) {
                            return Err(Error::request("event target must be an observed prop"));
                        }
                        pending_events.push((ordinal, event.clone(), id));
                    }
                    let peer = if let Some(position) = social_peer_position {
                        let next = room
                            .world
                            .organism_entity_ids()
                            .iter()
                            .map(|(id, _)| id.raw())
                            .max()
                            .unwrap_or(room.actor.raw())
                            .checked_add(1)
                            .ok_or_else(|| Error::request("peer ID exhausted"))?;
                        let id = alife_core::OrganismId(next);
                        let entity = room
                            .world
                            .spawn_social_agent("qualia-social-peer", id, *position, 0.0)
                            .map_err(Error::request)?;
                        observed_props.push(("social_peer".to_owned(), entity));
                        opening = Some(
                            serde_json::json!({"social_peer":id,"social_entity":entity,"position":position}),
                        );
                        Some(id)
                    } else {
                        None
                    };
                    for utterance in utterances {
                        if !(1..=6).contains(&utterance.words.len()) {
                            return Err(Error::request("scripted speech needs one to six tokens"));
                        }
                        utterance
                            .source_position
                            .validate()
                            .map_err(Error::request)?;
                        let tokens = utterance
                            .words
                            .iter()
                            .map(|word| {
                                lexicon
                                    .get(word)
                                    .copied()
                                    .ok_or_else(|| Error::request(format!("unknown word {word:?}")))
                            })
                            .collect::<Result<_>>()?;
                        scheduled.push(Utterance {
                            spec: utterance.clone(),
                            addressee: if utterance.address_peer {
                                if utterance.addressee_organism {
                                    return Err(Error::request("cue has two addressees"));
                                }
                                Some(peer.ok_or_else(|| {
                                    Error::request("peer cue requires a native peer")
                                })?)
                            } else {
                                utterance.addressee_organism.then_some(room.actor)
                            },
                            tokens,
                        });
                    }
                    if let Some(chem) = initial_chemicals {
                        room.world
                            .apply_organism_chemical_overrides(room.actor, chem)
                            .map_err(Error::request)?;
                        record_homeostasis = true;
                    }
                    if let Some(clamp) = chemical_clamp {
                        room.world
                            .apply_organism_chemical_overrides(room.actor, clamp)
                            .map_err(Error::request)?;
                        room_chemical_clamp = Some(*clamp);
                        record_homeostasis = true;
                    }
                    if let Some(rule) = teaching_feedback {
                        if chemical_clamp.as_ref().and_then(|c| c.pain).is_some()
                            || chemical_events
                                .iter()
                                .any(|e| e.update_clamp && e.set_chemicals.pain.is_some())
                        {
                            return Err(Error::request(
                                "teaching feedback requires unconstrained pain",
                            ));
                        }
                        feedback = Some(TeachingFeedback::new(rule, &resolver, &scheduled)?);
                    }
                    if let Some(spec) = thermal_shelter {
                        shelter = Some(ThermalShelter::resolve(spec, &resolver)?);
                        record_homeostasis = true;
                    }
                    if !chemical_events.is_empty() {
                        if chemical_events.len() > 16 {
                            return Err(Error::request(
                                "room supports at most sixteen chemical events",
                            ));
                        }
                        for ev in chemical_events {
                            alife_core::Validate::validate_contract(&ev.set_chemicals)
                                .map_err(Error::request)?;
                        }
                        room_chemical_events = chemical_events.clone();
                        record_homeostasis = true;
                    }
                    if let Some(terrain) = terrain {
                        opening = Some(terrain.inspect(&room, &observed_props, &pending_events)?);
                    }
                    if let Some(gate) = pressure_gate {
                        let value = opening.as_mut().ok_or_else(|| {
                            Error::request("pressure gate requires a terrain witness")
                        })?;
                        value["pressure_gate"] =
                            gate.configure(&mut room.world, &observed_props)?;
                    }
                }
            }
            if !room.alive() {
                return Err(Error::request("cut actor is dead"));
            }
            for assertion in &spec.assertions {
                assertion.validate(&resolver, &lexicon, navigation.is_some())?;
            }
            let cut = Self {
                teaching_feedback: feedback,
                thermal_shelter: shelter,
                spec: spec.clone(),
                opening,
                flat,
                observed_props,
                room,
                gpu,
                resolver,
                navigation,
                scheduled,
                events: pending_events,
                chemical_clamp: room_chemical_clamp,
                chemical_events: room_chemical_events,
                record_homeostasis,
                teacher_free,
                silence,
                lexicon,
            };
            if pre_step_ticks == 0 {
                cut.run().validate_teaching(true)?;
            }
            Ok(cut)
        })();
        result.map_err(|error: Error| error.room(&spec.room_id))
    }

    pub fn run(&self) -> RoomRun {
        let mut run = RoomRun {
            id: self.spec.room_id.clone(),
            flat: self.flat.clone(),
            observed_props: self.observed_props.clone(),
            observed_pre: None,
            record_pressure_gates: matches!(
                &self.spec.setup,
                ScenarioSetup::CustomWorld {
                    pressure_gate: Some(_),
                    ..
                }
            ),
            record_visibility: matches!(
                &self.spec.setup,
                ScenarioSetup::CustomWorld {
                    record_visibility: true,
                    ..
                }
            ),
            interval_observations: Vec::new(),
            room: self.room.clone(),
            gpu: self.gpu.clone(),
            resolver: self.resolver.clone(),
            assertions: self.spec.assertions.clone(),
            navigation: self.navigation.clone(),
            navigation_outcome: None,
            scheduled: self.scheduled.clone(),
            events: self.events.clone(),
            chemical_clamp: self.chemical_clamp,
            chemical_events: self.chemical_events.clone(),
            teaching_feedback: self.teaching_feedback.clone(),
            thermal_shelter: self.thermal_shelter,
            record_homeostasis: self.record_homeostasis,
            teacher_free: self.teacher_free,
            silence: self.silence,
            lexicon: self.lexicon.clone(),
            cut_tick: self.room.world.tick().raw(),
            records: Vec::new(),
            activations: Vec::new(),
            replay_rows: Vec::new(),
            utterances: Vec::new(),
            seen_speech: self
                .room
                .world
                .audible_utterances()
                .iter()
                .map(|u| u.utterance_id.raw())
                .collect(),
            initial_distances: BTreeMap::new(),
            minimum_distances: BTreeMap::new(),
            food: BTreeMap::new(),
            first_ownership: BTreeMap::new(),
            meal_ticks: BTreeMap::new(),
            ownership: BTreeMap::new(),
            pickups: Vec::new(),
            pose_before: None,
        };
        for object in self.room.world.object_snapshots() {
            if matches!(
                object.kind,
                WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy
            ) {
                run.food.insert(
                    object.id.raw(),
                    (
                        object.label,
                        object.kind,
                        FoundationFoodOutcome::new(self.room.actor, object.id),
                    ),
                );
            }
        }
        run.observe_distances();
        run.initial_distances = run.minimum_distances.clone();
        run
    }

    pub fn install_cut_policy(
        &mut self,
        policy: &Policy,
        gpu: Arc<GpuTypedCutSnapshot>,
    ) -> Result<()> {
        self.room
            .install_policy(&policy.inputs, &policy.phenotype)
            .map_err(|error| Error::request(error).room(&self.spec.room_id))?;
        self.gpu = gpu;
        Ok(())
    }

    pub fn commit_cut(&mut self, run: RoomRun, gpu: Arc<GpuTypedCutSnapshot>) {
        self.room = run.room;
        self.gpu = gpu;
        self.navigation = run.navigation;
    }
}

#[derive(Debug, Serialize)]
struct PaidPickup {
    decision_index: usize,
    target_entity: DecimalU64,
    energy_cost: f32,
}
#[derive(Debug, Serialize, Clone)]
struct CandidateInput {
    action_id: u32,
    entity: Option<DecimalU64>,
    family: u8,
    features: alife_core::CandidateFeatureVector,
}
#[derive(Clone, Debug, Serialize)]
struct MovementEvidence {
    primitive: u32,
    entity: DecimalU64,
    range_change: f64,
    energy_cost: f32,
}
struct DecisionRecord {
    movement: Option<MovementEvidence>,
    inputs: Option<Vec<CandidateInput>>,
    heard_player_tokens: Vec<u32>,
    tick: u64,
    candidates: Vec<(u32, Option<WorldEntityId>)>,
    logits: Vec<f32>,
    representative: u16,
    motors: [u16; 6],
    representative_mask: u32,
    motor_masks: [u32; 6],
}

#[derive(Debug, Serialize)]
struct DecisionTrace {
    movement: Option<MovementEvidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_inputs: Option<Vec<CandidateInput>>,
    heard_player_tokens: Vec<u32>,
    decision_index: usize,
    world_tick: DecimalU64,
    representative_index: u16,
    motor_indices: [u16; 6],
    selected_action_id: u32,
    selected_target_entity_id: Option<DecimalU64>,
    representative_mask: u32,
    motor_masks: [u32; 6],
    logits: Vec<Option<f32>>,
}

#[derive(Debug, Serialize)]
struct CreatureUtterance {
    paid: bool,
    approaching_food: Option<DecimalU64>,
    utterance_id: DecimalU64,
    world_tick: DecimalU64,
    token_ids: Vec<u32>,
    words: Vec<String>,
}

#[derive(Debug, Serialize)]
struct FoodOutcome {
    first_ownership_tick: Option<DecimalU64>,
    paid_meal_ticks: Vec<DecimalU64>,
    target_label: String,
    target_entity_id: DecimalU64,
    explicit_grab_acquisition_events: usize,
    ordinary_acquisition_events: usize,
    consumption_events: usize,
    nourished_meal_events: usize,
}

#[derive(Debug, Serialize)]
struct NavigationOutcome {
    kind: navigation::TaskKind,
    actor_position: Vec3f,
    target_position: Vec3f,
    distance: f32,
    goal_distance: f32,
    minimum_distance: f32,
    path_length: f32,
    captured: bool,
    native_target_consumed: bool,
    traversed: bool,
    maze_gates_completed: u8,
    maze_route_invalid: bool,
    tick: DecimalU64,
    elapsed_ticks: DecimalU64,
    target_entity_id: DecimalU64,
    held_ticks: DecimalU64,
    longest_held_ticks: DecimalU64,
    release_count: DecimalU64,
    first_capture_tick: Option<DecimalU64>,
    first_meal_tick: Option<DecimalU64>,
    first_traversal_tick: Option<DecimalU64>,
    consumption_events: usize,
    nourished_meal_events: usize,
}
impl From<navigation::TaskObservation> for NavigationOutcome {
    fn from(value: navigation::TaskObservation) -> Self {
        Self {
            kind: value.kind,
            actor_position: value.actor_position,
            target_position: value.target_position,
            distance: value.distance,
            goal_distance: value.goal_distance,
            minimum_distance: value.minimum_distance,
            path_length: value.path_length,
            captured: value.captured,
            native_target_consumed: value.native_target_consumed,
            traversed: value.traversed,
            maze_gates_completed: value.maze_gates_completed,
            maze_route_invalid: value.maze_route_invalid,
            tick: DecimalU64(value.tick.raw()),
            elapsed_ticks: DecimalU64(value.elapsed_ticks),
            target_entity_id: DecimalU64(value.target.raw()),
            held_ticks: DecimalU64(value.held_ticks),
            longest_held_ticks: DecimalU64(value.longest_held_ticks),
            release_count: DecimalU64(value.release_count),
            first_capture_tick: value.first_capture_tick.map(|tick| DecimalU64(tick.raw())),
            first_meal_tick: value.first_meal_tick.map(|tick| DecimalU64(tick.raw())),
            first_traversal_tick: value
                .first_traversal_tick
                .map(|tick| DecimalU64(tick.raw())),
            consumption_events: value.food_outcome.consumption_events,
            nourished_meal_events: value.food_outcome.nourished_meal_events,
        }
    }
}

#[derive(Debug, Serialize)]
struct AssertionOutcome {
    index: usize,
    kind: &'static str,
    passed: bool,
    margin_status: Option<&'static str>,
    margin: Option<f64>,
    detail: &'static str,
}

#[derive(Debug, Serialize)]
pub struct RoomEvaluationOutcome {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    interval_observations: Vec<serde_json::Value>,
    room_id: String,
    pub passed: bool,
    alive_at_end: bool,
    decisions_executed: usize,
    world_ticks_executed: usize,
    final_world_tick: DecimalU64,
    assertions: Vec<AssertionOutcome>,
    min_target_distances: BTreeMap<String, f32>,
    food_outcomes: Vec<FoodOutcome>,
    paid_pickups: Vec<PaidPickup>,
    navigation_outcome: Option<NavigationOutcome>,
    creature_utterances: Vec<CreatureUtterance>,
    decision_traces: Option<Vec<DecisionTrace>>,
    activations: Option<Vec<super::ActivationTrace>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    final_homeostasis: Option<alife_core::HomeostaticSnapshot>,
}

pub(super) struct RoomReplayStep {
    pub microsteps: u8,
    pub behavior: alife_gpu_backend::GpuTrainingRolloutReceipt,
    pub candidate_families: Vec<alife_core::CandidateActionFamily>,
    pub capture: crate::gpu_live_runtime::workbench::WorkbenchReplayTickCapture,
}

pub(super) struct RoomRun {
    teaching_feedback: Option<TeachingFeedback>,
    observed_pre: Option<serde_json::Value>,
    thermal_shelter: Option<ThermalShelter>,
    record_visibility: bool,
    record_pressure_gates: bool,
    flat: Option<super::flat_fixture::Opened>,
    observed_props: Vec<(String, WorldEntityId)>,
    interval_observations: Vec<serde_json::Value>,
    pub id: String,
    pub room: WorkbenchRoom,
    pub gpu: Arc<GpuTypedCutSnapshot>,
    resolver: RoomTargetResolver,
    assertions: Vec<ScenarioAssertion>,
    navigation: Option<navigation::TaskState>,
    navigation_outcome: Option<navigation::TaskObservation>,
    scheduled: Vec<Utterance>,
    events: Vec<(usize, RoomEvent, WorldEntityId)>,
    chemical_clamp: Option<alife_core::ChemicalOverrides>,
    chemical_events: Vec<ScheduledChemicalEvent>,
    record_homeostasis: bool,
    teacher_free: bool,
    silence: bool,
    lexicon: BTreeMap<String, LanguageTokenId>,
    cut_tick: u64,
    records: Vec<DecisionRecord>,
    activations: Vec<super::ActivationTrace>,
    pub replay_rows: Vec<RoomReplayStep>,
    seen_speech: BTreeSet<u64>,
    utterances: Vec<(usize, CreatureUtterance)>,
    initial_distances: BTreeMap<String, f32>,
    minimum_distances: BTreeMap<String, f32>,
    food: BTreeMap<u64, (String, WorldObjectKind, FoundationFoodOutcome)>,
    first_ownership: BTreeMap<u64, DecimalU64>,
    meal_ticks: BTreeMap<u64, Vec<DecimalU64>>,
    ownership: BTreeMap<u64, Option<FoodOwnershipSnapshot>>,
    pickups: Vec<PaidPickup>,
    pose_before: Option<Vec3f>,
}

fn distance_change(point: Vec3f, before: Vec3f, after: Vec3f) -> f64 {
    let distance = |a: Vec3f| {
        let dx = f64::from(point.x) - f64::from(a.x);
        let dy = f64::from(point.y) - f64::from(a.y);
        let dz = f64::from(point.z) - f64::from(a.z);
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    distance(after) - distance(before)
}

impl RoomRun {
    pub fn validate_teaching(&self, at_cut: bool) -> Result<()> {
        let world = &self.room.world;
        let speech = world.audible_utterances();
        if self.teacher_free
            && (world
                .object_snapshots()
                .iter()
                .any(|o| o.teacher_channel.is_some())
                || speech
                    .iter()
                    .any(|u| u.source_kind == UtteranceSourceKind::Teacher))
        {
            return Err(Error::request("teacher-free room contains a teacher cue").room(&self.id));
        }
        if self.silence
            && at_cut
            && (speech
                .iter()
                .any(|u| u.source_kind == UtteranceSourceKind::Player)
                || self.room.has_heard_tokens().map_err(Error::request)?)
        {
            return Err(Error::request("true-silence cut contains heard tokens").room(&self.id));
        }
        Ok(())
    }

    pub fn before_tick(&mut self, emit: bool) -> Result<()> {
        let tick = self.room.world.tick().raw();
        let mut applied = Vec::new();
        if emit {
            let position = self.actor_position();
            for (ordinal, event, id) in &self.events {
                if event.when.matches(tick - self.cut_tick, position) {
                    if self
                        .room
                        .world
                        .entity(*id)
                        .is_none_or(|o| o.carried_by.is_some() || o.consumed)
                    {
                        return Err(
                            Error::request("world event target is no longer loose").room(&self.id)
                        );
                    }
                    self.room
                        .world
                        .editor_move_object(*id, event.move_prop.position)
                        .map_err(|e| Error::request(e).room(&self.id))?;
                    applied.push(*ordinal);
                }
            }
            self.events
                .retain(|(ordinal, _, _)| !applied.contains(ordinal));
            for utterance in &self.scheduled {
                if self
                    .cut_tick
                    .checked_add(u64::from(utterance.spec.offset_ticks))
                    == Some(tick)
                {
                    self.room
                        .world
                        .emit_player_tokens(
                            utterance.addressee,
                            utterance.spec.source_position,
                            utterance.tokens.clone(),
                        )
                        .map_err(|e| Error::request(e).room(&self.id))?;
                }
            }
            for ev in &self.chemical_events {
                if self.cut_tick.checked_add(u64::from(ev.offset_ticks)) == Some(tick) {
                    self.room
                        .world
                        .apply_organism_chemical_overrides(self.room.actor, &ev.set_chemicals)
                        .map_err(|e| Error::request(e).room(&self.id))?;
                    if ev.update_clamp {
                        match &mut self.chemical_clamp {
                            Some(clamp) => clamp.merge_from(&ev.set_chemicals),
                            None => self.chemical_clamp = Some(ev.set_chemicals),
                        }
                    }
                }
            }
            self.validate_teaching(false)?;
        }
        if let Some(clamp) = self.chemical_clamp {
            self.room
                .world
                .apply_organism_chemical_overrides(self.room.actor, &clamp)
                .map_err(|e| Error::request(e).room(&self.id))?;
        }
        if self.record_homeostasis || self.record_visibility || !self.observed_props.is_empty() {
            let world = &self.room.world;
            let mut observation =
                super::flat_fixture::observe(world, self.room.actor, false, &self.observed_props)
                    .map_err(Error::request)?;
            if self.record_visibility {
                let report = world
                    .sensory_report(self.room.actor, world.tick())
                    .map_err(Error::request)?;
                observation["visible"] = serde_json::json!(report
                    .visible_entities
                    .iter()
                    .map(|v| v.id)
                    .collect::<Vec<_>>());
            }
            if !applied.is_empty() {
                observation["world_events"] = serde_json::json!(applied);
            }
            if self.record_pressure_gates {
                observation["pressure_gates"] =
                    serde_json::json!(world.pressure_gates().collect::<Vec<_>>());
            }
            observation["player_utterances"] = serde_json::json!(world
                .audible_utterances()
                .iter()
                .filter(|u| u.source_kind == UtteranceSourceKind::Player)
                .collect::<Vec<_>>());
            self.observed_pre = Some(observation);
        }
        self.pose_before = self.actor_position();
        self.ownership = self
            .food
            .keys()
            .map(|&id| (id, ownership(&self.room.world, WorldEntityId(id))))
            .collect();
        Ok(())
    }

    fn actor_position(&self) -> Option<Vec3f> {
        let record = self.room.world.organism_registry().get(self.room.actor)?;
        self.room
            .world
            .entity(record.world_entity_id())
            .map(|e| e.position)
    }

    pub fn after_tick(&mut self, evidence: DecisionEvidenceRow) -> Result<()> {
        let teaching_pain = self.apply_teaching_feedback(&evidence)?;
        let shelter_relief = match self.thermal_shelter {
            Some(shelter) => shelter.apply(&mut self.room)?,
            None => 0.0,
        };
        if let Some(flat) = &self.flat {
            let mut row = flat
                .observe(&self.room.world, self.room.actor, true)
                .map_err(Error::request)?;
            if self.records.is_empty() {
                row["opening_candidate_order"] = serde_json::json!(evidence
                    .candidates
                    .iter()
                    .map(|c| (c.action_id.raw(), c.target.entity))
                    .collect::<Vec<_>>());
            }
            self.interval_observations.push(row);
        }
        let channels = evidence
            .patch
            .outcome()
            .joint
            .as_ref()
            .map(|j| j.channel_outcomes.as_slice())
            .unwrap_or(&[]);
        if let Some(before) = self.observed_pre.take() {
            let world = &self.room.world;
            let mut after =
                super::flat_fixture::observe(world, self.room.actor, true, &self.observed_props)
                    .map_err(Error::request)?;
            if self.record_pressure_gates {
                after["pressure_gates"] =
                    serde_json::json!(world.pressure_gates().collect::<Vec<_>>());
                after["object_nutrition"] = serde_json::json!(self
                    .observed_props
                    .iter()
                    .filter_map(|(_, id)| world.entity(*id).map(|o| (o.id, o.nutrition)))
                    .collect::<Vec<_>>());
            }
            let selection = evidence
                .candidates
                .iter()
                .map(|c| (c.action_id.raw(), c.target.entity))
                .collect::<Vec<_>>();
            let heard = &evidence
                .patch
                .pre_action()
                .sensory()
                .language_context
                .heard_tokens;
            self.interval_observations.push(serde_json::json!({
                "before":before, "after":after, "heard":heard, "candidates":selection, "teaching_pain":teaching_pain,
                "shelter_relief":shelter_relief,
                "channels":channels.iter().filter_map(|c| c.execution_evidence.map(|e| serde_json::json!({
                    "channel":c.channel, "action":e.primitive, "target":e.command_target, "succeeded":e.succeeded,
                    "energy":c.physical.energy_cost, "contact":c.physical.contact,
                    "contact_entity":c.physical.target_entity, "nutrition":e.body_inputs.nutrition,
                    "play_stimulation":e.body_inputs.play_stimulation
                }))).collect::<Vec<_>>()
            }));
        }
        let movement = channels
            .iter()
            .find(|r| r.channel == alife_core::MotorChannel::Locomotion)
            .and_then(|r| {
                let exec = r.execution_evidence?;
                let entity = exec.command_target?;
                if !exec.succeeded
                    || r.physical.contact != alife_core::PhysicalContactKind::Moved
                    || r.physical.target_entity != Some(entity)
                    || r.physical.energy_cost.raw() <= 0.0
                {
                    return None;
                }
                let point = evidence
                    .candidates
                    .iter()
                    .find(|c| c.target.entity == Some(entity) && c.action_id == exec.primitive)?
                    .target
                    .position?;
                Some(MovementEvidence {
                    primitive: exec.primitive.raw(),
                    entity: DecimalU64(entity.raw()),
                    range_change: distance_change(point, self.pose_before?, self.actor_position()?),
                    energy_cost: r.physical.energy_cost.raw(),
                })
            });
        let paid_speech = channels.iter().any(|r| {
            r.physical.energy_cost.raw() > 0.0
                && r.execution_evidence
                    .is_some_and(|e| e.succeeded && e.primitive.raw() == 400)
        });
        let approaching_food = channels.iter().find_map(|channel| {
            if channel.channel != alife_core::MotorChannel::Locomotion {
                return None;
            }
            let exec = channel.execution_evidence?;
            let entity = exec.command_target?;
            if exec.primitive.raw() != 101
                || self.food.get(&entity.raw())?.1 != WorldObjectKind::Food
                || self.ownership.get(&entity.raw())?.as_ref()?.consumed
            {
                return None;
            }
            let point = evidence
                .candidates
                .iter()
                .find(|c| c.action_id.raw() == 101 && c.target.entity == Some(entity))?
                .target
                .position?;
            (distance_change(point, self.pose_before?, self.actor_position()?) < 0.0)
                .then_some(DecimalU64(entity.raw()))
        });
        let world = &mut self.room.world;
        let outcome_tick = world.tick();
        for (&id, (_, _, food)) in &mut self.food {
            let after = ownership(world, WorldEntityId(id));
            let before = self.ownership[&id];
            if before.is_some_and(|o| o.owner != Some(self.room.actor))
                && after.is_some_and(|o| o.owner == Some(self.room.actor))
            {
                self.first_ownership
                    .entry(id)
                    .or_insert(DecimalU64(outcome_tick.raw()));
            }
            let events = food.observe(
                FoodOutcomeObservation {
                    organism: self.room.actor,
                    target: WorldEntityId(id),
                    decision_tick: Tick(evidence.tick),
                    outcome_tick,
                    before,
                    after,
                },
                &evidence.patch,
            );
            if events.nourished
                && channels
                    .iter()
                    .filter_map(|ch| ch.execution_evidence)
                    .any(|e| {
                        e.succeeded
                            && e.primitive.raw() == 210
                            && e.command_target == Some(WorldEntityId(id))
                            && e.body_inputs.nutrition > 0.0
                    })
            {
                self.meal_ticks
                    .entry(id)
                    .or_default()
                    .push(DecimalU64(outcome_tick.raw()));
            }
            if matches!(
                events.acquisition,
                Some(crate::foundation_training::food_outcome::FoodAcquisitionKind::Grab)
            ) {
                food.explicit_grab_acquisition_events += 1;
                let outcome = evidence.patch.outcome();
                let physical = outcome
                    .joint
                    .as_ref()
                    .and_then(|joint| {
                        joint
                            .channel_outcomes
                            .iter()
                            .find(|ch| ch.channel == alife_core::MotorChannel::Manipulation)
                            .map(|ch| &ch.physical)
                    })
                    .unwrap_or(&outcome.physical);
                let cost = physical.energy_cost.raw();
                if physical.target_entity == Some(WorldEntityId(id)) && cost > 0.0 {
                    self.pickups.push(PaidPickup {
                        decision_index: self.records.len(),
                        target_entity: DecimalU64(id),
                        energy_cost: cost,
                    });
                }
            }
        }
        if let Some(state) = &mut self.navigation {
            if self.room.alive() {
                self.navigation_outcome = Some(
                    navigation::advance_after_actual_tick(
                        &mut self.room.world,
                        self.room.actor,
                        state,
                        Some(&evidence.patch),
                    )
                    .map_err(|error| Error::request(error).room(&self.id))?,
                );
            }
        }
        for u in self.room.world.audible_utterances() {
            if u.source_kind == UtteranceSourceKind::Creature
                && self.seen_speech.insert(u.utterance_id.raw())
            {
                let token_ids = u
                    .tokens
                    .iter()
                    .map(|token| u32::from(token.raw()))
                    .collect();
                let words = u
                    .tokens
                    .iter()
                    .map(|token| {
                        self.lexicon
                            .iter()
                            .find(|(_, v)| *v == token)
                            .map_or(String::new(), |(word, _)| word.clone())
                    })
                    .collect();
                self.utterances.push((
                    self.records.len(),
                    CreatureUtterance {
                        paid: paid_speech && u.speaker_id == Some(self.room.actor),
                        approaching_food,
                        utterance_id: DecimalU64(u.utterance_id.raw()),
                        world_tick: DecimalU64(u.emitted_tick.raw()),
                        token_ids,
                        words,
                    },
                ));
            }
        }
        self.observe_distances();
        let inputs = evidence.activation.is_some().then(|| {
            evidence
                .candidates
                .iter()
                .map(|c| CandidateInput {
                    action_id: c.action_id.raw(),
                    entity: c.target.entity.map(|e| DecimalU64(e.raw())),
                    family: c.family.raw(),
                    features: c.features,
                })
                .collect()
        });
        let heard = evidence
            .patch
            .pre_action()
            .sensory()
            .language_context
            .heard_tokens
            .iter()
            .flatten()
            .filter(|t| t.source_kind == UtteranceSourceKind::Player)
            .map(|t| t.token_id)
            .collect();
        if let Some(capture) = evidence.replay_capture {
            self.replay_rows.push(RoomReplayStep {
                microsteps: evidence.microsteps,
                behavior: evidence.behavior.clone(),
                candidate_families: evidence.candidates.iter().map(|c| c.family).collect(),
                capture,
            });
        }
        if let Some(activation) = evidence.activation {
            self.activations.push(super::ActivationTrace {
                decision_index: self.records.len(),
                world_tick: DecimalU64(evidence.tick),
                active_activation_side: activation.active_side,
                brain_atp_q16: evidence.brain_atp_q16,
                microsteps: evidence.microsteps,
                active_weight_bank: activation.weight_bank,
                active_weight_generation: DecimalU64(activation.weight_generation),
                transport_dispatch_generation: DecimalU64(activation.dispatch_generation),
                activations: activation.values,
            });
        }
        let b = evidence.behavior;
        self.records.push(DecisionRecord {
            movement,
            inputs,
            heard_player_tokens: heard,
            tick: evidence.tick,
            candidates: evidence
                .candidates
                .iter()
                .map(|c| (c.action_id.raw(), c.target.entity))
                .collect(),
            logits: b.logits,
            representative: b.representative_index,
            motors: b.motor_indices,
            representative_mask: b.representative_mask,
            motor_masks: b.motor_masks,
        });
        Ok(())
    }

    fn observe_distances(&mut self) {
        let world = &self.room.world;
        let Some(actor) = world
            .organism_registry()
            .get(self.room.actor)
            .and_then(|r| world.entity(r.world_entity_id()))
        else {
            return;
        };
        for (label, ids) in &self.resolver.labels {
            if ids.len() == 1 {
                if let Some(object) = ids.first().and_then(|id| world.entity(WorldEntityId(*id))) {
                    let distance = (actor.position.x - object.position.x)
                        .hypot(actor.position.z - object.position.z);
                    self.minimum_distances
                        .entry(label.clone())
                        .and_modify(|d| *d = d.min(distance))
                        .or_insert(distance);
                }
            }
        }
    }

    pub fn outcome(
        mut self,
        include_traces: bool,
        include_activations: bool,
    ) -> Result<RoomEvaluationOutcome> {
        let assertions = self
            .assertions
            .iter()
            .enumerate()
            .map(|(index, assertion)| assertion.evaluate(index, &self))
            .collect::<Result<Vec<_>>>()?;
        let decision_traces = include_traces.then(|| {
            self.records
                .iter()
                .enumerate()
                .map(|(index, record)| {
                    let (action, target) = record.candidates[usize::from(record.representative)];
                    DecisionTrace {
                        movement: record.movement.clone(),
                        candidate_inputs: record.inputs.clone(),
                        heard_player_tokens: record.heard_player_tokens.clone(),
                        decision_index: index,
                        world_tick: DecimalU64(record.tick),
                        representative_index: record.representative,
                        motor_indices: record.motors,
                        selected_action_id: action,
                        selected_target_entity_id: target.map(|v| DecimalU64(v.raw())),
                        representative_mask: record.representative_mask,
                        motor_masks: record.motor_masks,
                        logits: record
                            .logits
                            .iter()
                            .enumerate()
                            .map(|(i, &logit)| {
                                (record.representative_mask & (1 << i) != 0 && logit.is_finite())
                                    .then_some(logit)
                            })
                            .collect(),
                    }
                })
                .collect()
        });
        let alive = self.room.alive();
        let final_tick = self.room.world.tick().raw();
        let final_homeostasis = self
            .record_homeostasis
            .then(|| {
                self.room
                    .world
                    .organism_registry()
                    .get(self.room.actor)
                    .map(|record| record.biochemistry().homeostasis)
            })
            .flatten();
        Ok(RoomEvaluationOutcome {
            interval_observations: self.interval_observations,
            room_id: self.id,
            passed: assertions.iter().all(|v| v.passed),
            alive_at_end: alive,
            decisions_executed: self.records.len(),
            world_ticks_executed: self.records.len(),
            final_world_tick: DecimalU64(final_tick),
            assertions,
            min_target_distances: self.minimum_distances,
            paid_pickups: self.pickups,
            food_outcomes: self
                .food
                .into_iter()
                .filter(|(_, (_, kind, _))| *kind == WorldObjectKind::Food)
                .map(|(id, (label, _, food))| FoodOutcome {
                    target_entity_id: DecimalU64(id),
                    first_ownership_tick: self.first_ownership.get(&id).copied(),
                    paid_meal_ticks: self.meal_ticks.remove(&id).unwrap_or_default(),
                    target_label: label,
                    explicit_grab_acquisition_events: food.explicit_grab_acquisition_events,
                    ordinary_acquisition_events: food.ordinary_acquisition_events,
                    consumption_events: food.consumption_events,
                    nourished_meal_events: food.nourished_meal_events,
                })
                .collect(),
            navigation_outcome: self.navigation_outcome.map(NavigationOutcome::from),
            creature_utterances: self.utterances.into_iter().map(|(_, u)| u).collect(),
            decision_traces,
            activations: include_activations.then_some(self.activations),
            final_homeostasis,
        })
    }
}

impl ScenarioAssertion {
    fn validate(
        &self,
        r: &RoomTargetResolver,
        lexicon: &BTreeMap<String, LanguageTokenId>,
        navigation: bool,
    ) -> Result<()> {
        use ScenarioAssertion::*;
        let (target, channel, within) = match self {
            RequireRepresentativeAction {
                target_label,
                within_decisions,
                ..
            }
            | ForbidRepresentativeAction {
                target_label,
                within_decisions,
                ..
            } => (target_label.as_deref(), None, Some(*within_decisions)),
            RequireMotorChannelAction {
                channel,
                target_label,
                within_decisions,
                ..
            }
            | ForbidMotorChannelAction {
                channel,
                target_label,
                within_decisions,
                ..
            } => (
                target_label.as_deref(),
                Some(*channel),
                Some(*within_decisions),
            ),
            RequireMinLogitMargin {
                mask,
                min_margin,
                preferred_target_label,
                ..
            } => {
                if !min_margin.is_finite() {
                    return Err(Error::request("margin must be finite"));
                }
                (
                    preferred_target_label.as_deref(),
                    match mask {
                        MarginMask::Representative => None,
                        MarginMask::MotorChannel { channel } => Some(*channel),
                    },
                    None,
                )
            }
            RequireApproachTarget {
                target_label,
                min_distance_reduction,
            } => {
                if !min_distance_reduction.is_finite() || *min_distance_reduction < 0.0 {
                    return Err(Error::request("invalid distance reduction"));
                }
                (Some(target_label.as_str()), None, None)
            }
            RequireFoodConsumed {
                target_label,
                min_meals,
            } => {
                if *min_meals == 0 {
                    return Err(Error::request("meal threshold must be positive"));
                }
                (target_label.as_deref(), None, None)
            }
            RequireSpokenWord {
                word,
                within_decisions,
            } => {
                if !lexicon.contains_key(word) {
                    return Err(Error::request(format!("unknown word {word:?}")));
                }
                (None, None, Some(*within_decisions))
            }
            ForbidCreatureSpeech { within_decisions } => (None, None, Some(*within_decisions)),
            RequireNavigationCaptured | RequireNavigationTraversed if !navigation => {
                return Err(Error::request(
                    "navigation assertion needs a navigation task",
                ));
            }
            _ => (None, None, None),
        };
        if channel.is_some_and(|v| v >= 6) || within == Some(0) {
            return Err(Error::request("invalid channel or decision window"));
        }
        if let Some(label) = target {
            r.resolve(label)?;
        }
        Ok(())
    }

    fn evaluate(&self, index: usize, run: &RoomRun) -> Result<AssertionOutcome> {
        use ScenarioAssertion::*;
        let action =
            |id: u32, target: &Option<String>, within: usize, ch: Option<u8>| -> Result<bool> {
                let target = run.resolver.optional(target)?;
                Ok(run.records.iter().take(within).any(|row| {
                    let selected = ch.map_or(row.representative, |channel| {
                        row.motors[usize::from(channel)]
                    });
                    row.candidates.get(usize::from(selected)).is_some_and(
                        |(candidate_id, entity)| {
                            *candidate_id == id && target.is_none_or(|t| Some(t) == *entity)
                        },
                    )
                }))
            };
        let mut margin = None;
        let mut margin_status = None;
        let (kind, passed) = match self {
            RequireRepresentativeAction {
                action_id,
                target_label,
                within_decisions,
            } => (
                "require_representative_action",
                action(*action_id, target_label, *within_decisions, None)?,
            ),
            ForbidRepresentativeAction {
                action_id,
                target_label,
                within_decisions,
            } => (
                "forbid_representative_action",
                !action(*action_id, target_label, *within_decisions, None)?,
            ),
            RequireMotorChannelAction {
                channel,
                action_id,
                target_label,
                within_decisions,
            } => (
                "require_motor_channel_action",
                action(*action_id, target_label, *within_decisions, Some(*channel))?,
            ),
            ForbidMotorChannelAction {
                channel,
                action_id,
                target_label,
                within_decisions,
            } => (
                "forbid_motor_channel_action",
                !action(*action_id, target_label, *within_decisions, Some(*channel))?,
            ),
            RequireMinLogitMargin {
                mask,
                preferred_action_id,
                preferred_target_label,
                min_margin,
                at_decision,
            } => {
                let target = run.resolver.optional(preferred_target_label)?;
                let status = if let Some(row) = run.records.get(*at_decision) {
                    let mask = match mask {
                        MarginMask::Representative => row.representative_mask,
                        MarginMask::MotorChannel { channel } => {
                            row.motor_masks[usize::from(*channel)]
                        }
                    };
                    let (mut preferred, mut competitor) = (None::<f32>, None::<f32>);
                    for (i, (&logit, (id, entity))) in
                        row.logits.iter().zip(&row.candidates).enumerate()
                    {
                        if !logit.is_finite() || mask & (1 << i) == 0 {
                            continue;
                        }
                        let entry = if id == preferred_action_id
                            && target.is_none_or(|t| Some(t) == *entity)
                        {
                            &mut preferred
                        } else {
                            &mut competitor
                        };
                        if entry.is_none_or(|v| logit.total_cmp(&v).is_gt()) {
                            *entry = Some(logit);
                        }
                    }
                    match (preferred, competitor) {
                        (Some(p), Some(c)) => {
                            let difference = f64::from(p) - f64::from(c);
                            margin = Some(difference);
                            if difference >= f64::from(*min_margin) {
                                "passed"
                            } else {
                                "below_margin"
                            }
                        }
                        (None, Some(_)) => "missing_preferred",
                        (Some(_), None) => "missing_competitor",
                        (None, None) => "both_missing",
                    }
                } else {
                    "decision_not_reached"
                };
                margin_status = Some(status);
                ("require_min_logit_margin", status == "passed")
            }
            RequireApproachTarget {
                target_label,
                min_distance_reduction,
            } => (
                "require_approach_target",
                run.initial_distances
                    .get(target_label)
                    .zip(run.minimum_distances.get(target_label))
                    .is_some_and(|(a, b)| a - b >= *min_distance_reduction),
            ),
            RequireFoodConsumed {
                target_label,
                min_meals,
            } => {
                let target = run.resolver.optional(target_label)?;
                (
                    "require_food_consumed",
                    run.food
                        .iter()
                        .filter(|(id, _)| target.is_none_or(|t| t.raw() == **id))
                        .map(|(_, (_, _, m))| m.nourished_meal_events)
                        .sum::<usize>()
                        >= *min_meals as usize,
                )
            }
            RequireSpokenWord {
                word,
                within_decisions,
            } => (
                "require_spoken_word",
                run.utterances.iter().any(|(index, u)| {
                    *index < *within_decisions
                        && u.token_ids.contains(&u32::from(run.lexicon[word].raw()))
                }),
            ),
            ForbidCreatureSpeech { within_decisions } => (
                "forbid_creature_speech",
                run.utterances.iter().all(|(i, _)| i >= within_decisions),
            ),
            RequireNavigationCaptured => (
                "require_navigation_captured",
                run.navigation_outcome.as_ref().is_some_and(|n| n.captured),
            ),
            RequireNavigationTraversed => (
                "require_navigation_traversed",
                run.navigation_outcome.as_ref().is_some_and(|n| n.traversed),
            ),
            RequireAliveAtEnd => ("require_alive_at_end", run.room.alive()),
        };
        Ok(AssertionOutcome {
            index,
            kind,
            passed,
            margin_status,
            margin,
            detail: if passed { "met" } else { "unmet" },
        })
    }
}

#[cfg(test)]
mod surface_chemical_tests {
    use super::*;

    #[test]
    fn spawn_prop_surface_chemical_is_backward_compatible_and_validated() {
        let legacy: ScenarioSpawnPropSpec = serde_json::from_value(serde_json::json!({
            "label": "legacy_prop",
            "kind": "token",
            "position": { "x": 1.0, "y": 0.0, "z": 0.0 },
            "nutrition": 0.0,
            "hazard_pain": 0.0,
            "radius": 0.5,
            "token_id": 1
        }))
        .unwrap();
        assert_eq!(legacy.surface_chemical, None);

        let scented_prop: ScenarioSpawnPropSpec = serde_json::from_value(serde_json::json!({
            "label": "crucible_scented_prop",
            "kind": "token",
            "position": { "x": 2.0, "y": 0.0, "z": 0.0 },
            "nutrition": 0.0,
            "hazard_pain": 0.0,
            "radius": 0.6,
            "token_id": 1,
            "surface_temperature": -0.15,
            "surface_color": [0.22, 0.62, 0.88],
            "surface_material": [0.20, 0.35, 0.85],
            "surface_chemical": [0.0, -0.85, 0.0]
        }))
        .unwrap();
        assert_eq!(scented_prop.surface_chemical, Some([0.0, -0.85, 0.0]));

        let mut world = alife_world::HeadlessWorld::new(77);
        let id = world
            .editor_spawn_object(WorldEditorSpawnSpec {
                label: scented_prop.label.clone(),
                kind: WorldObjectKind::from(scented_prop.kind),
                organism_id: None,
                position: scented_prop.position,
                nutrition: scented_prop.nutrition,
                hazard_pain: scented_prop.hazard_pain,
                radius: scented_prop.radius,
                token_id: scented_prop.token_id,
            })
            .unwrap();
        scented_prop
            .apply_surface_properties(&mut world, id)
            .unwrap();
        assert_eq!(
            world.entity(id).unwrap().grounded_physical.chemical,
            [0.0, -0.85, 0.0]
        );

        let mut out_of_range = scented_prop.clone();
        out_of_range.surface_chemical = Some([0.0, -1.5, 0.0]);
        assert!(out_of_range
            .apply_surface_properties(&mut world, id)
            .is_err());

        let mut non_finite = scented_prop;
        non_finite.surface_chemical = Some([f32::NAN, 0.0, 0.0]);
        assert!(non_finite.apply_surface_properties(&mut world, id).is_err());
    }
}
