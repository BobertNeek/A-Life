use super::*;
mod teaching_feedback;
mod thermal_shelter;
use crate::foundation_training::food_outcome::{
    ownership, FoodAcquisitionKind, FoodOutcomeObservation, FoodOwnershipSnapshot, FoundationFoodOutcome,
};
use crate::foundation_training_cycle::{continuous_world, retained_navigation_tasks as navigation};
use crate::gpu_live_runtime::workbench::DecisionEvidenceRow;
use alife_core::{LanguageTokenId, MotorChannel, Tick, UtteranceSourceKind, Vec3f, WorldEntityId};
use alife_world::{HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind};
pub use navigation::TaskSpec as NavigationTaskSpec;
use serde_json::{json, Value};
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
    fn configure(&self, world: &mut HeadlessWorld, props: &[(String, WorldEntityId)]) -> Result<Value> {
        let find = |lbl: &str| {
            props
                .iter()
                .find(|(n, _)| n == lbl)
                .map(|(_, id)| *id)
                .ok_or_else(|| Error::request("pressure mechanism needs observed plate and gate"))
        };
        let (plate, gate) = (find(&self.plate)?, find(&self.gate)?);
        let [before, after] = self.corridor;
        ensure(
            world.grounded_unladen_endpoint(before, after).is_none(),
            "closed pressure gate does not obstruct the witnessed corridor",
        )?;
        let mut preview = world.clone();
        req(preview.editor_link_pressure_gate(plate, gate, self.open_position, self.minimum_load_radius))?;
        let link = preview
            .pressure_gates()
            .find(|l| l.plate == plate)
            .copied()
            .ok_or_else(|| Error::request("missing native pressure gate link"))?;
        req(preview.editor_move_object(gate, link.open_position))?;
        ensure(
            preview.grounded_unladen_endpoint(before, after).is_some(),
            "open pressure gate does not clear the witnessed corridor",
        )?;
        if self.connected {
            req(world.editor_link_pressure_gate(plate, gate, self.open_position, self.minimum_load_radius))?;
        }
        Ok(json!({"link":link,"connected":self.connected,"corridor":self.corridor}))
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

fn trace_route(
    world: &HeadlessWorld,
    mut at: Vec3f,
    pts: &[Vec3f],
    cargo: Option<f32>,
    err: &'static str,
) -> Result<Vec<Vec3f>> {
    let mut path = vec![at];
    for &pt in pts {
        at = cargo
            .map_or_else(|| world.grounded_unladen_endpoint(at, pt), |r| world.grounded_carry_endpoint(at, pt, r))
            .ok_or_else(|| Error::request(err))?;
        path.push(at);
    }
    Ok(path)
}

impl TerrainRoomSpec {
    fn attach(&self, world: &mut HeadlessWorld) -> Result<()> {
        let ok = self.surface.heights.len() <= 262_144
            && self.surface.obstacles.len() <= 128
            && (1..=32).contains(&self.route_witness.len());
        ensure(ok, "terrain room exceeds the grid, obstacle or route limit")?;
        let terrain = req(alife_world::WorldTerrain::new(self.surface.clone(), Default::default()))?;
        req(world.attach_terrain_in_place(terrain))
    }

    fn inspect(
        &self,
        room: &WorkbenchRoom,
        props: &[(String, WorldEntityId)],
        events: &[(usize, RoomEvent, WorldEntityId)],
    ) -> Result<Value> {
        let world = &room.world;
        let actor = world.organism_registry().get(room.actor).ok_or_else(|| Error::request("missing terrain actor"))?;
        let start =
            world.entity(actor.world_entity_id()).ok_or_else(|| Error::request("missing terrain body"))?.position;
        ensure(
            !world.object_snapshots().iter().any(|o| o.carried_by == Some(room.actor)),
            "unladen terrain witness requires an unladen actor",
        )?;
        let cargo = self
            .carry_prop
            .as_ref()
            .map(|lbl| {
                props
                    .iter()
                    .find(|(n, _)| n == lbl)
                    .and_then(|(_, id)| world.entity(*id))
                    .filter(|o| matches!(o.kind, WorldObjectKind::Ball | WorldObjectKind::ActivityToy))
                    .map(|o| o.radius)
                    .ok_or_else(|| Error::request("missing carry route cargo"))
            })
            .transpose()?;
        let grounded =
            trace_route(world, start, &self.route_witness, cargo, "terrain witness crosses impassable geometry")?;
        let obs = req(super::flat_fixture::observe(world, room.actor, false, props))?;
        let mut opening = json!({"kind":"retained_terrain_room_v1","binding":world.terrain_binding(),"route_witness":grounded,"opening_body_observation":obs});
        if let Some(radius) = cargo {
            opening["carried_prop_radius"] = json!(radius);
        }
        if let Some(change) = &self.after_move_route {
            let [(ordinal, event, entity)] = events else {
                return Err(Error::request("route change needs one observed native event"));
            };
            let EventTrigger::NearWaypoint { position, .. } = event.when else {
                return Err(Error::request("route change must follow reaching the waypoint"));
            };
            let ok = self.route_witness.first() == Some(&position)
                && self.route_witness.len() >= 2
                && cargo.is_none()
                && (2..=16).contains(&change.alternate.len())
                && change.alternate.last() == self.route_witness.last()
                && world.entity(*entity).is_some_and(|g| g.kind == WorldObjectKind::Obstacle);
            ensure(ok, "route evidence needs matched physical start, gate and exit")?;
            let mut moved = world.clone();
            req(moved.editor_move_object(*entity, event.move_prop.position))?;
            let wp = grounded[1];
            let orig = self.route_witness[1..].iter().try_fold(wp, |s, &e| moved.grounded_unladen_endpoint(s, e));
            ensure(orig.is_none() == change.closes_original, "native gate move does not produce the declared closure")?;
            let alt = trace_route(
                &moved,
                wp,
                &change.alternate,
                None,
                "alternate route is impassable after the native gate move",
            )?;
            opening["after_move_route"] =
                json!({"event":ordinal,"gate":entity,"original_blocked":orig.is_none(),"alternate":alt});
        }
        for (name, id) in props {
            if let Some(o) = world.entity(*id).filter(|o| o.kind == WorldObjectKind::Hazard) {
                opening["hazard_properties"][name] = json!([o.hazard_pain, o.grounded_physical.surface_temperature]);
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
    fn from(k: WorldObjectKindDto) -> Self {
        use WorldObjectKindDto as D;
        match k {
            D::Agent => Self::Agent,
            D::Food => Self::Food,
            D::Hazard => Self::Hazard,
            D::Obstacle => Self::Obstacle,
            D::Token => Self::Token,
            D::Ball => Self::Ball,
            D::ActivityToy => Self::ActivityToy,
            D::PressurePlate => Self::PressurePlate,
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
        world: &mut HeadlessWorld,
        id: WorldEntityId,
    ) -> std::result::Result<(), String> {
        if self.surface_temperature.is_none()
            && self.surface_material.is_none()
            && self.surface_color.is_none()
            && self.surface_chemical.is_none()
        {
            return Ok(());
        }
        let mut p = world.entity(id).ok_or("missing fixture object")?.grounded_physical;
        if let Some(t) = self.surface_temperature {
            if !(-0.9..=0.9).contains(&t) {
                return Err("surface temperature outside fixture bounds".into());
            }
            p.surface_temperature = t;
        }
        if let Some(m) = self.surface_material {
            p.material = m;
        }
        if let Some(c) = self.surface_color {
            p.color = c;
        }
        if let Some(ch) = self.surface_chemical {
            if !ch.into_iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(&v)) {
                return Err("surface chemical outside [-1.0, 1.0] bounds".into());
            }
            p.chemical = ch;
        }
        world.set_grounded_physical_properties(id, p).map_err(|e| e.to_string())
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
    fn from_world(world: &HeadlessWorld) -> Self {
        let mut r = Self::default();
        for o in world.object_snapshots() {
            if o.kind != WorldObjectKind::Agent {
                r.insert_entity(o.label, o.id);
            }
        }
        r
    }
    fn insert(&mut self, label: String, id: WorldEntityId) {
        self.labels.entry(label).or_default().insert(id.raw());
    }
    fn insert_entity(&mut self, label: String, id: WorldEntityId) {
        self.insert(label, id);
        self.insert(format!("entity_{}", id.raw()), id);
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
        label.as_deref().map(|l| self.resolve(l)).transpose()
    }
}

#[derive(Clone)]
struct Utterance {
    spec: ScheduledUtteranceSpec,
    addressee: Option<alife_core::OrganismId>,
    tokens: Vec<LanguageTokenId>,
}

#[derive(Default)]
struct RoomConfig {
    flat: Option<super::flat_fixture::Opened>,
    observed_props: Vec<(String, WorldEntityId)>,
    record_visibility: bool,
    record_pressure_gates: bool,
    resolver: RoomTargetResolver,
    assertions: Vec<ScenarioAssertion>,
    scheduled: Vec<Utterance>,
    chemical_events: Vec<ScheduledChemicalEvent>,
    thermal_shelter: Option<ThermalShelter>,
    record_homeostasis: bool,
    teacher_free: bool,
    silence: bool,
    lexicon: BTreeMap<String, LanguageTokenId>,
}

pub(super) struct RoomCut {
    pub spec: RoomScenarioSpec,
    pub opening: Option<Value>,
    pub room: WorkbenchRoom,
    pub(super) gpu: Arc<GpuTypedCutSnapshot>,
    cfg: Arc<RoomConfig>,
    navigation: Option<navigation::TaskState>,
    events: Vec<(usize, RoomEvent, WorldEntityId)>,
    chemical_clamp: Option<alife_core::ChemicalOverrides>,
    teaching_feedback: Option<TeachingFeedback>,
}

struct RoomBuilder {
    room: WorkbenchRoom,
    cfg: RoomConfig,
    opening: Option<Value>,
    navigation: Option<navigation::TaskState>,
    events: Vec<(usize, RoomEvent, WorldEntityId)>,
    chemical_clamp: Option<alife_core::ChemicalOverrides>,
    teaching_feedback: Option<TeachingFeedback>,
}

impl RoomBuilder {
    fn apply_chemicals(&mut self, chem: &alife_core::ChemicalOverrides) -> Result<()> {
        req(self.room.world.apply_organism_chemical_overrides(self.room.actor, chem))?;
        self.cfg.record_homeostasis = true;
        Ok(())
    }

    fn setup_custom(&mut self, setup: &ScenarioSetup) -> Result<()> {
        let ScenarioSetup::CustomWorld {
            terrain,
            remove_labels,
            observe_labels,
            record_visibility,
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
        } = setup
        else {
            return Ok(());
        };
        if let Some(t) = terrain {
            t.attach(&mut self.room.world)?;
        }
        self.cfg.teacher_free = *require_teacher_free;
        self.cfg.silence = *require_true_silence;
        self.cfg.record_visibility = *record_visibility;
        self.cfg.record_pressure_gates = pressure_gate.is_some();
        ensure(
            !self.cfg.silence || (self.cfg.teacher_free && utterances.is_empty()),
            "true silence requires teacher-free and no scripted speech",
        )?;
        for label in remove_labels {
            let id = self.cfg.resolver.resolve(label)?;
            req(self.room.world.editor_remove_object(id))?;
            self.cfg.resolver.remove(id);
        }
        for prop in move_props {
            let id = self.cfg.resolver.resolve(&prop.label)?;
            req(self.room.world.editor_move_object(id, prop.position))?;
        }
        for p in spawn_props {
            let kind = WorldObjectKind::from(p.kind);
            let bad = kind == WorldObjectKind::Agent
                || p.label.is_empty()
                || p.label.starts_with("entity_")
                || self.cfg.resolver.labels.contains_key(&p.label);
            ensure(!bad, "spawned prop has an invalid kind or conflicting label")?;
            let id = req(self.room.world.editor_spawn_object(WorldEditorSpawnSpec {
                label: p.label.clone(),
                kind,
                organism_id: None,
                position: p.position,
                nutrition: p.nutrition,
                hazard_pain: p.hazard_pain,
                radius: p.radius,
                token_id: p.token_id,
            }))?;
            req(p.apply_surface_properties(&mut self.room.world, id))?;
            self.cfg.resolver.insert_entity(p.label.clone(), id);
        }
        ensure(
            observe_labels.len() <= if pressure_gate.is_some() { 6 } else { 4 },
            "observe_labels accepts at most four objects",
        )?;
        for label in observe_labels {
            let id = self.cfg.resolver.resolve(label)?;
            ensure(!self.cfg.observed_props.iter().any(|(_, o)| *o == id), "repeated observed object")?;
            self.cfg.observed_props.push((label.clone(), id));
        }
        ensure(events.len() <= 16, "room supports at most sixteen world events")?;
        for (ord, ev) in events.iter().enumerate() {
            req(ev.move_prop.position.validate())?;
            if let EventTrigger::NearWaypoint { position, radius } = ev.when {
                req(position.validate())?;
                ensure(radius.is_finite() && radius > 0.0, "waypoint needs a positive finite radius")?;
            }
            let id = self.cfg.resolver.resolve(&ev.move_prop.label)?;
            ensure(
                spawn_props.iter().any(|p| p.label == ev.move_prop.label),
                "world events may move only fixture props",
            )?;
            ensure(self.cfg.observed_props.iter().any(|(_, o)| *o == id), "event target must be an observed prop")?;
            self.events.push((ord, ev.clone(), id));
        }
        let peer = if let Some(pos) = social_peer_position {
            let next = self
                .room
                .world
                .organism_entity_ids()
                .iter()
                .map(|(id, _)| id.raw())
                .max()
                .unwrap_or(self.room.actor.raw())
                .checked_add(1)
                .ok_or_else(|| Error::request("peer ID exhausted"))?;
            let id = alife_core::OrganismId(next);
            let ent = req(self.room.world.spawn_social_agent("qualia-social-peer", id, *pos, 0.0))?;
            self.cfg.observed_props.push(("social_peer".to_owned(), ent));
            self.opening = Some(json!({"social_peer":id,"social_entity":ent,"position":pos}));
            Some(id)
        } else {
            None
        };
        for u in utterances {
            ensure((1..=6).contains(&u.words.len()), "scripted speech needs one to six tokens")?;
            req(u.source_position.validate())?;
            let tokens = u
                .words
                .iter()
                .map(|w| self.cfg.lexicon.get(w).copied().ok_or_else(|| Error::request(format!("unknown word {w:?}"))))
                .collect::<Result<_>>()?;
            let addressee = if u.address_peer {
                ensure(!u.addressee_organism, "cue has two addressees")?;
                Some(peer.ok_or_else(|| Error::request("peer cue requires a native peer"))?)
            } else {
                u.addressee_organism.then_some(self.room.actor)
            };
            self.cfg.scheduled.push(Utterance { spec: u.clone(), addressee, tokens });
        }
        for chem in [initial_chemicals.as_ref(), chemical_clamp.as_ref()].into_iter().flatten() {
            self.apply_chemicals(chem)?;
        }
        self.chemical_clamp = *chemical_clamp;
        if let Some(rule) = teaching_feedback {
            let clamped = chemical_clamp.as_ref().and_then(|c| c.pain).is_some()
                || chemical_events.iter().any(|e| e.update_clamp && e.set_chemicals.pain.is_some());
            ensure(!clamped, "teaching feedback requires unconstrained pain")?;
            self.teaching_feedback = Some(TeachingFeedback::new(rule, &self.cfg.resolver, &self.cfg.scheduled)?);
        }
        if let Some(s) = thermal_shelter {
            self.cfg.thermal_shelter = Some(ThermalShelter::resolve(s, &self.cfg.resolver)?);
            self.cfg.record_homeostasis = true;
        }
        if !chemical_events.is_empty() {
            ensure(chemical_events.len() <= 16, "room supports at most sixteen chemical events")?;
            for ev in chemical_events {
                req(alife_core::Validate::validate_contract(&ev.set_chemicals))?;
            }
            self.cfg.chemical_events = chemical_events.clone();
            self.cfg.record_homeostasis = true;
        }
        if let Some(t) = terrain {
            self.opening = Some(t.inspect(&self.room, &self.cfg.observed_props, &self.events)?);
        }
        if let Some(gate) = pressure_gate {
            let val =
                self.opening.as_mut().ok_or_else(|| Error::request("pressure gate requires a terrain witness"))?;
            val["pressure_gate"] = gate.configure(&mut self.room.world, &self.cfg.observed_props)?;
        }
        Ok(())
    }
}

fn build_lexicon(phenotype: &BrainPhenotype) -> BTreeMap<String, LanguageTokenId> {
    let cb = phenotype.language_codebook();
    let mut lex: BTreeMap<_, _> = (1..cb.code_count())
        .map(|raw| {
            let tok = LanguageTokenId::new(raw).expect("bounded codebook token");
            (cb.pronounceable_symbol(tok), tok)
        })
        .collect();
    for &(w, raw) in alife_core::BASIC_VOCABULARY_V1 {
        lex.insert(w.to_string(), LanguageTokenId::new(raw).expect("bounded codebook token"));
    }
    lex
}

impl RoomCut {
    pub fn new(
        spec: RoomScenarioSpec,
        room: WorkbenchRoom,
        gpu: Arc<GpuTypedCutSnapshot>,
        phenotype: &BrainPhenotype,
        pre_step_ticks: usize,
    ) -> Result<Self> {
        let room_id = spec.room_id.clone();
        let build = || -> Result<Self> {
            let mut b = RoomBuilder {
                cfg: RoomConfig {
                    resolver: RoomTargetResolver::from_world(&room.world),
                    lexicon: build_lexicon(phenotype),
                    assertions: spec.assertions.clone(),
                    ..Default::default()
                },
                room,
                opening: None,
                navigation: None,
                events: Vec::new(),
                chemical_clamp: None,
                teaching_feedback: None,
            };
            match &spec.setup {
                ScenarioSetup::SavedLifeBaseline => {}
                ScenarioSetup::FlatPhysical { fixture } => {
                    let f = req(super::flat_fixture::configure(&mut b.room.world, b.room.actor, fixture))?;
                    b.opening = Some(f.setup.clone());
                    b.cfg.flat = Some(f);
                    b.cfg.resolver = RoomTargetResolver::from_world(&b.room.world);
                    (b.cfg.teacher_free, b.cfg.silence) = (true, true);
                }
                ScenarioSetup::PublishedOpening { case, initial_chemicals } => {
                    let scene = req(super::published_rooms::configure(&mut b.room.world, b.room.actor, case))?;
                    b.cfg.resolver = RoomTargetResolver::from_world(&b.room.world);
                    b.cfg.teacher_free = true;
                    if let Some(chem) = initial_chemicals {
                        b.apply_chemicals(chem)?;
                        for role in ["food", "toy", "obstacle", "hazard"] {
                            if let Some(id) = scene[role]["id"].as_u64() {
                                b.cfg.observed_props.push((role.to_owned(), WorldEntityId(id)));
                            }
                        }
                    }
                    b.opening = Some(scene);
                }
                ScenarioSetup::CueFreeFood => {
                    let food = req(continuous_world::workbench_cue_free_food(&mut b.room.world, b.room.actor))?;
                    b.cfg.resolver.insert("cue_free_food".into(), food);
                }
                ScenarioSetup::NavigationTask { task, initial_chemicals } => {
                    let st = req(navigation::configure(&mut b.room.world, b.room.actor, *task))?;
                    if let Some(chem) = initial_chemicals {
                        b.apply_chemicals(chem)?;
                        b.cfg.observed_props.push(("navigation_target".to_owned(), st.target));
                        let obs: Vec<_> = st
                            .walls
                            .iter()
                            .filter_map(|id| {
                                let w = b.room.world.entity(*id)?;
                                let (p, r) = (w.position, w.radius);
                                Some([p.x - r, p.z - r, p.x + r, p.z + r])
                            })
                            .collect();
                        b.opening = Some(json!({ "navigation_obstacles": obs }));
                    }
                    b.cfg.resolver.insert("navigation_target".into(), st.target);
                    b.navigation = Some(st);
                }
                ScenarioSetup::CustomWorld { .. } => b.setup_custom(&spec.setup)?,
            }
            ensure(b.room.alive(), "cut actor is dead")?;
            for a in &spec.assertions {
                a.validate(&b.cfg.resolver, &b.cfg.lexicon, b.navigation.is_some())?;
            }
            let cut = Self {
                spec,
                opening: b.opening,
                room: b.room,
                gpu,
                cfg: Arc::new(b.cfg),
                navigation: b.navigation,
                events: b.events,
                chemical_clamp: b.chemical_clamp,
                teaching_feedback: b.teaching_feedback,
            };
            if pre_step_ticks == 0 {
                cut.run().validate_teaching(true)?;
            }
            Ok(cut)
        };
        build().map_err(|e| e.room(&room_id))
    }

    pub fn run(&self) -> RoomRun {
        let mut run = RoomRun {
            id: self.spec.room_id.clone(),
            cfg: Arc::clone(&self.cfg),
            room: self.room.clone(),
            gpu: Arc::clone(&self.gpu),
            replay_rows: Vec::new(),
            navigation: self.navigation.clone(),
            events: self.events.clone(),
            chemical_clamp: self.chemical_clamp,
            teaching_feedback: self.teaching_feedback.clone(),
            cut_tick: self.room.world.tick().raw(),
            seen_speech: self.room.world.audible_utterances().iter().map(|u| u.utterance_id.raw()).collect(),
            pose_before: None,
            acc: RunAcc::default(),
        };
        for o in self.room.world.object_snapshots() {
            if matches!(o.kind, WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy) {
                run.acc.food.insert(o.id.raw(), (o.label, o.kind, FoundationFoodOutcome::new(self.room.actor, o.id)));
            }
        }
        run.observe_distances();
        run.acc.initial_distances = run.acc.minimum_distances.clone();
        run
    }

    pub fn install_cut_policy(&mut self, policy: &Policy, gpu: Arc<GpuTypedCutSnapshot>) -> Result<()> {
        req(self.room.install_policy(&policy.inputs, &policy.phenotype)).map_err(|e| e.room(&self.spec.room_id))?;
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
    b: alife_gpu_backend::GpuTrainingRolloutReceipt,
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
    fn from(v: navigation::TaskObservation) -> Self {
        let opt = |t: Option<Tick>| t.map(|t| DecimalU64(t.raw()));
        Self {
            kind: v.kind,
            actor_position: v.actor_position,
            target_position: v.target_position,
            distance: v.distance,
            goal_distance: v.goal_distance,
            minimum_distance: v.minimum_distance,
            path_length: v.path_length,
            captured: v.captured,
            native_target_consumed: v.native_target_consumed,
            traversed: v.traversed,
            maze_gates_completed: v.maze_gates_completed,
            maze_route_invalid: v.maze_route_invalid,
            tick: DecimalU64(v.tick.raw()),
            elapsed_ticks: DecimalU64(v.elapsed_ticks),
            target_entity_id: DecimalU64(v.target.raw()),
            held_ticks: DecimalU64(v.held_ticks),
            longest_held_ticks: DecimalU64(v.longest_held_ticks),
            release_count: DecimalU64(v.release_count),
            first_capture_tick: opt(v.first_capture_tick),
            first_meal_tick: opt(v.first_meal_tick),
            first_traversal_tick: opt(v.first_traversal_tick),
            consumption_events: v.food_outcome.consumption_events,
            nourished_meal_events: v.food_outcome.nourished_meal_events,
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
    interval_observations: Vec<Value>,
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

#[derive(Default)]
struct RunAcc {
    observed_pre: Option<Value>,
    interval_observations: Vec<Value>,
    navigation_outcome: Option<navigation::TaskObservation>,
    records: Vec<DecisionRecord>,
    activations: Vec<super::ActivationTrace>,
    utterances: Vec<(usize, CreatureUtterance)>,
    initial_distances: BTreeMap<String, f32>,
    minimum_distances: BTreeMap<String, f32>,
    food: BTreeMap<u64, (String, WorldObjectKind, FoundationFoodOutcome)>,
    first_ownership: BTreeMap<u64, DecimalU64>,
    meal_ticks: BTreeMap<u64, Vec<DecimalU64>>,
    ownership: BTreeMap<u64, Option<FoodOwnershipSnapshot>>,
    pickups: Vec<PaidPickup>,
}

pub(super) struct RoomRun {
    pub id: String,
    pub room: WorkbenchRoom,
    pub gpu: Arc<GpuTypedCutSnapshot>,
    pub replay_rows: Vec<RoomReplayStep>,
    cfg: Arc<RoomConfig>,
    teaching_feedback: Option<TeachingFeedback>,
    navigation: Option<navigation::TaskState>,
    events: Vec<(usize, RoomEvent, WorldEntityId)>,
    chemical_clamp: Option<alife_core::ChemicalOverrides>,
    cut_tick: u64,
    seen_speech: BTreeSet<u64>,
    pose_before: Option<Vec3f>,
    acc: RunAcc,
}

fn distance_change(point: Vec3f, before: Vec3f, after: Vec3f) -> f64 {
    let d = |a: Vec3f| {
        let (dx, dy, dz) = (
            f64::from(point.x) - f64::from(a.x),
            f64::from(point.y) - f64::from(a.y),
            f64::from(point.z) - f64::from(a.z),
        );
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    d(after) - d(before)
}

impl RoomRun {
    pub fn validate_teaching(&self, at_cut: bool) -> Result<()> {
        let (world, speech) = (&self.room.world, self.room.world.audible_utterances());
        let has_teacher = world.object_snapshots().iter().any(|o| o.teacher_channel.is_some())
            || speech.iter().any(|u| u.source_kind == UtteranceSourceKind::Teacher);
        if self.cfg.teacher_free && has_teacher {
            return Err(Error::request("teacher-free room contains a teacher cue").room(&self.id));
        }
        if self.cfg.silence
            && at_cut
            && (speech.iter().any(|u| u.source_kind == UtteranceSourceKind::Player)
                || req(self.room.has_heard_tokens())?)
        {
            return Err(Error::request("true-silence cut contains heard tokens").room(&self.id));
        }
        Ok(())
    }

    pub fn before_tick(&mut self, emit: bool) -> Result<()> {
        let tick = self.room.world.tick().raw();
        let mut applied = Vec::new();
        if emit {
            let pos = self.actor_position();
            for (ord, ev, id) in &self.events {
                if ev.when.matches(tick - self.cut_tick, pos) {
                    if self.room.world.entity(*id).is_none_or(|o| o.carried_by.is_some() || o.consumed) {
                        return Err(Error::request("world event target is no longer loose").room(&self.id));
                    }
                    req(self.room.world.editor_move_object(*id, ev.move_prop.position))
                        .map_err(|e| e.room(&self.id))?;
                    applied.push(*ord);
                }
            }
            self.events.retain(|(ord, _, _)| !applied.contains(ord));
            for u in &self.cfg.scheduled {
                if self.cut_tick.checked_add(u64::from(u.spec.offset_ticks)) == Some(tick) {
                    req(self.room.world.emit_player_tokens(u.addressee, u.spec.source_position, u.tokens.clone()))
                        .map_err(|e| e.room(&self.id))?;
                }
            }
            for ev in &self.cfg.chemical_events {
                if self.cut_tick.checked_add(u64::from(ev.offset_ticks)) == Some(tick) {
                    req(self.room.world.apply_organism_chemical_overrides(self.room.actor, &ev.set_chemicals))
                        .map_err(|e| e.room(&self.id))?;
                    if ev.update_clamp {
                        match &mut self.chemical_clamp {
                            Some(c) => c.merge_from(&ev.set_chemicals),
                            None => self.chemical_clamp = Some(ev.set_chemicals),
                        }
                    }
                }
            }
            self.validate_teaching(false)?;
        }
        if let Some(clamp) = self.chemical_clamp {
            req(self.room.world.apply_organism_chemical_overrides(self.room.actor, &clamp))
                .map_err(|e| e.room(&self.id))?;
        }
        if self.cfg.record_homeostasis || self.cfg.record_visibility || !self.cfg.observed_props.is_empty() {
            let world = &self.room.world;
            let mut obs = req(super::flat_fixture::observe(world, self.room.actor, false, &self.cfg.observed_props))?;
            if self.cfg.record_visibility {
                let rep = req(world.sensory_report(self.room.actor, world.tick()))?;
                obs["visible"] = json!(rep.visible_entities.iter().map(|v| v.id).collect::<Vec<_>>());
            }
            if !applied.is_empty() {
                obs["world_events"] = json!(applied);
            }
            if self.cfg.record_pressure_gates {
                obs["pressure_gates"] = json!(world.pressure_gates().collect::<Vec<_>>());
            }
            obs["player_utterances"] = json!(world
                .audible_utterances()
                .iter()
                .filter(|u| u.source_kind == UtteranceSourceKind::Player)
                .collect::<Vec<_>>());
            self.acc.observed_pre = Some(obs);
        }
        self.pose_before = self.actor_position();
        self.acc.ownership =
            self.acc.food.keys().map(|&id| (id, ownership(&self.room.world, WorldEntityId(id)))).collect();
        Ok(())
    }

    fn actor_position(&self) -> Option<Vec3f> {
        let rec = self.room.world.organism_registry().get(self.room.actor)?;
        self.room.world.entity(rec.world_entity_id()).map(|e| e.position)
    }

    pub fn after_tick(&mut self, evidence: DecisionEvidenceRow) -> Result<()> {
        let teaching_pain = self.apply_teaching_feedback(&evidence)?;
        let shelter_relief = self.cfg.thermal_shelter.map_or(Ok(0.0), |s| s.apply(&mut self.room))?;
        let candidates: Vec<_> = evidence.candidates.iter().map(|c| (c.action_id.raw(), c.target.entity)).collect();
        if let Some(flat) = &self.cfg.flat {
            let mut row = req(flat.observe(&self.room.world, self.room.actor, true))?;
            if self.acc.records.is_empty() {
                row["opening_candidate_order"] = json!(candidates);
            }
            self.acc.interval_observations.push(row);
        }
        let channels = evidence.patch.outcome().joint.as_ref().map_or(&[][..], |j| j.channel_outcomes.as_slice());
        let heard_tokens = &evidence.patch.pre_action().sensory().language_context.heard_tokens;
        if let Some(before) = self.acc.observed_pre.take() {
            let world = &self.room.world;
            let mut after = req(super::flat_fixture::observe(world, self.room.actor, true, &self.cfg.observed_props))?;
            if self.cfg.record_pressure_gates {
                after["pressure_gates"] = json!(world.pressure_gates().collect::<Vec<_>>());
                after["object_nutrition"] = json!(self
                    .cfg
                    .observed_props
                    .iter()
                    .filter_map(|(_, id)| world.entity(*id).map(|o| (o.id, o.nutrition)))
                    .collect::<Vec<_>>());
            }
            let ch_json: Vec<_> = channels.iter().filter_map(|c| {
                let e = c.execution_evidence?;
                Some(json!({"channel":c.channel,"action":e.primitive,"target":e.command_target,"succeeded":e.succeeded,
                    "energy":c.physical.energy_cost,"contact":c.physical.contact,"contact_entity":c.physical.target_entity,
                    "nutrition":e.body_inputs.nutrition,"play_stimulation":e.body_inputs.play_stimulation}))
            }).collect();
            self.acc.interval_observations.push(json!({"before":before,"after":after,"heard":heard_tokens,
                "candidates":candidates,"teaching_pain":teaching_pain,"shelter_relief":shelter_relief,"channels":ch_json}));
        }
        let (movement, approaching_food) = self.locomotion_evidence(&evidence, channels);
        let paid_speech = channels.iter().any(|r| {
            r.physical.energy_cost.raw() > 0.0
                && r.execution_evidence.is_some_and(|e| e.succeeded && e.primitive.raw() == 400)
        });
        self.update_food_outcomes(&evidence, channels);
        if let Some(state) = &mut self.navigation {
            if self.room.alive() {
                self.acc.navigation_outcome = Some(
                    req(navigation::advance_after_actual_tick(
                        &mut self.room.world,
                        self.room.actor,
                        state,
                        Some(&evidence.patch),
                    ))
                    .map_err(|e| e.room(&self.id))?,
                );
            }
        }
        self.record_utterances(paid_speech, approaching_food);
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
        let heard_player_tokens = heard_tokens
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
        if let Some(act) = evidence.activation {
            self.acc.activations.push(super::ActivationTrace {
                decision_index: self.acc.records.len(),
                world_tick: DecimalU64(evidence.tick),
                active_activation_side: act.active_side,
                brain_atp_q16: evidence.brain_atp_q16,
                microsteps: evidence.microsteps,
                active_weight_bank: act.weight_bank,
                active_weight_generation: DecimalU64(act.weight_generation),
                transport_dispatch_generation: DecimalU64(act.dispatch_generation),
                observed_drives: evidence.patch.pre_action().homeostasis().drives.to_array(),
                observed_hormones: evidence.patch.pre_action().homeostasis().hormones.to_array(),
                activations: act.values,
            });
        }
        self.acc.records.push(DecisionRecord {
            movement,
            inputs,
            heard_player_tokens,
            tick: evidence.tick,
            candidates,
            b: evidence.behavior,
        });
        Ok(())
    }

    fn locomotion_evidence(
        &self,
        ev: &DecisionEvidenceRow,
        channels: &[alife_core::experience::ChannelPhysicalOutcome],
    ) -> (Option<MovementEvidence>, Option<DecimalU64>) {
        let Some(r) = channels.iter().find(|r| r.channel == MotorChannel::Locomotion) else {
            return (None, None);
        };
        let (Some(exec), Some(before), Some(after)) = (r.execution_evidence, self.pose_before, self.actor_position())
        else {
            return (None, None);
        };
        let Some(entity) = exec.command_target else {
            return (None, None);
        };
        let cand_pos = |act_id: u32| {
            ev.candidates
                .iter()
                .find(|c| c.action_id.raw() == act_id && c.target.entity == Some(entity))?
                .target
                .position
        };
        let movement = (exec.succeeded
            && r.physical.contact == alife_core::PhysicalContactKind::Moved
            && r.physical.target_entity == Some(entity)
            && r.physical.energy_cost.raw() > 0.0)
            .then(|| cand_pos(exec.primitive.raw()))
            .flatten()
            .map(|pt| MovementEvidence {
                primitive: exec.primitive.raw(),
                entity: DecimalU64(entity.raw()),
                range_change: distance_change(pt, before, after),
                energy_cost: r.physical.energy_cost.raw(),
            });
        let approaching = (exec.primitive.raw() == 101
            && self.acc.food.get(&entity.raw()).is_some_and(|(_, k, _)| *k == WorldObjectKind::Food)
            && self.acc.ownership.get(&entity.raw()).and_then(|o| o.as_ref()).is_some_and(|o| !o.consumed))
        .then(|| cand_pos(101))
        .flatten()
        .filter(|&pt| distance_change(pt, before, after) < 0.0)
        .map(|_| DecimalU64(entity.raw()));
        (movement, approaching)
    }

    fn update_food_outcomes(
        &mut self,
        ev: &DecisionEvidenceRow,
        channels: &[alife_core::experience::ChannelPhysicalOutcome],
    ) {
        let tick = self.room.world.tick();
        for (&id, (_, _, food)) in &mut self.acc.food {
            let (before, after) = (self.acc.ownership[&id], ownership(&self.room.world, WorldEntityId(id)));
            let obs = FoodOutcomeObservation {
                organism: self.room.actor,
                target: WorldEntityId(id),
                decision_tick: Tick(ev.tick),
                outcome_tick: tick,
                before,
                after,
            };
            let events = food.observe(obs, &ev.patch);
            if events.acquisition.is_some()
                || (before.is_some_and(|o| o.owner != Some(self.room.actor))
                    && after.is_some_and(|o| o.owner == Some(self.room.actor)))
            {
                self.acc.first_ownership.entry(id).or_insert(DecimalU64(tick.raw()));
            }
            if events.nourished
                && channels.iter().filter_map(|c| c.execution_evidence).any(|e| {
                    e.succeeded
                        && e.primitive.raw() == 210
                        && e.command_target == Some(WorldEntityId(id))
                        && e.body_inputs.nutrition > 0.0
                })
            {
                self.acc.meal_ticks.entry(id).or_default().push(DecimalU64(tick.raw()));
            }
            if matches!(events.acquisition, Some(FoodAcquisitionKind::Grab)) {
                food.explicit_grab_acquisition_events += 1;
                let phys = channels
                    .iter()
                    .find(|c| c.channel == MotorChannel::Manipulation)
                    .map_or(&ev.patch.outcome().physical, |c| &c.physical);
                let cost = phys.energy_cost.raw();
                if phys.target_entity == Some(WorldEntityId(id)) && cost > 0.0 {
                    self.acc.pickups.push(PaidPickup {
                        decision_index: self.acc.records.len(),
                        target_entity: DecimalU64(id),
                        energy_cost: cost,
                    });
                }
            }
        }
    }

    fn record_utterances(&mut self, paid_speech: bool, approaching_food: Option<DecimalU64>) {
        for u in self.room.world.audible_utterances() {
            if u.source_kind == UtteranceSourceKind::Creature && self.seen_speech.insert(u.utterance_id.raw()) {
                let token_ids = u.tokens.iter().map(|t| u32::from(t.raw())).collect();
                let words = u
                    .tokens
                    .iter()
                    .map(|tok| {
                        self.cfg.lexicon.iter().find(|(_, v)| *v == tok).map_or(String::new(), |(w, _)| w.clone())
                    })
                    .collect();
                self.acc.utterances.push((
                    self.acc.records.len(),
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
    }

    fn observe_distances(&mut self) {
        let world = &self.room.world;
        let Some(actor) =
            world.organism_registry().get(self.room.actor).and_then(|r| world.entity(r.world_entity_id()))
        else {
            return;
        };
        for (label, ids) in &self.cfg.resolver.labels {
            if ids.len() == 1 {
                if let Some(obj) = ids.first().and_then(|id| world.entity(WorldEntityId(*id))) {
                    let d = (actor.position.x - obj.position.x).hypot(actor.position.z - obj.position.z);
                    self.acc.minimum_distances.entry(label.clone()).and_modify(|m| *m = m.min(d)).or_insert(d);
                }
            }
        }
    }

    pub fn outcome(self, include_traces: bool, include_activations: bool) -> Result<RoomEvaluationOutcome> {
        let assertions: Vec<_> =
            self.cfg.assertions.iter().enumerate().map(|(i, a)| a.evaluate(i, &self)).collect::<Result<_>>()?;
        let n = self.acc.records.len();
        let decision_traces = include_traces.then(|| {
            self.acc
                .records
                .into_iter()
                .enumerate()
                .map(|(index, r)| {
                    let (action, target) = r.candidates[usize::from(r.b.representative_index)];
                    let logits =
                        r.b.logits
                            .into_iter()
                            .enumerate()
                            .map(|(i, l)| (r.b.representative_mask & (1 << i) != 0 && l.is_finite()).then_some(l))
                            .collect();
                    DecisionTrace {
                        movement: r.movement,
                        candidate_inputs: r.inputs,
                        heard_player_tokens: r.heard_player_tokens,
                        decision_index: index,
                        world_tick: DecimalU64(r.tick),
                        representative_index: r.b.representative_index,
                        motor_indices: r.b.motor_indices,
                        selected_action_id: action,
                        selected_target_entity_id: target.map(|v| DecimalU64(v.raw())),
                        representative_mask: r.b.representative_mask,
                        motor_masks: r.b.motor_masks,
                        logits,
                    }
                })
                .collect()
        });
        let (alive, final_tick) = (self.room.alive(), self.room.world.tick().raw());
        let final_homeostasis = self
            .cfg
            .record_homeostasis
            .then(|| self.room.world.organism_registry().get(self.room.actor).map(|r| r.biochemistry().homeostasis))
            .flatten();
        let mut meal_ticks = self.acc.meal_ticks;
        let food_outcomes = self
            .acc
            .food
            .into_iter()
            .filter(|(_, (_, k, _))| *k == WorldObjectKind::Food)
            .map(|(id, (label, _, f))| FoodOutcome {
                target_entity_id: DecimalU64(id),
                first_ownership_tick: self.acc.first_ownership.get(&id).copied(),
                paid_meal_ticks: meal_ticks.remove(&id).unwrap_or_default(),
                target_label: label,
                explicit_grab_acquisition_events: f.explicit_grab_acquisition_events,
                ordinary_acquisition_events: f.ordinary_acquisition_events,
                consumption_events: f.consumption_events,
                nourished_meal_events: f.nourished_meal_events,
            })
            .collect();
        Ok(RoomEvaluationOutcome {
            interval_observations: self.acc.interval_observations,
            room_id: self.id,
            passed: assertions.iter().all(|v| v.passed),
            alive_at_end: alive,
            decisions_executed: n,
            world_ticks_executed: n,
            final_world_tick: DecimalU64(final_tick),
            assertions,
            min_target_distances: self.acc.minimum_distances,
            paid_pickups: self.acc.pickups,
            food_outcomes,
            navigation_outcome: self.acc.navigation_outcome.map(NavigationOutcome::from),
            creature_utterances: self.acc.utterances.into_iter().map(|(_, u)| u).collect(),
            decision_traces,
            activations: include_activations.then_some(self.acc.activations),
            final_homeostasis,
        })
    }
}

impl ScenarioAssertion {
    fn validate(&self, r: &RoomTargetResolver, lex: &BTreeMap<String, LanguageTokenId>, nav: bool) -> Result<()> {
        use ScenarioAssertion::*;
        let (target, channel, within) = match self {
            RequireRepresentativeAction { target_label, within_decisions, .. }
            | ForbidRepresentativeAction { target_label, within_decisions, .. } => {
                (target_label.as_deref(), None, Some(*within_decisions))
            }
            RequireMotorChannelAction { channel, target_label, within_decisions, .. }
            | ForbidMotorChannelAction { channel, target_label, within_decisions, .. } => {
                (target_label.as_deref(), Some(*channel), Some(*within_decisions))
            }
            RequireMinLogitMargin { mask, min_margin, preferred_target_label, .. } => {
                ensure(min_margin.is_finite(), "margin must be finite")?;
                let ch = match mask {
                    MarginMask::Representative => None,
                    MarginMask::MotorChannel { channel } => Some(*channel),
                };
                (preferred_target_label.as_deref(), ch, None)
            }
            RequireApproachTarget { target_label, min_distance_reduction } => {
                ensure(
                    min_distance_reduction.is_finite() && *min_distance_reduction >= 0.0,
                    "invalid distance reduction",
                )?;
                (Some(target_label.as_str()), None, None)
            }
            RequireFoodConsumed { target_label, min_meals } => {
                ensure(*min_meals > 0, "meal threshold must be positive")?;
                (target_label.as_deref(), None, None)
            }
            RequireSpokenWord { word, within_decisions } => {
                if !lex.contains_key(word) {
                    return Err(Error::request(format!("unknown word {word:?}")));
                }
                (None, None, Some(*within_decisions))
            }
            ForbidCreatureSpeech { within_decisions } => (None, None, Some(*within_decisions)),
            RequireNavigationCaptured | RequireNavigationTraversed if !nav => {
                return Err(Error::request("navigation assertion needs a navigation task"));
            }
            _ => (None, None, None),
        };
        ensure(channel.is_none_or(|v| v < 6) && within != Some(0), "invalid channel or decision window")?;
        if let Some(label) = target {
            r.resolve(label)?;
        }
        Ok(())
    }

    fn evaluate(&self, index: usize, run: &RoomRun) -> Result<AssertionOutcome> {
        use ScenarioAssertion::*;
        let (mut margin, mut margin_status) = (None, None);
        let (kind, passed) = match self {
            RequireRepresentativeAction { action_id, target_label, within_decisions }
            | ForbidRepresentativeAction { action_id, target_label, within_decisions } => {
                let forbid = matches!(self, ForbidRepresentativeAction { .. });
                let hit = eval_action(run, *action_id, target_label, *within_decisions, None)?;
                (if forbid { "forbid_representative_action" } else { "require_representative_action" }, hit ^ forbid)
            }
            RequireMotorChannelAction { channel, action_id, target_label, within_decisions }
            | ForbidMotorChannelAction { channel, action_id, target_label, within_decisions } => {
                let forbid = matches!(self, ForbidMotorChannelAction { .. });
                let hit = eval_action(run, *action_id, target_label, *within_decisions, Some(*channel))?;
                (if forbid { "forbid_motor_channel_action" } else { "require_motor_channel_action" }, hit ^ forbid)
            }
            RequireMinLogitMargin { mask, preferred_action_id, preferred_target_label, min_margin, at_decision } => {
                let target = run.cfg.resolver.optional(preferred_target_label)?;
                let status = eval_logit_margin(
                    run.acc.records.get(*at_decision),
                    *mask,
                    *preferred_action_id,
                    target,
                    *min_margin,
                    &mut margin,
                );
                margin_status = Some(status);
                ("require_min_logit_margin", status == "passed")
            }
            RequireApproachTarget { target_label, min_distance_reduction } => (
                "require_approach_target",
                run.acc
                    .initial_distances
                    .get(target_label)
                    .zip(run.acc.minimum_distances.get(target_label))
                    .is_some_and(|(a, b)| a - b >= *min_distance_reduction),
            ),
            RequireFoodConsumed { target_label, min_meals } => {
                let target = run.cfg.resolver.optional(target_label)?;
                let sum: usize = run
                    .acc
                    .food
                    .iter()
                    .filter(|(id, _)| target.is_none_or(|t| t.raw() == **id))
                    .map(|(_, (_, _, m))| m.nourished_meal_events)
                    .sum();
                ("require_food_consumed", sum >= *min_meals as usize)
            }
            RequireSpokenWord { word, within_decisions } => (
                "require_spoken_word",
                run.acc.utterances.iter().any(|(i, u)| {
                    *i < *within_decisions && u.token_ids.contains(&u32::from(run.cfg.lexicon[word].raw()))
                }),
            ),
            ForbidCreatureSpeech { within_decisions } => {
                ("forbid_creature_speech", run.acc.utterances.iter().all(|(i, _)| i >= within_decisions))
            }
            RequireNavigationCaptured => {
                ("require_navigation_captured", run.acc.navigation_outcome.as_ref().is_some_and(|n| n.captured))
            }
            RequireNavigationTraversed => {
                ("require_navigation_traversed", run.acc.navigation_outcome.as_ref().is_some_and(|n| n.traversed))
            }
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

fn eval_action(run: &RoomRun, id: u32, target: &Option<String>, within: usize, ch: Option<u8>) -> Result<bool> {
    let target = run.cfg.resolver.optional(target)?;
    Ok(run.acc.records.iter().take(within).any(|row| {
        let sel = ch.map_or(row.b.representative_index, |c| row.b.motor_indices[usize::from(c)]);
        row.candidates
            .get(usize::from(sel))
            .is_some_and(|(cid, ent)| *cid == id && target.is_none_or(|t| Some(t) == *ent))
    }))
}

fn eval_logit_margin(
    row: Option<&DecisionRecord>,
    mask: MarginMask,
    preferred_action_id: u32,
    target: Option<WorldEntityId>,
    min_margin: f32,
    margin: &mut Option<f64>,
) -> &'static str {
    let Some(row) = row else {
        return "decision_not_reached";
    };
    let bits = match mask {
        MarginMask::Representative => row.b.representative_mask,
        MarginMask::MotorChannel { channel } => row.b.motor_masks[usize::from(channel)],
    };
    let (mut pref, mut comp) = (None::<f32>, None::<f32>);
    for (i, (&logit, (id, ent))) in row.b.logits.iter().zip(&row.candidates).enumerate() {
        if !logit.is_finite() || bits & (1 << i) == 0 {
            continue;
        }
        let slot =
            if *id == preferred_action_id && target.is_none_or(|t| Some(t) == *ent) { &mut pref } else { &mut comp };
        if slot.is_none_or(|v| logit.total_cmp(&v).is_gt()) {
            *slot = Some(logit);
        }
    }
    match (pref, comp) {
        (Some(p), Some(c)) => {
            let diff = f64::from(p) - f64::from(c);
            *margin = Some(diff);
            if diff >= f64::from(min_margin) {
                "passed"
            } else {
                "below_margin"
            }
        }
        (None, Some(_)) => "missing_preferred",
        (Some(_), None) => "missing_competitor",
        (None, None) => "both_missing",
    }
}

#[cfg(test)]
mod surface_chemical_tests {
    use super::*;

    #[test]
    fn spawn_prop_surface_chemical_is_backward_compatible_and_validated() {
        let legacy: ScenarioSpawnPropSpec = serde_json::from_value(json!({
            "label": "legacy_prop", "kind": "token", "position": { "x": 1.0, "y": 0.0, "z": 0.0 },
            "nutrition": 0.0, "hazard_pain": 0.0, "radius": 0.5, "token_id": 1
        }))
        .unwrap();
        assert_eq!(legacy.surface_chemical, None);

        let scented_prop: ScenarioSpawnPropSpec = serde_json::from_value(json!({
            "label": "crucible_scented_prop", "kind": "token", "position": { "x": 2.0, "y": 0.0, "z": 0.0 },
            "nutrition": 0.0, "hazard_pain": 0.0, "radius": 0.6, "token_id": 1,
            "surface_temperature": -0.15, "surface_color": [0.22, 0.62, 0.88],
            "surface_material": [0.20, 0.35, 0.85], "surface_chemical": [0.0, -0.85, 0.0]
        }))
        .unwrap();
        assert_eq!(scented_prop.surface_chemical, Some([0.0, -0.85, 0.0]));

        let mut world = HeadlessWorld::new(77);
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
        scented_prop.apply_surface_properties(&mut world, id).unwrap();
        assert_eq!(world.entity(id).unwrap().grounded_physical.chemical, [0.0, -0.85, 0.0]);

        let mut out_of_range = scented_prop.clone();
        out_of_range.surface_chemical = Some([0.0, -1.5, 0.0]);
        assert!(out_of_range.apply_surface_properties(&mut world, id).is_err());

        let mut non_finite = scented_prop;
        non_finite.surface_chemical = Some([f32::NAN, 0.0, 0.0]);
        assert!(non_finite.apply_surface_properties(&mut world, id).is_err());
    }
}
