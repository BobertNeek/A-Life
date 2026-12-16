//! Explicit counterfactual training branches. The original life remains dead;
//! a new attempt restores its retained preterminal acquired-state snapshot.
use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingAttemptOriginV1 {
    pub schema: u16,
    pub kind: String,
    pub attempt_nonce: u64,
    pub source_current_sha256: String,
    pub source_terminal: CurrentTerminalDispositionV1,
    pub retained_world_seed: u64,
    pub retained_world_tick: u64,
    pub organism_id: u64,
    pub policy_version: u64,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
    pub handoff_sha256: String,
    pub private_life_sha256: String,
    #[serde(default, deserialize_with = "read_previous", serialize_with = "write_previous")]
    pub previous: Vec<TrainingAttemptEvidenceV1>,
    pub record_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingAttemptEvidenceV1 {
    pub schema: u16,
    pub kind: String,
    pub attempt_nonce: u64,
    pub source_current_sha256: String,
    pub source_terminal: CurrentTerminalDispositionV1,
    pub retained_world_seed: u64,
    pub retained_world_tick: u64,
    pub organism_id: u64,
    pub policy_version: u64,
    pub actor_optimizer_step: u32,
    pub value_optimizer_step: u32,
    pub handoff_sha256: String,
    pub private_life_sha256: String,
    pub previous_record_sha256: Option<String>,
    pub record_sha256: String,
}

fn read_previous<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<TrainingAttemptEvidenceV1>, D::Error> {
    Ok(Option::<Vec<TrainingAttemptEvidenceV1>>::deserialize(d)?.unwrap_or_default())
}
fn write_previous<S: serde::Serializer>(
    records: &[TrainingAttemptEvidenceV1],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    if records.is_empty() {
        s.serialize_none()
    } else {
        records.serialize(s)
    }
}

impl TrainingAttemptEvidenceV1 {
    fn validate(&self) -> Result<()> {
        let (t, e) = (&self.source_terminal, &self.source_terminal.terminal_event);
        if self.schema != 1
            || self.kind != "explicit-preterminal-training-branch-v1"
            || self.attempt_nonce == 0
            || self.attempt_nonce == self.retained_world_seed
            || self.attempt_nonce == t.session_nonce
            || self.organism_id == 0
            || self.policy_version == 0
            || ![
                &self.source_current_sha256,
                &self.handoff_sha256,
                &self.private_life_sha256,
                &t.retained_state_sha256,
                &t.baseline_current_sha256,
                &t.request_sha256,
                &self.record_sha256,
            ]
            .iter()
            .all(|h| is_hash(h))
            || t.schema != 1
            || t.kind != "observed-terminal-retained-brain-v1"
            || t.retained_world_seed != self.retained_world_seed
            || t.retained_world_tick != self.retained_world_tick
            || t.organism_id != self.organism_id
            || t.observed_world_tick < t.retained_world_tick
            || t.terminal_death_tick.is_some_and(|v| v < t.retained_world_tick || v > t.observed_world_tick)
            || e["kind"] != "continuous-terminal-v1"
            || e["terminal"] != true
            || e["session_nonce"].as_u64() != Some(t.session_nonce)
            || e["source_world_seed"].as_u64() != Some(t.retained_world_seed)
            || e["organism_id"].as_u64() != Some(t.organism_id)
            || e["world_tick"].as_u64() != Some(t.observed_world_tick)
            || e["terminal_death_tick"] != serde_json::to_value(t.terminal_death_tick)?
        {
            return Err("training attempt origin differs from its bound terminal observation".into());
        }
        Ok(())
    }

    fn origin(&self, previous: Vec<Self>) -> TrainingAttemptOriginV1 {
        TrainingAttemptOriginV1 {
            schema: self.schema,
            kind: self.kind.clone(),
            attempt_nonce: self.attempt_nonce,
            source_current_sha256: self.source_current_sha256.clone(),
            source_terminal: self.source_terminal.clone(),
            retained_world_seed: self.retained_world_seed,
            retained_world_tick: self.retained_world_tick,
            organism_id: self.organism_id,
            policy_version: self.policy_version,
            actor_optimizer_step: self.actor_optimizer_step,
            value_optimizer_step: self.value_optimizer_step,
            handoff_sha256: self.handoff_sha256.clone(),
            private_life_sha256: self.private_life_sha256.clone(),
            previous,
            record_sha256: self.record_sha256.clone(),
        }
    }
}

impl TrainingAttemptOriginV1 {
    fn evidence(&self) -> TrainingAttemptEvidenceV1 {
        TrainingAttemptEvidenceV1 {
            schema: self.schema,
            kind: self.kind.clone(),
            attempt_nonce: self.attempt_nonce,
            source_current_sha256: self.source_current_sha256.clone(),
            source_terminal: self.source_terminal.clone(),
            retained_world_seed: self.retained_world_seed,
            retained_world_tick: self.retained_world_tick,
            organism_id: self.organism_id,
            policy_version: self.policy_version,
            actor_optimizer_step: self.actor_optimizer_step,
            value_optimizer_step: self.value_optimizer_step,
            handoff_sha256: self.handoff_sha256.clone(),
            private_life_sha256: self.private_life_sha256.clone(),
            previous_record_sha256: self.previous.last().map(|p| p.record_sha256.clone()),
            record_sha256: self.record_sha256.clone(),
        }
    }

    fn digest(&self) -> Result<String> {
        let mut v = self.clone();
        v.record_sha256.clear();
        sha(&v)
    }

    fn validate_record(&self) -> Result<()> {
        let cur = self.evidence();
        let mut prev: Option<&TrainingAttemptEvidenceV1> = None;
        let mut nonces = std::collections::BTreeSet::new();
        for (i, rec) in self.previous.iter().chain(std::iter::once(&cur)).enumerate() {
            rec.validate()?;
            if rec.previous_record_sha256.as_deref() != prev.map(|p| p.record_sha256.as_str())
                || rec.record_sha256 != rec.origin(self.previous[..i].to_vec()).digest()?
                || !nonces.insert(rec.attempt_nonce)
                || prev.is_some_and(|p| {
                    p.retained_world_seed != rec.retained_world_seed
                        || p.organism_id != rec.organism_id
                        || p.policy_version > rec.policy_version
                        || p.actor_optimizer_step > rec.actor_optimizer_step
                        || p.value_optimizer_step > rec.value_optimizer_step
                })
            {
                return Err("training attempt origin ancestry or optimizer history changed".into());
            }
            prev = Some(rec);
        }
        Ok(())
    }

    pub(super) fn validate(&self, current: &CurrentTrainingCheckpointV1) -> Result<()> {
        self.validate_record()?;
        let life = current.life.as_ref().ok_or("training branch private life missing")?;
        let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
        if !current.seeds.is_consumed(self.attempt_nonce)
            && (sha(&current.handoff)? != self.handoff_sha256 || sha(life)? != self.private_life_sha256)
        {
            return Err("unconsumed training branch differs from its retained heads or private life".into());
        }
        if current.seed != self.retained_world_seed
            || save.creatures.len() != 1
            || save.creatures[0].organism_id.raw() != self.organism_id
            || save.world.tick.raw() < self.retained_world_tick
            || current.handoff.policy_version < self.policy_version
            || current.handoff.actor.optimizer_step < self.actor_optimizer_step
            || current.handoff.value.optimizer_step < self.value_optimizer_step
        {
            return Err("training branch replaced its retained life or rolled back acquired heads".into());
        }
        Ok(())
    }
}

impl CurrentTrainingCheckpointV1 {
    pub fn begin_training_attempt_from_terminal(&self, source_bytes: &[u8], attempt_nonce: u64) -> Result<Self> {
        self.validate()?;
        let source_sha = self.admitted_source_sha256(source_bytes)?;
        let terminal = self
            .terminal_disposition
            .as_ref()
            .ok_or("explicit training branch requires an observed terminal source")?;
        if attempt_nonce == 0
            || attempt_nonce == self.seed
            || (self.seeds.contains(attempt_nonce) && self.seeds.pending_range.is_none_or(|[a, _]| a != attempt_nonce))
            || self.seeds.pending_range.is_some_and(|[a, _]| a != attempt_nonce)
        {
            return Err("training attempt nonce must be the next unused owned seed or a fresh unused nonce".into());
        }
        let mut probe = self.seeds.clone();
        if probe.pending_range.is_none() {
            probe.reserve(attempt_nonce, attempt_nonce)?;
        }
        let life = self.life.as_ref().ok_or("training branch requires retained private life")?;
        let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
        let world = save.restore_headless_world()?;
        let res: Vec<_> = world.organism_registry().iter().collect();
        if res.len() != 1 || !res[0].lifecycle().is_alive() {
            return Err("training branch requires a living PRETERMINAL snapshot; no dead body is resurrected".into());
        }
        let mut origin = TrainingAttemptOriginV1 {
            schema: 1,
            kind: "explicit-preterminal-training-branch-v1".into(),
            attempt_nonce,
            source_current_sha256: source_sha,
            source_terminal: terminal.clone(),
            retained_world_seed: self.seed,
            retained_world_tick: save.world.tick.raw(),
            organism_id: res[0].organism_id().raw(),
            policy_version: self.handoff.policy_version,
            actor_optimizer_step: self.handoff.actor.optimizer_step,
            value_optimizer_step: self.handoff.value.optimizer_step,
            handoff_sha256: sha(&self.handoff)?,
            private_life_sha256: sha(life)?,
            previous: self.training_attempt_origin.as_ref().map_or_else(Vec::new, |p| {
                let mut r = p.previous.clone();
                r.push(p.evidence());
                r
            }),
            record_sha256: String::new(),
        };
        origin.record_sha256 = origin.digest()?;
        let mut next = self.clone();
        next.terminal_disposition = None;
        next.training_attempt_origin = Some(origin);
        next.validate()?;
        Ok(next)
    }

    pub fn require_training_session_nonce(&self, nonce: u64) -> Result<()> {
        self.require_living_continuation()?;
        if let Some(o) = &self.training_attempt_origin {
            if !self.seeds.is_consumed(o.attempt_nonce) && nonce != o.attempt_nonce {
                return Err("first training branch dispatch must use its explicit attempt nonce".into());
            }
        }
        Ok(())
    }

    pub fn require_fresh_cohort_continuation(&self) -> Result<()> {
        self.require_living_continuation()?;
        if self.training_attempt_origin.is_some() {
            return Err("retained-private training branch requires continuous care; fresh cohort would discard its private life".into());
        }
        Ok(())
    }
}
