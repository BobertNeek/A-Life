//! A later observed death retires continuation of the last valid retained brain.
use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurrentTerminalDispositionV1 {
    pub schema: u16,
    pub kind: String,
    pub baseline_current_sha256: String,
    pub request_sha256: String,
    pub retained_state_sha256: String,
    pub session_nonce: u64,
    pub organism_id: u64,
    pub retained_world_seed: u64,
    pub retained_world_tick: u64,
    pub observed_world_tick: u64,
    pub terminal_death_tick: Option<u64>,
    pub terminal_event: serde_json::Value,
}

#[derive(Deserialize)]
struct TerminalObservation {
    kind: String,
    terminal: bool,
    session_nonce: u64,
    source_world_seed: u64,
    organism_id: u64,
    world_tick: u64,
    terminal_death_tick: Option<u64>,
}

impl CurrentTerminalDispositionV1 {
    pub(super) fn validate(&self, current: &CurrentTrainingCheckpointV1) -> Result<()> {
        let ev: TerminalObservation = serde_json::from_value(self.terminal_event.clone())?;
        let life = current.life.as_ref().ok_or("terminal retained private life missing")?;
        let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
        if self.schema != 1
            || self.kind != "observed-terminal-retained-brain-v1"
            || !is_hash(&self.baseline_current_sha256)
            || !is_hash(&self.request_sha256)
            || save.creatures.len() != 1
            || save.creatures[0].organism_id.raw() != self.organism_id
            || self.organism_id == 0
            || self.retained_world_seed != current.seed
            || self.retained_world_tick != save.world.tick.raw()
            || self.session_nonce == 0
            || self.session_nonce == current.seed
            || !current.seeds.is_consumed(self.session_nonce)
            || self.observed_world_tick < self.retained_world_tick
            || self.terminal_death_tick.is_some_and(|t| t < self.retained_world_tick || t > self.observed_world_tick)
            || ev.kind != "continuous-terminal-v1"
            || !ev.terminal
            || ev.session_nonce != self.session_nonce
            || ev.source_world_seed != self.retained_world_seed
            || ev.organism_id != self.organism_id
            || ev.world_tick != self.observed_world_tick
            || ev.terminal_death_tick != self.terminal_death_tick
        {
            return Err("terminal disposition differs from retained life or committed observation".into());
        }
        let mut retained = current.clone();
        retained.terminal_disposition = None;
        if self.retained_state_sha256 != format!("{:x}", Sha256::digest(retained.encode()?)) {
            return Err("terminal disposition retained brain/private-state binding differs".into());
        }
        Ok(())
    }
}

impl CurrentTrainingCheckpointV1 {
    pub fn require_living_continuation(&self) -> Result<()> {
        if self.terminal_disposition.is_some() {
            return Err("Current records an observed terminal individual; continuation is retired".into());
        }
        Ok(())
    }

    pub fn with_terminal_disposition(
        &self,
        baseline_current_sha256: &str,
        request_sha256: &str,
        session_nonce: u64,
        terminal_event: serde_json::Value,
    ) -> Result<Self> {
        self.validate()?;
        self.require_living_continuation()?;
        let ev: TerminalObservation = serde_json::from_value(terminal_event.clone())?;
        if ev.session_nonce != session_nonce {
            return Err("terminal observation belongs to a different dispatched session".into());
        }
        let life = self.life.as_ref().ok_or("terminal retained private life missing")?;
        let save = alife_world::PortableSaveFile::from_json_str(&life.world_json)?;
        let mut next = self.clone();
        next.terminal_disposition = Some(CurrentTerminalDispositionV1 {
            schema: 1,
            kind: "observed-terminal-retained-brain-v1".into(),
            baseline_current_sha256: baseline_current_sha256.into(),
            request_sha256: request_sha256.into(),
            retained_state_sha256: format!("{:x}", Sha256::digest(self.encode()?)),
            session_nonce,
            organism_id: ev.organism_id,
            retained_world_seed: self.seed,
            retained_world_tick: save.world.tick.raw(),
            observed_world_tick: ev.world_tick,
            terminal_death_tick: ev.terminal_death_tick,
            terminal_event,
        });
        next.validate()?;
        Ok(next)
    }
}
