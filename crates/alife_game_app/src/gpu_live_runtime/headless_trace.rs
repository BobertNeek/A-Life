//! Optional host-side observation of ordinary production ticks. Never replay input.
use super::*;
use std::io::Write;

#[cfg(feature = "bevy-app")]
const DEFAULT_MAX_TICKS: u32 = 10_000;

pub(crate) struct HeadlessActionTrace {
    path: PathBuf,
    file: Option<std::fs::File>,
    max_ticks: u32,
    written_ticks: u32,
    first_world_tick: Option<u64>,
    last_world_tick: Option<u64>,
    error: Option<String>,
}

impl HeadlessActionTrace {
    #[cfg(feature = "bevy-app")]
    pub(crate) fn from_environment() -> Option<Self> {
        let path = std::env::var_os("ALIFE_ACTION_TRACE_PATH")?;
        let limit =
            std::env::var_os("ALIFE_HEADLESS_TRACE_MAX_TICKS").map(|v| v.to_string_lossy().parse::<u32>()).transpose();
        Some(Self::open(path.into(), limit.map(|l| l.unwrap_or(DEFAULT_MAX_TICKS)).map_err(|e| e.to_string())))
    }

    fn open(path: PathBuf, limit: std::result::Result<u32, String>) -> Self {
        let mut trace = Self {
            path,
            file: None,
            max_ticks: 0,
            written_ticks: 0,
            first_world_tick: None,
            last_world_tick: None,
            error: None,
        };
        match limit {
            Ok(l) if (1..=1_000_000).contains(&l) => {
                trace.max_ticks = l;
                match std::fs::OpenOptions::new().write(true).create_new(true).open(&trace.path) {
                    Ok(f) => trace.file = Some(f),
                    Err(e) => trace.fail(e.to_string()),
                }
            }
            _ => trace.fail("ALIFE_HEADLESS_TRACE_MAX_TICKS must be in 1..=1000000".into()),
        }
        trace
    }

    fn fail(&mut self, error: String) {
        eprintln!("Headless action trace stopped: {error}");
        self.error = Some(error);
        self.file = None;
    }

    pub(crate) fn record(&mut self, tick: Tick, row: impl FnOnce() -> serde_json::Value) {
        if self.file.is_none() || self.written_ticks >= self.max_ticks {
            return;
        }
        let row = row();
        if let Err(e) = writeln!(self.file.as_mut().expect("open trace"), "{row}") {
            self.fail(e.to_string());
            return;
        }
        self.written_ticks += 1;
        self.first_world_tick.get_or_insert(tick.raw());
        self.last_world_tick = Some(tick.raw());
    }

    pub(crate) fn status(&self) -> serde_json::Value {
        serde_json::json!({
            "path": self.path, "scope": "headless_authoritative_ticks",
            "max_ticks": self.max_ticks, "written_ticks": self.written_ticks,
            "first_world_tick": self.first_world_tick, "last_world_tick": self.last_world_tick,
            "limit_reached": self.max_ticks > 0 && self.written_ticks >= self.max_ticks, "error": self.error,
        })
    }
}

#[cfg(feature = "bevy-app")]
impl GpuLiveBrainRuntime {
    pub(crate) fn headless_action_trace_row(
        &self,
        summaries: &[LiveBrainTickSummary],
        elapsed_seconds: f64,
    ) -> serde_json::Value {
        trace_row(
            &self.world,
            summaries,
            &self.last_sealed_patches,
            |id| self.residents.get(&id.raw()).map(|r| r.sleep_scheduler.state()),
            elapsed_seconds,
        )
    }
}

pub(crate) fn trace_row(
    world: &HeadlessWorld,
    summaries: &[LiveBrainTickSummary],
    patches: &[ExperiencePatch],
    sleep_state: impl Fn(OrganismId) -> Option<SleepState>,
    elapsed_seconds: f64,
) -> serde_json::Value {
    let actions: Vec<_> = summaries.iter().map(|s| {
        let patch = patches.iter().find(|p| {
            s.patch_sealed
                && p.header().phase == alife_core::ExperiencePatchPhase::Sealed
                && s.organism_id == p.header().organism_id
                && s.patch_sequence_id == Some(p.header().sequence_id.raw())
                && s.world_tick_before == p.header().world_tick
                && s.world_tick_after == p.outcome().outcome_tick
        });
        serde_json::json!({
            "organism_id": s.organism_id.raw(), "tick_before": s.world_tick_before.raw(), "tick_after": s.world_tick_after.raw(),
            "status": format!("{:?}", s.status), "action_scope": "representative_candidate", "action": s.selected_action_kind,
            "action_id": s.selected_action_id, "target_id": s.target_entity, "sequence_id": s.patch_sequence_id,
            "sealed": s.patch_sealed, "learning_updates": s.learning_updates,
            "selected_bundle": patch.and_then(|p| p.selected_bundle()),
            "selected_action": patch.map(|p| &p.decision().selected_action),
            "outcome": patch.map(|p| p.outcome()),
        })
    }).collect();
    serde_json::json!({
        "scope": "headless_authoritative_tick", "world_tick": world.tick().raw(), "elapsed_seconds": elapsed_seconds, "actions": actions,
        "organisms": world.organism_registry().iter().map(|rec| {
            let bio = rec.biochemistry();
            serde_json::json!({
                "organism_id": rec.organism_id().raw(), "stable_id": rec.world_entity_id().raw(),
                "neural_sleep": sleep_state(rec.organism_id()), "sleep_phase": rec.sleep_phase(),
                "sleep_cycle_id": rec.sleep_cycle_id(), "body_sleeping": bio.body.sleeping,
                "energy": bio.body.energy, "health": bio.body.health, "hunger": bio.homeostasis.drives.hunger,
                "fatigue": bio.homeostasis.drives.fatigue, "sleep_pressure": bio.homeostasis.hormones.sleep_pressure,
                "brain_atp": bio.homeostasis.drives.brain_atp, "death_tick": rec.lifecycle().death_tick(),
            })
        }).collect::<Vec<_>>(),
        "food": world.object_snapshots().iter().filter(|o| o.kind == WorldObjectKind::Food).map(|o| {
            serde_json::json!({"id": o.id.raw(), "position": o.position, "consumed": o.consumed, "carried_by": o.carried_by})
        }).collect::<Vec<_>>(),
    })
}
