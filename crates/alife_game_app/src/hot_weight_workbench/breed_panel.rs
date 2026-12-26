//! A read-only evaluator for fresh founders. A breed is not a saved training
//! life and cannot be opened by the calibration or PPO protocol.
use super::*;
use crate::founder_promotion::matched::{Subject, RECEIVER};
use serde_json::{json, value::RawValue};
use std::io::{self, BufRead, Read, Write};

struct Panel {
    room: WorkbenchRoom,
    snapshot: Arc<GpuTypedCutSnapshot>,
    policy: Arc<Policy>,
    backend: GpuClosedLoopBackend,
    slots: usize,
    pressure: WorkbenchPressureControl,
    cuts: BTreeMap<String, Cut>,
}

#[derive(Serialize)]
struct Rows {
    cut_id: String,
    revision: DecimalU64,
    plasticity_mode: WorkbenchPlasticity,
    rooms: Vec<RoomEvaluationOutcome>,
}

impl Panel {
    fn open(subject: &Subject, slots: usize) -> Result<(Self, serde_json::Value)> {
        ensure((1..=MAX_ROOMS).contains(&slots), "invalid wave size")?;
        let prod = GpuRuntimeProfile::production_v1();
        let selected = src(GpuClosedLoopBackend::preselect_required_adapter(prod))?;
        let mut profile = prod;
        profile.growth_chunk_slots = slots.min(32) as u16;
        profile.max_hot_brains = slots.max(32) as u32;
        let next = src(GpuClosedLoopBackend::preselect_matching_adapter(profile, &selected.selector()))?;
        let slots = GpuClosedLoopBackend::preflight_workbench_wave_slots(&next, profile, slots)?;
        let import = lost(GpuClosedLoopBackend::new_production_from_preselected_adapter(selected, prod))?;
        let adapter = same_adapter_digest(&import)?;
        let mut runtime = src(subject.room(import))?;
        let inputs = Arc::new(src(runtime.live_foundation_compiler_inputs(RECEIVER))?.clone());
        let (mut room, snapshot) = src(runtime.workbench_import_cut(RECEIVER))?;
        let pressure = runtime.workbench_pressure(0);
        ensure_src(
            room.private_prior_resume.is_none()
                && room.sampling.counter == 0
                && room.sampling.demonstrator.is_none()
                && !runtime.foundation_training_sampling_was_restored(RECEIVER),
            "Expected a fresh receiver and evaluation sampler",
        )?;
        drop(runtime);
        let parts = snapshot.checkpoint.clone().into_parts();
        let bits =
            if parts.active_weight_bank == 0 { &parts.lifetime_bank_0_bits } else { &parts.lifetime_bank_1_bits };
        let actor = room.world.organism_registry().get(RECEIVER).ok_or_else(|| Error::source("Receiver missing"))?;
        let proof = src(subject.receipt(actor, bits))?;
        ensure_src(
            actor.birth_tick() == room.world.tick()
                && parts.organism_id == RECEIVER
                && parts.checkpoint_tick == room.world.tick(),
            "Wrong room birth or receiver",
        )?;
        let phenotype = Arc::new(src(PhenotypeCompiler::compile_validated(&inputs, &BrainCapacityClass::n2048()))?);
        ensure_src(
            snapshot.phenotype.phenotype_hash() == phenotype.phenotype_hash()
                && parts.phenotype_hash == phenotype.phenotype_hash(),
            "Receiver compiler mismatch",
        )?;
        src(room.install_policy_arc(&inputs, &phenotype))?;
        room.biochemical_atp = true;
        let v11 = &snapshot.topology.v11_checkpoint;
        let policy = Arc::new(Policy {
            inputs,
            phenotype,
            branches: v11.dendritic_branches.clone(),
            vnext_config: v11.vnext_config,
            vnext_sparse_edges: v11.vnext_sparse_edges.clone(),
            edits: Vec::new(),
            scope: WeightEditScope::RecurrentAndDecoder,
            guardrails: Default::default(),
        });
        let mut backend = lost(GpuClosedLoopBackend::new_workbench_from_preselected_adapter(next, profile))?;
        check_same_adapter(&backend, adapter)?;
        backend.set_workbench_admitted_wave_slots(slots)?;
        let receipt = json!({
            "schema":"qualia.breed.panel.v1", "subject":proof, "hardware":backend.hardware_receipt(),
            "admitted_wave_slots":slots, "revision":"0", "world_tick":room.world.tick().raw(),
            "sampler":{"seed":room.sampling.seed,"counter":room.sampling.counter,"temperature":room.sampling.temperature},
            "phenotype_hash":hex_words(policy.phenotype.phenotype_hash().0),
            "synapse_count":policy.phenotype.synapses().len(), "live_synapse_count":bits.len(),
            "topology_blake3":blake3::hash(&src(serde_json::to_vec(&snapshot.topology))?).to_hex().to_string(),
        });
        Ok((
            Self { room, snapshot: Arc::new(snapshot), policy, backend, slots, pressure, cuts: BTreeMap::new() },
            receipt,
        ))
    }

    fn capture(&mut self, args: CaptureCutArgs) -> Result<CaptureCutResult> {
        ensure(
            args.biochemical_atp
                && args.pre_step_ticks.unwrap_or(0) == 0
                && args.pre_step_plasticity.is_none()
                && args.controlled_gpu_time_ns.map(|v| v.0) == Some(0),
            "Expected biochemical ATP, zero pressure and a fresh cut",
        )?;
        ensure(
            (1..=128).contains(&args.cut_id.len())
                && !self.cuts.contains_key(&args.cut_id)
                && self.cuts.len() < MAX_CUTS
                && (1..=MAX_ROOMS).contains(&args.suite.len()),
            "Invalid cut",
        )?;
        let mut ids = BTreeSet::new();
        let mut rooms = vec![];
        for spec in args.suite {
            ensure((1..=128).contains(&spec.room_id.len()) && ids.insert(spec.room_id.clone()), "Invalid room ID")?;
            rooms.push(scenario::RoomCut::new(
                spec,
                self.room.clone(),
                Arc::clone(&self.snapshot),
                &self.policy.phenotype,
                0,
            )?);
        }
        let result = CaptureCutResult {
            cut_id: args.cut_id.clone(),
            captured_at_revision: DecimalU64(0),
            biochemical_atp: true,
            room_count: rooms.len(),
            pin_eligible: false,
            room_ticks: rooms.iter().map(|r| (r.spec.room_id.clone(), DecimalU64(r.room.world.tick().raw()))).collect(),
            published_openings: rooms
                .iter()
                .filter_map(|r| r.opening.clone().map(|o| (r.spec.room_id.clone(), o)))
                .collect(),
        };
        self.cuts.insert(args.cut_id, Cut { revision: 0, policy: Arc::clone(&self.policy), rooms });
        Ok(result)
    }

    fn evaluate(&mut self, args: EvaluateArgs) -> Result<Rows> {
        validate_eval_limits(args.max_decisions, args.max_world_ticks)?;
        ensure(
            matches!(args.plasticity_mode, WorkbenchPlasticity::Active)
                && args.controlled_gpu_time_ns.map(|v| v.0) == Some(0)
                && !args.capture_activations
                && args.include_decision_traces,
            "Only active, zero-pressure observations are supported",
        )?;
        let cut = self.cuts.get(&args.cut_id).ok_or_else(|| Error::request("Missing cut"))?;
        let list = args.room_ids.ok_or_else(|| Error::request("Explicit room list required"))?;
        let selected: BTreeSet<_> = list.iter().cloned().collect();
        let mut runs = collect_runs(cut, &selected, false);
        ensure(
            !list.is_empty() && runs.len() == list.len() && selected.len() == list.len(),
            "Missing or duplicate room",
        )?;
        for wave in runs.chunks_mut(self.slots) {
            let handles = admit_wave(&mut self.backend, wave, &cut.policy, &cut.policy)?;
            let cfg = WaveStepCfg {
                revision: 0,
                pressure: self.pressure,
                plasticity: args.plasticity_mode,
                emit: true,
                capture_activations: false,
                capture_replay: false,
            };
            let result =
                run_wave_steps(&mut self.backend, wave, &handles, args.max_decisions.min(args.max_world_ticks), cfg);
            finish_wave(&mut self.backend, &handles, result)?;
        }
        Ok(Rows {
            cut_id: args.cut_id,
            revision: DecimalU64(0),
            plasticity_mode: args.plasticity_mode,
            rooms: collect_outcomes(runs, true, false)?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request<'a> {
    schema: u16,
    id: String,
    op: &'a str,
    #[serde(borrow)]
    args: &'a RawValue,
}

/// Only the four operations needed by the public card client. The ordinary
/// workbench's marked-life admission contract stays intact.
pub fn run(parent: &Path, candidate: Option<&Path>, slots: usize) -> Result<()> {
    let subject = src(Subject::open(parent, candidate))?;
    let (mut panel, receipt) = Panel::open(&subject, slots)?;
    let (mut input, mut output) = (io::stdin().lock(), io::stdout().lock());
    protocol::write_success(&mut output, "birth", receipt)?;
    let mut line = String::new();
    loop {
        line.clear();
        let n = input.by_ref().take(16 << 20).read_line(&mut line)?;
        ensure(n > 0 && line.ends_with('\n'), "Incomplete request")?;
        let r: Request<'_> = req(serde_json::from_str(&line))?;
        ensure(r.schema == 1 && (1..=256).contains(&r.id.len()), "Invalid schema or request ID")?;
        let args = r.args.get();
        let result = match r.op {
            "capture_cut" => req(serde_json::from_str(args))
                .and_then(|a| panel.capture(a))
                .and_then(|value| protocol::write_success(&mut output, &r.id, value)),
            "evaluate" => req(serde_json::from_str(args))
                .and_then(|a| panel.evaluate(a))
                .and_then(|value| protocol::write_success(&mut output, &r.id, value)),
            "clear_cuts" => {
                panel.cuts.clear();
                protocol::write_success(&mut output, &r.id, ())
            }
            "shutdown" => {
                src(subject.check_files())?;
                protocol::write_success(&mut output, &r.id, ())?;
                return Ok(());
            }
            _ => Err(Error::request("Read-only breed panel operation required")),
        };
        if let Err(e) = result {
            protocol::write_error(&mut output, Some(&r.id), &e)?;
            if e.code == "backend_lost" {
                return Err(e);
            }
        }
        output.flush()?;
    }
}
