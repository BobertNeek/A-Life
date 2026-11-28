//! In-crate, opt-in test-feature pilot for an already-loaded Workbench.
//! Only ordinary app requests and the stock dispatcher. No process, device
//! selection, file, permissions, transport, retry, or production entry point.
use super::*;
use alife_core::{DendriticBranch, MAX_DENDRITIC_BRANCHES};

const PAIR: usize = 2;
const BASE_REV: u64 = 0;
const EDIT_REV: u64 = 1;
const N2048_WIDTH: usize = 2048;
const MAX_HORIZON: usize = 8;

fn require(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::request(msg)) }
}
fn hash(raw: &[u8]) -> [u8; 32] {
    Sha256::digest(raw).into()
}

/// Opaque outside the in-crate reviewed test caller. Values are supplied by it;
/// none are produced here from assertions or from synthetic/ordinary game rows.
pub(super) struct ReviewedPair {
    pub(super) disposable_source_path: PathBuf,
    pub(super) source_sha256: String,
    pub(super) base_phenotype_hash: String,
    pub(super) adapter_digest: [u64; 4],
    pub(super) organism_id: DecimalU64,
    pub(super) at_tick: DecimalU64,
    pub(super) horizon: usize,
    pub(super) cut_id: String,
    pub(super) target_room: String,
    pub(super) foil_room: String,
    pub(super) capture_request_sha256: [u8; 32],
    pub(super) patch_request_sha256: [u8; 32],
    pub(super) branch: ReviewedBranchShape,
}

/// Generic shape of one existing slot, supplied by a reviewed test case.
/// No model- or fixture-specific constants are compiled into this helper.
#[derive(Clone, Copy)]
pub(super) struct ReviewedBranchShape {
    pub(super) baseline_count: usize,
    pub(super) ordinal: usize,
    pub(super) target: u32,
    pub(super) ordered_sources: [u32; 2],
}

impl ReviewedBranchShape {
    fn valid(self) -> bool {
        self.baseline_count <= MAX_DENDRITIC_BRANCHES
            && self.ordinal < self.baseline_count
            && (self.target as usize) < N2048_WIDTH
            && self.ordered_sources[0] != self.ordered_sources[1]
            && self.ordered_sources.iter().all(|s| (*s as usize) < N2048_WIDTH)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage { Cut, A, Repeat, Before, Review, Patch, After, B, Done, Dead }

impl Stage {
    fn op(self) -> Option<&'static str> {
        match self {
            Self::Cut => Some("capture_cut"),
            Self::A | Self::Repeat | Self::B => Some("evaluate"),
            Self::Before | Self::After => Some("export_recipe"),
            Self::Patch => Some("patch_weights"),
            _ => None,
        }
    }
    fn next(self) -> Self {
        match self {
            Self::Cut => Self::A, Self::A => Self::Repeat, Self::Repeat => Self::Before,
            Self::Before => Self::Review, Self::Patch => Self::After,
            Self::After => Self::B, Self::B => Self::Done, _ => Self::Dead,
        }
    }
}

pub(super) struct PairGame<'a> {
    wb: &'a mut HotWeightWorkbench,
    case: &'a ReviewedPair,
    stage: Stage,
    ids: BTreeSet<String>,
    a: Option<serde_json::Value>,
    attest: Option<[[u8; 32]; 4]>,
    observed: Vec<[u8; 32]>,
    before: Option<HotWeightRecipeV1>,
    planned: Option<DendriticBranchSet>,
}

/// A trusted test caller constructs this only after independently validating real
/// phase/readback, physical payment/control, actor/value/Adam/learning, the exact
/// four native stage receipts, and one approved patch. Struct shape is NOT
/// authenticity or user authority. No untrusted protocol operation accepts it.
pub(super) struct ReviewedBeforePatch {
    pub(super) same_pair_reply_sha256: [[u8; 32]; 4],
    pub(super) exact_patch_request_sha256: [u8; 32],
}

impl<'a> PairGame<'a> {
    pub(super) fn begin(wb: &'a mut HotWeightWorkbench, case: &'a ReviewedPair) -> Result<Self> {
        let s = wb.session()?;
        let ids = [&case.cut_id, &case.target_room, &case.foil_room];
        require(ids.iter().all(|x| !x.is_empty() && x.len() <= 128)
            && case.target_room != case.foil_room
            && (1..=MAX_HORIZON).contains(&case.horizon)
            && case.at_tick.0.checked_add(case.horizon as u64).is_some()
            && case.branch.valid()
            && case.capture_request_sha256 != [0; 32] && case.patch_request_sha256 != [0; 32],
            "unreviewed pair identity")?;
        require(wb.config.use_software_vulkan_test_adapter && s.backend.is_some()
            && s.admitted_slots == PAIR && s.max_cache_bytes == 0
            && s.revision == BASE_REV && s.cuts.is_empty() && s.pinned.is_none()
            && s.source_path == case.disposable_source_path && s.source_path.is_absolute()
            && s.source_path.file_name().and_then(|s| s.to_str()) == Some("source.alife-checkpoint")
            && s.source_sha256 == case.source_sha256
            && s.adapter_digest == case.adapter_digest
            && hex_words(s.base.phenotype.phenotype_hash().0) == case.base_phenotype_hash
            && s.base_room.actor.raw() == case.organism_id.0
            && s.base_room.world.tick().raw() == case.at_tick.0,
            "not the exact reviewed unused two-resident game context")?;
        Ok(Self { wb, case, stage: Stage::Cut, ids: BTreeSet::new(), a: None, attest: None,
                  observed: Vec::new(), before: None, planned: None })
    }

    pub(super) fn accept_independent_review(&mut self, review: ReviewedBeforePatch) -> Result<()> {
        let stage = std::mem::replace(&mut self.stage, Stage::Dead);
        require(stage == Stage::Review && !self.ids.is_empty() && self.attest.is_none()
            && self.observed.as_slice() == review.same_pair_reply_sha256.as_slice()
            && review.exact_patch_request_sha256 == self.case.patch_request_sha256,
            "no matching independent before-patch review")?;
        self.attest = Some(review.same_pair_reply_sha256);
        self.stage = Stage::Patch;
        Ok(())
    }

    /// One original ordinary NDJSON line in, one original stock success line
    /// out. Only a trusted, separately scoped in-crate caller may supply it.
    /// Refusal or ambiguous stock outcome is terminal; never retry a mutation.
    pub(super) fn step(&mut self, line: &[u8]) -> Result<Vec<u8>> {
        let stage = std::mem::replace(&mut self.stage, Stage::Dead);
        require(stage.op().is_some() && line.len() <= MAX_LINE_BYTES + 1
            && line.last() == Some(&b'\n') && !line[..line.len() - 1].contains(&b'\n'),
            "no next reviewed bounded game line")?;
        let q: Request<'_> = serde_json::from_slice(line).map_err(Error::request)?;
        require(q.schema == 1 && !q.id.is_empty() && q.id.len() <= MAX_ID
            && stage.op() == Some(q.op) && self.ids.insert(q.id.clone()),
            "wrong or repeated game operation")?;
        let revision = if matches!(stage, Stage::After | Stage::B) { EDIT_REV } else { BASE_REV };
        require(self.wb.session()?.revision == revision, "unexpected live game revision")?;
        match stage {
            Stage::Cut => {
                let a: CaptureCutArgs = parse(q.args)?;
                require(hash(line) == self.case.capture_request_sha256
                    && a.cut_id == self.case.cut_id && a.suite.len() == PAIR
                    && a.suite[0].room_id == self.case.target_room
                    && a.suite[1].room_id == self.case.foil_room
                    && a.suite.iter().all(|r| matches!(&r.setup,
                        ScenarioSetup::CustomWorld { require_teacher_free: true, .. }))
                    && a.pre_step_ticks == Some(0)
                    && matches!(a.pre_step_plasticity, Some(WorkbenchPlasticity::Frozen))
                    && a.controlled_gpu_time_ns == Some(DecimalU64(0)),
                    "not the exact reviewed target/foil t0 cut")?;
            }
            Stage::A | Stage::Repeat | Stage::B => {
                let a: EvaluateArgs = parse(q.args)?;
                let ids = a.room_ids.as_deref().unwrap_or(&[]);
                require(a.cut_id == self.case.cut_id && ids.len() == PAIR
                    && ids[0] == self.case.target_room && ids[1] == self.case.foil_room
                    && matches!(a.plasticity_mode, WorkbenchPlasticity::Frozen)
                    && a.max_world_ticks == self.case.horizon && a.max_decisions == self.case.horizon
                    && a.capture_activations && a.include_decision_traces
                    && a.controlled_gpu_time_ns == Some(DecimalU64(0)),
                    "wrong unmodified Frozen pair replay")?;
            }
            Stage::Before | Stage::After => {
                let a: RecipeArgs = parse(q.args)?;
                require(a.output_path.is_none()
                    && parse::<serde_json::Value>(q.args)? == serde_json::json!({"output_path": null}),
                    "only explicit null no-path recipe report allowed")?;
            }
            Stage::Patch => {
                require(self.attest.is_some() && hash(line) == self.case.patch_request_sha256,
                    "this exact recipe has no independent game review")?;
                let a: PatchWeightsArgs = parse(q.args)?;
                let g = a.guardrails.unwrap_or_default();
                require(a.expected_revision == DecimalU64(BASE_REV)
                    && matches!(a.scope, WeightEditScope::ActionCandidateOnly) && a.edits.is_empty()
                    && g.max_edited_synapses == Some(0) && g.max_edited_fraction == Some(0.0)
                    && g.max_relative_l2_delta == Some(0.0) && g.max_abs_weight.is_none(),
                    "only empty genetic edits under exact caps are allowed")?;
                let base = self.before.as_ref().ok_or_else(|| Error::request("no native base recipe"))?;
                let next = a.v11_dendritic_branches.ok_or_else(|| Error::request("no reviewed branch table"))?;
                check_branch(&base.v11_dendritic_branches, &next, self.case.branch)?;
                self.planned = Some(next);
            }
            _ => return Err(Error::request("terminal game test stage")),
        }

        let mut response = Vec::new();
        require(!dispatch(self.wb, &mut response, &q)?, "unexpected daemon terminal acknowledgement")?;
        let r: serde_json::Value = serde_json::from_slice(&response).map_err(Error::request)?;
        let data = r.get("result").ok_or_else(|| Error::request("no native success result"))?;
        require(r["schema"] == 1 && r["ok"] == true && r["id"] == q.id.as_str(), "wrong native reply identity")?;
        self.verify_result(stage, data)?;
        if matches!(stage, Stage::Cut | Stage::A | Stage::Repeat | Stage::Before) {
            self.observed.push(hash(&response));
        }
        self.stage = stage.next();
        Ok(response)
    }

    fn verify_result(&mut self, stage: Stage, data: &serde_json::Value) -> Result<()> {
        let cut = &self.case.cut_id;
        let tick = self.case.at_tick.0.to_string();
        match stage {
            Stage::Cut => {
                let map = data["room_ticks"].as_object().ok_or_else(|| Error::request("no native room ticks"))?;
                require(data["cut_id"] == cut.as_str() && data["captured_at_revision"] == "0"
                    && data["room_count"] == PAIR && data["pin_eligible"] == true && map.len() == PAIR
                    && map.get(&self.case.target_room).and_then(|v| v.as_str()) == Some(tick.as_str())
                    && map.get(&self.case.foil_room).and_then(|v| v.as_str()) == Some(tick.as_str()),
                    "native two-slot cut not pinned exactly at revision zero")?;
            }
            Stage::A | Stage::Repeat | Stage::B => {
                let rev = if stage == Stage::B { "1" } else { "0" };
                let cases = [self.case.target_room.as_str(), self.case.foil_room.as_str()];
                let public = replay_projection(data, cut, &cases, self.case.at_tick.0,
                                               self.case.horizon, rev)?;
                if stage == Stage::A { self.a = Some(public); }
                else if stage == Stage::Repeat {
                    require(self.a.as_ref() == Some(&public), "native A/A public trace differs")?;
                }
                // Even B is selection only here; no paid physical inference.
            }
            Stage::Before | Stage::After => {
                require(data.get("written_path").is_some_and(|v| v.is_null()), "non-null recipe output path")?;
                let q: HotWeightRecipeV1 = serde_json::from_value(data["recipe"].clone()).map_err(Error::request)?;
                require(q.schema == 1 && q.source_sha256 == self.case.source_sha256
                    && q.base_phenotype_hash == self.case.base_phenotype_hash
                    && q.target_phenotype_hash == q.base_phenotype_hash && q.edits.is_empty(),
                    "incorrect recipe source/genetic identity")?;
                if stage == Stage::Before {
                    require(q.revision == DecimalU64(BASE_REV)
                        && q.v11_dendritic_branches.branches().len() == self.case.branch.baseline_count,
                        "wrong native r0 branches")?;
                    self.before = Some(q);
                } else {
                    let old = self.before.as_ref().ok_or_else(|| Error::request("no r0 recipe"))?;
                    let planned = self.planned.as_ref().ok_or_else(|| Error::request("no r1 proposal"))?;
                    require(q.revision == DecimalU64(EDIT_REV) && q.policy_version == old.policy_version
                        && matches!(q.scope, WeightEditScope::ActionCandidateOnly)
                        && q.guardrails.max_edited_synapses == Some(0)
                        && q.guardrails.max_edited_fraction == Some(0.0)
                        && q.guardrails.max_relative_l2_delta == Some(0.0)
                        && q.guardrails.max_abs_weight.is_none()
                        && same_set(planned, &q.v11_dendritic_branches), "r1 recipe differs from exact branch-only proposal")?;
                }
            }
            Stage::Patch => require(data["revision"] == "1" && data["changed_weights"] == 0
                && data["branch_count"] == self.case.branch.baseline_count
                && data["phenotype_hash"] == self.case.base_phenotype_hash.as_str()
                && self.wb.session()?.revision == EDIT_REV, "no unique native branch-only CAS success")?,
            _ => return Err(Error::request("terminal result")),
        }
        Ok(())
    }
}

fn same_branch(a: &DendriticBranch, b: &DendriticBranch) -> bool {
    a.target == b.target && a.threshold.to_bits() == b.threshold.to_bits()
        && a.output_gain.to_bits() == b.output_gain.to_bits()
        && a.inputs.len() == b.inputs.len()
        && a.inputs.iter().zip(&b.inputs).all(|(x, y)|
            x.source == y.source && x.weight.to_bits() == y.weight.to_bits())
}

fn same_set(a: &DendriticBranchSet, b: &DendriticBranchSet) -> bool {
    a.branches().len() == b.branches().len()
        && a.branches().iter().zip(b.branches()).all(|(a, b)| same_branch(a, b))
}

fn check_branch(stock: &DendriticBranchSet, candidate: &DendriticBranchSet,
                shape: ReviewedBranchShape) -> Result<()> {
    let a = stock.branches();
    let b = candidate.branches();
    require(shape.valid() && a.len() == shape.baseline_count && b.len() == shape.baseline_count
        && a.iter().zip(b).enumerate()
        .all(|(index, (old, new))| same_branch(old, new) == (index != shape.ordinal)),
        "only one exact branch slot may differ")?;
    let (a, b) = (&a[shape.ordinal], &b[shape.ordinal]);
    require(a.target == shape.target && b.target == a.target
        && a.output_gain < 0.0 && b.output_gain.to_bits() == a.output_gain.to_bits()
        && a.inputs.len() == 2 && b.inputs.len() == 2
        && a.inputs[0].source == shape.ordered_sources[0] && a.inputs[1].source == shape.ordered_sources[1]
        && b.inputs[0].source == a.inputs[0].source && b.inputs[1].source == a.inputs[1].source,
        "changed non-allowlisted target, input order, or gain")?;
    require(a.threshold > 0.0 && b.threshold > 0.0
        && [a, b].iter().all(|x| x.inputs[0].weight > 0.0
            && (x.inputs[0].weight.to_bits() ^ (1 << 31)) == x.inputs[1].weight.to_bits()),
        "only tied signed inputs with positive threshold")?;
    let x = [f64::from(a.inputs[0].weight), f64::from(a.inputs[1].weight), f64::from(a.threshold)];
    let y = [f64::from(b.inputs[0].weight), f64::from(b.inputs[1].weight), f64::from(b.threshold)];
    require(x.iter().zip(y).map(|(&x, y)| (x - y).powi(2)).sum::<f64>()
        <= 0.25 * x.iter().map(|x| x.powi(2)).sum::<f64>(), "local relative norm exceeds one half")
}

fn check_public_masks(logits: &[serde_json::Value], representative: u64, mask: u64,
                      motor_masks: &[serde_json::Value]) -> Result<()> {
    let n = logits.len();
    require(n > 0 && n <= 32 && representative < n as u64 && (mask >> n) == 0
        && (mask & (1 << representative)) != 0 && logits[representative as usize].is_number()
        && motor_masks.len() == 6
        && motor_masks.iter().all(|x| x.as_u64().is_some_and(|v| (v >> n) == 0)),
        "impossible actual candidate selection or mask")
}

fn replay_projection(raw: &serde_json::Value, cut: &str, rooms: &[&str; 2], tick: u64,
                     horizon: usize, rev: &str) -> Result<serde_json::Value> {
    let fail = || Error::request("no two pinned native room reports");
    let mut copy = raw.get("rooms").and_then(|v| v.as_array()).ok_or_else(fail)?.clone();
    require(raw["cut_id"] == cut && raw["revision"] == rev && raw["plasticity_mode"] == "frozen"
        && raw["pinned_same_slot"] == true && raw["admitted_wave_slots"] == PAIR
        && raw["total_rooms"] == PAIR && copy.len() == PAIR
        && (1..=MAX_HORIZON).contains(&horizon), "not actual two-slot native Frozen replay")?;
    let end = tick.checked_add(horizon as u64).ok_or_else(|| Error::request("tick overflow"))?.to_string();
    for (room, expected) in copy.iter_mut().zip(rooms) {
        require(room["room_id"] == *expected && room["alive_at_end"] == true
            && room["decisions_executed"] == horizon && room["world_ticks_executed"] == horizon
            && room["final_world_tick"] == end, "native room horizon or identity differs")?;
        let decisions = room["decision_traces"].as_array_mut().ok_or_else(fail)?;
        require(decisions.len() == horizon, "cut omitted decision rows")?;
        for (i, row) in decisions.iter_mut().enumerate() {
            require(row["decision_index"] == i && row["world_tick"] == (tick + i as u64).to_string(),
                "wrong decision clock")?;
            let representative = row["representative_index"].as_u64().ok_or_else(fail)?;
            let mask = row["representative_mask"].as_u64().ok_or_else(fail)?;
            let indices = row["motor_indices"].as_array().ok_or_else(fail)?;
            require(indices.len() == 6
                && indices.iter().all(|x| x.as_u64().is_some_and(|v| v <= u64::from(u16::MAX))),
                "invalid typed native motor indices")?;
            check_public_masks(row["logits"].as_array().ok_or_else(fail)?, representative, mask,
                               row["motor_masks"].as_array().ok_or_else(fail)?)?;
            for (j, x) in row["logits"].as_array_mut().ok_or_else(fail)?.iter_mut().enumerate() {
                if !x.is_null() {
                    require(mask & (1 << j) != 0, "logit not in public representative mask")?;
                    native_f32_bits(x)?;
                }
            }
        }
        let activations = room["activations"].as_array_mut().ok_or_else(fail)?;
        require(activations.len() == horizon, "cut omitted N2048 traces")?;
        for (i, row) in activations.iter_mut().enumerate() {
            require(row["decision_index"] == i && row["world_tick"] == (tick + i as u64).to_string()
                && row["active_activation_side"].as_u64().is_some_and(|x| x < 2)
                && row["active_weight_bank"].as_u64().is_some_and(|x| x < 2)
                && row["active_weight_generation"].as_str().is_some_and(decimal_u64)
                && row["transport_dispatch_generation"].as_str().is_some_and(decimal_u64),
                "wrong active side/bank/generation or decision clock")?;
            row.as_object_mut().ok_or_else(fail)?.remove("transport_dispatch_generation");
            let words = row["activations"].as_array_mut().ok_or_else(fail)?;
            require(words.len() == N2048_WIDTH, "not actual N2048 activation width")?;
            for x in words { native_f32_bits(x)?; }
        }
    }
    Ok(serde_json::Value::Array(copy))
}

fn decimal_u64(x: &str) -> bool {
    x.parse::<u64>().is_ok_and(|n| n.to_string() == x)
}

fn native_f32_bits(v: &mut serde_json::Value) -> Result<()> {
    let f = v.as_f64().ok_or_else(|| Error::request("not public native f32"))? as f32;
    require(f.is_finite(), "not finite public native f32")?;
    *v = serde_json::Value::from(f.to_bits());
    Ok(())
}

#[test]
fn ordered_game_pilot_cannot_skip_review_or_repeat_patch() {
    assert_eq!(Stage::Cut.next().next().next().next(), Stage::Review);
    assert_eq!(Stage::Review.op(), None);
    assert_eq!(Stage::Patch.next().next().next(), Stage::Done);
    assert_eq!(Stage::Done.op(), None);
    assert_eq!(Stage::Dead.op(), None);
}

#[test]
fn game_pilot_does_not_collapse_signed_zero_or_allow_three_phases_to_float() {
    let mut v = serde_json::json!(-0.0_f64);
    native_f32_bits(&mut v).unwrap();
    assert_eq!(v.as_u64(), Some(1_u64 << 31));
    assert!(!decimal_u64("00") && !decimal_u64("+0") && decimal_u64("0"));
    assert!(replay_projection(&serde_json::json!({}), "x", &["y", "z"], 17, 1, "0").is_err());
}

// Asset-free shape fixtures only. Values below are not stock/candidate weights.
const TOY: ReviewedBranchShape = ReviewedBranchShape {
    baseline_count: 4, ordinal: 1, target: 12, ordered_sources: [3, 5],
};

fn synthetic_table(gain: f32, distinct_threshold: bool, unrelated: bool) -> DendriticBranchSet {
    use alife_core::DendriticInputRef;
    let input = |source, weight| DendriticInputRef::new(source, weight).unwrap();
    let rows = (0..TOY.baseline_count).map(|i| {
        if i == TOY.ordinal {
            return DendriticBranch::new(TOY.target, if distinct_threshold { 0.625 } else { 0.75 },
                                         gain, vec![input(3, 1.0), input(5, -1.0)]).unwrap();
        }
        let target = if i < TOY.ordinal { i as u32 } else { 20+i as u32 };
        let g = if unrelated && i == 0 { -0.0 } else { 0.0 };
        DendriticBranch::new(target, 0.25, g, vec![input(3, 0.25)]).unwrap()
    }).collect();
    DendriticBranchSet::new(rows).unwrap()
}

#[test]
fn game_pilot_branch_allows_one_signed_local_change_but_rejects_negative_zero() {
    let old = synthetic_table(-0.5, false, false);
    let new = synthetic_table(-0.5, true, false);
    assert!(check_branch(&old, &new, TOY).is_ok());
    assert!(check_branch(&old, &old, TOY).is_err());
    assert!(check_branch(&old, &synthetic_table(-0.5, true, true), TOY).is_err());
    assert!(check_branch(&synthetic_table(-0.0, false, false),
                         &synthetic_table(-0.0, true, false), TOY).is_err());
    assert!(check_branch(&old, &synthetic_table(-0.75, true, false), TOY).is_err());
    assert!(check_branch(&old,&new, ReviewedBranchShape { ordered_sources:[5,3], ..TOY }).is_err());
    assert!(check_branch(&old,&new, ReviewedBranchShape { ordinal:4, ..TOY }).is_err());
    assert!(check_branch(&old,&new, ReviewedBranchShape { baseline_count:3, ..TOY }).is_err());
}

#[test]
fn game_pilot_requires_actual_bounded_candidate_projection() {
    let logs = [serde_json::json!(0.25), serde_json::Value::Null];
    let mm = serde_json::json!([1,0,2,1,0,0]);
    let mm = mm.as_array().unwrap();
    assert!(check_public_masks(&logs, 0, 1, mm).is_ok());
    assert!(check_public_masks(&logs, 0, 0, mm).is_err());
    assert!(check_public_masks(&logs, 0, 5, mm).is_err());
    assert!(check_public_masks(&logs, 1, 2, mm).is_err());
    assert!(check_public_masks(&logs, 2, 1, mm).is_err());
    let mut bad = mm.to_vec();
    bad[3] = serde_json::json!(4);
    assert!(check_public_masks(&logs, 0, 1, &bad).is_err());
}
