//! One physical scene relocation and passive, exact-target GPU capture evidence.
use super::food_outcome::{ownership, FoodOutcomeObservation as Obs, FoodOwnershipSnapshot as Snap};
use super::{FoundationFoodOutcome, FoundationScenarioSetup, Result};
use alife_core::{
    ExperiencePatch, MotorChannel as Chan, OrganismId, PerceptionFrame, PolicyBackend, Tick, Validate, Vec3f,
    WorldEntityId,
};
use alife_gpu_backend::{GpuTrainingBehaviorKind as BehKind, GpuTrainingRolloutReceipt as Rollout};
use alife_world::HeadlessWorld;
use serde_json::{json, Value};

fn chk(ok: bool, msg: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(msg.into())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodRelocationEvent {
    pub row: usize,
    pub decision_tick: u64,
    pub from_position: Vec3f,
    pub to_position: Vec3f,
    pub ownership_before: Snap,
    pub ownership_after: Snap,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodRelocationAssessment {
    pub rows: usize,
    pub pre_relocation_visible_rows: usize,
    pub post_relocation_visible_rows: usize,
    pub post_relocation_acquisitions: usize,
    pub post_relocation_nourished_meals: usize,
    pub completed: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FoundationFoodRelocationReceipt {
    pub schema: u16,
    pub organism: OrganismId,
    pub target: WorldEntityId,
    pub setup_tick: u64,
    pub initial_position: Vec3f,
    pub relocation_target: Vec3f,
    pub relocation: Option<FoundationFoodRelocationEvent>,
    pub captured_rows: usize,
    pub trained_rows: usize,
    pub acquisition_rows: Vec<usize>,
    pub nourished_meal_rows: Vec<usize>,
    pub trained_post_relocation_acquisitions: usize,
    pub trained_post_relocation_nourished_meals: usize,
    pub trained_pre_relocation_visible_rows: usize,
    pub trained_post_relocation_visible_rows: usize,
    pub food_outcome: FoundationFoodOutcome,
    pub lesson_completed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<FoundationFoodRelocationAssessment>,
    pub rows: Vec<Value>,
}

fn target_visible(w: &HeadlessWorld, f: &PerceptionFrame, tgt: WorldEntityId) -> bool {
    let Some(t) = w.entity(tgt) else { return false };
    f.grounded_object_slots().iter().any(|s| {
        w.tracked_objects().record(f.organism_id(), s.tracked_object_id).is_some_and(|r| {
            r.tracking_key == t.tracking_key
                && r.tracking_provenance == t.tracking_provenance
                && r.last_seen_tick == f.tick()
        })
    })
}

pub(crate) struct RelocatedFoodCollector {
    receipt: FoundationFoodRelocationReceipt,
}

#[derive(Clone, Copy)]
pub(crate) struct RelocatedFoodStepStart {
    tick: Tick,
    position: Vec3f,
    ownership: Snap,
    body: BodyState,
}

#[derive(Clone, Copy, serde::Serialize)]
struct BodyState {
    entity: WorldEntityId,
    position: Vec3f,
    velocity: Vec3f,
    body_yaw: f32,
    head_yaw: f32,
    gaze_yaw: f32,
}

impl BodyState {
    fn capture(w: &HeadlessWorld, org: OrganismId) -> Option<Self> {
        let entity = w.organism_registry().get(org)?.world_entity_id();
        let b = w.entity(entity)?;
        Some(Self {
            entity,
            position: b.position,
            velocity: b.grounded_physical.velocity,
            body_yaw: b.body_yaw,
            head_yaw: b.head_yaw,
            gaze_yaw: b.body_yaw + b.head_yaw,
        })
    }
}

impl RelocatedFoodCollector {
    pub(crate) fn new(w: &HeadlessWorld, sc: &FoundationScenarioSetup, seed: u64) -> Result<Self> {
        let (org, body) = *w.organism_entity_ids().first().ok_or("relocated-food learner missing")?;
        let o = w.entity(body).ok_or("learner body missing")?.position;
        let init = w.entity(sc.food).ok_or("food missing")?.position;
        let side = if seed & 1 == 0 { 1.0 } else { -1.0 };
        let reloc = Vec3f::new(o.x - side * (init.z - o.z), init.y, o.z + side * (init.x - o.x));
        chk(reloc != init, "relocated-food scene requires an actual sideways move")?;
        Ok(Self {
            receipt: FoundationFoodRelocationReceipt {
                schema: 1,
                organism: org,
                target: sc.food,
                setup_tick: sc.start_tick,
                initial_position: init,
                relocation_target: reloc,
                relocation: None,
                captured_rows: 0,
                trained_rows: 0,
                acquisition_rows: Vec::new(),
                nourished_meal_rows: Vec::new(),
                trained_post_relocation_acquisitions: 0,
                trained_post_relocation_nourished_meals: 0,
                trained_pre_relocation_visible_rows: 0,
                trained_post_relocation_visible_rows: 0,
                food_outcome: FoundationFoodOutcome::new(org, sc.food),
                lesson_completed: false,
                assessment: None,
                rows: Vec::new(),
            },
        })
    }

    pub(crate) fn before_step(&mut self, w: &mut HeadlessWorld) -> Result<RelocatedFoodStepStart> {
        let r = &mut self.receipt;
        let tgt = r.target;
        if r.relocation.is_none() && w.tick().raw().saturating_sub(r.setup_tick) >= 2 {
            let from = w.entity(tgt).ok_or("food missing")?.position;
            let own_b = ownership(w, tgt).ok_or("food missing")?;
            if from != r.relocation_target && super::relocate_unheld_foundation_food(w, tgt, r.relocation_target)? {
                let f = w.entity(tgt).ok_or("relocated food missing")?;
                let ok = f.position == r.relocation_target
                    && f.position != from
                    && f.grounded_physical.velocity == Vec3f::ZERO;
                chk(ok, "relocated-food world move was not realized")?;
                r.relocation = Some(FoundationFoodRelocationEvent {
                    row: r.rows.len(),
                    decision_tick: w.tick().raw(),
                    from_position: from,
                    to_position: f.position,
                    ownership_before: own_b,
                    ownership_after: ownership(w, tgt).ok_or("food missing")?,
                });
            }
        }
        Ok(RelocatedFoodStepStart {
            tick: w.tick(),
            position: w.entity(tgt).ok_or("food missing")?.position,
            ownership: ownership(w, tgt).ok_or("food missing")?,
            body: BodyState::capture(w, r.organism).ok_or("relocated-food learner body missing before capture")?,
        })
    }

    pub(crate) fn observe_step(
        &mut self,
        w: &HeadlessWorld,
        before: RelocatedFoodStepStart,
        s: &crate::FoundationTrainingStep,
        summaries: &[crate::LiveBrainTickSummary],
    ) -> Result<()> {
        let sum = summaries
            .iter()
            .find(|x| {
                x.organism_id == s.patch.header().organism_id
                    && x.world_tick_before == before.tick
                    && x.world_tick_after == s.patch.outcome().outcome_tick
                    && x.patch_sealed
                    && x.patch_sequence_id == Some(s.patch.header().sequence_id.raw())
            })
            .ok_or("relocated-food motor summary identity mismatch")?;
        self.observe_row(w, before, &s.frame, &s.behavior, &s.patch, sum.motor_execution.as_ref())
    }

    fn observe_row(
        &mut self,
        w: &HeadlessWorld,
        before: RelocatedFoodStepStart,
        f: &PerceptionFrame,
        beh: &Rollout,
        p: &ExperiencePatch,
        motor: Option<&crate::LiveMotorExecutionTrace>,
    ) -> Result<()> {
        p.validate_contract()?;
        if let Some(m) = motor {
            let ok = p.selected_bundle().is_some_and(|b| {
                b.channels == m.requested_channels
                    && p.outcome().joint.as_ref().is_some_and(|j| {
                        j.channel_outcomes.len() == m.channel_receipts.len()
                            && j.channel_outcomes
                                .iter()
                                .zip(&m.channel_receipts)
                                .all(|(o, r)| o.channel == r.command.channel && o.physical == r.physical)
                    })
            });
            chk(ok, "relocated-food motor receipt differs from sealed patch")?;
        }
        let r = &mut self.receipt;
        let obs = Obs {
            organism: r.organism,
            target: r.target,
            decision_tick: before.tick,
            outcome_tick: w.tick(),
            before: Some(before.ownership),
            after: ownership(w, r.target),
        };
        let id_ok = obs.matches_row(f, beh, p)
            && f.body().pose.translation == before.body.position
            && p.decision().policy_backend() == PolicyBackend::NeuralClosedLoopGpu
            && beh.behavior == BehKind::OnPolicy
            && beh.sampling.demonstrator.is_none();
        chk(id_ok, "relocated-food capture identity or on-policy evidence mismatch")?;
        beh.on_policy_log_probability()?;
        let rep = f
            .candidates()
            .get(beh.representative_index as usize)
            .ok_or("relocated-food representative is outside the captured candidates")?;
        let sel = &p.decision().selected_action;
        chk(
            rep.action_id == sel.action_id && rep.target.entity == sel.target_entity,
            "relocated-food selected action differs from sampled GPU candidate",
        )?;
        if let Some(cmd) = p.selected_bundle().and_then(|b| b.channels.iter().find(|c| c.channel == Chan::Manipulation))
        {
            let c = f
                .candidates()
                .get(beh.motor_indices[2] as usize)
                .ok_or("relocated-food manipulation is outside sampled GPU candidates")?;
            chk(
                c.action_id == cmd.primitive && c.target.entity == cmd.target.and_then(|t| t.entity),
                "relocated-food manipulation differs from sampled GPU candidate",
            )?;
        }
        let row = r.rows.len();
        chk(
            r.rows.last().is_none_or(|prev| prev["outcome_tick"].as_u64().is_some_and(|t| t <= before.tick.raw())),
            "relocated-food capture ticks overlap or regress",
        )?;
        let (acq_b, meal_b) = (r.food_outcome.ordinary_acquisition_events, r.food_outcome.nourished_meal_events);
        r.food_outcome.observe(obs, p);
        let (acq, meal) =
            (r.food_outcome.ordinary_acquisition_events > acq_b, r.food_outcome.nourished_meal_events > meal_b);
        if acq {
            r.acquisition_rows.push(row);
        }
        if meal {
            r.nourished_meal_rows.push(row);
        }
        let (ev, out) = (p.decision().neural_evidence()?, p.outcome());
        let mut trace = json!({
            "organism_id": r.organism, "sequence_id": p.header().sequence_id, "decision_tick": before.tick,
            "outcome_tick": w.tick(), "frame_digest": ev.frame_digest, "dispatch_generation": ev.dispatch_generation,
            "behavior": beh.behavior, "food_visible": target_visible(w, f, r.target),
            "body_before_decision": before.body, "body_after_outcome": BodyState::capture(w, r.organism),
            "selected_action": p.decision().selected_action, "selected_commands": p.selected_bundle().map(|b| &b.channels),
            "applied_motor_channels": motor.map(|m| m.channel_receipts.iter().map(|c| json!({
                "command": c.command, "phase": format!("{:?}", c.phase), "physical": c.physical, "observation": c.observation,
            })).collect::<Vec<_>>()),
            "physical": out.physical, "channel_outcomes": out.joint.as_ref().map(|j| &j.channel_outcomes),
            "physiology": out.measured_physiology.map(|t| json!({
                "before_energy": t.before.body.energy, "after_energy": t.after.body.energy,
                "before_hunger": t.before.homeostasis.drives.hunger, "after_hunger": t.after.homeostasis.drives.hunger,
                "before_health": t.before.body.health, "after_health": t.after.body.health,
                "before_injury": t.before.body.injury, "after_injury": t.after.body.injury,
                "before_pain": t.before.homeostasis.drives.pain, "after_pain": t.after.homeostasis.drives.pain,
            })),
        });
        obs.decorate_trace(&mut trace);
        trace["row"] = json!(row);
        trace["food_relocated"] = json!(r.relocation.is_some());
        trace["food_position_before_decision"] = json!(before.position);
        trace["food_position_after_outcome"] = json!(w.entity(r.target).map(|x| x.position));
        trace["ordinary_acquisition"] = json!(acq);
        trace["nourished_meal"] = json!(meal);
        r.rows.push(trace);
        Ok(())
    }

    fn outcome_window(&self, rows: usize) -> FoundationFoodRelocationAssessment {
        let r = &self.receipt;
        let (mut pre, mut post) = (0, 0);
        for t in r.rows.iter().take(rows) {
            if t["food_visible"] == true {
                if t["food_relocated"] == true {
                    post += 1;
                } else {
                    pre += 1;
                }
            }
        }
        let (mut acq, mut meal, mut done) = (0, 0, false);
        if let Some(ev) = &r.relocation {
            let in_w = |&&row: &&usize| row >= ev.row && row < rows;
            acq = r.acquisition_rows.iter().filter(in_w).count();
            meal = r
                .nourished_meal_rows
                .iter()
                .filter(in_w)
                .filter(|m| r.acquisition_rows.iter().any(|a| *a >= ev.row && *a <= **m))
                .count();
            done = meal > 0 && pre > 0 && post > 0;
        }
        FoundationFoodRelocationAssessment {
            rows,
            pre_relocation_visible_rows: pre,
            post_relocation_visible_rows: post,
            post_relocation_acquisitions: acq,
            post_relocation_nourished_meals: meal,
            completed: done,
        }
    }

    fn finalize(
        mut self,
        trained_rows: usize,
        w: Option<FoundationFoodRelocationAssessment>,
    ) -> FoundationFoodRelocationReceipt {
        let r = &mut self.receipt;
        r.captured_rows = r.rows.len();
        r.trained_rows = trained_rows;
        match w {
            Some(a) => {
                r.trained_pre_relocation_visible_rows = 0;
                r.trained_post_relocation_visible_rows = 0;
                r.trained_post_relocation_acquisitions = 0;
                r.trained_post_relocation_nourished_meals = 0;
                r.lesson_completed = false;
                r.assessment = Some(a);
            }
            None => {
                let tw = self.outcome_window(trained_rows);
                let r = &mut self.receipt;
                r.trained_pre_relocation_visible_rows = tw.pre_relocation_visible_rows;
                r.trained_post_relocation_visible_rows = tw.post_relocation_visible_rows;
                r.trained_post_relocation_acquisitions = tw.post_relocation_acquisitions;
                r.trained_post_relocation_nourished_meals = tw.post_relocation_nourished_meals;
                r.lesson_completed = tw.completed;
                r.assessment = None;
            }
        }
        for (i, t) in self.receipt.rows.iter_mut().enumerate() {
            t["loss_row"] = json!(i < trained_rows);
        }
        self.receipt
    }

    pub(crate) fn finish(self, trained_rows: usize) -> Result<FoundationFoodRelocationReceipt> {
        let n = self.receipt.rows.len();
        chk(trained_rows <= n && n - trained_rows <= 1, "relocated-food training window is inconsistent")?;
        Ok(self.finalize(trained_rows, None))
    }

    pub(crate) fn finish_assessment(self, rows: usize) -> Result<FoundationFoodRelocationReceipt> {
        chk(rows == self.receipt.rows.len(), "relocated-food assessment window differs from captured observations")?;
        let a = self.outcome_window(rows);
        Ok(self.finalize(0, Some(a)))
    }
}
