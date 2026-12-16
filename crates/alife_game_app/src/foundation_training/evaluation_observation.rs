//! Reporting only: a bounded waking trace cannot establish what happens after sleep.
use alife_core::{OrganismId, SleepPhase, Tick};
use alife_world::HeadlessWorld;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationEvaluationStopReason {
    TickBudgetExhausted,
    LessonBoundary,
    NeuralSleep,
    TerminalDeath,
    MissingWakingCapture,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationEvaluationOutcome {
    Completed,
    NotCompleted,
    SleepCensored,
    TerminalDeath,
    MissingWakingCapture,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationEvaluationObservation {
    pub organism_id: OrganismId,
    pub stop_reason: FoundationEvaluationStopReason,
    pub lesson_outcome: Option<FoundationEvaluationOutcome>,
    pub requested_ticks: usize,
    pub tick_calls: usize,
    pub captured_waking_steps: usize,
    pub last_tick_world_before: u64,
    pub final_world_tick: u64,
    pub neural_phase_before_last_tick: Option<SleepPhase>,
    pub final_neural_phase: Option<SleepPhase>,
    pub final_body_sleeping: Option<bool>,
    pub terminal_death_tick: Option<u64>,
}

impl FoundationEvaluationObservation {
    pub(super) fn new(requested_ticks: usize, organism_id: OrganismId) -> Self {
        Self {
            organism_id,
            stop_reason: FoundationEvaluationStopReason::TickBudgetExhausted,
            lesson_outcome: None,
            requested_ticks,
            tick_calls: 0,
            captured_waking_steps: 0,
            last_tick_world_before: 0,
            final_world_tick: 0,
            neural_phase_before_last_tick: None,
            final_neural_phase: None,
            final_body_sleeping: None,
            terminal_death_tick: None,
        }
    }

    pub(super) fn before_tick(&mut self, world: &HeadlessWorld) {
        self.tick_calls += 1;
        self.last_tick_world_before = world.tick().raw();
        self.neural_phase_before_last_tick = world.organism_registry().get(self.organism_id).map(|r| r.sleep_phase());
    }

    pub(super) fn finish(
        &mut self,
        world: &HeadlessWorld,
        retirement_death_tick: Option<u64>,
        captured_waking_steps: usize,
        lesson_completed: Option<bool>,
    ) {
        let rec = world.organism_registry().get(self.organism_id);
        self.captured_waking_steps = captured_waking_steps;
        self.final_world_tick = world.tick().raw();
        self.final_neural_phase = rec.map(|r| r.sleep_phase());
        self.final_body_sleeping = rec.map(|r| r.biochemistry().body.sleeping);
        self.terminal_death_tick =
            rec.and_then(|r| r.lifecycle().death_tick()).map(Tick::raw).or(retirement_death_tick);
        self.classify(lesson_completed);
    }

    pub(super) fn classify(&mut self, lesson_completed: Option<bool>) {
        use FoundationEvaluationOutcome as Out;
        use FoundationEvaluationStopReason as Stop;
        if self.terminal_death_tick.is_some() {
            self.stop_reason = Stop::TerminalDeath;
        } else if self.stop_reason == Stop::MissingWakingCapture
            && self.final_world_tick > self.last_tick_world_before
            && [self.neural_phase_before_last_tick, self.final_neural_phase]
                .into_iter()
                .flatten()
                .any(|p| p != SleepPhase::Awake)
        {
            self.stop_reason = Stop::NeuralSleep;
        }
        self.lesson_outcome = lesson_completed.map(|done| match self.stop_reason {
            Stop::TerminalDeath => Out::TerminalDeath,
            Stop::MissingWakingCapture => Out::MissingWakingCapture,
            _ if done => Out::Completed,
            Stop::NeuralSleep => Out::SleepCensored,
            Stop::TickBudgetExhausted | Stop::LessonBoundary => Out::NotCompleted,
        });
    }
}

pub(super) fn write_lesson_receipt(
    output: &std::path::Path,
    observation: &FoundationEvaluationObservation,
    mut document: serde_json::Value,
) -> super::Result<()> {
    let filename = if document["lesson_completed"] == false || observation.captured_waking_steps == 0 {
        "lesson-diagnostic.json"
    } else {
        "lesson-trace.json"
    };
    document["evaluation_observation"] = serde_json::to_value(observation)?;
    alife_storage::write(output.join(filename), serde_json::to_vec_pretty(&document)?)?;
    Ok(())
}
