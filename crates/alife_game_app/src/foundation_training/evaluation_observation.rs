//! Reporting only: a bounded waking trace cannot establish what happens after sleep.
use alife_core::SleepPhase;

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
    /// The measured criterion was false within this observation window only.
    NotCompleted,
    /// No post-sleep waking decision was observed; inability to wake is unproven.
    SleepCensored,
    TerminalDeath,
    MissingWakingCapture,
}

/// Additional evidence beside the unchanged `lesson_completed` acceptance flag.
/// Historical receipts have no observation and must remain unknown.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FoundationEvaluationObservation {
    pub organism_id: alife_core::OrganismId,
    pub stop_reason: FoundationEvaluationStopReason,
    pub lesson_outcome: Option<FoundationEvaluationOutcome>,
    pub requested_ticks: usize,
    pub tick_calls: usize,
    pub captured_waking_steps: usize,
    pub last_tick_world_before: u64,
    pub final_world_tick: u64,
    pub neural_phase_before_last_tick: Option<SleepPhase>,
    pub final_neural_phase: Option<SleepPhase>,
    /// Ordinary Rest may set this while the neural scheduler is still Awake.
    pub final_body_sleeping: Option<bool>,
    pub terminal_death_tick: Option<u64>,
}

impl FoundationEvaluationObservation {
    pub(super) fn new(requested_ticks: usize, organism_id: alife_core::OrganismId) -> Self {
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

    pub(super) fn before_tick(&mut self, world: &alife_world::HeadlessWorld) {
        self.tick_calls += 1;
        self.last_tick_world_before = world.tick().raw();
        self.neural_phase_before_last_tick = world
            .organism_registry()
            .get(self.organism_id)
            .map(|record| record.sleep_phase());
    }

    pub(super) fn finish(
        &mut self,
        world: &alife_world::HeadlessWorld,
        retirement_death_tick: Option<u64>,
        captured_waking_steps: usize,
        lesson_completed: Option<bool>,
    ) {
        let record = world.organism_registry().get(self.organism_id);
        self.captured_waking_steps = captured_waking_steps;
        self.final_world_tick = world.tick().raw();
        self.final_neural_phase = record.map(|record| record.sleep_phase());
        self.final_body_sleeping = record.map(|record| record.biochemistry().body.sleeping);
        self.terminal_death_tick = record
            .and_then(|record| record.lifecycle().death_tick())
            .map(alife_core::Tick::raw)
            .or(retirement_death_tick);
        self.classify(lesson_completed);
    }

    pub(super) fn classify(&mut self, lesson_completed: Option<bool>) {
        use FoundationEvaluationOutcome as Outcome;
        use FoundationEvaluationStopReason as Stop;
        if self.terminal_death_tick.is_some() {
            self.stop_reason = Stop::TerminalDeath;
        } else if self.stop_reason == Stop::MissingWakingCapture
            && self.final_world_tick > self.last_tick_world_before
            && [self.neural_phase_before_last_tick, self.final_neural_phase]
                .into_iter()
                .flatten()
                .any(|phase| phase != SleepPhase::Awake)
        {
            // Also covers a Waking -> Awake tick, which is not dispatchable.
            // Body sleep alone, absent state, or no world progress is insufficient.
            self.stop_reason = Stop::NeuralSleep;
        }
        self.lesson_outcome = lesson_completed.map(|completed| match self.stop_reason {
            Stop::TerminalDeath => Outcome::TerminalDeath,
            Stop::MissingWakingCapture => Outcome::MissingWakingCapture,
            _ if completed => Outcome::Completed,
            Stop::NeuralSleep => Outcome::SleepCensored,
            Stop::TickBudgetExhausted | Stop::LessonBoundary => Outcome::NotCompleted,
        });
    }
}

pub(super) fn write_lesson_receipt(
    output: &std::path::Path,
    observation: &FoundationEvaluationObservation,
    mut document: serde_json::Value,
) -> super::Result<()> {
    let filename =
        if document["lesson_completed"] == false || observation.captured_waking_steps == 0 {
            "lesson-diagnostic.json"
        } else {
            "lesson-trace.json"
        };
    document["evaluation_observation"] = serde_json::to_value(observation)?;
    alife_storage::write(output.join(filename), serde_json::to_vec_pretty(&document)?)?;
    Ok(())
}
