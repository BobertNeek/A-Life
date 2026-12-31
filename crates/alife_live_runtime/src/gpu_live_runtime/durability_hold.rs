use alife_core::SleepPhase;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BrainAtpWorldTickMode {
    Charge { recover: bool },
    DurabilityHold,
}

pub fn brain_atp_world_tick_mode(
    phase_before: SleepPhase,
    schedule_sleep: bool,
    completed_waiting_for_durable_permit: bool,
) -> BrainAtpWorldTickMode {
    if completed_waiting_for_durable_permit {
        BrainAtpWorldTickMode::DurabilityHold
    } else {
        BrainAtpWorldTickMode::Charge { recover: phase_before != SleepPhase::Awake || !schedule_sleep }
    }
}

pub fn sleep_recovery_body_event_due(phase_before: SleepPhase, completed_waiting_for_durable_permit: bool) -> bool {
    phase_before != SleepPhase::Awake && !completed_waiting_for_durable_permit
}

pub fn motor_eligible(phase: SleepPhase) -> bool {
    phase == SleepPhase::Awake
}

/// The scheduler suppresses dispatch across either edge of sleep. Body-only
/// contact may run in those intervals, independently of physical recovery.
pub fn sleeping_body_contact_due(before: SleepPhase, after: SleepPhase) -> bool {
    before != SleepPhase::Awake || after != SleepPhase::Awake
}
