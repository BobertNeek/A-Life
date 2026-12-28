//! Synthetic evidence only. Exercise the same summary writers used by both
//! trace modes and the ordinary continuation, without a GPU or a live world.
use super::{feeding::Attempt, *};
use alife_core::{
    ActionCandidate, ActionKind, ActionTarget, BodyEventDelta, CandidateActionFamily, CandidateFeatureVector,
    CandidateObservationRef, Confidence, DurationTicks, ExecutedChannelEvidenceV1, Intensity, NormalizedScalar,
    PhysicalActionOutcome, WorldEntityId,
};
use alife_world::{EatFailureReason, HeadlessMotorChannelReceipt};

fn body(x: f32) -> Body {
    Body {
        age_ticks: 0,
        hunger: 0.5,
        temperature_stress: 0.,
        energy: 0.5,
        health: 1.,
        sleeping: false,
        scheduled_sleep: false,
        position: Vec3f::new(x, 0., 0.),
        yaw: 0.,
    }
}

fn idle(hunger: f32) -> Choice {
    Choice { blocked: false, accepted: None, intake: Intake { sealed_hunger_before: hunger, ..Intake::default() } }
}

fn moving(m: f32) -> Choice {
    Choice {
        accepted: Some(Accepted { action: Id::STEP_FORWARD.raw(), command_target: None, distance_m: m }),
        ..idle(0.5)
    }
}

#[test]
fn accepted_motion_requires_own_success_but_allows_partial_collision() -> Result<()> {
    let command = ChannelCommand::new(
        MotorChannel::Locomotion,
        Id::STEP_FORWARD,
        None,
        Vec3f::ZERO,
        Intensity::new(1.)?,
        DurationTicks::new(1),
        0.,
        Confidence::new(1.)?,
        0,
    )?;
    let mut receipt = ChannelPhysicalOutcome::new(
        MotorChannel::Locomotion,
        PhysicalActionOutcome {
            contact: PhysicalContactKind::Collision,
            target_entity: Some(WorldEntityId(9)),
            displacement: Vec3f::new(0., 0., 0.125),
            collision_normal: None,
            energy_cost: NormalizedScalar::new(0.04)?,
        },
    )?;
    assert!(Accepted::read(Some(&command), Some(&receipt)).is_none());
    receipt = receipt.with_execution_evidence(ExecutedChannelEvidenceV1::new(
        Id::STEP_FORWARD,
        None,
        true,
        BodyEventDelta::zero(),
    )?)?;
    assert_eq!(Accepted::read(Some(&command), Some(&receipt)).unwrap().distance_m, 0.125);
    assert!(Accepted::read(None, Some(&receipt)).is_none());
    let wrong = ChannelCommand { primitive: Id::APPROACH, ..command.clone() };
    assert!(Accepted::read(Some(&wrong), Some(&receipt)).is_none());
    receipt.execution_evidence.as_mut().unwrap().succeeded = false;
    assert!(Accepted::read(Some(&command), Some(&receipt)).is_none());
    Ok(())
}

#[test]
fn pose_shifts_do_not_move_the_anchor_and_sleep_does_not_break_immediate_recurrence() {
    let mut period = Period::new(10, body(4.).position);
    period.record(body(4.), Some(body(6.)), Some(false), None);
    period.record(body(6.), Some(body(6.)), Some(false), Some(&moving(0.)));
    period.record(body(6.), Some(body(6.005)), Some(true), Some(&moving(0.005)));
    let asleep = Body { sleeping: true, scheduled_sleep: true, ..body(6.005) };
    period.record(asleep, Some(asleep), Some(true), None);
    period.record(asleep, Some(body(6.005)), Some(true), None);
    period.record(body(6.005), Some(body(6.005)), Some(false), Some(&Choice { blocked: true, ..idle(0.5) }));
    let data = json!(period);
    let motion = &data["movement"];
    assert_eq!(motion["world_shift_without_accepted_move_ticks"], 1);
    assert_eq!(motion["world_shift_without_accepted_move_m"], 2.);
    assert_eq!(motion["accepted_locomotion"], 2);
    assert_eq!(motion["displacements"], 1);
    assert_eq!(motion["displacements_ge_0_01_m"], 0);
    assert_eq!(motion["first_displacement"]["outcome_tick"], 13);
    let blocked = &motion["first_block_after_displacement"];
    assert_eq!(blocked["ticks_since_move"], 3);
    assert_eq!(blocked["sealed_since_move"], 1);
    assert_eq!(blocked["next_sealed_decision"], true);
    assert!(motion["at_128_after_first_displacement"].is_null());
    let tail = &data["last_128"];
    assert_eq!((tail["start_tick"].as_u64(), tail["end_tick"].as_u64()), (Some(11), Some(16)));
    assert_eq!(tail["coverage"]["world_ticks"], 5);
    assert_eq!(tail["coverage"]["physical_sleep_at_night_ticks"], 2);
    assert_eq!(tail["coverage"]["scheduled_sleep_ticks"], 2);
    assert_eq!(tail["coverage"]["night_spans"], 1);
}

#[test]
fn approach_and_forward_anchors_are_measured_independently() {
    let mut period = Period::new(0, Vec3f::ZERO);
    let mut approach = moving(1.);
    let movement = approach.accepted.as_mut().unwrap();
    movement.action = Id::APPROACH.raw();
    movement.command_target = Some(7);
    period.record(body(0.), Some(body(1.)), None, Some(&approach));
    period.record(body(1.), Some(body(2.)), None, Some(&moving(1.)));
    for _ in 0..127 {
        period.record(body(2.), Some(body(2.)), None, Some(&idle(0.5)));
    }
    assert!(json!(period)["movement"]["at_128_after_first_forward_step"].is_null());
    period.record(body(2.), Some(body(3.)), None, Some(&moving(1.)));
    let data = json!(period.movement);
    assert_eq!(data["first_displacement"]["command_target"], 7);
    assert_eq!(data["first_forward_step"]["from_initial_m"], 2.);
    assert_eq!(data["at_128_after_first_displacement"]["from_initial_m"], 2.);
    assert_eq!(data["at_128_after_first_forward_step"]["from_initial_m"], 3.);
}

#[test]
fn displacement_plus_128_counts_subsequent_seals_and_clips_the_tail() {
    let mut period = Period::new(40, body(10.).position);
    for i in 0..128 {
        let x = 10. + i as f32;
        period.record(body(x), Some(body(x + 1.)), Some(true), Some(&moving(1.)));
    }
    assert!(json!(period)["movement"]["at_128_after_first_displacement"].is_null());
    period.record(body(138.), Some(body(138.)), Some(true), None);
    period.record(body(138.), Some(body(139.)), Some(true), Some(&moving(1.)));
    let data = json!(period);
    let motion = &data["movement"];
    assert_eq!(motion["first_displacement"]["from_initial_m"], 1.);
    assert_eq!(motion["at_128_after_first_displacement"]["outcome_tick"], 170);
    assert_eq!(motion["at_128_after_first_displacement"]["from_initial_m"], 129.);
    assert_eq!(motion["next_128_after_first_displacement"]["max_consecutive_displacements"], 128);
    assert_eq!(data["last_128"]["start_tick"], 41);
    assert_eq!(data["last_128"]["coverage"]["night_spans"], 1);
    assert_eq!(data["last_128"]["coverage"]["world_ticks"], 129);
    assert_eq!(data["last_128"]["distance_m"], 128.);
    for _ in 0..130 {
        period.record(body(139.), Some(body(139.)), Some(false), Some(&Choice { blocked: true, ..idle(0.5) }));
    }
    // Trailing unsealed time is part of overall exposure but outside the tail.
    period.record(body(139.), Some(body(12.)), None, None);
    let data = json!(period);
    assert_eq!(data["movement"]["max_from_initial_m"], 129.);
    assert_eq!(data["movement"]["final_from_initial_m"], 2.);
    assert_eq!(data["movement"]["first_block_after_displacement"]["intervening_displacements"], 128);
    assert_eq!(data["movement"]["first_block_after_displacement"]["next_sealed_decision"], false);
    assert_eq!(data["movement"]["consecutive_blocked_forward"], 130);
    let tail = &data["last_128"];
    assert_eq!(tail["sealed"], 128);
    assert_eq!(tail["blocked_targetless_forward"], 128);
    assert_eq!(tail["consecutive_blocked_forward"], 128);
    assert_eq!(tail["max_consecutive_blocked_forward"], 128);
    assert_eq!(tail["distance_m"], 0.);
    assert_eq!(tail["coverage"]["night_ticks"], 0);
    assert_eq!(tail["end_tick"], 300);
    assert_eq!(data["end_tick"], 301);
}

fn eating(id: u64, phase: ActionPhase, bitter: bool, matched: bool) -> Result<Choice> {
    let entity = WorldEntityId(id);
    let target = ActionTarget::new(Some(entity), None);
    let command = ChannelCommand::new(
        MotorChannel::Manipulation,
        Id::EAT,
        Some(target),
        Vec3f::ZERO,
        Intensity::new(1.)?,
        DurationTicks::new(1),
        0.,
        Confidence::new(1.)?,
        0,
    )?;
    let candidate = ActionCandidate::new(
        0,
        Id::EAT,
        ActionKind::Interact,
        CandidateActionFamily::Ingest,
        CandidateObservationRef::ObjectSlot(0),
        target,
        CandidateFeatureVector::zero(),
        Confidence::new(1.)?,
        NormalizedScalar::new(0.1)?,
        DurationTicks::new(1),
        DurationTicks::new(1),
    )?;
    let consumed = phase == ActionPhase::Completed;
    let physical = PhysicalActionOutcome {
        contact: if consumed { PhysicalContactKind::Consumed } else { PhysicalContactKind::None },
        target_entity: Some(entity),
        displacement: Vec3f::ZERO,
        collision_normal: None,
        energy_cost: NormalizedScalar::new(0.04)?,
    };
    let receipt = HeadlessMotorChannelReceipt {
        adjustment: alife_world::MotorIntensityAdjustment::unscaled(command.intensity),
        command,
        phase,
        grip_transfers: Vec::new(),
        play_stimulation: 0.,
        investigation: 0.,
        observation: None,
        physical,
        eat_failure: (phase == ActionPhase::Attempt).then_some(EatFailureReason::FoodOutOfReach),
    };
    let other = if matched { entity } else { WorldEntityId(id + 1) };
    let damage = if bitter { 0.125 } else { 0. };
    let observed = ChannelPhysicalOutcome::new(
        MotorChannel::Manipulation,
        PhysicalActionOutcome { target_entity: Some(other), ..physical },
    )?
    .with_execution_evidence(ExecutedChannelEvidenceV1::new(
        Id::EAT,
        Some(other),
        consumed,
        BodyEventDelta { nutrition: if consumed { 0.25 } else { 0. }, damage, ..BodyEventDelta::zero() },
    )?)?;
    let food = Food {
        id,
        variety: None,
        stage: None,
        signed_taste: if bitter { -0.25 } else { 0.25 },
        hazard_pain: damage,
        carried_by: None,
    };
    let attempt = Attempt::read(&receipt, &[observed], &[candidate], &[food]);
    let before = if bitter { 0.5 } else { 0.75 };
    let relief = if consumed && !bitter { -0.25 } else { 0. };
    Ok(Choice {
        blocked: false,
        accepted: None,
        intake: Intake {
            offers: 1,
            first_offered_target: Some(id),
            attempt: Some(attempt),
            sealed_hunger_before: before,
            measured_hunger_before: Some(before),
            measured_hunger_after: Some(before + relief),
            joint_energy_delta: Some(if bitter { -0.125 } else { 0.125 }),
            joint_hunger_delta: Some(relief),
        },
    })
}

#[test]
fn offered_failed_prepared_and_unmatched_bites_cannot_supply_a_matched_dose() -> Result<()> {
    let mut period = Period::new(40, Vec3f::ZERO);
    let mut offer = idle(0.5);
    offer.intake.offers = 1;
    for choice in [
        offer,
        eating(1, ActionPhase::Attempt, false, true)?,
        eating(1, ActionPhase::Preparation, false, true)?,
        eating(1, ActionPhase::Completed, false, false)?,
    ] {
        period.record(body(0.), Some(body(0.)), None, Some(&choice));
    }
    let data = json!(period);
    let feed = &data["feeding"];
    assert_eq!(feed["first_offer_tick"], 41);
    assert_eq!(feed["first_attempt_tick"], 42);
    assert_eq!(feed["first_bite_tick"], 44);
    let events = &feed["events_by_outcome_tick"];
    assert!(events["41"]["attempt"].is_null());
    assert_eq!(events["42"]["attempt"]["failure"], "food_out_of_reach");
    assert_eq!(events["42"]["attempt"]["target_offered"], true);
    assert_eq!(events["44"]["attempt"]["consumed"], true);
    assert!(events["44"]["attempt"]["nutrition_input"].is_null());
    assert!(events["44"]["previous_bite"].is_null());
    assert_eq!(feed["all"]["attempts"], 3);
    assert_eq!(feed["all"]["bites"], 1);
    assert_eq!(feed["all"]["missing_matched_dose"], 1);
    assert_eq!(feed["all"]["positive_nutrition"], 0);
    assert_eq!(feed["after_first_displacement"]["bites"], 0);
    Ok(())
}

#[test]
fn joint_first_step_bitter_contact_and_later_re_eating_stay_distinct() -> Result<()> {
    let mut period = Period::new(200, Vec3f::ZERO);
    let mut simultaneous = eating(1, ActionPhase::Completed, false, true)?;
    simultaneous.accepted = moving(0.01).accepted;
    period.record(body(0.), Some(body(0.01)), None, Some(&simultaneous));
    period.record(body(0.01), Some(body(0.01)), None, Some(&eating(1, ActionPhase::Completed, true, true)?));
    period.record(body(0.01), Some(body(0.01)), None, Some(&idle(0.75)));
    period.record(body(0.01), Some(body(0.01)), None, None);
    period.record(body(0.01), Some(body(0.01)), None, Some(&eating(2, ActionPhase::Completed, false, true)?));
    period.record(body(0.01), Some(body(0.01)), None, None);
    let data = json!(period);
    assert_eq!(data["movement"]["displacements_ge_0_01_m"], 1);
    let feed = &data["feeding"];
    assert_eq!(feed["bites_on_first_displacement"], 1);
    assert_eq!(feed["first_negative_taste_tick"], 202);
    assert_eq!(feed["first_ingestion_damage_tick"], 202);
    assert_eq!(feed["first_bite_after_move_tick"], 202);
    assert_eq!(feed["next_bite_after_move_tick"], 205);
    assert_eq!(feed["first_all_three_after_move_tick"], 205);
    assert_eq!(feed["first_bite_after_hunger_rise_tick"], 205);
    assert_eq!(feed["last_bite"]["ticks_since_bite"], 1);
    let counts = &feed["after_first_displacement"];
    assert_eq!(counts["positive_nutrition"], 2);
    assert_eq!(counts["negative_taste"], 1);
    assert_eq!(counts["ingestion_damage"], 1);
    assert_eq!(counts["all_three"], 1);
    assert_eq!(counts["different_target_from_previous_bite"], 1);
    let second = &feed["events_by_outcome_tick"]["205"];
    assert_eq!(second["previous_bite"]["signed_taste"], -0.25);
    assert_eq!(second["previous_bite"]["damage_input"], 0.125);
    assert_eq!(second["previous_bite"]["first_hunger_rise_decision_tick"], 202);
    assert_eq!(second["previous_bite"]["ticks_since_bite"], 3);
    assert_eq!(second["sealed_hunger_before"], 0.75);
    assert_eq!(second["measured_hunger_after"], 0.5);
    Ok(())
}

#[test]
fn followup_keeps_known_bite_history_but_resets_origin_and_censors_terminal_pose() -> Result<()> {
    let mut life = Life::new(80, body(1.), false);
    life.body(80, body(1.), Some(body(2.)), None);
    life.observe_periods(body(1.), Some(body(2.)), None, Some(&moving(1.)), false);
    life.body(81, body(2.), Some(body(2.)), None);
    life.observe_periods(body(2.), Some(body(2.)), None, Some(&eating(1, ActionPhase::Completed, false, true)?), false);
    assert!(life.followup.is_none());
    life.body(82, body(2.), Some(body(2.)), None);
    life.observe_periods(body(2.), Some(body(2.)), None, Some(&eating(2, ActionPhase::Completed, false, true)?), true);
    life.body(83, body(2.), None, None);
    life.observe_periods(body(2.), None, None, Some(&moving(0.25)), true);
    let data = json!(life);
    assert_eq!(data["death_tick"], 84);
    assert!(data["right_censored_at_tick"].is_null());
    let followup = &data["followup"];
    assert_eq!(followup["start_tick"], 82);
    assert_eq!(followup["end_tick"], 84);
    assert_eq!(followup["feeding"]["events_by_outcome_tick"]["83"]["previous_bite"]["outcome_tick"], 82);
    assert_eq!(followup["feeding"]["first_bite_after_hunger_rise_tick"], 83);
    assert_eq!(followup["feeding"]["after_first_displacement"]["bites"], 0);
    assert_eq!(data["physical"]["feeding"]["after_first_displacement"]["bites"], 2);
    assert_eq!(followup["movement"]["last_alive_from_initial_m"], 0.);
    assert_eq!(data["physical"]["movement"]["last_alive_from_initial_m"], 1.);
    assert_eq!(followup["movement"]["distance_m"], 0.25);
    assert!(followup["movement"]["final_from_initial_m"].is_null());
    assert!(followup["movement"]["first_displacement"]["from_initial_m"].is_null());
    Ok(())
}

#[test]
fn missing_biology_cannot_imply_relief_or_a_hunger_rebound() -> Result<()> {
    let mut period = Period::new(0, Vec3f::ZERO);
    period.record(body(0.), Some(body(1.)), None, Some(&moving(1.)));
    let mut unknown = eating(1, ActionPhase::Completed, false, true)?;
    unknown.intake.measured_hunger_before = None;
    unknown.intake.measured_hunger_after = None;
    unknown.intake.joint_hunger_delta = None;
    unknown.intake.joint_energy_delta = None;
    period.record(body(1.), Some(body(1.)), None, Some(&unknown));
    period.record(body(1.), Some(body(1.)), None, Some(&idle(1.)));
    for id in [2, 3] {
        period.record(body(1.), Some(body(1.)), None, Some(&eating(id, ActionPhase::Completed, false, true)?));
    }
    let feed = json!(period.feeding);
    assert_eq!(feed["first_positive_nutrition_after_move_tick"], 2);
    assert_eq!(feed["first_all_three_after_move_tick"], 4);
    assert_eq!(feed["next_all_three_after_move_tick"], 5);
    assert_eq!(feed["first_bite_after_hunger_rise_tick"], 5);
    assert_eq!(feed["all"]["positive_nutrition"], 3);
    assert_eq!(feed["all"]["hunger_relief"], 2);
    assert_eq!(feed["all"]["energy_gain"], 2);
    assert!(feed["events_by_outcome_tick"]["4"]["previous_bite"]["measured_hunger_after"].is_null());
    Ok(())
}

#[test]
fn frequent_bites_keep_bounded_examples_and_no_false_hunger_rise() -> Result<()> {
    let mut period = Period::new(0, Vec3f::ZERO);
    let mut bite = eating(1, ActionPhase::Completed, true, true)?;
    for tick in 0..2400 {
        bite.accepted = if tick == 100 { moving(1.).accepted } else { None };
        let x = if tick <= 100 { 0. } else { 1. };
        let next = if tick < 100 { 0. } else { 1. };
        period.record(body(x), Some(body(next)), None, Some(&bite));
    }
    let data = json!(period);
    let feed = &data["feeding"];
    assert_eq!(feed["all"]["bites"], 2400);
    assert!(feed["first_bite_after_hunger_rise_tick"].is_null());
    let events = feed["events_by_outcome_tick"].as_object().unwrap();
    assert_eq!(events.len(), 5);
    for key in ["1", "101", "102", "103", "2400"] {
        assert!(events.contains_key(key), "missing retained bite at {key}");
    }
    assert_eq!(events["101"]["simultaneous_displacement"]["distance_m"], 1.);
    assert_eq!(events["102"]["earlier_displacement"]["outcome_tick"], 101);
    assert_eq!(data["last_128"]["sealed"], 128);
    assert_eq!(data["last_128"]["coverage"]["climate_ticks"], 0);
    Ok(())
}
