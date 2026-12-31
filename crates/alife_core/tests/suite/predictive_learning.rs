use crate::fx::conf;
use alife_core::predictive::GroundedSuccessorPredictor;
use alife_core::*;

fn transition(action: u32, seq: u64, condition: JointMotorCondition, target: Vec<f32>) -> PredictionTargetReceipt {
    PredictionTargetReceipt::for_successor(
        OrganismId(7),
        ExperienceSequenceId(seq),
        ActionId(action),
        Tick::new(seq),
        [17, 29, 41, 53],
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        condition,
        SemanticStateVector::new(target).unwrap(),
    )
    .unwrap()
}

fn mse(prediction: &[f32], target: &[f32]) -> f32 {
    prediction.iter().zip(target).map(|(p, t)| (p - t) * (p - t)).sum::<f32>() / prediction.len() as f32
}

fn r06_cmd(channel: MotorChannel, entity: u64, payload: u32) -> ChannelCommand {
    ChannelCommand {
        channel,
        primitive: ActionId(7),
        target: Some(ActionTarget::new(Some(WorldEntityId(entity)), None)),
        direction: Vec3f::ZERO,
        intensity: Intensity::new(0.8).unwrap(),
        duration_ticks: DurationTicks::new(2),
        stand_off_distance: 0.0,
        payload: BoundedMotorPayload::new(vec![payload]).unwrap(),
        confidence: conf(0.9),
        coordination_group: 0,
    }
}

#[test]
fn r06_full_category_storage_preserves_keys_and_reports_unmodelled_inputs() {
    let cond = |cmds: &[ChannelCommand]| {
        JointMotorCondition::new(cmds.iter().map(|c| MotorChannelFactor::from_command(c).unwrap()).collect()).unwrap()
    };
    let known = transition(7, 1, cond(&[r06_cmd(MotorChannel::Vocal, 100, 7)]), vec![0.1, 0.9]);
    let mut predictor = GroundedSuccessorPredictor::default();
    predictor.observe(&known).unwrap();
    let mut encoded = serde_json::to_value(&predictor).unwrap();
    let remaining = MAX_PREDICTOR_CATEGORIES - predictor.stored_category_count();
    let rows = encoded["rows"].as_array_mut().unwrap();
    for primitive in 1..=remaining {
        rows.push(serde_json::json!({"key":{"Category":{"channel":511,"category":{"Primitive":primitive}}},"weights":[0.0,0.0]}));
    }
    predictor = serde_json::from_value(encoded).unwrap();
    assert_eq!(predictor.stored_category_count(), MAX_PREDICTOR_CATEGORIES);
    let novel = transition(
        7,
        1,
        cond(&[r06_cmd(MotorChannel::Vocal, 200, 7), r06_cmd(MotorChannel::Locomotion, 300, 8)]),
        vec![0.9, 0.1],
    );
    let before_fc = predictor.predict(novel.source_state(), novel.motor_condition()).unwrap();
    assert!(before_fc.category_coverage.unmodelled_categories > 0);
    let before = serde_json::to_value(&predictor).unwrap();
    predictor.observe(&novel).unwrap();
    let after = serde_json::to_value(&predictor).unwrap();
    let keys = |v: &serde_json::Value| {
        v["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["key"].get("Category").is_some())
            .map(|r| r["key"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&before), keys(&after));
    assert_ne!(before["rows"][0]["weights"], after["rows"][0]["weights"]);
    assert!(after["rows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["key"]["Continuous"]["channel"] == serde_json::json!(0)));
    let fc = predictor.predict(novel.source_state(), novel.motor_condition()).unwrap();
    assert_eq!(
        (fc.category_coverage.unmodelled_categories, fc.category_coverage.stored_categorical_keys),
        (before_fc.category_coverage.unmodelled_categories, 4096)
    );
    let rt: GroundedSuccessorPredictor = serde_json::from_value(after).unwrap();
    assert_eq!((&rt, rt.predict(novel.source_state(), novel.motor_condition()).unwrap()), (&predictor, fc));
    let frozen = predictor.clone();
    let mut invalid = novel;
    invalid.target_state.values[0] = f32::NAN;
    assert!(predictor.observe(&invalid).is_err() && predictor == frozen);
}

#[test]
fn grounded_action_conditioned_prediction_rejects_constant_successor_collapse() {
    let motor = |action| {
        JointMotorCondition::new(vec![MotorChannelFactor {
            channel: MotorChannel::Locomotion,
            primitive: ActionId(action),
            intensity: 0.8,
            duration_ticks: 2,
            direction: Vec3f::new(1.0, 0.0, 0.0),
            stand_off_distance: 0.0,
            confidence: 0.9,
            target: None,
            payload: Vec::new(),
            coordination_group: 0,
        }])
        .unwrap()
    };
    let (move_left, move_right) =
        (transition(101, 1, motor(101), vec![0.1, 0.9]), transition(202, 2, motor(202), vec![0.9, 0.1]));
    let mut predictor = GroundedSuccessorPredictor::default();
    for _ in 0..12 {
        predictor.observe(&move_left).unwrap();
        predictor.observe(&move_right).unwrap();
    }
    let (left, right) = (
        predictor.predict(move_left.source_state(), move_left.motor_condition()).unwrap(),
        predictor.predict(move_right.source_state(), move_right.motor_condition()).unwrap(),
    );
    let const_loss = 0.16_f32;
    assert!(mse(&left.predicted_successor, &move_left.target_state().values) < const_loss * 0.25);
    assert!(mse(&right.predicted_successor, &move_right.target_state().values) < const_loss * 0.25);
    assert!(
        left.predicted_successor[0] < 0.3
            && right.predicted_successor[0] > 0.7
            && (left.predicted_successor[0] - right.predicted_successor[0]).abs() > 0.4
    );
    let update = predictor.observe(&move_left).unwrap();
    assert!(
        update.target_digest == move_left.target_digest()
            && update.error.iter().any(|e| *e != 0.0)
            && predictor.last_update() == Some(&update)
    );
}
