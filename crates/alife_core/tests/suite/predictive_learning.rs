use alife_core::predictive::GroundedSuccessorPredictor;
use alife_core::{
    ActionId, ExperienceSequenceId, JointMotorCondition, MotorChannel, MotorChannelFactor, OrganismId,
    PredictionTargetReceipt, SemanticStateVector, Tick, Vec3f,
};

fn motor_condition(action: u32) -> JointMotorCondition {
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
}

fn transition(action: u32, sequence: u64, target_values: Vec<f32>) -> PredictionTargetReceipt {
    PredictionTargetReceipt::for_successor(
        OrganismId(7),
        ExperienceSequenceId(sequence),
        ActionId(action),
        Tick::new(sequence),
        [17, 29, 41, 53],
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        motor_condition(action),
        SemanticStateVector::new(target_values).unwrap(),
    )
    .unwrap()
}

fn mean_squared_error(prediction: &[f32], target: &[f32]) -> f32 {
    prediction
        .iter()
        .zip(target)
        .map(|(prediction, target)| {
            let error = prediction - target;
            error * error
        })
        .sum::<f32>()
        / prediction.len() as f32
}

fn r06_command(channel: MotorChannel, entity: u64, payload: u32) -> alife_core::ChannelCommand {
    alife_core::ChannelCommand {
        channel,
        primitive: ActionId(7),
        target: Some(alife_core::ActionTarget::new(Some(alife_core::WorldEntityId(entity)), None)),
        direction: Vec3f::ZERO,
        intensity: alife_core::Intensity::new(0.8).unwrap(),
        duration_ticks: alife_core::DurationTicks::new(2),
        stand_off_distance: 0.0,
        payload: alife_core::BoundedMotorPayload::new(vec![payload]).unwrap(),
        confidence: alife_core::Confidence::new(0.9).unwrap(),
        coordination_group: 0,
    }
}

fn r06_condition(commands: &[alife_core::ChannelCommand]) -> JointMotorCondition {
    JointMotorCondition::new(
        commands.iter().map(|command| MotorChannelFactor::from_command(command).unwrap()).collect(),
    )
    .unwrap()
}

fn r06_transition(condition: JointMotorCondition, target: Vec<f32>) -> PredictionTargetReceipt {
    PredictionTargetReceipt::for_successor(
        OrganismId(7),
        ExperienceSequenceId(1),
        ActionId(7),
        Tick::new(1),
        [17, 29, 41, 53],
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        condition,
        SemanticStateVector::new(target).unwrap(),
    )
    .unwrap()
}

#[test]
fn r06_full_category_storage_preserves_keys_and_reports_unmodelled_inputs() {
    let known = r06_transition(r06_condition(&[r06_command(MotorChannel::Vocal, 100, 7)]), vec![0.1, 0.9]);
    let mut predictor = GroundedSuccessorPredictor::default();
    predictor.observe(&known).unwrap();
    let mut encoded = serde_json::to_value(&predictor).unwrap();
    let remaining = alife_core::MAX_PREDICTOR_CATEGORIES - predictor.stored_category_count();
    // A valid, full saved coefficient table. These unused exact identities carry
    // zero coefficients; the test concerns bounded admission, not learned skill.
    let rows = encoded["rows"].as_array_mut().unwrap();
    for primitive in 1..=remaining {
        rows.push(serde_json::json!({
            "key": {"Category": {"channel": 511, "category": {"Primitive": primitive}}}, "weights": [0.0, 0.0]
        }));
    }
    predictor = serde_json::from_value(encoded).unwrap();
    assert_eq!(predictor.stored_category_count(), alife_core::MAX_PREDICTOR_CATEGORIES);
    let novel = r06_transition(
        r06_condition(&[r06_command(MotorChannel::Vocal, 200, 7), r06_command(MotorChannel::Locomotion, 300, 8)]),
        vec![0.9, 0.1],
    );
    let before_forecast = predictor.predict(novel.source_state(), novel.motor_condition()).unwrap();
    assert!(before_forecast.category_coverage.unmodelled_categories > 0);
    let before = serde_json::to_value(&predictor).unwrap();
    predictor.observe(&novel).unwrap();
    let after = serde_json::to_value(&predictor).unwrap();
    let keys = |value: &serde_json::Value| {
        value["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["key"].get("Category").is_some())
            .map(|row| row["key"].clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&before), keys(&after), "no eviction, remapping or hidden admission");
    assert_ne!(before["rows"][0]["weights"], after["rows"][0]["weights"], "known coefficients still learn");
    assert!(
        after["rows"].as_array().unwrap().iter().any(|row| row["key"]["Continuous"]["channel"] == serde_json::json!(0)),
        "new continuous channels remain learnable"
    );
    let forecast = predictor.predict(novel.source_state(), novel.motor_condition()).unwrap();
    assert_eq!(
        forecast.category_coverage.unmodelled_categories,
        before_forecast.category_coverage.unmodelled_categories
    );
    assert_eq!(forecast.category_coverage.stored_categorical_keys, 4096);
    let roundtrip: GroundedSuccessorPredictor = serde_json::from_value(after).unwrap();
    assert_eq!(roundtrip, predictor);
    assert_eq!(roundtrip.predict(novel.source_state(), novel.motor_condition()).unwrap(), forecast);
    let frozen = predictor.clone();
    let mut invalid = novel;
    invalid.target_state.values[0] = f32::NAN;
    assert!(predictor.observe(&invalid).is_err());
    assert_eq!(predictor, frozen, "failed update is atomic even at capacity");
}

#[test]
fn r06_predictor_decoder_rejects_invalid_sparse_rows() {
    let target = r06_transition(r06_condition(&[r06_command(MotorChannel::Vocal, 100, 7)]), vec![0.1, 0.9]);
    let mut predictor = GroundedSuccessorPredictor::default();
    predictor.observe(&target).unwrap();
    let original = serde_json::to_value(&predictor).unwrap();
    let mut duplicate = original.clone();
    let row = duplicate["rows"][0].clone();
    duplicate["rows"].as_array_mut().unwrap().push(row.clone());
    let mut oversized_weights = original.clone();
    oversized_weights["rows"][0]["weights"] = serde_json::json!(vec![0.0; 33]);
    let mut oversized_rows = original.clone();
    oversized_rows["rows"] = serde_json::json!(vec![row; 10_000]);
    let mut bad_channel = original.clone();
    let index =
        bad_channel["rows"].as_array().unwrap().iter().position(|row| row["key"].get("Continuous").is_some()).unwrap();
    bad_channel["rows"][index]["key"]["Continuous"]["channel"] = serde_json::json!(65535);
    let mut bad_component = original.clone();
    bad_component["rows"][index]["key"]["Continuous"]["component"] = serde_json::json!("Unrecognized");
    let mut bad_weight = original.clone();
    bad_weight["rows"][0]["weights"][0] = serde_json::Value::Null;
    let mut empty_rows = original.clone();
    empty_rows["rows"] = serde_json::json!([]);
    let mut no_bias = original.clone();
    no_bias["rows"].as_array_mut().unwrap().remove(0);
    let mut no_semantic = original.clone();
    no_semantic["rows"].as_array_mut().unwrap().remove(1);
    let mut no_update = original.clone();
    no_update["last_update"] = serde_json::Value::Null;
    let mut bad_prediction = original.clone();
    bad_prediction["last_update"]["prediction"]["predicted_successor"][0] = serde_json::json!(2.0);
    let mut bad_error = original.clone();
    bad_error["last_update"]["error"][0] = serde_json::json!(-2.0);
    let mut bad_mean = original.clone();
    bad_mean["last_update"]["mean_squared_error"] = serde_json::json!(2.0);
    for invalid in [
        duplicate,
        oversized_weights,
        oversized_rows,
        bad_channel,
        bad_component,
        bad_weight,
        empty_rows,
        no_bias,
        no_semantic,
        no_update,
        bad_prediction,
        bad_error,
        bad_mean,
    ] {
        assert!(serde_json::from_value::<GroundedSuccessorPredictor>(invalid).is_err());
    }
    assert_eq!(serde_json::from_value::<GroundedSuccessorPredictor>(original).unwrap(), predictor);
}

#[test]
fn grounded_action_conditioned_prediction_rejects_constant_successor_collapse() {
    let move_left = transition(101, 1, vec![0.1, 0.9]);
    let move_right = transition(202, 2, vec![0.9, 0.1]);
    let mut predictor = GroundedSuccessorPredictor::default();
    for _ in 0..12 {
        predictor.observe(&move_left).unwrap();
        predictor.observe(&move_right).unwrap();
    }
    let left_prediction = predictor.predict(move_left.source_state(), move_left.motor_condition()).unwrap();
    let right_prediction = predictor.predict(move_right.source_state(), move_right.motor_condition()).unwrap();
    let constant_loss = (0.4_f32 * 0.4 + 0.4 * 0.4) / 2.0;
    eprintln!(
        "twelve-exposure predictions: left={:?}, right={:?}, mse_left={}, mse_right={}",
        left_prediction.predicted_successor,
        right_prediction.predicted_successor,
        mean_squared_error(&left_prediction.predicted_successor, &move_left.target_state().values),
        mean_squared_error(&right_prediction.predicted_successor, &move_right.target_state().values),
    );
    assert!(
        mean_squared_error(&left_prediction.predicted_successor, &move_left.target_state().values)
            < constant_loss * 0.25
    );
    assert!(
        mean_squared_error(&right_prediction.predicted_successor, &move_right.target_state().values)
            < constant_loss * 0.25
    );
    assert!(left_prediction.predicted_successor[0] < 0.3);
    assert!(right_prediction.predicted_successor[0] > 0.7);
    assert!((left_prediction.predicted_successor[0] - right_prediction.predicted_successor[0]).abs() > 0.4);
    let update = predictor.observe(&move_left).unwrap();
    assert_eq!(update.target_digest, move_left.target_digest());
    assert!(update.error.iter().any(|error| *error != 0.0));
    assert_eq!(predictor.last_update(), Some(&update));
}

#[test]
fn expression_wide_forecast_keeps_decoder_addresses_and_uses_the_last_target() {
    use alife_core::cognitive_context::{CognitiveCandidateInput, CognitiveContinuationV1};
    use alife_core::{CandidateFeatureDigest, NormalizedScalar, Validate};
    let unit = |v| NormalizedScalar::new(v).unwrap();
    let predictor = GroundedSuccessorPredictor::default();
    let state = SemanticStateVector::new(vec![0.5; 29]).unwrap();
    let mut first = predictor.predict(&state, &motor_condition(5)).unwrap();
    first.source_digest = state.canonical_digest().unwrap();
    first.predicted_successor.fill(0.5);
    let mut next = predictor.predict(&state, &motor_condition(8)).unwrap();
    next.source_digest = state.canonical_digest().unwrap();
    next.predicted_successor.fill(0.5);
    next.predicted_successor[28] = 1.;
    let mut input = CognitiveCandidateInput {
        candidate_index: 0,
        candidate_feature_digest: CandidateFeatureDigest([1, 2]),
        tracked_object_id: None,
        forecast_available: true,
        prediction: first,
        continuation: Some(CognitiveContinuationV1 {
            candidate_index: 1,
            candidate_feature_digest: CandidateFeatureDigest([3, 4]),
            prediction: next,
            uncertainty: unit(0.25),
        }),
        concept_match: unit(0.8),
        gap_match: unit(0.4),
        prior_residual: unit(0.1),
    };
    input.validate_contract().unwrap();
    let decoder = input.decoder_values(true).unwrap();
    assert_eq!(&decoder[..13], &[0.5; 13]);
    assert_eq!(&decoder[13..17], &[0.8, 0.4, 0.1, 1.]);
    assert!((decoder[17] - 0.375 / 29.).abs() < 1e-7);
    let disabled = input.decoder_values(false).unwrap();
    assert_eq!(&disabled[..13], &[0.; 13]);
    assert_eq!(&disabled[13..], &[0.8, 0.4, 0.1, 0., 0.]);
    input.continuation = None;
    input.prediction.predicted_successor[28] = f32::NAN;
    assert!(input.decoder_values(true).is_err());
    input.prediction.predicted_successor.pop();
    assert!(input.decoder_values(true).is_err());
}
