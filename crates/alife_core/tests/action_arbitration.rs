use alife_core::{
    ActionArbitrationTraceRef, ActionCommand, ActionId, ActionKind, ActionTarget, Confidence,
    DurationTicks, Intensity, MotorPayloadKind, MotorPayloadRef, OrganismId, ScaffoldContractError,
    TeacherLessonMetadata, TeacherLessonResponseChannel, Validate, Vec3f, WorldEntityId,
};

#[test]
fn structured_command_preserves_required_fields_and_validates_ranges() {
    let teacher = TeacherLessonMetadata {
        teacher_entity: Some(WorldEntityId(7)),
        lesson_id: 42,
        response_channel: TeacherLessonResponseChannel::Speech,
    };
    let payload = MotorPayloadRef {
        kind: MotorPayloadKind::Speech,
        payload_id: 99,
        schema_version: 1,
    };
    let trace_ref = ActionArbitrationTraceRef::new(123).unwrap();

    let command = ActionCommand::structured(
        OrganismId(1),
        ActionId::new(4096).unwrap(),
        ActionKind::Vocalize,
        ActionTarget::new(Some(WorldEntityId(2)), Some(Vec3f::new(3.0, 4.0, 5.0))),
        Intensity::new(0.6).unwrap(),
        DurationTicks::new(12),
        Confidence::new(0.7).unwrap(),
        0b1010,
        Some(teacher),
        Some(payload),
        Some(trace_ref),
    )
    .unwrap();

    assert_eq!(command.action_id.raw(), 4096);
    assert_eq!(command.target_entity, Some(WorldEntityId(2)));
    assert_eq!(command.target_position, Some(Vec3f::new(3.0, 4.0, 5.0)));
    assert_eq!(command.source_mask, 0b1010);
    assert_eq!(command.teacher_lesson, Some(teacher));
    assert_eq!(command.motor_payload, Some(payload));
    assert_eq!(command.arbitration_trace, Some(trace_ref));
    assert!(command.validate_contract().is_ok());

    let mut bad_position = command;
    bad_position.target_position = Some(Vec3f::new(f32::NAN, 0.0, 0.0));
    assert_eq!(
        bad_position.validate_contract(),
        Err(ScaffoldContractError::NonFiniteFloat)
    );

    let mut bad_duration = command;
    bad_duration.duration_ticks = DurationTicks::ZERO;
    assert_eq!(
        bad_duration.validate_contract(),
        Err(ScaffoldContractError::ScalarOutOfRange)
    );

    let mut bad_intensity = command;
    bad_intensity.intensity = Intensity(1.5);
    assert_eq!(
        bad_intensity.validate_contract(),
        Err(ScaffoldContractError::ScalarOutOfRange)
    );
}
