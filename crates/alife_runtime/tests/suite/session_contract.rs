use alife_core::{ScaffoldContractError, Tick};
use alife_runtime::{DurableGpuCheckpointRef, GpuSessionAuthority, GpuSessionConsumerKind, GpuSessionFailStopCause};

#[test]
fn device_loss_fail_stops_actions_and_retains_latest_durable_checkpoint() {
    let mut authority = GpuSessionAuthority::new(GpuSessionConsumerKind::Gameplay);
    let durable =
        DurableGpuCheckpointRef::try_new(Tick::new(41), "fnv1a64:0123456789abcdef".to_string(), [1, 2, 3, 4]).unwrap();
    authority.note_durable_checkpoint(durable.clone()).unwrap();

    authority.fail_stop(GpuSessionFailStopCause::DeviceLost);

    assert_eq!(authority.latest_durable_checkpoint(), Some(&durable));
    assert_eq!(authority.ensure_neural_actions_available(), Err(ScaffoldContractError::NeuralBackendUnavailable));
}
