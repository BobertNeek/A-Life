use super::*;

#[test]
fn changed_world_brain_or_memory_seal_rejects_before_preparation_and_keeps_state() {
    let (mut host, trainer) = fixture();
    for completed_ticks in 0..3 {
        if completed_ticks > 0 {
            host.step(&trainer, 0.9).unwrap();
        }
        for change_brain in [false, true] {
            let mut tampered = host.snapshot();
            let mut record = tampered
                .world()
                .organism_registry()
                .iter()
                .next()
                .unwrap()
                .clone();
            let mut brain = record.state_graph().brain.content_digest;
            let mut memory = record.state_graph().memory.content_digest;
            if change_brain {
                brain[0] ^= 1;
            } else {
                memory[0] ^= 1;
            }
            record
                .seal_cognitive_subsystems(record.biochemistry().tick, brain, memory)
                .unwrap();
            tampered
                .world_mut()
                .replace_organism_record_exact(record)
                .unwrap();
            let before = serde_json::to_vec(&tampered.checkpoint(&trainer).unwrap()).unwrap();
            let mut prepared = false;
            assert!(tampered
                .step_with_preparation(&trainer, 0.9, |draft, _| {
                    prepared = true;
                    Ok(draft)
                })
                .is_err());
            assert!(!prepared);
            assert_eq!(
                before,
                serde_json::to_vec(&tampered.checkpoint(&trainer).unwrap()).unwrap()
            );
            assert!(CpuCanonicalHost::from_checkpoint(
                tampered.checkpoint(&trainer).unwrap(),
                &trainer
            )
            .is_err());
        }
    }
}
