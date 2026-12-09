use super::support;

#[test]
fn n512_gpu_activity_changes_with_current_frame_and_recurrent_weights() {
    pollster::block_on(async {
        let phenotype = support::n512_phenotype(4101);
        let nonzero0 = support::perception_frame(7, true, 1);
        let nonzero1 = support::perception_frame(9, true, 2);
        let nonzero2 = support::perception_frame(13, true, 1);
        let mut fixture = support::GpuPipelineFixture::new(&phenotype).await;
        fixture.restore_mutable_checkpoint();
        fixture.set_recurrent_genetic_weights_zeroed(false);
        let nonzero = fixture.run([&nonzero0, &nonzero1, &nonzero2]).await;
        fixture.restore_mutable_checkpoint();
        let zero_frame = fixture
            .run_with_complete_frame_payload_zeroed([&nonzero0, &nonzero1, &nonzero2])
            .await;
        assert_ne!(
            active_sample(&nonzero.slots[0]),
            active_sample(&zero_frame.slots[0])
        );
        fixture.restore_mutable_checkpoint();
        fixture.set_recurrent_genetic_weights_zeroed(false);
        let normal = fixture.run([&nonzero0, &nonzero1, &nonzero2]).await;
        fixture.restore_mutable_checkpoint();
        fixture.set_recurrent_genetic_weights_zeroed(true);
        let zero = fixture.run([&nonzero0, &nonzero1, &nonzero2]).await;
        fixture.set_recurrent_genetic_weights_zeroed(false);
        assert_ne!(
            recurrent_active_sample(&normal, 0),
            recurrent_active_sample(&zero, 0)
        );
        assert!(normal
            .slots
            .iter()
            .chain(&zero.slots)
            .all(|slot| slot.finite_rejections == 0));
    });
}

#[test]
fn one_n512_batch_honors_heterogeneous_compiled_two_three_four_schedules() {
    pollster::block_on(async {
        let two = support::n512_phenotype_at_maturation(4101, 0.2);
        let three = support::n512_phenotype_at_maturation(4101, 0.5);
        let four = support::n512_phenotype_at_maturation(4101, 0.8);
        assert_eq!(
            [
                two.microstep_count(),
                three.microstep_count(),
                four.microstep_count()
            ],
            [2, 3, 4]
        );
        let frames = [
            support::perception_frame(7, true, 1),
            support::perception_frame(9, true, 2),
            support::perception_frame(13, true, 1),
        ];
        let mut fixture =
            support::GpuPipelineFixture::new_with_phenotypes([&two, &three, &four]).await;
        let readback = fixture.run([&frames[0], &frames[1], &frames[2]]).await;
        assert_eq!(readback.host_final_sides, vec![0, 1, 0]);
        assert_eq!(
            readback
                .slots
                .iter()
                .map(|slot| slot.gpu_active_side)
                .collect::<Vec<_>>(),
            vec![0, 1, 0]
        );
        for (slot, phenotype) in readback.slots.iter().zip([&two, &three, &four]) {
            assert_eq!(
                (slot.active_tiles, slot.active_synapses),
                support::expected_cadence_counts(phenotype, phenotype.microstep_count().into())
            );
            assert_eq!(slot.finite_rejections, 0);
        }
    });
}

fn active_sample(slot: &support::SlotReadback) -> &[f32] {
    if slot.gpu_active_side == 0 {
        &slot.activation_a
    } else {
        &slot.activation_b
    }
}

fn recurrent_active_sample(readback: &support::BatchReadback, slot: usize) -> Vec<f32> {
    let active = active_sample(&readback.slots[slot]);
    readback
        .recurrent_sample_positions
        .iter()
        .map(|position| active[*position])
        .collect()
}
