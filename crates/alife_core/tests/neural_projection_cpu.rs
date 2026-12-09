use alife_core::{
    cpu_spmv_projection, update_oja_shadow_traces, BrainClassSpec, BrainScaleTier, CooEntry,
    CooTile, CpuNeuralState, NeuralDiagnostics, NeuralProjectionSchema, OjaUpdateConfig,
    ProjectionTile, SparseTileCoord, SparseTilePayload, SynapseWeightSplit,
};

fn weights(genetic: f32, lifetime: f32, alpha: f32, h: f32) -> SynapseWeightSplit {
    SynapseWeightSplit::new(genetic, lifetime, alpha, h, 0.0).unwrap()
}

#[test]
fn cpu_spmv_uses_masks_and_effective_weight_formula() {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let mut state = CpuNeuralState::for_brain_class(&spec).unwrap();
    state.activations[0] = 2.0;
    state.activations[1] = 3.0;

    let mut active_schema = NeuralProjectionSchema::empty_for_brain_class(&spec).unwrap();
    let tile = ProjectionTile::new_coo(
        0,
        SparseTileCoord::new(0, 0).unwrap(),
        CooTile::new(vec![
            CooEntry::new(0, 0, weights(0.5, 0.25, 0.5, 0.5)).unwrap(),
            CooEntry::new(1, 1, weights(-0.25, 0.5, 0.25, 1.0)).unwrap(),
        ])
        .unwrap(),
    );
    active_schema.projections[0].tiles.push(tile.clone());
    active_schema.rebuild_supertile_masks();
    let report =
        cpu_spmv_projection(&active_schema, &mut state, NeuralDiagnostics::reference()).unwrap();

    assert_eq!(report.active_tiles, 1);
    assert_eq!(report.active_synapses, 2);
    assert_eq!(state.accumulators[0], 2.0 * 1.0);
    assert_eq!(state.accumulators[1], 3.0 * 0.5);

    let mut culled_schema = NeuralProjectionSchema::empty_for_brain_class(&spec).unwrap();
    culled_schema.projections[0].tiles.push(tile);
    culled_schema.rebuild_supertile_masks();
    culled_schema.projections[0].supertile_masks[0].active_microtile_mask = 0;
    let mut culled_state = CpuNeuralState::for_brain_class(&spec).unwrap();
    culled_state.activations[0] = 2.0;
    let report = cpu_spmv_projection(
        &culled_schema,
        &mut culled_state,
        NeuralDiagnostics::reference(),
    )
    .unwrap();
    assert_eq!(report.mask_skipped_tiles, 1);
    assert_eq!(culled_state.accumulators[0], 0.0);
}

#[test]
fn oja_shadow_update_is_bounded_and_uses_safe_floats() {
    let spec = BrainClassSpec::for_tier(BrainScaleTier::Nano512);
    let mut state = CpuNeuralState::for_brain_class(&spec).unwrap();
    state.previous_activations[0] = 0.8;
    state.activations[0] = 0.6;

    let mut schema = NeuralProjectionSchema::empty_for_brain_class(&spec).unwrap();
    schema.projections[0].tiles.push(ProjectionTile::new_coo(
        0,
        SparseTileCoord::new(0, 0).unwrap(),
        CooTile::new(vec![
            CooEntry::new(0, 0, weights(0.0, 0.0, 0.5, 0.9)).unwrap()
        ])
        .unwrap(),
    ));
    schema.rebuild_supertile_masks();

    let report = update_oja_shadow_traces(
        &mut schema,
        &state,
        OjaUpdateConfig {
            learning_rate: 4.0,
            learning_rate_scale: 1.0,
            decay: 1.0,
            shadow_min: -1.0,
            shadow_max: 1.0,
        },
    )
    .unwrap();

    assert_eq!(report.active_synapses, 1);
    let SparseTilePayload::Coo(tile) = &schema.projections[0].tiles[0].payload else {
        panic!("expected COO tile");
    };
    assert!((-1.0..=1.0).contains(&tile.entries[0].weights.h_shadow));
}
