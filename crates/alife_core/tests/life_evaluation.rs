use alife_core::{
    EnvironmentalRegime, MetricReading, OrganismId, PassiveLifeEvent, PassiveLifeStatistics,
    PassiveMetricKind, Tick,
};

#[test]
fn unexposed_passive_metrics_are_unknown_and_updates_are_constant_state() {
    let mut statistics = PassiveLifeStatistics::new(OrganismId(7), Tick(10)).unwrap();
    assert_eq!(
        statistics.metric(PassiveMetricKind::FoodSuccess),
        MetricReading::Unknown
    );
    assert_eq!(
        statistics.metric(PassiveMetricKind::UnaidedComprehension),
        MetricReading::Unknown
    );

    statistics
        .observe(PassiveLifeEvent::SurvivalTick {
            tick: Tick(11),
            regime: EnvironmentalRegime::Temperate,
            energy_q16: 49_152,
            movement_distance_q16: 32_768,
            gpu_dispatched: true,
            gpu_throttled: false,
        })
        .unwrap();
    statistics
        .observe(PassiveLifeEvent::SurvivalTick {
            tick: Tick(12),
            regime: EnvironmentalRegime::Unknown,
            energy_q16: 49_152,
            movement_distance_q16: 32_768,
            gpu_dispatched: true,
            gpu_throttled: false,
        })
        .unwrap();
    statistics
        .observe(PassiveLifeEvent::FoodOutcome { beneficial: true })
        .unwrap();
    statistics
        .observe(PassiveLifeEvent::Comprehension {
            assisted: false,
            correct: true,
        })
        .unwrap();

    assert_eq!(statistics.survival_ticks(), 2);
    assert_eq!(statistics.environmental_regime_ticks()[0], 1);
    assert_eq!(statistics.unknown_environmental_regime_ticks().unwrap(), 1);
    assert_eq!(
        statistics.metric(PassiveMetricKind::FoodSuccess),
        MetricReading::Measured {
            value_q16: 65_535,
            exposures: 1,
        }
    );
    assert_eq!(statistics.gpu_dispatches(), 2);
    assert_eq!(statistics.gpu_throttled_dispatches(), 0);
    statistics.finalize(Tick(13), "starvation").unwrap();
    statistics.validate_contract().unwrap();

    let encoded = serde_json::to_vec(&statistics).unwrap();
    let wire = serde_json::to_value(&statistics).unwrap();
    assert!(wire.get("energy_stability").is_some());
    assert!(wire.get("mean_brain_atp").is_none());
    assert_eq!(
        serde_json::to_value(PassiveMetricKind::MeanBrainAtp).unwrap(),
        serde_json::json!("EnergyStability")
    );
    let restored: PassiveLifeStatistics = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(restored, statistics);
}
