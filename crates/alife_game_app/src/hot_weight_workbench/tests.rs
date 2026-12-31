use super::*;

#[test]
fn hot_weight_workbench_capture_cut_uses_strict_scenario_shapes() {
    let request = r#"{"cut_id":"suite","suite":[
        {"room_id":"saved","setup":{"kind":"saved_life_baseline"}},
        {"room_id":"maze","setup":{"kind":"navigation_task","task":{"kind":"two_turn_maze","rotation_radians":0.0,"mirror":false,"prey_speed_per_tick":0.0}}},
        {"room_id":"scripted","setup":{"kind":"custom_world","spawn_props":[{"kind":"food","label":"snack","position":{"x":1.0,"y":0.0,"z":0.0},"nutrition":0.2,"hazard_pain":0.0,"radius":0.2}],
          "require_teacher_free":true,"utterances":[{"offset_ticks":0,"source_position":{"x":0.0,"y":0.0,"z":0.0},"addressee_organism":true,"words":["food"]}]},
          "assertions":[{"kind":"require_min_logit_margin","mask":{"kind":"motor_channel","channel":2},"preferred_action_id":4,"preferred_target_label":"snack","min_margin":0.2,"at_decision":0}]}
    ]}"#;
    let parsed: CaptureCutArgs = serde_json::from_str(request).unwrap();
    assert_eq!(parsed.suite.len(), 3);
    assert!(matches!(parsed.suite[1].setup, ScenarioSetup::NavigationTask { .. }));
    assert!(serde_json::from_str::<CaptureCutArgs>(&request.replace("\"mirror\":false", "\"invented\":false")).is_err());
}
