use super::*;
use std::io::Cursor;

#[test]
fn hot_weight_workbench_daemon_bounds_and_drains_lines() {
    let mut input = br#"{"schema":1,"id":"bad","op":"capabilities","args":{"extra":0}}
{"schema":1,"id":null,"op":"capabilities","args":{}}
"#
    .to_vec();
    input.extend(std::iter::repeat_n(b'x', 16 * 1024 * 1024 + 1));
    input.extend_from_slice(b"\n");
    input.extend_from_slice(
        br#"{"schema":1,"id":"usable","op":"capabilities","args":{}}
{"schema":1,"id":"stop","op":"shutdown","args":{}}
"#,
    );
    let mut output = Vec::new();
    run_daemon_with_io(Cursor::new(input), &mut output, Default::default()).unwrap();
    let rows: Vec<serde_json::Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 5);
    assert_eq!(rows[0]["error"]["code"], "invalid_request");
    assert!(rows[1]["id"].is_null());
    assert!(rows[2]["id"].is_null());
    assert_eq!(
        rows[3]["result"]["supported_ops"].as_array().unwrap().len(),
        17
    );
    assert_eq!(rows[4]["result"]["status"], "shutting_down");
}

#[cfg(feature = "gpu-tests")]
fn real_round_trip(software: bool) {
    use serde_json::{json, Value};
    let profile = GpuRuntimeProfile::production_v1();
    let selected = if software {
        match GpuClosedLoopBackend::preselect_software_vulkan_runtime_test_adapter(profile) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("software Vulkan fixture unavailable: {error}");
                return;
            }
        }
    } else {
        GpuClosedLoopBackend::preselect_required_adapter(profile).unwrap()
    };
    let backend =
        GpuClosedLoopBackend::new_production_from_preselected_adapter(selected, profile).unwrap();
    let temp = TemporaryDirectory::new(&std::env::temp_dir()).unwrap();
    let checkpoint =
        crate::gpu_live_runtime::workbench::produce_workbench_fixture(backend, &temp.path).unwrap();
    let output_dir = temp.path.join("export");
    let source = read_current_training_checkpoint(&checkpoint).unwrap();
    let old = source.handoff.actor.weights[0];
    assert_ne!(old, 0.0);
    assert!(!source.handoff.actor.stage_mask.is_trainable(0));
    let edit = json!({"index": 0, "old_bits": old.to_bits(), "new_bits": (old * 0.875).to_bits()});
    let suite = (0..4)
        .map(|i| {
            json!({"room_id":i.to_string(), "setup":{"kind":"saved_life_baseline"},
        "assertions":[{"kind":"require_alive_at_end"}]})
        })
        .collect::<Vec<_>>();
    let spec = json!({"cut_id":"room-cut","suite":suite});
    let evaluate = json!({"cut_id":"room-cut","plasticity_mode":"active","max_decisions":3,"max_world_ticks":3,
        "include_decision_traces":true,"capture_activations":true});
    let mut solo = evaluate.clone();
    solo["room_ids"] = json!(["2"]);
    let requests = [
        ("capabilities", json!({})),
        (
            "load_checkpoint",
            json!({"checkpoint_path":checkpoint,"max_parallel_slots":4}),
        ),
        ("list_synapses", json!({"limit":1})),
        ("capture_cut", spec),
        ("evaluate", evaluate.clone()),
        ("evaluate", solo),
        (
            "patch_weights",
            json!({"expected_revision":"0","scope":"recurrent_and_decoder","edits":[edit]}),
        ),
        ("export_recipe", json!({})),
        ("export_checkpoint", json!({"output_dir":output_dir})),
        ("recover_backend", json!({})),
        ("reset_weights", json!({"expected_revision":"1"})),
        (
            "evaluate",
            json!({"cut_id":"room-cut","plasticity_mode":"frozen","max_decisions":2,"max_world_ticks":2}),
        ),
        ("shutdown", json!({})),
    ];
    let input = requests
        .iter()
        .enumerate()
        .map(|(i, (op, args))| {
            json!({"schema":1,"id":i.to_string(),"op":op,"args":args}).to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    let config = HotWeightWorkbenchConfig {
        use_software_vulkan_test_adapter: software,
        growth_chunk_slots_override: Some(2),
        ..Default::default()
    };
    let mut output = Vec::new();
    run_daemon_with_io(Cursor::new(input), &mut output, config).unwrap();
    let rows: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), requests.len());
    for (row, (op, _)) in rows.iter().zip(&requests) {
        assert_eq!(row["ok"], true, "{op}: {row}");
    }
    let parallel = &rows[4]["result"]["rooms"];
    let solo = &rows[5]["result"]["rooms"][0];
    assert_eq!(parallel[2]["decision_traces"], solo["decision_traces"]);
    for i in 0..3 {
        assert_eq!(
            parallel[2]["activations"][i]["activations"],
            solo["activations"][i]["activations"]
        );
    }
    assert_eq!(rows[8]["result"]["cold_verified"], true);
    let calibrated =
        read_current_training_checkpoint(&output_dir.join("CALIBRATED-PARENT.alife-checkpoint"))
            .unwrap();
    assert_eq!(
        calibrated.handoff.actor.weights[0].to_bits(),
        (old * 0.875).to_bits()
    );
    assert_eq!(
        calibrated.handoff.actor.update_ages,
        source.handoff.actor.update_ages
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn hot_weight_workbench_software_vulkan_daemon_round_trip() {
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| real_round_trip(true))
        .unwrap()
        .join()
        .unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "physical GPU qualification"]
fn hot_weight_workbench_physical_daemon_round_trip() {
    // New Game and retained checkpoint compilation are large on debug builds.
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(|| real_round_trip(false))
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn hot_weight_workbench_capture_cut_uses_strict_scenario_shapes() {
    let request = r#"{"cut_id":"suite","suite":[
        {"room_id":"saved","setup":{"kind":"saved_life_baseline"}},
        {"room_id":"food","setup":{"kind":"cue_free_food"}},
        {"room_id":"maze","setup":{"kind":"navigation_task","task":{"kind":"two_turn_maze","rotation_radians":0.0,"mirror":false,"prey_speed_per_tick":0.0}}},
        {"room_id":"scripted","setup":{"kind":"custom_world","spawn_props":[{"kind":"food","label":"snack","position":{"x":1.0,"y":0.0,"z":0.0},"nutrition":0.2,"hazard_pain":0.0,"radius":0.2}],
          "require_teacher_free":true,"utterances":[{"offset_ticks":0,"source_position":{"x":0.0,"y":0.0,"z":0.0},"addressee_organism":true,"words":["food"]}]},
          "assertions":[{"kind":"require_min_logit_margin","mask":{"kind":"motor_channel","channel":2},"preferred_action_id":4,"preferred_target_label":"snack","min_margin":0.2,"at_decision":0}]}
    ]}"#;
    let parsed: CaptureCutArgs = serde_json::from_str(request).unwrap();
    assert_eq!(parsed.suite.len(), 4);
    assert!(matches!(
        parsed.suite[2].setup,
        ScenarioSetup::NavigationTask { .. }
    ));
    assert!(serde_json::from_str::<CaptureCutArgs>(
        &request.replace("\"mirror\":false", "\"invented\":false")
    )
    .is_err());
}
