#![cfg(feature = "hot-weight-workbench")]

#[test]
fn hot_weight_workbench_cli_capabilities_requires_no_device() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_hot_weight_workbench"))
        .arg("--capabilities")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let capabilities: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(capabilities["protocol_schema"], 1);
    assert_eq!(capabilities["brain_class"], "n2048");
    assert_eq!(capabilities["supported_ops"].as_array().unwrap().len(), 11);
}
