//! Black-box contract for the opt-in tool and its independent verifier.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        // Only a new, uniquely named directory created by this test.
        if let (Ok(base), Ok(dir)) = (Path::new(env!("CARGO_TARGET_TMPDIR")).canonicalize(), self.0.canonicalize()) {
            if dir.parent() == Some(base.as_path()) && dir.file_name() == self.0.file_name() {
                let _ = fs::remove_dir_all(dir);
            }
        }
    }
}

#[test]
fn research_growth_cli_verifies_a_masked_germline_and_refuses_tampering_or_overwrite() {
    let base = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = base.join(format!("n4096-test-{}-{stamp}", std::process::id()));
    fs::create_dir_all(base).unwrap();
    fs::create_dir(&dir).unwrap();
    let _cleanup = Scratch(dir.clone());
    let bundle = dir.join("bundle");
    let mask = dir.join("mask.json");
    fs::write(&mask, br#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"gate":[1648,1649]},"protected_decoder_edits":[{"index":0,"lock":"freeze"}]}"#).unwrap();
    let run = |op: &str, failure: Option<&str>| {
        let output = Command::new(env!("CARGO_BIN_EXE_n4096_growth"))
            .args([op, "r86"])
            .arg(&bundle)
            .arg("--mask")
            .arg(&mask)
            .output()
            .unwrap();
        let errors = String::from_utf8_lossy(&output.stderr);
        match failure {
            None => assert!(output.status.success(), "{op} failed: {errors}"),
            Some(reason) => {
                assert!(!output.status.success() && errors.contains(reason), "expected {reason}, got {errors}")
            }
        }
        output.stdout
    };
    let proof = run("migrate", None);
    assert_eq!(proof, run("verify", None));
    let carried: serde_json::Value =
        serde_json::from_slice(&fs::read(bundle.join("framework-mask.json")).unwrap()).unwrap();
    assert_eq!(carried["protected_neurons"]["gate"], serde_json::json!([3248, 3249]));
    assert!(bundle.join("inherited-wiring.json").is_file());
    run("migrate", Some("refusing to overwrite"));
    fs::write(bundle.join("growth.json"), b"{}").unwrap();
    run("verify", Some("reconstruction differs in growth.json"));
    assert_eq!(fs::read(bundle.join("growth.json")).unwrap(), b"{}");
    fs::write(&mask, br#"{"schema":"qualia.framework_mask.v1","protected_neurons":{"bad":[2048]}}"#).unwrap();
    run("verify", Some("protected neuron outside"));
}
