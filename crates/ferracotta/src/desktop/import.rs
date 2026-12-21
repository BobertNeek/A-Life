//! Machine and interactive access to one guided model import.
use super::*;
use bevy_ferracotta::editor::blender::ImportDraft;
use ferracotta_core::{ImportMode, ImportPlan, PartCategory};
use serde_json::{json, Value};
use std::path::Path;

pub(super) type Proposal = (ImportDraft, ImportPlan);

pub(super) fn validate(o: &Options, outputs: usize) -> Result<(), String> {
    let tagged = o.category.is_some() || o.label.is_some() || o.kind.is_some() || o.paired.is_some();
    if (tagged || o.review || o.plan_out.is_some() || o.plan_in.is_some() || o.mode.is_some())
        && !o.input.as_ref().is_some_and(|p| parts::is_model(p))
    {
        return Err("Import options require a model file".into());
    }
    if tagged && o.mode.as_deref() != Some("part") {
        return Err("Use --as part for a single label, or --plan-in to classify several parts".into());
    }
    if o.review
        && (o.plan_out.is_some()
            || o.dry
            || o.inspect
            || o.clean
            || o.smoke
            || o.apply.is_some()
            || !o.add.is_empty()
            || outputs > usize::from(o.capture.is_some())
            || o.pose.is_some()
            || o.view.is_some()
            || o.phase.is_some())
    {
        return Err("Use --review by itself or with --capture to see the proposed import".into());
    }
    if o.plan_out.is_some() && (outputs != 0 || o.smoke || o.apply.is_some() || !o.add.is_empty() || o.dry) {
        return Err("--plan-out only writes a proposed import plan".into());
    }
    if let Some(p) = &o.plan_out {
        parts::validate_output_name(p, false)?;
        if parts::suffix(p) != "json" {
            return Err("Choose a .json destination for --plan-out".into());
        }
    }
    Ok(())
}

pub(super) fn prepare(path: &Path, as_part: bool, o: &Options) -> Result<Proposal, String> {
    let from_file: Option<ImportPlan> = o
        .plan_in
        .as_ref()
        .map(|p| {
            use std::io::Read;
            let mut bytes = vec![];
            const LIMIT: u64 = 8 * 1024 * 1024;
            let meta = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
            if !meta.is_file() {
                return Err(format!("{} is not a file", p.display()));
            }
            std::fs::File::open(p)
                .and_then(|file| file.take(LIMIT + 1).read_to_end(&mut bytes))
                .map_err(|e| format!("{}: {e}", p.display()))?;
            if bytes.len() > LIMIT as usize {
                return Err("Import plan exceeds 8 MiB".to_string());
            }
            serde_json::from_slice(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&bytes))
                .map_err(|e| format!("{}: {e}", p.display()))
        })
        .transpose()?;
    let part = as_part || (o.mode.is_none() && from_file.as_ref().is_some_and(|p| p.mode == ImportMode::Part));
    let draft = ImportDraft::read(path, if part { ImportMode::Part } else { ImportMode::Creature })?;
    let mut plan = from_file.unwrap_or_else(|| draft.plan().clone());
    plan.check(draft.plan())?;
    if part {
        let t = &mut plan.groups[0];
        if let Some(label) = &o.label {
            t.label = label.trim().to_owned();
        }
        if let Some(category) = &o.category {
            let cat: PartCategory = serde_json::from_value(Value::String(category.to_ascii_lowercase()))
                .map_err(|_| "Unknown category • see --schema")?;
            t.category = cat;
            t.kind = cat.types()[0].into();
            t.paired = cat.paired();
        }
        if let Some(kind) = &o.kind {
            t.kind = kind.trim().to_owned();
        }
        if let Some(paired) = o.paired {
            t.paired = paired;
        }
        t.validate()?;
    }
    plan.check(draft.plan())?;
    Ok((draft, plan))
}

pub(super) fn write_plan(path: &Path, plan: &ImportPlan) -> Result<(), String> {
    let bytes = serde_json::to_vec(plan).map_err(|e| e.to_string())?;
    parts::write_new_atomic(path, &bytes)?;
    println!(
        "{}",
        json!({"ok":true,"plan":path.to_string_lossy(),"mode":plan.mode,"source_digest":plan.source_digest,
        "triangles":plan.assignments.len(),"groups":plan.groups})
    );
    Ok(())
}

pub(super) fn guide() -> Value {
    json!({
        "categories":PartCategory::ALL.map(|c|json!({"id":c,"types":c.types(),"paired":c.paired()})),
        "review":"Use --open model.blend --as creature --plan-out plan.json. Adjust groups or assignments. Use --plan-in plan.json with --dry-run or --review --capture preview.png before importing.",
        "groups":"Each group has label, category, type and paired (on reuse). Types can be custom. Index 0 is the body or the sole part.",
        "assignments":"One group index per evaluated triangle. Preserve version and source_digest. A sculpted region needs interior vertices to move."
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_validate_matrix_and_atomic_plan_write() {
        let model = Some(PathBuf::from("fox.blend"));
        // Reject --plan-out non-json & trailing slash.
        assert!(validate(
            &Options { input: model.clone(), plan_out: Some(PathBuf::from("p.txt")), ..Default::default() },
            0
        )
        .is_err());
        assert!(validate(
            &Options { input: model.clone(), plan_out: Some(PathBuf::from("p.json/")), ..Default::default() },
            0
        )
        .is_err());
        assert!(validate(
            &Options { input: model.clone(), plan_out: Some(PathBuf::from("p.json")), ..Default::default() },
            0
        )
        .is_ok());
        // Reject --as creature with --label and --review with --dry.
        assert!(validate(
            &Options {
                input: model.clone(),
                mode: Some("creature".into()),
                label: Some("Ear".into()),
                ..Default::default()
            },
            0
        )
        .is_err());
        assert!(validate(&Options { input: model.clone(), review: true, dry: true, ..Default::default() }, 0).is_err());

        // prepare() includes failing path on missing --plan-in.
        let miss = PathBuf::from("nonexistent_plan_xyz.json");
        let err = prepare(Path::new("fox.blend"), false, &Options { plan_in: Some(miss), ..Default::default() })
            .err()
            .unwrap();
        assert!(err.contains("nonexistent_plan_xyz.json"), "{err}");

        // write_plan() refuses overwrite cleanly.
        let dir = std::env::temp_dir().join(format!(
            "fc-import-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let plan_path = dir.join("plan.json");
        let plan = ImportPlan {
            version: 1,
            mode: ImportMode::Part,
            source_digest: "deadbeef".into(),
            groups: vec![ferracotta_core::PartTag::new("Ear", PartCategory::Ears)],
            assignments: vec![0],
        };
        write_plan(&plan_path, &plan).unwrap();
        assert!(plan_path.is_file());
        assert!(write_plan(&plan_path, &plan).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
