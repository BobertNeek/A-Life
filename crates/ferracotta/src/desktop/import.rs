//! Machine and interactive access to one guided model import.
use super::*;
use bevy_ferracotta::editor::blender::ImportDraft;
use ferracotta_core::{ImportMode, ImportPlan, PartCategory};
use serde_json::{json, Value};
use std::path::Path;

pub(super) type Proposal = (ImportDraft, ImportPlan);

pub(super) fn validate(o: &Options, outputs: usize) -> Result<(), String> {
    let tagged = o.category.is_some() || o.label.is_some() || o.kind.is_some() || o.paired.is_some();
    let scripted = o.apply.is_some() || !o.add.is_empty();
    reject(
        (tagged || o.review || o.plan_out.is_some() || o.plan_in.is_some() || o.mode.is_some())
            && !o.input.as_ref().is_some_and(|p| parts::is_model(p)),
        "Import options require a model file",
    )?;
    reject(
        tagged && o.mode.as_deref() != Some("part"),
        "Use --as part for a single label, or --plan-in to classify several parts",
    )?;
    reject(
        o.review
            && (o.plan_out.is_some()
                || o.dry
                || o.inspect
                || o.clean
                || o.smoke
                || scripted
                || outputs > usize::from(o.capture.is_some())
                || o.pose.is_some()
                || o.view.is_some()
                || o.phase.is_some()),
        "Use --review by itself or with --capture to see the proposed import",
    )?;
    reject(
        o.plan_out.is_some() && (outputs != 0 || o.smoke || scripted || o.dry),
        "--plan-out only writes a proposed import plan",
    )?;
    if let Some(p) = &o.plan_out {
        parts::validate_output_name(p, false)?;
        reject(parts::suffix(p) != "json", "Choose a .json destination for --plan-out")?;
    }
    Ok(())
}

pub(super) fn prepare(path: &Path, as_part: bool, o: &Options) -> Result<Proposal, String> {
    let from_file: Option<ImportPlan> = o
        .plan_in
        .as_ref()
        .map(|p| parts::read_json_limited(p, 8 * 1024 * 1024, "Import plan exceeds 8 MiB", true))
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
            (t.category, t.kind, t.paired) = (cat, cat.types()[0].into(), cat.paired());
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
    parts::write_new_atomic(path, &serde_json::to_vec(plan).map_err(|e| e.to_string())?)?;
    println!(
        "{}",
        json!({"ok":true,"plan":path.to_string_lossy(),"mode":plan.mode,"source_digest":plan.source_digest,"triangles":plan.assignments.len(),"groups":plan.groups})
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
