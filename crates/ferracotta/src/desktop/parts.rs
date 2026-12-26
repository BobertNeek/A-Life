//! Command-line access to the same library and blueprints as Studio.
//! Machine-readable commands write one JSON document to standard output.
use super::*;
use bevy_ferracotta::{
    editor::{save_blueprint_with_theme, view_sheet_with_theme},
    PartLibrary, StudioTheme,
};
use ferracotta_core::{PartBlueprint, PartCatalog, PartDescriptor};
use serde_json::{json, Value};
use std::path::Path;

#[derive(Debug)]
pub(super) struct Placement {
    pub id: String,
    pub socket: Option<(u8, f32, [f32; 3])>,
    pub symmetry: Option<SymmetryMode>,
}

impl Placement {
    pub fn new(id: String) -> Self {
        Self { id, socket: None, symmetry: None }
    }

    pub fn at(&mut self, raw: &str) -> Result<(), String> {
        if self.socket.is_some() {
            return Err("Use --at once per --attach".into());
        }
        let values = raw.split(',').collect::<Vec<_>>();
        let fail = "--at expects SEGMENT,T,X,Y,Z, for example 3,1,0.6,1,-0.2";
        let [index, t, x, y, z] = values[..] else { return Err(fail.into()) };
        let number = |s: &str| s.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or(fail);
        let t = number(t)?;
        let dir = [number(x)?, number(y)?, number(z)?];
        if !(0.0..=1.).contains(&t) || dir.iter().all(|&c| c.abs() < 1e-5) {
            return Err("Use a segment fraction between 0 and 1 and a nonzero direction".into());
        }
        self.socket = Some((index.parse().map_err(|_| fail)?, t, dir));
        Ok(())
    }

    fn operation(&self, bp: &CreatureBlueprint) -> Value {
        let n = ferracotta_core::SpineSdf::from_blueprint(bp).nodes().len();
        let (segment, t, direction) = self.socket.unwrap_or((n.saturating_sub(2) as u8, 1., [0.68, 0.84, -0.19]));
        json!({"op":"attach","part":self.id,"symmetry":self.symmetry,"at":{"segment":segment,"t":t,"direction":direction}})
    }
}

pub(super) fn apply(
    bp: &CreatureBlueprint,
    options: &Options,
    lib: &PartLibrary,
) -> Result<ferracotta_core::edit::Edited, String> {
    use std::io::Read;
    const MAX: u64 = ferracotta_core::edit::MAX_PROGRAM_BYTES as u64;
    let mut data = vec![];
    if let Some(path) = &options.apply {
        let reader: Box<dyn Read> = if path.as_os_str() == "-" {
            Box::new(std::io::stdin())
        } else {
            let meta = std::fs::metadata(path).map_err(|e| format!("{} • {e}", path.display()))?;
            if !meta.is_file() {
                return Err(format!("{} is not a file", path.display()));
            }
            Box::new(std::fs::File::open(path).map_err(|e| format!("{} • {e}", path.display()))?)
        };
        reader.take(MAX + 1).read_to_end(&mut data).map_err(|e| format!("{} • {e}", path.display()))?;
        if data.len() as u64 > MAX {
            return Err("Edit program exceeds 2 MiB".into());
        }
    } else {
        let ops: Vec<_> = options.add.iter().map(|p| p.operation(bp)).collect();
        data = serde_json::to_vec(&json!({"version":1,"form":options.form,"operations":ops}))
            .map_err(|e| e.to_string())?;
    }
    let examples = samples();
    ferracotta_core::edit::apply(bp, &data, |id| {
        if options.apply.is_none() && suffix(Path::new(id)) == "fpart" {
            bevy_ferracotta::open_part(Path::new(id))
        } else {
            examples.resolve(id, lib).map_err(|e| format!("Unknown part '{id}' • {e} • use --list-parts"))
        }
    })
    .map_err(|e| e.message)
}

pub(super) fn suffix(path: &Path) -> String {
    path.extension().unwrap_or_default().to_string_lossy().to_ascii_lowercase()
}

pub(super) fn is_model(path: &Path) -> bool {
    matches!(suffix(path).as_str(), "blend" | "glb" | "gltf" | "obj" | "fbx")
}

pub(super) fn strip_trailing_seps(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim_end_matches(['/', '\\']);
    if trimmed.is_empty() || trimmed.ends_with(':') || trimmed.len() == raw.len() {
        path.to_path_buf()
    } else {
        PathBuf::from(trimmed)
    }
}

pub(super) fn validate_output_name(path: &Path, is_dir_target: bool) -> Result<(), String> {
    let raw = path.to_string_lossy();
    if raw.is_empty() {
        return Err("Output path must not be empty".into());
    }
    if !is_dir_target && (raw.ends_with('/') || raw.ends_with('\\')) {
        return Err(format!("Output path {} must name a file, not a directory", path.display()));
    }
    let clean = if is_dir_target { strip_trailing_seps(path) } else { path.to_path_buf() };
    let Some(name_os) = clean.file_name() else {
        return Err(format!("Invalid output path {}", path.display()));
    };
    let name = name_os.to_string_lossy();
    if name.ends_with('.') || name.ends_with(' ') {
        return Err(format!("Output name {} must not end with a dot or space", path.display()));
    }
    let stem = name.split('.').next().unwrap_or(&name);
    let upper = stem.to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && matches!(upper.as_bytes()[3], b'1'..=b'9'));
    if reserved {
        return Err(format!("Output name {} uses a reserved Windows device name", path.display()));
    }
    Ok(())
}

pub(super) fn path_exists_any(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

pub(super) fn check_output_preflight(path: &Path, is_dir_target: bool) -> Result<(), String> {
    validate_output_name(path, is_dir_target)?;
    let clean = if is_dir_target { strip_trailing_seps(path) } else { path.to_path_buf() };
    if let Some(parent) = clean.parent().filter(|p| !p.as_os_str().is_empty()) {
        if !parent.is_dir() {
            return Err(format!("Parent directory {} does not exist", parent.display()));
        }
    }
    if path_exists_any(&clean)? {
        return Err(format!("Choose a new destination. {} already exists", clean.display()));
    }
    Ok(())
}

pub(super) fn check_showcase_preflight(path: &Path) -> Result<(), String> {
    validate_output_name(path, true)?;
    let clean = strip_trailing_seps(path);
    match std::fs::symlink_metadata(&clean) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err("Choose an empty showcase folder".into());
            }
            if std::fs::read_dir(&clean).map_err(|e| format!("{}: {e}", clean.display()))?.next().is_some() {
                return Err("Choose an empty showcase folder".into());
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = clean.parent().filter(|p| !p.as_os_str().is_empty()) {
                if !parent.is_dir() {
                    return Err(format!("Parent directory {} does not exist", parent.display()));
                }
            }
        }
        Err(e) => return Err(format!("{}: {e}", clean.display())),
    }
    Ok(())
}

pub(super) fn write_new_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    check_output_preflight(path, false)?;
    let tmp = path.with_file_name(format!(
        ".ferracotta-tmp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()
    ));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    match std::fs::hard_link(&tmp, path) {
        Ok(()) => {
            let _ = std::fs::remove_file(&tmp);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let _ = std::fs::remove_file(&tmp);
            Err(format!("Choose a new destination. {} already exists", path.display()))
        }
        Err(_) => {
            if path_exists_any(path)? {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("Choose a new destination. {} already exists", path.display()));
            }
            if let Err(e) = std::fs::rename(&tmp, path) {
                let _ = std::fs::remove_file(&tmp);
                return Err(format!("{}: {e}", path.display()));
            }
            Ok(())
        }
    }
}

pub(super) fn validated_root(custom: Option<PathBuf>, desktop: bool) -> Result<PathBuf, String> {
    let dir = root(custom, desktop);
    if let Ok(meta) = std::fs::symlink_metadata(&dir) {
        if !meta.is_dir() {
            return Err(format!("Library path {} is not a directory", dir.display()));
        }
    }
    Ok(dir)
}

pub(super) fn root(custom: Option<PathBuf>, desktop: bool) -> PathBuf {
    custom
        .or_else(|| std::env::var_os("FERRACOTTA_HOME").filter(|v| !v.is_empty()).map(PathBuf::from))
        .or_else(|| {
            if !desktop {
                return None;
            }
            let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
            std::env::var_os(home).filter(|v| !v.is_empty()).map(|p| PathBuf::from(p).join("Ferracotta"))
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

pub(super) fn list(lib: &PartLibrary, query: &str) -> Result<Value, String> {
    let mut rows = vec![];
    let mut warnings = vec![];
    let query = query.to_lowercase();
    let mut add = |d: &PartDescriptor, source: &str, kind: &str| {
        if [d.id.as_str(), d.display_name.as_str(), d.category.as_str(), kind]
            .iter()
            .any(|s| s.to_lowercase().contains(&query))
        {
            rows.push(json!({"id":d.id,"name":d.display_name,"category":d.category,"source":source,
                "role":d.default_role,"symmetry":d.default_symmetry,"type":kind}));
        }
    };
    for d in PartCatalog::starter_library().iter() {
        add(d, "catalog", &d.display_name);
    }
    for (id, item) in samples().parts()? {
        add(&item.descriptor(id), "sample", item.part.design.tag.as_ref().map_or("Sample", |t| t.kind.as_str()));
    }
    lib.visit(|result| match result {
        Ok(item) => add(
            &item.descriptor(&item.key()),
            "library",
            item.part.design.tag.as_ref().map_or("Saved", |t| t.kind.as_str()),
        ),
        Err(e) => warnings.push(e),
    })?;
    rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    Ok(json!({"parts":rows,"warnings":warnings}))
}

fn active(family: &CreatureBlueprint, form: CreatureFormId) -> &CreatureBlueprint {
    let Some(forms) = &family.variants else { return family };
    match form {
        CreatureFormId::AdultFemale => family,
        CreatureFormId::Baby => &forms.baby,
        CreatureFormId::Pregnant => &forms.pregnant,
        CreatureFormId::AdultMale => &forms.male,
        CreatureFormId::Elder => &forms.elder,
    }
}

pub(super) fn rig_summary(bp: &CreatureBlueprint) -> Value {
    bp.design.rig.as_ref().map_or(Value::Null, |r|json!({"bones":r.bones,"vertices":r.skin.len(),
"faces":bp.design.source.as_ref().map(|s|s.triangles.len()),"clips":r.animations.iter().map(|c|json!({"name":c.name,"keys":c.keys.iter().map(|k|k.time).collect::<Vec<_>>()})).collect::<Vec<_>>() }))
}
pub(super) fn inspect(family: &CreatureBlueprint, form: CreatureFormId) -> Value {
    let bp = active(family, form);
    let parts: Vec<_> = bp
        .attachments
        .iter()
        .map(|a| {
            json!({
                "id":a.id, "part":a.part_id, "role":a.role,"anchor":a.anchor, "symmetry":a.symmetry,
                "scale":a.scale, "rotation_xyz":a.rotation_xyz,
                "tag":a.design.tag,"region":bp.design.region(a),"morph":a.design.morph,"pigment":a.design.pigment,
                "surface":a.design.surface,"frame":a.design.frame,"flipped":a.design.flipped,"limb":a.limb_chain,
                "joint_directions":a.design.joint_directions,
                "tip_profile":a.design.tip_profile,
                "vertices":a.design.source.as_ref().map(|s|s.vertices.len()),
                "segments":a.limb_chain.as_ref().map(|c|c.segments.len())
            })
        })
        .collect();
    json!({"ok":true,"schema":bp.schema_version,"name":bp.name,"digest":family.digest_hex(),"form":form,"coat":bp.coat,
        "rig":rig_summary(bp),
        "forms":if family.variants.is_some(){5}else{1},"core":bp.core,
        "body_vertices":bp.design.source.as_ref().map(|s|s.vertices.len()),"attachments":parts})
}

pub(super) fn selected(bp: &CreatureBlueprint, id: Option<u32>) -> Result<PartBlueprint, String> {
    if let Some(id) = id {
        let a = bp.attachments.iter().find(|a| a.id == id).ok_or("Unknown attachment ID • use --inspect")?;
        PartBlueprint::selected(&format!("{} • {}", bp.name, a.part_id), bp, a)
    } else {
        PartBlueprint::from_body(bp)
    }
    .map_err(|e| e.to_string())
}

/// Gather the editable sources and previews under one new directory.
/// Publish only complete bundles, and never replace an earlier bundle.
pub(super) fn bundle(
    bp: &CreatureBlueprint,
    form: CreatureFormId,
    dest: &Path,
    style: &StudioTheme,
) -> Result<(), String> {
    use std::fs;
    let dest = strip_trailing_seps(dest);
    check_output_preflight(&dest, true)?;
    let tmp = dest.with_file_name(format!(
        ".ferracotta-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()
    ));
    fs::create_dir(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let names = ["creature.json", "card.png", "rig.glb", "views.png", "manifest.json"];
    let result = (|| {
        for name in &names[..2] {
            save_blueprint_with_theme(bp, &tmp.join(name), style)?;
        }
        let selected = active(bp, form);
        bevy_ferracotta::save_blueprint(selected, &tmp.join(names[2]))?;
        fs::write(tmp.join(names[3]), view_sheet_with_theme(selected, 384, style)?).map_err(|e| e.to_string())?;
        fs::write(tmp.join(names[4]), inspect(bp, form).to_string()).map_err(|e| e.to_string())?;
        if path_exists_any(&dest)? {
            return Err("Choose an unused output directory".into());
        }
        fs::rename(&tmp, &dest).map_err(|e| format!("{}: {e}", dest.display()))
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&tmp);
    }
    result
}

pub(super) enum Launch {
    Done,
    Start {
        family: Box<CreatureBlueprint>,
        save: PathBuf,
        queued: Option<PathBuf>,
        form: CreatureFormId,
        receipt: Option<Value>,
    },
    Review(PathBuf, Box<import::Proposal>),
}

pub(super) fn prepare(options: &Options, desktop: bool, style: &StudioTheme) -> Result<Launch, String> {
    use bevy_ferracotta::{open_blueprint, save_part};
    let dir = validated_root(options.library.clone(), desktop)?;
    let lib = PartLibrary::new(&dir).with_theme(*style);
    if options.list {
        println!("{}", list(&lib, options.query.as_deref().unwrap_or(""))?);
        return Ok(Launch::Done);
    }
    if options.schema {
        let mut guide = ferracotta_core::edit::guide();
        guide["starters"] = json!(starter_ids());
        guide["commands"] = json!(HELP);
        guide["model_import"] = import::guide();
        println!("{guide}");
        return Ok(Launch::Done);
    }
    let file_outputs = [options.export.as_ref(), options.sheet.as_ref(), options.capture.as_ref()];
    for p in file_outputs.into_iter().flatten() {
        check_output_preflight(p, false)?;
    }
    if let Some(p) = &options.bundle {
        check_output_preflight(p, true)?;
    }
    if let Some(p) = &options.plan_out {
        check_output_preflight(p, false)?;
    }
    if let Some(p) = &options.showcase {
        check_showcase_preflight(p)?;
    }
    let outputs = [
        options.export.as_ref(),
        options.sheet.as_ref(),
        options.capture.as_ref(),
        options.bundle.as_ref(),
        options.showcase.as_ref(),
    ];
    if let Some(p) = options.input.as_deref().filter(|p| suffix(p) == "fpart" && options.inspect) {
        if outputs.iter().any(|p| p.is_some())
            || options.apply.is_some()
            || !options.add.is_empty()
            || options.form.is_some()
        {
            return Err("Use --attach FILE.fpart with a creature to edit or export it".into());
        }
        let item = bevy_ferracotta::open_part(p)?;
        let embed_depth = match item.part.anchor {
            ferracotta_core::AttachmentAnchor::SdfSurface { embed_depth, .. } => Some(embed_depth),
            _ => None,
        };
        println!(
            "{}",
            json!({"ok":true,"name":item.name,"id":item.key(),"category":item.category(),
            "tag":item.part.design.tag,"part":item.part.part_id,"scale":item.part.scale,
            "symmetry":item.part.symmetry,"role":item.part.role,"frame":item.part.design.frame,
            "embed_depth":embed_depth,"limb":item.part.limb_chain,
            "vertices":item.part.design.source.as_ref().map(|s|s.vertices.len())})
        );
        return Ok(Launch::Done);
    }
    let headless =
        options.smoke || options.inspect || options.showcase.is_some() || outputs.iter().any(|p| p.is_some());
    let scripted = options.apply.is_some() || !options.add.is_empty();
    let input = options.input.as_deref();
    let deferred = !headless
        && !scripted
        && options.mode.is_none()
        && !options.clean
        && !options.review
        && options.plan_in.is_none()
        && options.plan_out.is_none();
    let source = input.filter(|_| !deferred);
    let model = source.is_some_and(is_model);
    let part_out = options.export.as_deref().is_some_and(|p| suffix(p) == "fpart");
    let model_part = model
        && (options.mode.as_deref() == Some("part")
            || part_out && options.part_id.is_none() && options.mode.is_none() && !scripted);
    let proposal = source.filter(|_| model).map(|p| import::prepare(p, model_part, options)).transpose()?;
    if let Some((draft, plan)) = &proposal {
        if let Some(dest) = &options.plan_out {
            import::write_plan(dest, plan)?;
            return Ok(Launch::Done);
        }
        if options.review {
            return Ok(Launch::Review(dir.join("creature_blueprint.json"), Box::new((draft.clone(), plan.clone()))));
        }
    }
    use bevy_ferracotta::editor::blender::Imported;
    if let Some((draft, plan)) = proposal.as_ref().filter(|(_, p)| p.mode == ferracotta_core::ImportMode::Part) {
        if options.export.is_some() && !part_out
            || scripted
            || options.sheet.is_some()
            || options.bundle.is_some()
            || options.capture.is_some()
            || options.part_id.is_some()
            || options.showcase.is_some()
        {
            return Err("A single part can be saved to .fpart or opened with --review".into());
        }
        let persist_lib = !options.dry && !options.inspect;
        let Imported::Part(item) = (if persist_lib { lib.commit_import(draft, plan)? } else { draft.resolve(plan)? })
        else {
            unreachable!()
        };
        if let Some(p) = &options.export {
            save_part(&item, p)?;
        }
        println!(
            "{}",
            json!({"ok":true,"name":item.name,"tag":item.part.design.tag,"id":item.key(),"saved":persist_lib,"vertices":item.part.design.source.as_ref().map(|s|s.vertices.len())})
        );
        return Ok(Launch::Done);
    }
    let mut bp = if let Some(path) = source {
        if let Some((draft, plan)) = &proposal {
            let Imported::Creature(mut data) = draft.resolve(plan)? else { unreachable!() };
            data.auto_generate_variants();
            *data
        } else {
            open_blueprint(path).map_err(|e| format!("Could not open {} • {e}", path.display()))?
        }
    } else {
        let id = options.starter.as_deref().unwrap_or("kilnivore");
        if let Some(bp) = CreatureBlueprint::starter(id) {
            bp
        } else if samples().ids().any(|name| name == id) {
            samples().open(id)?
        } else {
            return Err(format!("Choose a starter from {}", starter_ids().join(", ")));
        }
    };
    // Studio materializes the four additional forms before opening a
    // document. Use the same snapshot for inspection, dry runs and writes
    // so digest guards also work when dropping the file into Studio.
    if bp.variants.is_none() {
        bp.auto_generate_variants();
    }
    let mut form = options.form.unwrap_or(CreatureFormId::AdultFemale);
    let mut aliases = std::collections::BTreeMap::new();
    let mut keep = vec![];
    if scripted {
        let edited = apply(&bp, options, &lib)?;
        form = edited.form;
        bp = edited.blueprint;
        aliases = edited.aliases;
        keep = edited.parts;
    }
    bp.validate().map_err(|e| e.to_string())?;
    let subject = active(&bp, form);
    let extracted = if part_out { Some(selected(subject, options.part_id)?) } else { None };
    let mut ids = vec![];
    if !options.dry && !options.inspect {
        if let Some((draft, plan)) = &proposal {
            lib.commit_import(draft, plan)?;
        }
        for item in &keep {
            ids.push(lib.keep(item)?);
        }
    }
    if let Some(path) = &options.export {
        if let Some(item) = extracted {
            save_part(&item, path)?;
        } else {
            let output = if matches!(suffix(path).as_str(), "blend" | "glb") { subject } else { &bp };
            save_blueprint_with_theme(output, path, style)
                .map_err(|e| format!("Could not write {} • {e}", path.display()))?;
        }
    }
    if let Some(path) = &options.bundle {
        bundle(&bp, form, path, style)?;
    }
    if let Some(path) = &options.sheet {
        let bytes = view_sheet_with_theme(subject, 384, style)?;
        write_new_atomic(path, &bytes)?;
    }
    let receipt = if headless || scripted || options.mode.is_some() || options.plan_in.is_some() {
        let mut report = inspect(&bp, form);
        report["aliases"] = json!(aliases);
        report["stored_parts"] = json!(ids);
        report["dry_run"] = json!(options.dry);
        if let Some(path) = outputs.iter().find_map(|p| *p) {
            report["output"] = json!(path.to_string_lossy());
        }
        Some(report)
    } else {
        None
    };
    if options.capture.is_none() && options.showcase.is_none() && !options.smoke {
        if let Some(report) = &receipt {
            println!("{report}");
            return Ok(Launch::Done);
        }
    }
    let save =
        if (options.capture.is_some() || options.smoke || options.showcase.is_some()) && options.library.is_none() {
            PathBuf::from("creature_blueprint.json")
        } else {
            dir.join("creature_blueprint.json")
        };
    Ok(Launch::Start { family: Box::new(bp), save, queued: options.input.clone().filter(|_| deferred), form, receipt })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleepers_settle_without_rolling_or_stretching_their_legs() {
        use ferracotta_core::{ik::solve_with_sleep, math::distance};
        for name in samples().ids() {
            let mut family = samples().open(name).unwrap();
            if family.variants.is_none() {
                family.auto_generate_variants();
            }
            for form in CreatureFormId::ALL {
                let bp = active(&family, form);
                for weight in [0.0, 0.5, 1.] {
                    let pose = solve_with_sleep(bp, AnimationActivity::Sleeping, 1.8, 0., 0., weight);
                    assert_eq!(pose.root_rotation_xyz, [0.; 3]);
                    assert!(pose.root_y_offset.is_finite());
                    for limb in &pose.limbs {
                        let a = bp.attachments.iter().find(|a| a.id == limb.attachment_id).unwrap();
                        let chain = a.limb_chain.as_ref().unwrap();
                        let scale = a.scale.iter().sum::<f32>() / 3.;
                        for (pair, segment) in limb.joints.windows(2).zip(&chain.segments) {
                            let error = distance(pair[0], pair[1]) - (segment.length * scale).max(0.03);
                            assert!(error.abs() < 0.001, "{name} {form:?} joint length error {error}");
                        }
                        if weight == 1.
                            && limb.role == PartRole::LocomotionLimb
                            && matches!(name, "nova" | "riptide" | "caldera")
                        {
                            let foot = limb.joints.last().unwrap()[1] + pose.root_y_offset
                                - chain.segments.last().unwrap().end_radius * scale;
                            assert!(foot.abs() < 0.05, "{name} {form:?} foot clearance {foot}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dragon_sculpts_follow_coat_and_accept_part_finish() {
        use ferracotta_core::{CoatPattern, SurfaceTexture};
        let library = samples();
        let parts = library.parts().unwrap();
        let mut coat = library.open("caldera").unwrap().coat;
        coat.pattern = CoatPattern::Solid;
        coat.primary_rgb = [31, 221, 66];
        coat.accent_rgb = [72, 255, 157];
        coat.surface = SurfaceTexture::Bark;
        for key in ["sample-caldera-wing", "sample-caldera-horn", "sample-caldera-head"] {
            let mut a = parts[key].part.clone();
            let src = a.design.source.as_ref().unwrap();
            assert_eq!(a.coat(&coat).surface, SurfaceTexture::Bark);
            let m = a.design.bake_sculpt(src, &a.coat(&coat), &Default::default());
            assert!(m.colors.iter().filter(|c| c[1] > c[0] && c[1] > c[2]).count() > m.colors.len() / 2, "{key}");
            a.design.pigment = Some([1, 4, 255]);
            a.design.surface = Some(SurfaceTexture::Metal);
            assert_eq!(a.coat(&coat).surface, SurfaceTexture::Metal);
            let blue = a.design.bake_sculpt(src, &a.coat(&coat), &Default::default());
            assert!(blue.colors.iter().filter(|c| c[2] > c[1]).count() > blue.colors.len() / 2, "{key}");
        }
    }

    #[test]
    fn nova_keeps_the_authored_pilot_and_boots() {
        let nova = samples().open("nova").unwrap();
        assert!(nova.variants.is_some());
        for label in ["Sky pilot hair", "Courier face"] {
            let sculpt = |form: CreatureFormId| {
                active(&nova, form)
                    .attachments
                    .iter()
                    .find(|a| a.design.tag.as_ref().is_some_and(|tag| tag.label == label))
                    .unwrap()
                    .design
                    .source
                    .as_deref()
                    .unwrap()
            };
            assert!(sculpt(CreatureFormId::AdultFemale) != sculpt(CreatureFormId::AdultMale), "{label}");
        }
        for form in CreatureFormId::ALL {
            let legs = active(&nova, form).attachments.iter().find(|a| a.role == PartRole::LocomotionLimb).unwrap();
            assert_eq!(legs.design.tip_profile.as_deref(), Some("foot-boot"));
            assert_eq!(legs.limb_chain.as_ref().unwrap().end_effector, ferracotta_core::EndEffectorKind::Pad);
        }
    }

    #[test]
    fn sample_cards_walk_and_strip_back_to_a_bare_spine() {
        use ferracotta_core::{solve_creature_pose, topology};
        for name in samples().ids() {
            let quadruped = matches!(name, "riptide" | "caldera");
            let mut source = samples().open(name).unwrap();
            if source.variants.is_none() {
                source.auto_generate_variants();
            }
            for form in CreatureFormId::ALL {
                let mut bp = active(&source, form).clone();
                bp.variants = None;
                bp.validate().unwrap();
                let step = |time| {
                    let pose = solve_creature_pose(&bp, AnimationActivity::Moving, time, 1., 0.);
                    let limbs = |role| pose.limbs.iter().filter(move |l| l.role == role);
                    assert_eq!(limbs(PartRole::ManipulatorLimb).count(), if quadruped { 0 } else { 2 });
                    let feet: Vec<_> = limbs(PartRole::LocomotionLimb).map(|leg| *leg.joints.last().unwrap()).collect();
                    assert_eq!(feet.len(), if quadruped { 4 } else { 2 });
                    feet
                };
                let quarter = std::f32::consts::FRAC_PI_2 / 7.2;
                for half in 0..2 {
                    let mid = (1. + 2. * half as f32) * quarter;
                    let before = step(mid - quarter * 0.5);
                    let peak = step(mid);
                    let after = step(mid + quarter * 0.5);
                    for pair in 0..peak.len() / 2 {
                        let swing = 2 * pair + (pair + half) % 2;
                        let stance = swing ^ 1;
                        assert!(peak[swing][1] > peak[stance][1] + 0.02, "{name} {form:?} lift {swing}");
                        // In body space the raised foot advances toward -Z while the support foot pushes back.
                        assert!(after[swing][2] < before[swing][2], "{name} {form:?} swing {swing}");
                        assert!(after[stance][2] > before[stance][2], "{name} {form:?} stance {stance}");
                    }
                }
                while let Some(a) = bp.attachments.last() {
                    let id = a.id;
                    topology::delete(&mut bp, id);
                }
                bp.validate().unwrap();
                assert!(bp.design.source.is_none() && bp.design.regions.is_empty());
            }
        }
    }

    #[test]
    fn forest_recipes_take_the_wearers_coat_and_keep_the_ear_base_in_the_socket() {
        let library = samples();
        let parts = library.parts().unwrap();
        for key in ["sample-forest-ear", "sample-forest-head", "sample-forest-mane"] {
            let part = &parts[key].part;
            let mesh = part.design.source.as_ref().unwrap();
            let mut coat = CreatureBlueprint::preset_biped().coat;
            coat.primary_rgb = [30, 195, 82];
            let actual = part.coat(&coat);
            assert_eq!(actual.primary_rgb, coat.primary_rgb);
            assert_eq!(actual.belly_patch, 0.);
            assert!(mesh.colors.iter().all(|[r, g, b]| r == g && g == b));
        }
        let ear = &parts["sample-forest-ear"].part;
        let AttachmentAnchor::SdfSurface { embed_depth, .. } = ear.anchor else { panic!() };
        let vertices = &ear.design.source.as_ref().unwrap().vertices;
        let base: Vec<_> = vertices.iter().filter(|v| v[2] <= embed_depth).collect();
        assert!(base.len() > vertices.len() / 10);
        for axis in [0, 1] {
            let center = base.iter().map(|p| p[axis]).sum::<f32>() / base.len() as f32;
            assert!(center.abs() < 0.01, "ear base off center by {center}");
        }
    }

    #[test]
    fn forest_face_follows_the_detachable_head_in_every_form() {
        use ferracotta_core::{math, resolve_attachment_points, solve_creature_pose, SpineSdf};
        let source = samples().open("forest").unwrap();
        for form in CreatureFormId::ALL {
            let mut bp = source.generate_form(form);
            let head = bp.attachments.iter().find(|a| a.part_id == "model-foresthead").unwrap().id;
            let children = bp.attachment_descendants(head);
            assert_eq!(children.len(), 6, "eyes, ears, brow and mane");
            let measure = |doc: &CreatureBlueprint| {
                let sdf = SpineSdf::from_blueprint(doc);
                let pose = solve_creature_pose(doc, AnimationActivity::Idle, 0., 0., 0.);
                let mut positions = doc
                    .attachments
                    .iter()
                    .filter(|a| children.contains(&a.id))
                    .map(|a| resolve_attachment_points(doc, &sdf, &pose, a)[0].position)
                    .collect::<Vec<_>>();
                let face = doc.attachments.iter().find(|a| a.id == head).unwrap();
                positions.push(resolve_attachment_points(doc, &sdf, &pose, face)[0].position);
                positions
            };
            let before = measure(&bp);
            let mask = bp.attachments.iter_mut().find(|a| a.id == head).unwrap();
            let AttachmentAnchor::Cage { offset, .. } = &mut mask.anchor else { panic!("missing pivot") };
            offset[1] -= 0.33;
            let after = measure(&bp);
            let delta = math::sub(after[6], before[6]);
            assert!(math::len(delta) > 0.03);
            for (p, q) in before.into_iter().zip(after) {
                assert!(math::distance(math::sub(q, p), delta) < 1e-5, "{form:?} face detached");
            }
            bp.validate().unwrap();
            let restored = CreatureBlueprint::from_json(&serde_json::to_string(&bp).unwrap()).unwrap();
            assert_eq!(restored.digest(), bp.digest());
        }
    }

    #[test]
    fn standalone_fpart_export_and_inspect_report_frame_and_embed() {
        let dir = std::env::temp_dir().join(format!(
            "fc-parts-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let lib_root = dir.join("lib");
        let fpart_path = dir.join("horn.fpart");
        let export_opts = Options {
            starter: Some("kilnivore".into()),
            part_id: Some(7),
            export: Some(fpart_path.clone()),
            library: Some(lib_root.clone()),
            ..Default::default()
        };
        assert!(matches!(prepare(&export_opts, false, &StudioTheme::default()).unwrap(), Launch::Done));
        assert!(fpart_path.is_file());
        assert!(!lib_root.join("Parts").exists(), "standalone --export .fpart must not create Parts/");

        let loaded = bevy_ferracotta::open_part(&fpart_path).unwrap();
        let raw = serde_json::to_string(&loaded).unwrap();
        assert!(raw.contains("embed_depth"));
        let inspect_opts = Options {
            input: Some(fpart_path.clone()),
            inspect: true,
            library: Some(lib_root.clone()),
            ..Default::default()
        };
        assert!(matches!(prepare(&inspect_opts, false, &StudioTheme::default()).unwrap(), Launch::Done));
        // Also verify standalone `.fpart` export from a creature card with source meshes (`source.is_some()`).
        let pip_card = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/creatures/Pip.png");
        let pip_fpart = dir.join("pip_part.fpart");
        let pip_export = Options {
            input: Some(pip_card),
            part_id: Some(1),
            export: Some(pip_fpart.clone()),
            library: Some(lib_root.clone()),
            ..Default::default()
        };
        assert!(matches!(prepare(&pip_export, false, &StudioTheme::default()).unwrap(), Launch::Done));
        assert!(pip_fpart.is_file());
        assert!(!lib_root.join("Parts").exists(), "card --export .fpart must not populate Parts/");

        let family_path = dir.join("pip.json");
        let copy = Options {
            input: pip_export.input.clone(),
            export: Some(family_path),
            library: Some(lib_root.clone()),
            ..Default::default()
        };
        assert!(matches!(prepare(&copy, false, &StudioTheme::default()).unwrap(), Launch::Done));
        assert!(!lib_root.join("Parts").exists(), "exporting a card must not archive raw parts");
        // Creature inspect JSON also includes `frame` on every attachment.
        let bp = ferracotta_core::CreatureBlueprint::preset_kilnivore();
        let report = inspect(&bp, ferracotta_core::CreatureFormId::AdultFemale);
        assert!(report["attachments"].as_array().unwrap().iter().all(|a| a.get("frame").is_some()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preflight_validates_parents_overwrites_library_file_and_showcase_before_mutating() {
        let dir = std::env::temp_dir().join(format!(
            "fc-parts-preflight-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let lib_root = dir.join("lib");

        // Regular file as --library is rejected.
        let bad_lib = dir.join("not_a_dir.txt");
        std::fs::write(&bad_lib, b"x").unwrap();
        let lib_err = prepare(
            &Options { list: true, library: Some(bad_lib), ..Default::default() },
            false,
            &StudioTheme::default(),
        )
        .err()
        .unwrap();
        assert!(lib_err.contains("not a directory"), "{lib_err}");

        // Missing parent on --export and --bundle fails preflight without creating Parts/.
        let pip_card = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/creatures/Pip.png");
        assert!(pip_card.is_file(), "Pip must ship with the CLI");
        let missing_parent = format!("Parent directory {} does not exist", dir.join("missing_parent").display());
        let missing_export = Options {
            input: Some(pip_card.clone()),
            export: Some(dir.join("missing_parent/out.png")),
            library: Some(lib_root.clone()),
            ..Default::default()
        };
        assert_eq!(prepare(&missing_export, false, &StudioTheme::default()).err().unwrap(), missing_parent);
        assert!(!lib_root.join("Parts").exists());

        let missing_bundle = Options {
            input: Some(pip_card.clone()),
            bundle: Some(dir.join("missing_parent/out_bundle")),
            library: Some(lib_root.clone()),
            ..Default::default()
        };
        assert_eq!(prepare(&missing_bundle, false, &StudioTheme::default()).err().unwrap(), missing_parent);
        assert!(!lib_root.join("Parts").exists());

        // Non-empty showcase folder fails preflight before mutating library.
        let non_empty = dir.join("non_empty_showcase");
        std::fs::create_dir_all(&non_empty).unwrap();
        std::fs::write(non_empty.join("existing.txt"), b"hi").unwrap();
        let showcase_err = prepare(
            &Options {
                input: Some(pip_card),
                showcase: Some(non_empty),
                library: Some(lib_root.clone()),
                ..Default::default()
            },
            false,
            &StudioTheme::default(),
        );
        assert_eq!(showcase_err.err().as_deref(), Some("Choose an empty showcase folder"));
        assert!(!lib_root.join("Parts").exists());

        // --sheet refuses overwrite & missing parent, and --apply on a directory fails with path.
        let existing_sheet = dir.join("exists.png");
        std::fs::write(&existing_sheet, b"old").unwrap();
        let overwrite = prepare(
            &Options {
                starter: Some("blank".into()),
                sheet: Some(existing_sheet.clone()),
                library: Some(lib_root.clone()),
                ..Default::default()
            },
            false,
            &StudioTheme::default(),
        );
        assert_eq!(
            overwrite.err().unwrap(),
            format!("Choose a new destination. {} already exists", existing_sheet.display())
        );
        assert_eq!(std::fs::read(&existing_sheet).unwrap(), b"old");

        let apply_dir_err = prepare(
            &Options {
                starter: Some("blank".into()),
                apply: Some(dir.clone()),
                library: Some(lib_root),
                ..Default::default()
            },
            false,
            &StudioTheme::default(),
        )
        .err()
        .unwrap();
        assert!(apply_dir_err.contains("not a file"), "{apply_dir_err}");

        // Reserved Windows names and trailing slashes rejected cleanly.
        assert!(validate_output_name(Path::new("out.png/"), false).is_err());
        assert!(validate_output_name(Path::new("CON.json"), false).is_err());
        assert!(validate_output_name(Path::new("NUL.png"), false).is_err());
        assert!(validate_output_name(Path::new("LPT1.fpart"), false).is_err());
        assert!(validate_output_name(Path::new("bad. "), false).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
