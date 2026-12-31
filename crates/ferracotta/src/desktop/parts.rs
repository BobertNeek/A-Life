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

}
