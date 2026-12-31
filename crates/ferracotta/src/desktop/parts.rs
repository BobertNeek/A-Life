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
    pub fn at(&mut self, raw: &str) -> Result<(), String> {
        reject(self.socket.is_some(), "Use --at once per --attach")?;
        let values = raw.split(',').collect::<Vec<_>>();
        let fail = "--at expects SEGMENT,T,X,Y,Z, for example 3,1,0.6,1,-0.2";
        let [index, t, x, y, z] = values[..] else { return Err(fail.into()) };
        let num = |s: &str| s.parse::<f32>().ok().filter(|v| v.is_finite()).ok_or(fail);
        let (t, dir) = (num(t)?, [num(x)?, num(y)?, num(z)?]);
        reject(
            !(0.0..=1.).contains(&t) || dir.iter().all(|&c| c.abs() < 1e-5),
            "Use a segment fraction between 0 and 1 and a nonzero direction",
        )?;
        self.socket = Some((index.parse().map_err(|_| fail)?, t, dir));
        Ok(())
    }

    fn operation(&self, bp: &CreatureBlueprint) -> Value {
        let n = ferracotta_core::SpineSdf::from_blueprint(bp).nodes().len();
        let (segment, t, direction) = self.socket.unwrap_or((n.saturating_sub(2) as u8, 1., [0.68, 0.84, -0.19]));
        json!({"op":"attach","part":self.id,"symmetry":self.symmetry,"at":{"segment":segment,"t":t,"direction":direction}})
    }
}

pub(super) fn read_limited(path: &Path, limit: u64, too_large: &str, check_file: bool) -> Result<Vec<u8>, String> {
    use std::io::Read;
    if check_file {
        let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        reject(!meta.is_file(), &format!("{} is not a file", path.display()))?;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(limit + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    reject(bytes.len() as u64 > limit, too_large)?;
    Ok(bytes)
}

pub(super) fn apply(
    bp: &CreatureBlueprint,
    o: &Options,
    lib: &PartLibrary,
) -> Result<ferracotta_core::edit::Edited, String> {
    use std::io::Read;
    const MAX: u64 = ferracotta_core::edit::MAX_PROGRAM_BYTES as u64;
    let data = match &o.apply {
        Some(p) if p.as_os_str() == "-" => {
            let mut buf = vec![];
            std::io::stdin().take(MAX + 1).read_to_end(&mut buf).map_err(|e| format!("{} • {e}", p.display()))?;
            reject(buf.len() as u64 > MAX, "Edit program exceeds 2 MiB")?;
            buf
        }
        Some(p) => read_limited(p, MAX, "Edit program exceeds 2 MiB", true)?,
        None => {
            let ops: Vec<_> = o.add.iter().map(|p| p.operation(bp)).collect();
            serde_json::to_vec(&json!({"version":1,"form":o.form,"operations":ops})).map_err(|e| e.to_string())?
        }
    };
    let examples = samples();
    ferracotta_core::edit::apply(bp, &data, |id| {
        if o.apply.is_none() && suffix(Path::new(id)) == "fpart" {
            bevy_ferracotta::open_part(Path::new(id))
        } else {
            examples.resolve(id, lib).map_err(|e| format!("Unknown part '{id}' • {e} • use --list-parts"))
        }
    })
    .map_err(|e| e.message)
}

pub(super) fn read_json_limited<T: serde::de::DeserializeOwned>(
    path: &Path,
    limit: u64,
    msg: &str,
    file: bool,
) -> Result<T, String> {
    let bytes = read_limited(path, limit, msg, file)?;
    serde_json::from_slice(bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&bytes))
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) fn create_synced(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::File::create_new(path).and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
}
pub(super) fn suffix(path: &Path) -> String {
    path.extension().unwrap_or_default().to_string_lossy().to_ascii_lowercase()
}

pub(super) fn is_model(path: &Path) -> bool {
    matches!(suffix(path).as_str(), "blend" | "glb" | "gltf" | "obj" | "fbx")
}

pub(super) fn strip_trailing_seps(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let t = raw.trim_end_matches(['/', '\\']);
    if t.is_empty() || t.ends_with(':') || t.len() == raw.len() {
        path.to_path_buf()
    } else {
        t.into()
    }
}

pub(super) fn validate_output_name(path: &Path, is_dir_target: bool) -> Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    reject(raw.is_empty(), "Output path must not be empty")?;
    reject(
        !is_dir_target && (raw.ends_with('/') || raw.ends_with('\\')),
        &format!("Output path {} must name a file, not a directory", path.display()),
    )?;
    let clean = if is_dir_target { strip_trailing_seps(path) } else { path.to_path_buf() };
    let name = clean.file_name().ok_or_else(|| format!("Invalid output path {}", path.display()))?.to_string_lossy();
    reject(
        name.ends_with('.') || name.ends_with(' '),
        &format!("Output name {} must not end with a dot or space", path.display()),
    )?;
    let upper = name.split('.').next().unwrap_or(&name).to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && matches!(upper.as_bytes()[3], b'1'..=b'9'));
    reject(reserved, &format!("Output name {} uses a reserved Windows device name", path.display()))?;
    Ok(clean)
}

pub(super) fn path_exists_any(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

fn check_parent(clean: &Path) -> Result<(), String> {
    if let Some(p) = clean.parent().filter(|p| !p.as_os_str().is_empty()) {
        reject(!p.is_dir(), &format!("Parent directory {} does not exist", p.display()))?;
    }
    Ok(())
}

pub(super) fn check_output_preflight(path: &Path, is_dir_target: bool) -> Result<PathBuf, String> {
    let clean = validate_output_name(path, is_dir_target)?;
    check_parent(&clean)?;
    reject(path_exists_any(&clean)?, &format!("Choose a new destination. {} already exists", clean.display()))?;
    Ok(clean)
}

pub(super) fn check_showcase_preflight(path: &Path) -> Result<(), String> {
    let clean = validate_output_name(path, true)?;
    match std::fs::symlink_metadata(&clean) {
        Ok(meta) => {
            let nonempty = !meta.is_dir()
                || std::fs::read_dir(&clean).map_err(|e| format!("{}: {e}", clean.display()))?.next().is_some();
            reject(nonempty, "Choose an empty showcase folder")
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => check_parent(&clean),
        Err(e) => Err(format!("{}: {e}", clean.display())),
    }
}

fn temp_sibling(path: &Path, tag: &str) -> Result<PathBuf, String> {
    let nanos =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
    Ok(path.with_file_name(format!(".{tag}-{}-{nanos}", std::process::id())))
}

pub(super) fn write_dir_atomic(
    dest: &Path,
    tag: &str,
    exists_msg: &str,
    fill: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    let dest = check_output_preflight(dest, true)?;
    let tmp = temp_sibling(&dest, tag)?;
    std::fs::create_dir(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let res = (|| {
        fill(&tmp)?;
        reject(path_exists_any(&dest)?, exists_msg)?;
        std::fs::rename(&tmp, &dest).map_err(|e| format!("{}: {e}", dest.display()))
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    Ok(dest)
}

pub(super) fn write_new_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    check_output_preflight(path, false)?;
    let tmp = temp_sibling(path, "ferracotta-tmp")?;
    let exists_err = || format!("Choose a new destination. {} already exists", path.display());
    let res = (|| {
        create_synced(&tmp, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        match std::fs::hard_link(&tmp, path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(exists_err()),
            Err(_) => {
                reject(path_exists_any(path)?, &exists_err())?;
                std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
            }
        }
    })();
    let _ = std::fs::remove_file(&tmp);
    res
}

pub(super) fn validated_root(custom: Option<PathBuf>, desktop: bool) -> Result<PathBuf, String> {
    let dir = custom
        .or_else(|| std::env::var_os("FERRACOTTA_HOME").filter(|v| !v.is_empty()).map(PathBuf::from))
        .or_else(|| {
            let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
            desktop
                .then(|| std::env::var_os(home).filter(|v| !v.is_empty()).map(|p| PathBuf::from(p).join("Ferracotta")))
                .flatten()
        })
        .unwrap_or_else(|| PathBuf::from("."));
    reject(
        std::fs::symlink_metadata(&dir).is_ok_and(|m| !m.is_dir()),
        &format!("Library path {} is not a directory", dir.display()),
    )?;
    Ok(dir)
}

pub(super) fn list(lib: &PartLibrary, query: &str) -> Result<Value, String> {
    let (mut rows, mut warnings, q) = (vec![], vec![], query.to_lowercase());
    let mut add = |d: &PartDescriptor, src: &str, kind: &str| {
        if [d.id.as_str(), d.display_name.as_str(), d.category.as_str(), kind]
            .iter()
            .any(|s| s.to_lowercase().contains(&q))
        {
            rows.push(json!({"id":d.id,"name":d.display_name,"category":d.category,"source":src,"role":d.default_role,"symmetry":d.default_symmetry,"type":kind}));
        }
    };
    fn tag_kind<'a>(item: &'a PartBlueprint, fallback: &'a str) -> &'a str {
        item.part.design.tag.as_ref().map_or(fallback, |t| t.kind.as_str())
    }
    for d in PartCatalog::starter_library().iter() {
        add(d, "catalog", &d.display_name);
    }
    for (id, item) in samples().parts()? {
        add(&item.descriptor(id), "sample", tag_kind(item, "Sample"));
    }
    lib.visit(|r| match r {
        Ok(item) => add(&item.descriptor(&item.key()), "library", tag_kind(&item, "Saved")),
        Err(e) => warnings.push(e),
    })?;
    rows.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));
    Ok(json!({"parts":rows,"warnings":warnings}))
}

fn active(f: &CreatureBlueprint, form: CreatureFormId) -> &CreatureBlueprint {
    let Some(v) = &f.variants else { return f };
    match form {
        CreatureFormId::AdultFemale => f,
        CreatureFormId::Baby => &v.baby,
        CreatureFormId::Pregnant => &v.pregnant,
        CreatureFormId::AdultMale => &v.male,
        CreatureFormId::Elder => &v.elder,
    }
}

pub(super) fn inspect(family: &CreatureBlueprint, form: CreatureFormId) -> Value {
    let bp = active(family, form);
    let rig = bp.design.rig.as_ref().map_or(Value::Null, |r| {
        let clips: Vec<_> = r.animations.iter().map(|c| json!({"name":c.name,"keys":c.keys.iter().map(|k|k.time).collect::<Vec<_>>()})).collect();
        json!({"bones":r.bones,"vertices":r.skin.len(),"faces":bp.design.source.as_ref().map(|s|s.triangles.len()),"clips":clips})
    });
    let parts: Vec<_> = bp.attachments.iter().map(|a| json!({"id":a.id,"part":a.part_id,"role":a.role,"anchor":a.anchor,"symmetry":a.symmetry,"scale":a.scale,"rotation_xyz":a.rotation_xyz,"tag":a.design.tag,"region":bp.design.region(a),"morph":a.design.morph,"pigment":a.design.pigment,"surface":a.design.surface,"frame":a.design.frame,"flipped":a.design.flipped,"limb":a.limb_chain,"joint_directions":a.design.joint_directions,"tip_profile":a.design.tip_profile,"vertices":a.design.source.as_ref().map(|s|s.vertices.len()),"segments":a.limb_chain.as_ref().map(|c|c.segments.len())})).collect();
    json!({"ok":true,"schema":bp.schema_version,"name":bp.name,"digest":family.digest_hex(),"form":form,"coat":bp.coat,"rig":rig,"forms":if family.variants.is_some(){5}else{1},"core":bp.core,"body_vertices":bp.design.source.as_ref().map(|s|s.vertices.len()),"attachments":parts})
}

pub(super) fn selected(bp: &CreatureBlueprint, id: Option<u32>) -> Result<PartBlueprint, String> {
    match id {
        Some(id) => {
            let a = bp.attachments.iter().find(|a| a.id == id).ok_or("Unknown attachment ID • use --inspect")?;
            PartBlueprint::selected(&format!("{} • {}", bp.name, a.part_id), bp, a)
        }
        None => PartBlueprint::from_body(bp),
    }
    .map_err(|e| e.to_string())
}

pub(super) fn bundle(
    bp: &CreatureBlueprint,
    form: CreatureFormId,
    dest: &Path,
    style: &StudioTheme,
) -> Result<(), String> {
    write_dir_atomic(dest, "ferracotta", "Choose an unused output directory", |tmp| {
        for name in ["creature.json", "card.png"] {
            save_blueprint_with_theme(bp, &tmp.join(name), style)?;
        }
        let sel = active(bp, form);
        bevy_ferracotta::save_blueprint(sel, &tmp.join("rig.glb"))?;
        std::fs::write(tmp.join("views.png"), view_sheet_with_theme(sel, 384, style)?).map_err(|e| e.to_string())?;
        std::fs::write(tmp.join("manifest.json"), inspect(bp, form).to_string()).map_err(|e| e.to_string())
    })
    .map(|_| ())
}

pub(super) struct StartLaunch {
    pub family: Box<CreatureBlueprint>,
    pub save: PathBuf,
    pub queued: Option<PathBuf>,
    pub form: CreatureFormId,
    pub receipt: Option<Value>,
    pub proposal: Option<Box<import::Proposal>>,
}

pub(super) fn prepare(o: &Options, desktop: bool, style: &StudioTheme) -> Result<Option<StartLaunch>, String> {
    use bevy_ferracotta::{editor::blender::Imported, open_blueprint, save_part};
    let dir = validated_root(o.library.clone(), desktop)?;
    let lib = PartLibrary::new(&dir).with_theme(*style);
    if o.list {
        println!("{}", list(&lib, o.query.as_deref().unwrap_or(""))?);
        return Ok(None);
    }
    if o.schema {
        let mut guide = ferracotta_core::edit::guide();
        (guide["starters"], guide["commands"], guide["model_import"]) =
            (json!(starter_ids()), json!(HELP), import::guide());
        println!("{guide}");
        return Ok(None);
    }
    for (opt, is_dir) in
        [(&o.export, false), (&o.sheet, false), (&o.capture, false), (&o.plan_out, false), (&o.bundle, true)]
    {
        if let Some(p) = opt {
            check_output_preflight(p, is_dir)?;
        }
    }
    if let Some(p) = &o.showcase {
        check_showcase_preflight(p)?;
    }
    let outputs = o.outputs();
    let (has_output, scripted) = (outputs.iter().any(Option::is_some), o.apply.is_some() || !o.add.is_empty());
    if let Some(p) = o.input.as_deref().filter(|p| suffix(p) == "fpart" && o.inspect) {
        let bad = has_output || scripted || o.form.is_some();
        reject(bad, "Use --attach FILE.fpart with a creature to edit or export it")?;
        let item = bevy_ferracotta::open_part(p)?;
        let embed = if let AttachmentAnchor::SdfSurface { embed_depth, .. } = item.part.anchor {
            Some(embed_depth)
        } else {
            None
        };
        let v = item.part.design.source.as_ref().map(|s| s.vertices.len());
        println!(
            "{}",
            json!({"ok":true,"name":item.name,"id":item.key(),"category":item.category(),"tag":item.part.design.tag,"part":item.part.part_id,"scale":item.part.scale,"symmetry":item.part.symmetry,"role":item.part.role,"frame":item.part.design.frame,"embed_depth":embed,"limb":item.part.limb_chain,"vertices":v})
        );
        return Ok(None);
    }
    let headless = o.smoke || o.inspect || has_output;
    let deferred = !(headless
        || scripted
        || o.mode.is_some()
        || o.clean
        || o.review
        || o.plan_in.is_some()
        || o.plan_out.is_some());
    let source = o.input.as_deref().filter(|_| !deferred);
    let (model, part_out) = (source.is_some_and(is_model), o.export.as_deref().is_some_and(|p| suffix(p) == "fpart"));
    let model_part = model
        && (o.mode.as_deref() == Some("part") || part_out && o.part_id.is_none() && o.mode.is_none() && !scripted);
    let proposal = source.filter(|_| model).map(|p| import::prepare(p, model_part, o)).transpose()?;
    if let Some((draft, plan)) = &proposal {
        if let Some(dest) = &o.plan_out {
            import::write_plan(dest, plan)?;
            return Ok(None);
        }
        if o.review {
            return Ok(Some(StartLaunch {
                family: Box::default(),
                save: dir.join("creature_blueprint.json"),
                queued: None,
                form: CreatureFormId::AdultFemale,
                receipt: None,
                proposal: Some(Box::new((draft.clone(), plan.clone()))),
            }));
        }
    }
    if let Some((draft, plan)) = proposal.as_ref().filter(|(_, p)| p.mode == ferracotta_core::ImportMode::Part) {
        let bad = outputs[1..].iter().any(Option::is_some)
            || (o.export.is_some() && !part_out)
            || scripted
            || o.part_id.is_some();
        reject(bad, "A single part can be saved to .fpart or opened with --review")?;
        let save_lib = !o.dry && !o.inspect;
        let Imported::Part(item) = (if save_lib { lib.commit_import(draft, plan)? } else { draft.resolve(plan)? })
        else {
            unreachable!()
        };
        if let Some(p) = &o.export {
            save_part(&item, p)?;
        }
        let v = item.part.design.source.as_ref().map(|s| s.vertices.len());
        println!(
            "{}",
            json!({"ok":true,"name":item.name,"tag":item.part.design.tag,"id":item.key(),"saved":save_lib,"vertices":v})
        );
        return Ok(None);
    }
    let mut bp = match (source, &proposal) {
        (Some(_), Some((draft, plan))) => {
            let Imported::Creature(mut data) = draft.resolve(plan)? else { unreachable!() };
            data.auto_generate_variants();
            *data
        }
        (Some(path), None) => open_blueprint(path).map_err(|e| format!("Could not open {} • {e}", path.display()))?,
        (None, _) => {
            let id = o.starter.as_deref().unwrap_or("kilnivore");
            CreatureBlueprint::starter(id)
                .map(Ok)
                .or_else(|| samples().ids().any(|n| n == id).then(|| samples().open(id)))
                .unwrap_or_else(|| Err(format!("Choose a starter from {}", starter_ids().join(", "))))?
        }
    };
    if bp.variants.is_none() {
        bp.auto_generate_variants();
    }
    let (mut form, mut aliases, mut keep) =
        (o.form.unwrap_or(CreatureFormId::AdultFemale), std::collections::BTreeMap::new(), vec![]);
    if scripted {
        let edited = apply(&bp, o, &lib)?;
        (form, bp, aliases, keep) = (edited.form, edited.blueprint, edited.aliases, edited.parts);
    }
    bp.validate().map_err(|e| e.to_string())?;
    let subject = active(&bp, form);
    let extracted = part_out.then(|| selected(subject, o.part_id)).transpose()?;
    let mut ids = vec![];
    if !o.dry && !o.inspect {
        if let Some((draft, plan)) = &proposal {
            lib.commit_import(draft, plan)?;
        }
        for item in &keep {
            ids.push(lib.keep(item)?);
        }
    }
    if let Some(path) = &o.export {
        if let Some(item) = extracted {
            save_part(&item, path)?;
        } else {
            let output = if matches!(suffix(path).as_str(), "blend" | "glb") { subject } else { &bp };
            save_blueprint_with_theme(output, path, style)
                .map_err(|e| format!("Could not write {} • {e}", path.display()))?;
        }
    }
    if let Some(path) = &o.bundle {
        bundle(&bp, form, path, style)?;
    }
    if let Some(path) = &o.sheet {
        write_new_atomic(path, &view_sheet_with_theme(subject, 384, style)?)?;
    }
    let receipt = (headless || scripted || o.mode.is_some() || o.plan_in.is_some()).then(|| {
        let mut report = inspect(&bp, form);
        (report["aliases"], report["stored_parts"], report["dry_run"]) = (json!(aliases), json!(ids), json!(o.dry));
        if let Some(path) = outputs.iter().find_map(|p| *p) {
            report["output"] = json!(path.to_string_lossy());
        }
        report
    });
    let auto_win = o.capture.is_some() || o.showcase.is_some() || o.smoke;
    if !auto_win {
        if let Some(report) = &receipt {
            println!("{report}");
            return Ok(None);
        }
    }
    let save = if auto_win && o.library.is_none() {
        PathBuf::from("creature_blueprint.json")
    } else {
        dir.join("creature_blueprint.json")
    };
    Ok(Some(StartLaunch {
        family: Box::new(bp),
        save,
        queued: o.input.clone().filter(|_| deferred),
        form,
        receipt,
        proposal: None,
    }))
}
