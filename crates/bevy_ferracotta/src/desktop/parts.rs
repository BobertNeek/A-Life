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
            Box::new(std::fs::File::open(path).map_err(|e| format!("{} • {e}", path.display()))?)
        };
        reader.take(MAX + 1).read_to_end(&mut data).map_err(|e| e.to_string())?;
        if data.len() as u64 > MAX {
            return Err("Edit program exceeds 2 MiB".into());
        }
    } else {
        let ops: Vec<_> = options.add.iter().map(|p| p.operation(bp)).collect();
        data = serde_json::to_vec(&json!({"version":1,"form":options.form,"operations":ops}))
            .map_err(|e| e.to_string())?;
    }
    ferracotta_core::edit::apply(bp, &data, |id| {
        if options.apply.is_none() && suffix(Path::new(id)) == "fpart" {
            bevy_ferracotta::open_part(Path::new(id))
        } else {
            lib.open(id).map_err(|e| format!("Unknown part '{id}' • {e} • use --list-parts"))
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
                "surface":a.design.surface,"flipped":a.design.flipped,"limb":a.limb_chain,
                "vertices":a.design.source.as_ref().map(|s|s.vertices.len()),
                "segments":a.limb_chain.as_ref().map(|c|c.segments.len())
            })
        })
        .collect();
    json!({"ok":true,"schema":bp.schema_version,"name":bp.name,"digest":family.digest_hex(),"form":form,"coat":bp.coat,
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
    let tmp = dest.with_file_name(format!(
        ".ferracotta-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()
    ));
    fs::create_dir(&tmp).map_err(|e| e.to_string())?;
    let names = ["creature.json", "card.png", "rig.glb", "views.png", "manifest.json"];
    let result = (|| {
        for name in &names[..2] {
            save_blueprint_with_theme(bp, &tmp.join(name), style)?;
        }
        let selected = active(bp, form);
        bevy_ferracotta::save_blueprint(selected, &tmp.join(names[2]))?;
        fs::write(tmp.join(names[3]), view_sheet_with_theme(selected, 384, style)?).map_err(|e| e.to_string())?;
        fs::write(tmp.join(names[4]), inspect(bp, form).to_string()).map_err(|e| e.to_string())?;
        if dest.try_exists().map_err(|e| e.to_string())? {
            return Err("Choose an unused output directory".into());
        }
        fs::rename(&tmp, dest).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        for name in &names {
            let _ = fs::remove_file(tmp.join(name));
        }
        let _ = fs::remove_dir(tmp);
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
    let dir = root(options.library.clone(), desktop);
    let lib = PartLibrary::new(&dir).with_theme(*style);
    if options.list {
        println!("{}", list(&lib, options.query.as_deref().unwrap_or(""))?);
        return Ok(Launch::Done);
    }
    if options.schema {
        let mut guide = ferracotta_core::edit::guide();
        guide["starters"] = json!(ferracotta_core::STARTERS.map(|s| s.id));
        guide["commands"] = json!(HELP);
        guide["model_import"] = import::guide();
        println!("{guide}");
        return Ok(Launch::Done);
    }
    let outputs = [options.export.as_ref(), options.sheet.as_ref(), options.capture.as_ref(), options.bundle.as_ref()];
    for p in outputs.into_iter().flatten() {
        if p.try_exists().map_err(|e| e.to_string())? {
            return Err(format!("Choose a new destination. {} already exists", p.display()));
        }
    }
    if let Some(p) = options.input.as_deref().filter(|p| suffix(p) == "fpart" && options.inspect) {
        if outputs.iter().any(|p| p.is_some())
            || options.apply.is_some()
            || !options.add.is_empty()
            || options.form.is_some()
        {
            return Err("Use --attach FILE.fpart with a creature to edit or export it".into());
        }
        let item = bevy_ferracotta::open_part(p)?;
        println!(
            "{}",
            json!({"ok":true,"name":item.name,"id":item.key(),"category":item.category(),
            "tag":item.part.design.tag,"part":item.part.part_id,"scale":item.part.scale,
            "symmetry":item.part.symmetry,"role":item.part.role,"limb":item.part.limb_chain,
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
        let Imported::Part(item) = (if options.dry { draft.resolve(plan)? } else { lib.commit_import(draft, plan)? })
        else {
            unreachable!()
        };
        if let Some(p) = &options.export {
            save_part(&item, p)?;
        }
        println!(
            "{}",
            json!({"ok":true,"name":item.name,"tag":item.part.design.tag,"id":item.key(),"saved":!options.dry,"vertices":item.part.design.source.as_ref().map(|s|s.vertices.len())})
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
        CreatureBlueprint::starter(id)
            .ok_or_else(|| format!("Choose a starter from {}", ferracotta_core::STARTERS.map(|s| s.id).join(", ")))?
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
    if !options.dry {
        if let Some((draft, plan)) = &proposal {
            lib.commit_import(draft, plan)?;
        }
        if source.is_some()
            && !deferred
            && (!model || scripted)
            && (scripted || options.export.is_some() || options.bundle.is_some() || options.mode.is_some())
        {
            lib.collect(&bp)?;
        }
        for item in &keep {
            ids.push(lib.keep(item)?);
        }
    }
    if let Some(path) = &options.export {
        if let Some(item) = extracted {
            ids.push(lib.keep(&item)?);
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
        let mut file =
            std::fs::OpenOptions::new().create_new(true).write(true).open(path).map_err(|e| e.to_string())?;
        use std::io::Write;
        file.write_all(&view_sheet_with_theme(subject, 384, style)?).map_err(|e| e.to_string())?;
    }
    let receipt = if headless || scripted || options.mode.is_some() || options.plan_in.is_some() {
        let mut report = inspect(&bp, form);
        report["aliases"] = json!(aliases);
        report["stored_parts"] = json!(ids);
        report["dry_run"] = json!(options.dry);
        if let Some(path) = outputs.iter().find_map(|p| *p) {
            report["output"] = json!(path);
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
