//! Window, command-line and capture entry points shared by the installed app and example.
use std::path::PathBuf;
#[path = "desktop/appearance.rs"]
mod appearance;
#[path = "desktop/import.rs"]
mod import;
#[path = "desktop/parts.rs"]
mod parts;

use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
};
use bevy_ferracotta::{
    editor::{ImportReview, RigView, StudioCloseGuard, StudioSamples},
    CreatureAnimationDriver, CreatureBlueprintComponent, FerracottaEditorPlugin, StudioCreatureRoot, StudioFormBank,
    StudioOrbitCamera, StudioSession, StudioState, StudioTab, StudioTemplate, StudioTheme, StudioTool, COAT_THEMES,
};
use ferracotta_core::{
    AnimationActivity, AttachmentAnchor, CreatureBlueprint, CreatureFormId, ModularAttachment, PartRole, SymmetryMode,
};

fn reject(bad: bool, msg: &str) -> Result<(), String> {
    if bad {
        Err(msg.to_string())
    } else {
        Ok(())
    }
}

fn samples() -> StudioSamples {
    StudioSamples::new(&[
        ("pip", include_bytes!("../assets/creatures/Pip.png")),
        ("bramble", include_bytes!("../assets/creatures/Bramble.png")),
        ("ochre", include_bytes!("../assets/creatures/Ochre.png")),
        ("forest", include_bytes!("../assets/creatures/Forest.png")),
        ("nova", include_bytes!("../assets/creatures/Nova.png")),
        ("riptide", include_bytes!("../assets/creatures/Riptide.png")),
        ("caldera", include_bytes!("../assets/creatures/Caldera.png")),
    ])
    .with_curated_part_pack(include_bytes!("../assets/parts.json"))
}

fn starter_ids() -> Vec<&'static str> {
    ferracotta_core::STARTERS.iter().map(|s| s.id).chain(samples().ids()).collect()
}

#[derive(Resource)]
struct SmokeGuard(u32);

#[derive(Resource, Default)]
struct CaptureGuard {
    path: PathBuf,
    warmup_frames: u32,
    timeout_frames: u32,
    requested: bool,
    captured: bool,
    post_frames: u32,
}

#[derive(Resource)]
struct ShowcaseRunner {
    out_dir: PathBuf,
    step: usize,
    wait_frames: u32,
    ready_wait: u32,
}

const SHOWCASE_SHOTS: [(usize, u32, &str); 21] = [
    (1, 8, "01_sculpt_sdf_fur.png"),
    (3, 8, "02_paint_panda_fur.png"),
    (5, 8, "03_paint_viper_scales.png"),
    (7, 8, "04_form_pregnant_fur.png"),
    (9, 8, "05_form_baby_fur.png"),
    (11, 14, "06_form_elder_fur.png"),
    (13, 9, "07_wave_detail.png"),
    (15, 9, "08_half_blink.png"),
    (17, 9, "09_closed_lids.png"),
    (19, 9, "10_portrait.png"),
    (21, 9, "11_rotate.png"),
    (23, 9, "12_morph.png"),
    (25, 9, "13_spine.png"),
    (27, 9, "14_sculptiary.png"),
    (29, 9, "15_drive.png"),
    (31, 10, "16_kilnivore.png"),
    (33, 10, "17_palms_up.png"),
    (35, 10, "18_controls.png"),
    (38, 10, "19_preview.png"),
    (40, 10, "20_legs.png"),
    (42, 10, "21_cancel.png"),
];

fn is_valid_png(path: &std::path::Path) -> bool {
    let Ok(bytes) = std::fs::read(path) else { return false };
    bytes.len() >= 33
        && bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        && bytes[bytes.len() - 12..].windows(4).any(|w| w == b"IEND")
}

const HELP: &str = "\
Ferracotta Studio
  ferracotta [FILE] [OPTIONS]

Open a creature card (.png), a family (.json) or a trusted model (.blend, .glb, .gltf, .obj or .fbx).
Model import and .blend export require Blender.

  --open FILE             Open this file instead of a starter
  --starter PLAN          kilnivore (default), pip, bramble, ripple, ochre, forest,
                          nova, riptide, caldera, blank, biped, quadruped, serpent or glider
  --export FILE           Write .json, .png, .fpart, .glb or .blend, then exit
  --bundle DIR            New folder with JSON, editable card, rigged GLB and CPU views
  --sheet FILE.png        Four-view CPU preview without a graphics device
  --list-parts            Print catalog, example and saved parts as JSON
  --search WORD           Filter the part list by name, category or ID
  --schema                Describe the JSON editing protocol and give an example
  --inspect               Validate and print JSON details, digest and attachment IDs
  --form FORM             Form for --inspect, --attach or output. Use form inside edits
  --apply FILE|-          Apply a versioned edit program from a file or stdin
                          See --schema operations.rig for bones, meshes and weights
  --dry-run               Check and preview edits in JSON without writing anything
  --attach ID             Place a catalog ID, saved key, or .fpart file (repeatable)
  --at SEG,T,X,Y,Z        Spine segment, fraction and direction for the last part
  --single                Place the last part without a mirror
  --part-id ID            Extract a selected attachment with --export NAME.fpart
  --as part|creature      Import mode for a model (interactive default asks)
  --review                Open import review, optionally with --capture
  --plan-out FILE.json    Write suggested part labels and face groups without importing
  --plan-in FILE.json     Reuse edited labels and face assignments for this exact model
  --label NAME            Name for --as part
  --category GROUP        Category for --as part (see --schema)
  --type KIND             Suggested or custom type for --as part
  --pair | --no-pair      Default mirror behavior for a reusable part
  --library ROOT          Directory containing Parts and Sculptiary
  --template DIR          Preview a game menu and its part limits, without saving
  --theme SET|FILE        kiln (default), neutral or custom theme JSON
  --print-theme           Print editable theme JSON without starting a window
  --icons SET|DIR         kilnivore, neutral or a directory of PNG replacements
  --list-icons            List built-in sets and valid icon keys as JSON
  --export-icons DIR      Extract the built-in set as editable PNG masks
  --view VIEW             front, three-quarter, side, back or degrees from front
  --pose ACTIVITY         Fixed activity for --capture, e.g. signaling
  --time SECONDS          Fixed pose clock for --capture
  --capture FILE.png      Save a hidden-window screenshot, then exit
  --capture-showcase DIR  Capture the example poses in a new or empty directory
  --size WIDTHxHEIGHT     Window size, default 1280x760
  --clean                 Hide the editor controls
  --rig-view PANEL        Open the Rig workspace at joints, mesh, weights, pose, finish, reduce or clips
  --smoke                 Render six hidden frames, then exit
  -h, --help              Print this help and exit
  --version               Print the application version and exit";

#[derive(Default, Debug)]
struct Options {
    input: Option<PathBuf>,
    library: Option<PathBuf>,
    template: Option<PathBuf>,
    theme: Option<PathBuf>,
    icons: Option<PathBuf>,
    print_theme: bool,
    list_icons: bool,
    export_icons: Option<PathBuf>,
    mode: Option<String>,
    review: bool,
    plan_out: Option<PathBuf>,
    plan_in: Option<PathBuf>,
    label: Option<String>,
    category: Option<String>,
    kind: Option<String>,
    paired: Option<bool>,
    part_id: Option<u32>,
    apply: Option<PathBuf>,
    add: Vec<parts::Placement>,
    inspect: bool,
    rig_view: Option<RigView>,
    form: Option<CreatureFormId>,
    list: bool,
    query: Option<String>,
    dry: bool,
    schema: bool,
    sheet: Option<PathBuf>,
    bundle: Option<PathBuf>,
    pose: Option<AnimationActivity>,
    phase: Option<f32>,
    view: Option<f32>,
    starter: Option<String>,
    export: Option<PathBuf>,
    capture: Option<PathBuf>,
    showcase: Option<PathBuf>,
    size: Option<(u32, u32)>,
    clean: bool,
    smoke: bool,
}

impl Options {
    fn outputs(&self) -> [Option<&PathBuf>; 5] {
        [self.export.as_ref(), self.sheet.as_ref(), self.capture.as_ref(), self.bundle.as_ref(), self.showcase.as_ref()]
    }
}

fn take_val(args: &mut impl Iterator<Item = std::ffi::OsString>, flag: &str) -> Result<std::ffi::OsString, String> {
    args.next()
        .filter(|v| !v.is_empty() && !v.to_string_lossy().starts_with("--"))
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn take_str(args: &mut impl Iterator<Item = std::ffi::OsString>, flag: &str) -> Result<String, String> {
    Ok(take_val(args, flag)?.to_string_lossy().into_owned())
}

fn take_json<T: serde::de::DeserializeOwned>(
    args: &mut impl Iterator<Item = std::ffi::OsString>,
    flag: &str,
) -> Result<T, String> {
    serde_json::from_value(serde_json::Value::String(take_str(args, flag)?)).map_err(|e| e.to_string())
}

fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Options, String> {
    let mut args = args.into_iter();
    let mut o = Options::default();
    let mut preview_options = true;
    while let Some(arg) = args.next() {
        let flag = arg.to_string_lossy();
        preview_options &= matches!(flag.as_ref(), "--template" | "--size" | "--capture" | "--smoke" | "--view");
        match flag.as_ref() {
            "--template" if o.template.is_none() => o.template = Some(take_val(&mut args, &flag)?.into()),
            "--theme" if o.theme.is_none() => o.theme = Some(take_val(&mut args, &flag)?.into()),
            "--icons" if o.icons.is_none() => o.icons = Some(take_val(&mut args, &flag)?.into()),
            "--print-theme" => o.print_theme = true,
            "--list-icons" => o.list_icons = true,
            "--export-icons" if o.export_icons.is_none() => o.export_icons = Some(take_val(&mut args, &flag)?.into()),
            "--open" if o.input.is_none() => o.input = Some(take_val(&mut args, &flag)?.into()),
            "--starter" if o.starter.is_none() => o.starter = Some(take_str(&mut args, &flag)?),
            "--export" if o.export.is_none() => o.export = Some(take_val(&mut args, &flag)?.into()),
            "--capture" if o.capture.is_none() => o.capture = Some(take_val(&mut args, &flag)?.into()),
            "--capture-showcase" if o.showcase.is_none() => o.showcase = Some(take_val(&mut args, &flag)?.into()),
            "--review" => o.review = true,
            "--plan-in" if o.plan_in.is_none() => o.plan_in = Some(take_val(&mut args, &flag)?.into()),
            "--plan-out" if o.plan_out.is_none() => o.plan_out = Some(take_val(&mut args, &flag)?.into()),
            "--label" if o.label.is_none() => o.label = Some(take_str(&mut args, &flag)?),
            "--category" if o.category.is_none() => o.category = Some(take_str(&mut args, &flag)?),
            "--type" if o.kind.is_none() => o.kind = Some(take_str(&mut args, &flag)?),
            "--pair" | "--no-pair" if o.paired.is_none() => o.paired = Some(flag == "--pair"),
            "--inspect" => o.inspect = true,
            "--form" if o.form.is_none() => o.form = Some(take_json(&mut args, &flag)?),
            "--schema" => o.schema = true,
            "--list-parts" => o.list = true,
            "--search" if o.query.is_none() => (o.list, o.query) = (true, Some(take_str(&mut args, &flag)?)),
            "--apply" if o.apply.is_none() => o.apply = Some(take_val(&mut args, &flag)?.into()),
            "--dry-run" => (o.inspect, o.dry) = (true, true),
            "--library" if o.library.is_none() => o.library = Some(take_val(&mut args, &flag)?.into()),
            "--bundle" if o.bundle.is_none() => o.bundle = Some(take_val(&mut args, &flag)?.into()),
            "--sheet" if o.sheet.is_none() => o.sheet = Some(take_val(&mut args, &flag)?.into()),
            "--as" if o.mode.is_none() => {
                let m = take_str(&mut args, &flag)?;
                reject(!matches!(m.as_str(), "part" | "creature"), "--as expects part or creature")?;
                o.mode = Some(m);
            }
            "--part-id" if o.part_id.is_none() => {
                o.part_id = Some(take_str(&mut args, &flag)?.parse().map_err(|_| "Expected a numeric attachment ID")?)
            }
            "--attach" => {
                o.add.push(parts::Placement { id: take_str(&mut args, &flag)?, socket: None, symmetry: None })
            }
            "--at" => o.add.last_mut().ok_or("Use --attach before --at")?.at(&take_str(&mut args, &flag)?)?,
            "--single" => o.add.last_mut().ok_or("Use --attach before --single")?.symmetry = Some(SymmetryMode::Single),
            "--pose" if o.pose.is_none() => o.pose = Some(take_json(&mut args, &flag)?),
            "--time" if o.phase.is_none() => {
                let s: f32 = take_str(&mut args, &flag)?.parse().map_err(|_| "Expected seconds")?;
                reject(!(0.0..=86400.).contains(&s), "Time must be between 0 and 86400 seconds")?;
                o.phase = Some(s);
            }
            "--view" if o.view.is_none() => {
                use std::f32::consts::{FRAC_PI_2, PI};
                let v = take_str(&mut args, &flag)?;
                o.view = Some(match v.as_str() {
                    "front" => PI,
                    "three-quarter" => PI - 0.448,
                    "side" => FRAC_PI_2,
                    "back" => 0.,
                    t => {
                        let a = t
                            .parse::<f32>()
                            .ok()
                            .filter(|v| v.is_finite())
                            .ok_or("Choose front, three-quarter, side, back or a numeric angle in degrees")?;
                        PI - a.rem_euclid(360.).to_radians()
                    }
                });
            }
            "--size" if o.size.is_none() => {
                let raw = take_str(&mut args, &flag)?;
                o.size = Some(
                    raw.split_once('x')
                        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
                        .filter(|(w, h)| (480..=4096).contains(w) && (320..=4096).contains(h))
                        .ok_or("--size expects WIDTHxHEIGHT from 480x320 to 4096x4096")?,
                );
            }
            "--rig-view" if o.rig_view.is_none() => {
                use RigView as R;
                const V: [(&str, R); 7] = [
                    ("joints", R::Bones),
                    ("mesh", R::Mesh),
                    ("weights", R::Weights),
                    ("pose", R::Pose),
                    ("finish", R::Finish),
                    ("clips", R::Clips),
                    ("reduce", R::Reduce),
                ];
                let s = take_str(&mut args, &flag)?;
                let found = V.iter().find(|&&(k, _)| k == s).map(|&(_, r)| r);
                o.rig_view = Some(found.ok_or("Use --rig-view joints, mesh, weights, pose, finish, reduce or clips")?);
            }
            "--clean" => o.clean = true,
            "--smoke" => o.smoke = true,
            path if !path.starts_with('-') && o.input.is_none() => o.input = Some(arg.into()),
            _ => return Err(format!("Unexpected argument {flag}")),
        }
    }
    let outputs = o.outputs().into_iter().flatten().count();
    let design = [o.list_icons, o.print_theme, o.export_icons.is_some()].into_iter().filter(|x| *x).count();
    let (styled, disc) = (o.theme.is_some() || o.icons.is_some(), o.list || o.schema);
    let common = o.starter.is_some() || o.smoke || o.clean || o.size.is_some();
    let (scripted, is_part) = (o.apply.is_some() || !o.add.is_empty(), o.mode.as_deref() == Some("part"));
    let bad_tpl = o.template.is_some() && !preview_options;
    reject(bad_tpl, "Use --template on its own or with --capture, --view, --smoke or --size")?;
    reject(o.input.is_some() && o.starter.is_some(), "Choose a file or a starter, not both")?;
    reject(o.apply.is_some() && !o.add.is_empty(), "Use attach operations inside the edit program")?;
    let cap_ctl = o.capture.is_none() && (o.pose.is_some() || o.phase.is_some() || o.view.is_some());
    reject(cap_ctl, "Use --capture for view and pose controls")?;
    reject(o.dry && outputs != 0, "A dry run does not write output files")?;
    let bad_design = design > 1 || (design == 1 && (disc || o.dry || common)) || (o.list_icons && styled);
    reject(bad_design, "Run theme and icon discovery separately")?;
    let edit_mix = outputs != 0 || scripted || o.input.is_some() || o.inspect || common || o.list && o.schema;
    reject(
        (disc || design != 0) && edit_mix || (disc && styled),
        "Run discovery commands separately from creature edits",
    )?;
    let bad_smoke = o.smoke && (outputs != 0 || o.inspect || o.dry || o.plan_out.is_some());
    reject(bad_smoke, "Run --smoke without file exports, captures, or dry-run inspection")?;
    import::validate(&o, outputs)?;
    let no_win = disc
        || design != 0
        || o.plan_out.is_some()
        || o.export.is_some()
        || o.sheet.is_some()
        || o.bundle.is_some()
        || ((o.inspect || o.dry) && o.capture.is_none() && o.showcase.is_none());
    let bad_rig = o.rig_view.is_some()
        && (no_win || o.clean || o.review || o.showcase.is_some() || o.pose.is_some() || o.phase.is_some());
    reject(bad_rig, "--rig-view requires Studio controls or a Studio capture")?;
    reject(no_win && (o.clean || o.size.is_some()), "--clean and --size apply only when opening a window or capture")?;
    let bad_form = o.form.is_some()
        && (o.apply.is_some()
            || o.review
            || o.plan_out.is_some()
            || disc
            || is_part
            || o.showcase.is_some()
            || (outputs == 0 && !o.inspect && o.add.is_empty()));
    reject(bad_form, "Use --form for inspection, attachment or output. Put form inside an edit program.")?;
    for p in [&o.export, &o.capture, &o.sheet].into_iter().flatten() {
        parts::validate_output_name(p, false)?;
    }
    for p in [&o.bundle, &o.showcase, &o.export_icons].into_iter().flatten() {
        parts::validate_output_name(p, true)?;
    }
    let part_out = o.export.as_ref().is_some_and(|p| parts::suffix(p) == "fpart");
    let bad_exp = o
        .export
        .as_deref()
        .is_some_and(|p| !matches!(parts::suffix(p).as_str(), "json" | "png" | "fpart" | "glb" | "blend"));
    reject(bad_exp, "Choose .json, .png, .fpart, .glb or .blend for export")?;
    let bad_cap_dir =
        o.capture.as_ref().is_some_and(|p| p.parent().is_some_and(|d| !d.as_os_str().is_empty() && !d.is_dir()));
    reject(bad_cap_dir, "Choose an existing screenshot directory")?;
    reject(o.part_id.is_some() && !part_out, "Use --part-id with --export NAME.fpart")?;
    let bad_part = !o.review && is_part && (outputs > 0 && !part_out || scripted || o.part_id.is_some());
    reject(bad_part, "A model imported as a part can be exported to .fpart")?;
    reject(outputs > 1, "Choose one output per run")?;
    let bad_png = o
        .capture
        .as_ref()
        .or(o.sheet.as_ref())
        .is_some_and(|p| !p.extension().is_some_and(|s| s.eq_ignore_ascii_case("png")));
    reject(bad_png, "Use .png for a screenshot")?;
    Ok(o)
}

fn help_or_version_arg(args: &[std::ffi::OsString]) -> Option<&'static str> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let s = arg.to_string_lossy();
        match s.as_ref() {
            "--help" | "-h" => return Some(HELP),
            "--version" => return Some(env!("CARGO_PKG_VERSION")),
            "--template" | "--theme" | "--icons" | "--export-icons" | "--open" | "--starter" | "--export"
            | "--capture" | "--capture-showcase" | "--plan-in" | "--plan-out" | "--label" | "--category" | "--type"
            | "--form" | "--search" | "--apply" | "--library" | "--bundle" | "--sheet" | "--as" | "--part-id"
            | "--rig-view" | "--attach" | "--at" | "--pose" | "--time" | "--view" | "--size" => {
                let _ = iter.next();
            }
            "--print-theme" | "--list-icons" | "--review" | "--pair" | "--no-pair" | "--inspect" | "--schema"
            | "--list-parts" | "--dry-run" | "--single" | "--clean" | "--smoke" => {}
            other if !other.starts_with('-') => {}
            _ => return None,
        }
    }
    None
}

pub fn run(desktop: bool, dialogs: bool) -> AppExit {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let interactive = dialogs && !args.iter().any(|s| s.to_string_lossy().starts_with('-'));
    let show = |message: &str, level| {
        if interactive {
            rfd::MessageDialog::new().set_title("Ferracotta Studio").set_level(level).set_description(message).show();
        }
    };
    if let Some(message) = help_or_version_arg(&args) {
        println!("{message}");
        show(message, rfd::MessageLevel::Info);
        return AppExit::Success;
    }
    match parse(args).and_then(|opts| launch(opts, desktop)) {
        Ok(exit) => exit,
        Err(err) => {
            eprintln!("{}", serde_json::json!({"ok":false,"error":err}));
            show(&err, rfd::MessageLevel::Error);
            AppExit::error()
        }
    }
}

fn launch(options: Options, desktop: bool) -> Result<AppExit, String> {
    if let Some(folder) = &options.template {
        let mut template = StudioTemplate::from_directory(folder)?;
        if let Some(yaw) = options.view {
            template.rules.initial_view_degrees = Some((std::f32::consts::PI - yaw).to_degrees());
        }
        let mut app = window(&options, "Creature editor");
        template.install(&mut app)?;
        app.world_mut().resource_mut::<StudioSession>().open()?;
        app.add_systems(Update, |mut session: ResMut<StudioSession>, mut exit: MessageWriter<AppExit>| {
            if session.take_result().is_some() {
                exit.write(AppExit::Success);
            }
        });
        return run_window(app, options);
    }
    if appearance::discover(&options, desktop)? {
        return Ok(AppExit::Success);
    }
    let style = if options.list || options.schema {
        StudioTheme::default()
    } else {
        appearance::theme(&options, &parts::validated_root(options.library.clone(), desktop)?)?
    };
    let Some(start) = parts::prepare(&options, desktop, &style)? else {
        return Ok(AppExit::Success);
    };
    if let Some(dir) = &options.showcase {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        reject(std::fs::read_dir(dir).map_err(|e| e.to_string())?.next().is_some(), "Choose an empty showcase folder")?;
    }
    let mut app = window(&options, "Ferracotta Studio");
    app.insert_resource(samples())
        .add_plugins(FerracottaEditorPlugin { initial_blueprint: *start.family, save_path: start.save });
    if interactive(&options) {
        app.add_plugins(StudioCloseGuard);
    }
    appearance::install(&mut app, &options, desktop, style)?;
    #[cfg(windows)]
    if style.icons == bevy_ferracotta::IconSet::Kilnivore && options.icons.is_none() {
        app.add_systems(Startup, studio_window_icon);
    }
    app.world_mut().resource_mut::<StudioFormBank>().active_form = start.form;
    {
        let mut state = app.world_mut().resource_mut::<StudioState>();
        if let Some(path) = start.queued {
            state.queue_open(path);
        }
        if options.starter.as_deref() == Some("blank") {
            state.select_tool(StudioTool::Body);
        }
        if options.input.is_some() || options.starter.is_some() {
            state.frame_subject();
        }
        if options.clean {
            state.show_controls(false);
        }
        if let Some(view) = options.rig_view {
            state.open_rig(view);
        }
    }
    if let Some(proposal) = start.proposal {
        let (draft, plan) = *proposal;
        app.world_mut().resource_mut::<ImportReview>().open(draft, Some(plan))?;
    }
    let exit = run_window(app, options)?;
    if exit.is_success() {
        if let Some(report) = start.receipt {
            println!("{report}");
        }
    }
    Ok(exit)
}

#[cfg(windows)]
fn studio_window_icon(
    _main_thread: bevy::ecs::system::NonSendMarker,
    window: Query<Entity, With<bevy::window::PrimaryWindow>>,
) {
    use winit::{
        dpi::PhysicalSize,
        platform::windows::{IconExtWindows, WindowExtWindows},
        window::Icon,
    };
    let Ok(entity) = window.single() else { return };
    bevy::winit::WINIT_WINDOWS.with_borrow(|windows| {
        let Some(window) = windows.get_window(entity) else { return };
        let icon = |px: f64| {
            let size = (px * window.scale_factor()).round() as u32;
            let dims = Some(PhysicalSize::new(size, size));
            Icon::from_resource(2, dims).or_else(|_| Icon::from_resource(1, dims)).ok()
        };
        window.set_window_icon(icon(16.));
        window.set_taskbar_icon(icon(32.));
    });
}

fn interactive(options: &Options) -> bool {
    options.template.is_none() && !options.smoke && options.capture.is_none() && options.showcase.is_none()
}

fn window(options: &Options, title: &str) -> App {
    let smoke = options.smoke || options.capture.is_some();
    let visible = !smoke && options.showcase.is_none();
    let mut app = App::new();
    if visible {
        app.insert_resource(bevy::winit::WinitSettings {
            unfocused_mode: bevy::winit::UpdateMode::reactive_low_power(std::time::Duration::from_millis(250)),
            ..default()
        });
    }
    let plugins = DefaultPlugins.set(bevy::render::RenderPlugin {
        synchronous_pipeline_compilation: smoke || options.showcase.is_some(),
        ..default()
    });
    app.add_plugins(plugins.set(WindowPlugin {
        close_when_requested: !interactive(options),
        primary_window: Some(Window {
            title: title.into(),
            resolution: options.size.unwrap_or((1280, 760)).into(),
            visible,
            focused: visible,
            resize_constraints: if visible {
                bevy::window::WindowResizeConstraints { min_width: 480., min_height: 320., ..default() }
            } else {
                default()
            },
            ..default()
        }),
        ..default()
    }));
    app
}

fn run_window(mut app: App, options: Options) -> Result<AppExit, String> {
    let Options { smoke, view, pose, phase, capture, showcase, .. } = options;
    let (output, showcase_out) = (capture.clone(), showcase.clone());
    let shader_error = std::sync::Arc::new(std::sync::OnceLock::new());
    if smoke || output.is_some() || showcase_out.is_some() {
        use bevy::{
            render::{
                render_resource::{CachedPipelineState, PipelineCache},
                Render, RenderApp, RenderSystems,
            },
            shader::ShaderCacheError as Err,
        };
        let failure = shader_error.clone();
        let check = move |cache: Res<PipelineCache>| {
            if let Some(err) = cache.pipelines().find_map(|p| match &p.state {
                CachedPipelineState::Err(e @ (Err::ProcessShaderError(_) | Err::CreateShaderModule(_))) => Some(e),
                _ => None,
            }) {
                failure.get_or_init(|| err.to_string());
            }
        };
        app.sub_app_mut(RenderApp).add_systems(Render, check.in_set(RenderSystems::Cleanup));
    }
    if let Some(path) = capture {
        if let Some(yaw) = view {
            app.world_mut().resource_mut::<StudioOrbitCamera>().yaw = yaw;
        }
        app.add_systems(PreUpdate, move |mut q: Query<&mut CreatureAnimationDriver, With<StudioCreatureRoot>>| {
            if let Ok(mut d) = q.single_mut() {
                (d.paused, d.time_sec, d.activity) = (true, phase.unwrap_or(0.24), pose.unwrap_or_default());
            }
        })
        .insert_resource(CaptureGuard { path, warmup_frames: 16, timeout_frames: 240, post_frames: 4, ..default() })
        .add_systems(Update, capture_step);
    } else if let Some(dir) = showcase {
        app.insert_resource(ShowcaseRunner { out_dir: dir, step: 0, wait_frames: 8, ready_wait: 300 })
            .add_systems(Update, run_showcase_capture);
    } else if smoke {
        app.insert_resource(SmokeGuard(6)).add_systems(
            Update,
            |mut g: ResMut<SmokeGuard>, mut exit: MessageWriter<AppExit>| {
                if g.0 == 0 {
                    exit.write(AppExit::Success);
                } else {
                    g.0 -= 1;
                }
            },
        );
    }
    let exit = app.run();
    if let Some(err) = shader_error.get() {
        return Err(err.clone());
    }
    if exit.is_success() {
        if let Some(path) = output {
            reject(!is_valid_png(&path), &format!("Could not save screenshot to {}", path.display()))?;
        }
        if let Some(dir) = showcase_out {
            for (_, _, name) in SHOWCASE_SHOTS {
                let file = dir.join(name);
                reject(!is_valid_png(&file), &format!("Missing or incomplete showcase screenshot {}", file.display()))?;
            }
        }
    }
    Ok(exit)
}

fn capture_step(
    mut cmds: Commands,
    mut g: ResMut<CaptureGuard>,
    sub: Query<&CreatureBlueprintComponent, With<StudioCreatureRoot>>,
    mut exit: MessageWriter<AppExit>,
) {
    if g.timeout_frames == 0 {
        exit.write(AppExit::error());
        return;
    }
    g.timeout_frames -= 1;
    if g.captured {
        if g.post_frames == 0 || is_valid_png(&g.path) {
            exit.write(AppExit::Success);
        } else {
            g.post_frames -= 1;
        }
    } else if !g.requested && !sub.single().is_ok_and(|bp| bp.dirty) {
        if g.warmup_frames > 0 {
            g.warmup_frames -= 1;
        } else {
            g.requested = true;
            cmds.spawn(Screenshot::primary_window())
                .observe(save_to_disk(g.path.clone()))
                .observe(|_: On<ScreenshotCaptured>, mut g: ResMut<CaptureGuard>| g.captured = true);
        }
    }
}

fn add_ornament(bp: &mut CreatureBlueprint, part: &str, at: (u8, f32, [f32; 3]), sym: SymmetryMode, scale: [f32; 3]) {
    let id = bp.next_attachment_id();
    let (spine_segment, t, radial_dir) = at;
    bp.attachments.push(ModularAttachment {
        design: Default::default(),
        id,
        part_id: part.into(),
        role: PartRole::ArmorOrOrnament,
        anchor: AttachmentAnchor::SdfSurface { spine_segment, t, radial_dir, embed_depth: 0.03 },
        symmetry: sym,
        scale,
        rotation_xyz: [0.0; 3],
        limb_chain: None,
    });
}

#[allow(clippy::too_many_arguments)]
fn run_showcase_capture(
    mut commands: Commands,
    mut runner: ResMut<ShowcaseRunner>,
    camera: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    mut state: ResMut<StudioState>,
    mut bank: ResMut<StudioFormBank>,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut creature_q: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
    mut exit: MessageWriter<AppExit>,
) {
    use AnimationActivity as A;
    use CreatureFormId as F;
    use StudioTab as T;
    let Ok((mut bp_comp, mut driver)) = creature_q.single_mut() else { return };
    if bp_comp.dirty {
        return;
    }
    if runner.step == 27 && !state.sculptiary_ready() {
        if runner.ready_wait == 0 {
            exit.write(AppExit::error());
        } else {
            runner.ready_wait -= 1;
        }
        return;
    }
    if runner.wait_frames > 0 {
        runner.wait_frames -= 1;
        return;
    }
    if let Some(&(_, wait, file)) = SHOWCASE_SHOTS.iter().find(|&&(s, ..)| s == runner.step) {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(runner.out_dir.join(file)));
        (runner.wait_frames, runner.step) = (wait, runner.step + 1);
        return;
    }
    let set_bp =
        |bank: &mut StudioFormBank, bp_comp: &mut CreatureBlueprintComponent, bp: Option<CreatureBlueprint>, form| {
            if let Some(bp) = bp {
                bank.load_from_blueprint(bp);
            }
            (bank.active_form, bp_comp.blueprint) = (form, bank.get_form(form));
            bp_comp.mark_dirty();
        };
    let cam = |orbit: &mut StudioOrbitCamera, yaw_off: f32, pitch: f32, dist: f32, tgt: [f32; 3]| {
        (orbit.yaw, orbit.pitch, orbit.distance, orbit.target) =
            (std::f32::consts::PI - yaw_off, pitch, dist, Vec3::from(tgt));
    };
    let pip = || samples().open("pip").expect("bundled Pip card");

    type IntroShot = (F, Option<T>, A, f32, f32, f32, f32, [f32; 3]);
    const INTRO: [IntroShot; 6] = [
        (F::AdultFemale, None, A::Idle, 0.0, 0.52, 0.055, 2.94, [0.04, 0.64, 0.07]),
        (F::AdultFemale, Some(T::Paint), A::Curious, 0.4, 0.38, 0.055, 2.98, [0.0, 0.65, 0.0]),
        (F::AdultFemale, Some(T::Paint), A::Moving, 0.35, 0.92, 0.22, 2.85, [0.0, 0.48, -0.06]),
        (F::Pregnant, Some(T::TestDrive), A::Idle, 0.2, 1.08, 0.12, 2.95, [0.0, 0.64, 0.0]),
        (F::Baby, Some(T::TestDrive), A::Signaling, 0.25, 0.42, 0.14, 2.30, [0.0, 0.44, 0.0]),
        (F::Elder, Some(T::TestDrive), A::Moving, 0.35, 0.58, 0.14, 2.95, [0.0, 0.64, 0.0]),
    ];
    runner.wait_frames = match runner.step {
        12..=18 => 6,
        20..=28 | 36..=39 => 12,
        30 | 32 => 20,
        _ => 10,
    };
    match runner.step {
        s @ (0 | 2 | 4 | 6 | 8 | 10) => {
            let (form, tab, act, t, yaw, pitch, dist, tgt) = INTRO[s / 2];
            let bp = match s {
                0 | 6 => Some(pip()),
                2 => {
                    let mut bp = pip();
                    (bp.name, bp.coat) = ("Panda Kin".into(), COAT_THEMES[1].coat);
                    Some(bp)
                }
                4 => {
                    let mut bp = CreatureBlueprint::preset_quadruped();
                    (bp.name, bp.coat) = ("Jungle Viper".into(), COAT_THEMES[3].coat);
                    add_ornament(
                        &mut bp,
                        "crest-dorsal",
                        (1, 0.55, [0., 1., 0.]),
                        SymmetryMode::Centerline,
                        [1.1, 1.25, 1.35],
                    );
                    Some(bp)
                }
                8 => None,
                _ => {
                    let mut bp = pip();
                    add_ornament(
                        &mut bp,
                        "horn-curved",
                        (3, 0.92, [0.42, 0.85, -0.30]),
                        SymmetryMode::BilateralX,
                        [0.95; 3],
                    );
                    driver.speed = 0.85;
                    Some(bp)
                }
            };
            set_bp(&mut bank, &mut bp_comp, bp, form);
            if s == 0 {
                state.select_tool(StudioTool::Body);
                state.selected_attachment = Some(4);
                state.frame_subject();
            }
            if let Some(tab) = tab {
                state.active_tab = tab;
            }
            (driver.activity, driver.time_sec, driver.paused) = (act, t, true);
            cam(&mut orbit, yaw, pitch, dist, tgt);
        }
        12 => {
            set_bp(&mut bank, &mut bp_comp, Some(pip()), F::Baby);
            (driver.activity, driver.time_sec) = (A::Signaling, 0.25);
            cam(&mut orbit, 0.17, 0.045, 1.31, [0.064, 0.702, -0.065]);
        }
        14 => {
            set_bp(&mut bank, &mut bp_comp, None, F::AdultFemale);
            (driver.activity, driver.time_sec) = (A::Idle, 2.34);
            let pitch = orbit.pitch;
            cam(&mut orbit, 0.27, pitch, 1.32, [0.0, 1.10, -0.10]);
        }
        16 | 18 => driver.time_sec = if runner.step == 16 { 2.39 } else { 2.57 },
        20 => {
            (*orbit, state.selected_attachment, driver.time_sec) = (StudioOrbitCamera::default(), Some(9), 0.25);
            state.select_tool(StudioTool::Rotate);
            state.frame_subject();
        }
        22 => state.select_tool(StudioTool::Morph),
        24 => state.select_tool(StudioTool::Body),
        26 => {
            set_bp(&mut bank, &mut bp_comp, Some(CreatureBlueprint::preset_kilnivore()), F::AdultFemale);
            state.select_tool(StudioTool::Move);
            state.frame_subject();
            state.open_sculptiary(true);
        }
        28 => {
            state.test_drive(true, true);
            (orbit.yaw, driver.activity) = (std::f32::consts::PI - 0.25, A::Signaling);
        }
        30 | 32 => {
            if runner.step == 30 {
                set_bp(&mut bank, &mut bp_comp, Some(CreatureBlueprint::preset_kilnivore()), F::AdultFemale);
                state.test_drive(false, false);
                state.select_tool(StudioTool::Move);
                (state.selected_attachment, state.active_part_category) = (None, "Hands".into());
                *orbit = StudioOrbitCamera { yaw: std::f32::consts::PI - 0.448, ..default() };
                *driver = CreatureAnimationDriver { activity: A::Idle, ..default() };
            } else {
                state.show_controls(false);
                (orbit.yaw, driver.activity) = (std::f32::consts::PI, A::Inspecting);
            }
            state.frame_subject();
            (driver.paused, driver.time_sec) = (true, 0.24);
        }
        34 => {
            state.show_controls(true);
            state.show_shortcuts(true);
            driver.activity = A::Idle;
        }
        36 => {
            state.show_shortcuts(false);
            state.select_tool(StudioTool::Move);
            set_bp(&mut bank, &mut bp_comp, Some(CreatureBlueprint::preset_serpent()), F::AdultFemale);
            (state.active_part_category, driver.time_sec) = ("Ears".into(), 0.);
            cam(&mut orbit, 0.64, 0.23, 2.65, [0., 0.23, -0.11]);
        }
        37 | 39 => {
            let Ok((camera, view)) = camera.single() else { return };
            let (cat, part, p) = if runner.step == 37 {
                ("Ears", "ear-fennec", Vec3::new(0.06, 0.52, -0.77))
            } else {
                ("Legs", "leg-stout", Vec3::new(0.05, 0.19, -0.29))
            };
            (state.active_part_category, state.placing_part_id) = (cat.into(), Some(part.into()));
            state.virtual_pointer = camera.world_to_viewport(view, p).ok();
        }
        41 => {
            (state.virtual_pointer, state.placing_part_id) = (None, None);
            state.select_tool(StudioTool::Move);
        }
        _ => {
            exit.write(AppExit::Success);
            return;
        }
    }
    runner.step += 1;
}
