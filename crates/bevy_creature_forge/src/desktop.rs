//! Window, command-line and capture entry points shared by the installed app and example.
use std::path::PathBuf;

use bevy::{
    app::AppExit,
    prelude::*,
    render::view::screenshot::{save_to_disk, Screenshot},
};
use bevy_creature_forge::{
    CreatureAnimationDriver, CreatureBlueprintComponent, CreatureForgeEditorPlugin, CreatureForgeRuntimePlugin,
    StudioCreatureRoot, StudioFormBank, StudioOrbitCamera, StudioState, StudioTab, COAT_THEMES,
};
use creature_forge_core::{
    AnimationActivity, AttachmentAnchor, CreatureBlueprint, CreatureFormId, ModularAttachment, PartRole, SymmetryMode,
};

#[derive(Resource)]
struct SmokeGuard {
    frames_remaining: u32,
}

#[derive(Resource)]
struct ShowcaseRunner {
    out_dir: PathBuf,
    step: usize,
    wait_frames: u32,
}

const HELP: &str = "\
Creature Forge Studio
  creature-forge [FILE] [OPTIONS]

Open a creature card (.png), a family (.json) or a trusted model (.blend, .glb, .gltf, .obj or .fbx).
Model import and .blend export require Blender.

  --open FILE             Open this file instead of a starter
  --starter PLAN          biped, quadruped, serpent, glider or blank
  --export FILE           Write .json, .png, .glb or .blend, then exit
  --capture FILE.png      Save a hidden-window screenshot, then exit
  --capture-showcase DIR  Capture the example poses in a new or empty directory
  --size WIDTHxHEIGHT     Window size, default 1280x760
  --clean                 Hide the editor controls
  --smoke                 Render six hidden frames, then exit";

#[derive(Default, Debug)]
struct Options {
    input: Option<PathBuf>,
    starter: Option<String>,
    export: Option<PathBuf>,
    capture: Option<PathBuf>,
    showcase: Option<PathBuf>,
    size: Option<(u32, u32)>,
    clean: bool,
    smoke: bool,
}

fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Options, String> {
    let mut args = args.into_iter();
    let mut options = Options::default();
    while let Some(arg) = args.next() {
        let flag = arg.to_string_lossy();
        let mut value = || {
            args.next()
                .filter(|v| !v.is_empty() && !v.to_string_lossy().starts_with("--"))
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_ref() {
            "--open" if options.input.is_none() => options.input = Some(value()?.into()),
            "--starter" if options.starter.is_none() => options.starter = Some(value()?.to_string_lossy().into_owned()),
            "--export" if options.export.is_none() => options.export = Some(value()?.into()),
            "--capture" if options.capture.is_none() => options.capture = Some(value()?.into()),
            "--capture-showcase" if options.showcase.is_none() => options.showcase = Some(value()?.into()),
            "--size" => {
                let raw = value()?;
                let raw = raw.to_string_lossy();
                let pair = raw.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
                options.size = Some(
                    pair.filter(|(w, h)| (480..=4096).contains(w) && (320..=4096).contains(h))
                        .ok_or("--size expects WIDTHxHEIGHT from 480x320 to 4096x4096")?,
                );
            }
            "--clean" => options.clean = true,
            "--smoke" => options.smoke = true,
            path if !path.starts_with('-') && options.input.is_none() => options.input = Some(arg.into()),
            _ => return Err(format!("Unexpected argument {flag}")),
        }
    }
    if options.input.is_some() && options.starter.is_some() {
        return Err("Choose a file or a starter, not both".into());
    }
    if [&options.capture, &options.showcase, &options.export].iter().filter(|p| p.is_some()).count() > 1 {
        return Err("Choose one output per run".into());
    }
    if let Some(path) = &options.capture {
        if !path.extension().is_some_and(|s| s.eq_ignore_ascii_case("png")) {
            return Err("Use .png for a screenshot".into());
        }
    }
    Ok(options)
}

pub fn run(desktop: bool) -> AppExit {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let interactive = desktop
        && !args
            .iter()
            .any(|s| matches!(s.to_str(), Some("--smoke" | "--capture" | "--capture-showcase" | "--export")));
    let show = |message: &str, level| {
        if interactive && cfg!(all(windows, not(debug_assertions))) {
            rfd::MessageDialog::new()
                .set_title("Creature Forge Studio")
                .set_level(level)
                .set_description(message)
                .show();
        }
    };
    if args.iter().any(|s| s == "--help" || s == "-h" || s == "--version") {
        let message = if args.iter().any(|s| s == "--version") { env!("CARGO_PKG_VERSION") } else { HELP };
        println!("{message}");
        show(message, rfd::MessageLevel::Info);
        return AppExit::Success;
    }
    match parse(args).and_then(|opts| launch(opts, desktop)) {
        Ok(exit) => exit,
        Err(err) => {
            eprintln!("{err}");
            show(&err, rfd::MessageLevel::Error);
            AppExit::error()
        }
    }
}

fn launch(options: Options, desktop: bool) -> Result<AppExit, String> {
    let Options { input, starter, export, capture, showcase: showcase_dir, size, smoke, clean } = options;
    let window_size = size.unwrap_or((1280, 760));
    for path in capture.iter().chain(&export) {
        if path.try_exists().map_err(|e| e.to_string())? {
            return Err(format!("Choose a new destination. {} already exists", path.display()));
        }
    }
    let mut initial_blueprint = if let Some(path) = &input {
        bevy_creature_forge::open_blueprint(path).map_err(|e| format!("Could not open {} • {e}", path.display()))?
    } else {
        match starter.as_deref() {
            None | Some("biped") => CreatureBlueprint::preset_biped(),
            Some("quadruped") => CreatureBlueprint::preset_quadruped(),
            Some("serpent") => CreatureBlueprint::preset_serpent(),
            Some("glider") => CreatureBlueprint::preset_glider(),
            Some("blank") => CreatureBlueprint::preset_blank(),
            _ => return Err("Choose biped, quadruped, serpent, glider or blank".into()),
        }
    };
    if let Some(path) = export {
        if initial_blueprint.variants.is_none() {
            initial_blueprint.auto_generate_variants();
        }
        bevy_creature_forge::save_blueprint(&initial_blueprint, &path)
            .map_err(|e| format!("Could not write {} • {e}", path.display()))?;
        return Ok(AppExit::Success);
    }
    if let Some(dir) = &showcase_dir {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        if std::fs::read_dir(dir).map_err(|e| e.to_string())?.next().is_some() {
            return Err("Choose an empty showcase folder".into());
        }
    }
    // Shell shortcuts and dropped files can set the working directory to
    // arbitrary or read-only locations. Give installed copies a stable gallery.
    let mut save_path = PathBuf::from("creature_blueprint.json");
    if desktop && !smoke && capture.is_none() && showcase_dir.is_none() {
        let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
        if let Some(dir) = std::env::var_os(home).filter(|s| !s.is_empty()) {
            save_path = PathBuf::from(dir).join("Creature Forge").join(save_path);
        }
    }
    let smoke = smoke || capture.is_some();
    let mut app = App::new();
    // Automated runs can reach the first screenshot (or exit) before async
    // mesh pipelines are ready, especially with a cold driver cache.
    let plugins = DefaultPlugins.set(bevy::render::RenderPlugin {
        synchronous_pipeline_compilation: smoke || showcase_dir.is_some(),
        ..default()
    });
    app.add_plugins(plugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Creature Forge Studio".into(),
            resolution: window_size.into(),
            visible: !smoke && showcase_dir.is_none(),
            focused: !smoke && showcase_dir.is_none(),
            ..default()
        }),
        ..default()
    }))
    .add_plugins(CreatureForgeRuntimePlugin::default())
    .add_plugins(CreatureForgeEditorPlugin { initial_blueprint, save_path });

    {
        let mut state = app.world_mut().resource_mut::<StudioState>();
        if input.is_some() {
            state.frame_subject();
        }
        if clean {
            state.show_controls(false);
        }
    }
    if let Some(path) = capture {
        app.insert_resource(SmokeGuard { frames_remaining: 48 }).add_systems(
            Update,
            move |mut commands: Commands, mut guard: ResMut<SmokeGuard>, mut exit: MessageWriter<AppExit>| {
                if guard.frames_remaining == 24 {
                    commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path.clone()));
                }
                if guard.frames_remaining == 0 {
                    exit.write(AppExit::Success);
                } else {
                    guard.frames_remaining -= 1;
                }
            },
        );
    } else if let Some(dir) = showcase_dir {
        app.insert_resource(ShowcaseRunner { out_dir: dir, step: 0, wait_frames: 8 })
            .add_systems(Update, run_showcase_capture);
    } else if smoke {
        app.insert_resource(SmokeGuard { frames_remaining: 6 }).add_systems(Update, smoke_exit);
    }

    Ok(app.run())
}

fn smoke_exit(mut guard: ResMut<SmokeGuard>, mut exit: MessageWriter<AppExit>) {
    if guard.frames_remaining == 0 {
        exit.write(AppExit::Success);
    } else {
        guard.frames_remaining -= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_showcase_capture(
    mut commands: Commands,
    mut runner: ResMut<ShowcaseRunner>,
    mut state: ResMut<StudioState>,
    mut bank: ResMut<StudioFormBank>,
    mut orbit: ResMut<StudioOrbitCamera>,
    mut creature_q: Query<(&mut CreatureBlueprintComponent, &mut CreatureAnimationDriver), With<StudioCreatureRoot>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Ok((mut bp_comp, mut driver)) = creature_q.single_mut() else {
        return;
    };

    if bp_comp.dirty {
        return;
    }
    if runner.wait_frames > 0 {
        runner.wait_frames -= 1;
        return;
    }

    match runner.step {
        // Stage 0: Setup Shot 1 — Sculpt Mode (Amber Fox furry biped + arm-mounted horn spikes + selected limb gizmos)
        0 => {
            let mut bp = CreatureBlueprint::preset_biped();
            bp.coat = COAT_THEMES[0].coat; // Amber Fox 3D fur
                                           // Attach curved spikes directly onto the grabber arms (`AttachmentAnchor::LimbJoint`)!
            let spike_id = bp.next_attachment_id();
            bp.attachments.push(ModularAttachment {
                design: Default::default(),
                id: spike_id,
                part_id: "horn-curved".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: AttachmentAnchor::LimbJoint {
                    parent_attachment_id: 4, // arm-grabber
                    segment_index: 1,
                    t: 0.55,
                    radial_dir: [0.35, 0.25, 0.90],
                    parent_mirrored: false,
                },
                symmetry: SymmetryMode::BilateralX,
                scale: [0.62, 0.62, 0.62],
                rotation_xyz: [0.0; 3],
                limb_chain: None,
            });
            bank.load_from_blueprint(bp);
            bp_comp.blueprint = bank.get_form(CreatureFormId::AdultFemale);
            bp_comp.mark_dirty();
            state.active_tab = StudioTab::Sculpt;
            state.selected_attachment = Some(4); // Highlight arm & its draggable orange limb joints!
            state.status_message =
                "Drag mint for size  |  Blue for shoulder, elbow or wrist thickness  |  Orange to bend or stretch"
                    .into();
            driver.activity = AnimationActivity::Idle;
            driver.time_sec = 0.0;
            driver.paused = true;
            orbit.yaw = std::f32::consts::PI - 0.52;
            orbit.pitch = 0.055;
            orbit.distance = 2.94;
            orbit.target = Vec3::new(0.04, 0.64, 0.07);
            runner.wait_frames = 10;
            runner.step = 1;
        }
        1 => {
            let path = runner.out_dir.join("01_sculpt_sdf_fur.png");
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 8;
            runner.step = 2;
        }
        // Stage 2: Setup Shot 2 — Paint Mode (Panda Kin with thick 12-layer 3D volumetric fur!)
        2 => {
            let mut bp = CreatureBlueprint::preset_biped();
            bp.name = "Panda Kin".into();
            bp.coat = COAT_THEMES[1].coat; // Panda Kin Fur + Mask + 85% fluff
            bank.load_from_blueprint(bp);
            bp_comp.blueprint = bank.get_form(CreatureFormId::AdultFemale);
            bp_comp.mark_dirty();
            state.active_tab = StudioTab::Paint;
            state.status_message = "Paint Mode: 20-layer combed 3D fur shells + White Belly + 10 skin textures".into();
            driver.activity = AnimationActivity::Curious;
            driver.time_sec = 0.4;
            driver.paused = true;
            orbit.yaw = std::f32::consts::PI - 0.38;
            orbit.pitch = 0.055;
            orbit.distance = 2.98;
            orbit.target = Vec3::new(0.0, 0.65, 0.0);
            runner.wait_frames = 10;
            runner.step = 3;
        }
        3 => {
            let path = runner.out_dir.join("02_paint_panda_fur.png");
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 8;
            runner.step = 4;
        }
        // Stage 4: Setup Shot 3 — Paint Mode (Jungle Viper quadruped with glossy triplanar scales & dorsal crest!)
        4 => {
            let mut bp = CreatureBlueprint::preset_quadruped();
            bp.name = "Jungle Viper".into();
            bp.coat = COAT_THEMES[3].coat; // Jungle Viper glossy scales + spotted
            let crest_id = bp.next_attachment_id();
            bp.attachments.push(ModularAttachment {
                design: Default::default(),
                id: crest_id,
                part_id: "crest-dorsal".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: AttachmentAnchor::SdfSurface {
                    spine_segment: 1,
                    t: 0.55,
                    radial_dir: [0.0, 1.0, 0.0],
                    embed_depth: 0.03,
                },
                symmetry: SymmetryMode::Centerline,
                scale: [1.1, 1.25, 1.35],
                rotation_xyz: [0.0; 3],
                limb_chain: None,
            });
            bank.load_from_blueprint(bp);
            bp_comp.blueprint = bank.get_form(CreatureFormId::AdultFemale);
            bp_comp.mark_dirty();
            state.active_tab = StudioTab::Paint;
            state.status_message = "Paint Mode: Triplanar hexagonal Scales + Spotted coat + dorsal crest".into();
            driver.activity = AnimationActivity::Moving;
            driver.time_sec = 0.35;
            driver.paused = true;
            orbit.yaw = std::f32::consts::PI - 0.92;
            orbit.pitch = 0.22;
            orbit.distance = 2.85;
            orbit.target = Vec3::new(0.0, 0.48, -0.06);
            runner.wait_frames = 10;
            runner.step = 5;
        }
        5 => {
            let path = runner.out_dir.join("03_paint_viper_scales.png");
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 8;
            runner.step = 6;
        }
        // Stage 6: Setup Shot 4 — Auto-Generated Pregnant Form (side-3/4 view showing rounded gravid belly!)
        6 => {
            let mut bp = CreatureBlueprint::preset_biped();
            bp.coat = COAT_THEMES[0].coat; // Amber Fox 3D fur
            bank.load_from_blueprint(bp);
            bank.active_form = CreatureFormId::Pregnant;
            bp_comp.blueprint = bank.get_form(CreatureFormId::Pregnant);
            bp_comp.mark_dirty();
            state.active_tab = StudioTab::TestDrive;
            state.status_message = "Auto-Generated Pregnant Form (editable in Sculpt & Paint!)".into();
            driver.activity = AnimationActivity::Idle;
            driver.time_sec = 0.2;
            driver.paused = true;
            orbit.yaw = std::f32::consts::PI - 1.08;
            orbit.pitch = 0.12;
            orbit.distance = 2.95;
            orbit.target = Vec3::new(0.0, 0.64, 0.0);
            runner.wait_frames = 10;
            runner.step = 7;
        }
        7 => {
            let path = runner.out_dir.join("04_form_pregnant_fur.png");
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 8;
            runner.step = 8;
        }
        // Stage 8: Setup Shot 5 — Auto-Generated Baby Form (big head & eyes, fluffy down!)
        8 => {
            bank.active_form = CreatureFormId::Baby;
            bp_comp.blueprint = bank.get_form(CreatureFormId::Baby);
            bp_comp.mark_dirty();
            state.active_tab = StudioTab::TestDrive;
            state.status_message =
                "Auto-Generated Baby Form: neotenic big head & eyes, shorter limbs, extra-fluffy down".into();
            driver.activity = AnimationActivity::Signaling;
            driver.time_sec = 0.25;
            driver.paused = true;
            orbit.yaw = std::f32::consts::PI - 0.42;
            orbit.pitch = 0.14;
            orbit.distance = 2.30;
            orbit.target = Vec3::new(0.0, 0.44, 0.0);
            runner.wait_frames = 10;
            runner.step = 9;
        }
        9 => {
            let path = runner.out_dir.join("05_form_baby_fur.png");
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 8;
            runner.step = 10;
        }
        // Stage 10: Setup Shot 6 — Auto-Generated Elder Male / Elder Form (silvered coat, mature horns, Test Drive Walk!)
        10 => {
            let mut bp = CreatureBlueprint::preset_biped();
            bp.coat = COAT_THEMES[0].coat;
            let horn_id = bp.next_attachment_id();
            bp.attachments.push(ModularAttachment {
                design: Default::default(),
                id: horn_id,
                part_id: "horn-curved".into(),
                role: PartRole::ArmorOrOrnament,
                anchor: AttachmentAnchor::SdfSurface {
                    spine_segment: 3,
                    t: 0.92,
                    radial_dir: [0.42, 0.85, -0.30],
                    embed_depth: 0.03,
                },
                symmetry: SymmetryMode::BilateralX,
                scale: [0.95, 0.95, 0.95],
                rotation_xyz: [0.0; 3],
                limb_chain: None,
            });
            bank.load_from_blueprint(bp);
            bank.active_form = CreatureFormId::Elder;
            bp_comp.blueprint = bank.get_form(CreatureFormId::Elder);
            bp_comp.mark_dirty();
            state.active_tab = StudioTab::TestDrive;
            state.status_message =
                "Auto-Generated Elder Form: dignified silvering, larger mature horns & gentle stoop".into();
            driver.activity = AnimationActivity::Moving;
            driver.speed = 0.85;
            driver.time_sec = 0.35;
            driver.paused = true;
            orbit.yaw = std::f32::consts::PI - 0.58;
            orbit.pitch = 0.14;
            orbit.distance = 2.95;
            orbit.target = Vec3::new(0.0, 0.64, 0.0);
            runner.wait_frames = 10;
            runner.step = 11;
        }
        11 => {
            let path = runner.out_dir.join("06_form_elder_fur.png");
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 14;
            runner.step = 12;
        }
        // Same lens and pose across the blink sequence, without UI selection rings.
        12 | 14 | 16 | 18 => {
            if runner.step == 12 {
                let mut bp = CreatureBlueprint::preset_biped();
                bp.coat = COAT_THEMES[0].coat;
                bank.load_from_blueprint(bp);
                bank.active_form = CreatureFormId::Baby;
                bp_comp.blueprint = bank.get_form(bank.active_form);
                bp_comp.mark_dirty();
                driver.activity = AnimationActivity::Signaling;
                orbit.yaw = std::f32::consts::PI - 0.17;
                orbit.pitch = 0.045;
                orbit.distance = 1.31;
                orbit.target = Vec3::new(0.064, 0.702, -0.065);
                state.status_message = "Face and hand detail".into();
            } else if runner.step == 14 {
                bank.active_form = CreatureFormId::AdultFemale;
                bp_comp.blueprint = bank.get_form(bank.active_form);
                bp_comp.mark_dirty();
                driver.activity = AnimationActivity::Idle;
                orbit.yaw = std::f32::consts::PI - 0.27;
                orbit.distance = 1.32;
                orbit.target = Vec3::new(0.0, 1.10, -0.10);
                state.status_message = "Eyelid detail".into();
            }
            driver.time_sec = match runner.step {
                12 => 0.25,
                14 => 2.34,
                16 => 2.39,
                _ => 2.57,
            };
            runner.wait_frames = 6;
            runner.step += 1;
        }
        13 | 15 | 17 | 19 => {
            let names = ["07_wave_detail.png", "08_half_blink.png", "09_closed_lids.png", "10_portrait.png"];
            let path = runner.out_dir.join(names[(runner.step - 13) / 2]);
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 9;
            runner.step += 1;
        }
        20 | 22 | 24 | 26 | 28 => {
            use bevy_creature_forge::StudioTool;
            if runner.step == 20 {
                *orbit = StudioOrbitCamera::default();
                state.selected_attachment = Some(2);
                state.select_tool(StudioTool::Rotate);
                driver.time_sec = 0.25;
            } else if runner.step == 22 {
                state.select_tool(StudioTool::Morph);
            } else if runner.step == 24 {
                state.select_tool(StudioTool::Body);
            } else if runner.step == 26 {
                state.open_gallery(true);
            } else {
                state.test_drive(true, true);
                orbit.yaw = std::f32::consts::PI - 0.25;
                driver.activity = AnimationActivity::Signaling;
            }
            runner.wait_frames = 12;
            runner.step += 1;
        }
        21 | 23 | 25 | 27 | 29 => {
            let names = ["11_rotate.png", "12_morph.png", "13_spine.png", "14_gallery.png", "15_drive.png"];
            let path = runner.out_dir.join(names[(runner.step - 21) / 2]);
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(path));
            runner.wait_frames = 9;
            runner.step += 1;
        }
        _ => {
            exit.write(AppExit::Success);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_accepts_a_dropped_path_and_requires_unambiguous_actions() {
        let args = |s: &[&str]| parse(s.iter().map(|s| std::ffi::OsString::from(*s)));
        let opts = args(&["my fox.blend", "--size", "1024x700", "--export", "fox.json"]).unwrap();
        assert_eq!(opts.input, Some(PathBuf::from("my fox.blend")));
        assert_eq!(opts.size, Some((1024, 700)));
        assert_eq!(opts.export, Some(PathBuf::from("fox.json")));
        assert!(args(&["--open", "--clean"]).is_err());
        assert!(args(&["--export"]).is_err());
        assert!(args(&["--open", "a.png", "b.png"]).is_err());
        assert!(args(&["a.png", "--starter", "glider"]).is_err());
        assert!(args(&["--export", "a.json", "--capture", "a.png"]).is_err());
        assert!(args(&["--size", "huge"]).is_err());
    }
}
