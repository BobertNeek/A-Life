//! Studio configuration and editable icon kit. No window or graphics
//! device is needed to discover or extract the built-in artwork.
use super::*;
use bevy_ferracotta::{IconSet, StudioIcons, StudioTheme, ICON_NAMES};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
};

pub(super) fn theme(options: &Options, home: &Path) -> Result<StudioTheme, String> {
    let local = home.join("theme.json");
    let file = match options.theme.as_deref() {
        Some(path) if path.as_os_str() == "kiln" => return Ok(StudioTheme::kiln()),
        Some(path) if path.as_os_str() == "neutral" => return Ok(StudioTheme::neutral()),
        Some(path) => path,
        None if local.is_file() => &local,
        None => return Ok(StudioTheme::default()),
    };
    let mut raw = Vec::new();
    fs::File::open(file)
        .and_then(|f| f.take(65537).read_to_end(&mut raw))
        .map_err(|e| format!("{}: {e}", file.display()))?;
    if raw.len() > 65536 {
        return Err("Studio theme exceeds 64 KiB".into());
    }
    let bytes = raw.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&raw);
    serde_json::from_slice(bytes).map_err(|e| format!("{}: {e}", file.display()))
}

fn builtin(path: &Path) -> Option<IconSet> {
    match path.to_str()? {
        "kilnivore" => Some(IconSet::Kilnivore),
        "neutral" => Some(IconSet::Neutral),
        _ => None,
    }
}

pub(super) fn discover(options: &Options, desktop: bool) -> Result<bool, String> {
    if options.list_icons {
        println!("{}", serde_json::json!({"sets": ["kilnivore","neutral"],"icons": ICON_NAMES}));
        return Ok(true);
    }
    if !options.print_theme && options.export_icons.is_none() {
        return Ok(false);
    }
    let mut style = theme(options, &parts::validated_root(options.library.clone(), desktop)?)?;
    if let Some(p) = options.icons.as_deref() {
        style.icons = builtin(p).ok_or("Choose --icons kilnivore or neutral for --print-theme or --export-icons")?;
    }
    if let Some(dir) = &options.export_icons {
        // Stage in a temporary sibling directory and rename atomically so a failure never leaves half-written masks.
        let dir = parts::strip_trailing_seps(dir);
        parts::check_output_preflight(&dir, true)?;
        let tmp = dir.with_file_name(format!(
            ".ferracotta-icons-{}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos()
        ));
        fs::create_dir(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        let res = (|| -> Result<(), String> {
            for name in ICON_NAMES {
                let bytes = StudioIcons::png(style.icons, name)?;
                let file = tmp.join(format!("{name}.mask.png"));
                fs::File::create_new(&file)
                    .and_then(|mut f| {
                        f.write_all(&bytes)?;
                        f.sync_all()
                    })
                    .map_err(|e| format!("{}: {e}", file.display()))?;
            }
            if parts::path_exists_any(&dir)? {
                return Err(format!("Choose a new icon directory. {} already exists", dir.display()));
            }
            fs::rename(&tmp, &dir).map_err(|e| format!("{}: {e}", dir.display()))
        })();
        if let Err(e) = res {
            let _ = fs::remove_dir_all(&tmp);
            return Err(e);
        }
        println!(
            "{}",
            serde_json::json!({"ok":true,"base":style.icons,"directory":dir.to_string_lossy(),"files":ICON_NAMES.len()})
        );
    } else {
        println!("{}", serde_json::to_string_pretty(&style).map_err(|e| e.to_string())?);
    }
    Ok(true)
}

pub(super) fn install(app: &mut App, options: &Options, desktop: bool, style: StudioTheme) -> Result<(), String> {
    let home = parts::validated_root(options.library.clone(), desktop)?;
    let local = home.join("Icons");
    let icons = match options.icons.as_deref().or_else(|| local.is_dir().then_some(local.as_path())) {
        Some(p) => match builtin(p) {
            Some(set) => StudioIcons::new(set),
            None => StudioIcons::from_directory(p, &mut app.world_mut().resource_mut::<Assets<Image>>())?,
        },
        None => StudioIcons::default(),
    };
    app.insert_resource(style).insert_resource(icons);
    Ok(())
}

