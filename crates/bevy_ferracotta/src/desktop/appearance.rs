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
    let mut style = theme(options, &parts::root(options.library.clone(), desktop))?;
    if let Some(p) = options.icons.as_deref() {
        style.icons = builtin(p).ok_or("For a template choose --icons kilnivore or neutral")?;
    }
    if let Some(dir) = &options.export_icons {
        // A new directory only. Never overwrite an artist's work.
        fs::create_dir(dir).map_err(|e| format!("Choose a new icon directory. {}: {e}", dir.display()))?;
        for name in ICON_NAMES {
            let bytes = StudioIcons::png(style.icons, name)?;
            let file = dir.join(format!("{name}.mask.png"));
            fs::File::create_new(&file)
                .and_then(|mut f| f.write_all(&bytes))
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        println!("{}", serde_json::json!({"ok":true,"base":style.icons,"directory":dir,"files":ICON_NAMES.len()}));
    } else {
        println!("{}", serde_json::to_string_pretty(&style).map_err(|e| e.to_string())?);
    }
    Ok(true)
}

pub(super) fn install(app: &mut App, options: &Options, desktop: bool, style: StudioTheme) -> Result<(), String> {
    let home = parts::root(options.library.clone(), desktop);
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
