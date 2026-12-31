//! Studio configuration and editable icon kit. No window or graphics
//! device is needed to discover or extract the built-in artwork.
use super::*;
use bevy_ferracotta::{IconSet, StudioIcons, StudioTheme, ICON_NAMES};
use std::path::Path;

pub(super) fn theme(options: &Options, home: &Path) -> Result<StudioTheme, String> {
    let local = home.join("theme.json");
    let file = match options.theme.as_deref() {
        Some(path) if path.as_os_str() == "kiln" => return Ok(StudioTheme::kiln()),
        Some(path) if path.as_os_str() == "neutral" => return Ok(StudioTheme::neutral()),
        Some(path) => path,
        None if local.is_file() => &local,
        None => return Ok(StudioTheme::default()),
    };
    parts::read_json_limited(file, 65536, "Studio theme exceeds 64 KiB", false)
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
    if let Some(p) = &options.icons {
        style.icons = builtin(p).ok_or("Choose --icons kilnivore or neutral for --print-theme or --export-icons")?;
    }
    let Some(dir) = &options.export_icons else {
        println!("{}", serde_json::to_string_pretty(&style).map_err(|e| e.to_string())?);
        return Ok(true);
    };
    let clean = parts::strip_trailing_seps(dir);
    let msg = format!("Choose a new icon directory. {} already exists", clean.display());
    let dir = parts::write_dir_atomic(&clean, "ferracotta-icons", &msg, |tmp| {
        for name in ICON_NAMES {
            let file = tmp.join(format!("{name}.mask.png"));
            parts::create_synced(&file, &StudioIcons::png(style.icons, name)?)
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        Ok(())
    })?;
    println!(
        "{}",
        serde_json::json!({"ok":true,"base":style.icons,"directory":dir.to_string_lossy(),"files":ICON_NAMES.len()})
    );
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
