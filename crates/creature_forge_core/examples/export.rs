//! Export a portable blueprint or the demo biped to a rigged GLB.
use creature_forge_core::{export_glb, CreatureBlueprint};
use std::{
    env, fs,
    io::{Error, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let out = args.next().map(PathBuf::from).ok_or("Usage: export OUTPUT.glb [INPUT.json]")?;
    let bp = match args.next() {
        Some(file) => CreatureBlueprint::from_json(&fs::read_to_string(file)?)?,
        None => CreatureBlueprint::preset_biped(),
    };
    let bytes = export_glb(&bp).map_err(Error::other)?;
    fs::File::create_new(&out)?.write_all(&bytes)?;
    Ok(())
}
