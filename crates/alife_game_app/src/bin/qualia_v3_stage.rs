use std::{fs::File, io::Read, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (population, source, output, request) = match args.as_slice() {
        [source, output, request] => (false, source, output, request),
        [mode, source, output, request] if mode.as_os_str() == "--population" => {
            (true, source, output, request)
        }
        _ => return Err("usage: qualia_v3_stage [--population] SOURCE OUTPUT STAGE.json".into()),
    };
    let mut bytes = Vec::new();
    File::open(request)?.take(262145).read_to_end(&mut bytes)?;
    if bytes.len() > 262144 {
        return Err("oversized stage recipe".into());
    }
    let source = source.clone();
    let output = output.clone();
    let result = std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            if population {
                alife_game_app::run_qualia_population(&source, &output, &bytes)
            } else {
                alife_game_app::run_qualia_stage(&source, &output, &bytes)
            }
            .map_err(|e| e.to_string())
        })?
        .join()
        .map_err(|_| "native stage panicked")??;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
