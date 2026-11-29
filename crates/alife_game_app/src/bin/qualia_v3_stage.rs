use std::{fs::File, io::Read, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [source, output, request] = args.as_slice() else {
        return Err("usage: qualia_v3_stage CURRENT OUTPUT STAGE.json".into());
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
            alife_game_app::run_qualia_stage(&source, &output, &bytes).map_err(|e| e.to_string())
        })?
        .join()
        .map_err(|_| "native stage panicked")??;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
