fn main() -> Result<(), String> {
    std::thread::Builder::new()
        .name("hot-weight-workbench".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(alife_game_app::hot_weight_workbench::run_daemon)
        .map_err(|error| error.to_string())?
        .join()
        .map_err(|_| "workbench thread panicked".to_string())?
}
