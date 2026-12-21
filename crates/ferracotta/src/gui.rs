//! Double-clickable Windows launcher. The ferracotta command uses a
//! console subsystem so shells wait for it and receive the exit status.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod desktop;

fn main() -> bevy::app::AppExit {
    desktop::run(true, true)
}
