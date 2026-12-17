//! Standalone 3D Creature Studio example.
//!
//! Run interactively:
//!   cargo run -p bevy_ferracotta --example studio
//!
//! Run a quick automated smoke check (renders 6 frames and exits cleanly):
//!   cargo run -p bevy_ferracotta --example studio -- --smoke
//!
//! Capture showcase PNG screenshots across Sculpt, Paint (Fur & Scales), Pregnant, Baby, and Elder:
//!   cargo run -p bevy_ferracotta --example studio -- --capture-showcase <dir>

#[path = "../src/desktop.rs"]
mod desktop;

fn main() -> bevy::app::AppExit {
    desktop::run(false, false)
}
