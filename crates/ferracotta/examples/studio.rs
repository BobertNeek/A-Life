//! Standalone 3D Creature Studio example.
#[path = "../src/desktop.rs"]
mod desktop;

fn main() -> bevy::app::AppExit {
    desktop::run(false, false)
}
