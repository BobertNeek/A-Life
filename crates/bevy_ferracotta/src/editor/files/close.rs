//! Optional close handling for a dedicated Studio window. A host game
//! owns its own window and never installs this plugin.
use super::*;
use bevy::{app::AppExit, ecs::system::NonSendMarker, window::WindowCloseRequested};
use rfd::{MessageButtons, MessageDialog, MessageDialogResult, MessageLevel};

/// Add after `FerracottaEditorPlugin` on a dedicated desktop window with
/// `WindowPlugin::close_when_requested` disabled. An edited creature can
/// be saved to the Sculptiary, discarded, or kept open.
pub struct StudioCloseGuard;

impl Plugin for StudioCloseGuard {
    fn build(&self, app: &mut App) {
        let clean = app.world().resource::<StudioFormBank>().pack_for_save().digest();
        app.world_mut().resource_mut::<Io>().saved = Some(clean);
        app.add_systems(PostUpdate, on_close.run_if(game::standalone));
    }
}

fn snapshot_if_changed(
    bank: &StudioFormBank,
    active: &CreatureBlueprint,
    saved: Option<[u8; 32]>,
) -> Option<CreatureBlueprint> {
    let mut snapshot = bank.clone();
    snapshot.store_current(active);
    let packed = snapshot.pack_for_save();
    (saved != Some(packed.digest())).then_some(packed)
}

fn finish(
    choice: MessageDialogResult,
    document: &CreatureBlueprint,
    base: &Path,
    theme: &StudioTheme,
) -> Result<bool, String> {
    match choice {
        MessageDialogResult::Yes => stash(base, document, theme).map(|_| true),
        MessageDialogResult::No => Ok(true),
        _ => Ok(false),
    }
}

#[allow(clippy::too_many_arguments)]
fn on_close(
    _: NonSendMarker,
    mut requests: MessageReader<WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
    mut state: ResMut<StudioState>,
    bank: Res<StudioFormBank>,
    io: Res<Io>,
    style: Res<StudioTheme>,
    subject: Query<&CreatureBlueprintComponent, With<StudioCreatureRoot>>,
    review: Res<ImportReview>,
) {
    if requests.read().count() == 0 {
        return;
    }
    // A save dialog can be open or an import can still be writing files.
    // Never exit underneath it or mark a later edit as already saved.
    if io.task.is_some() || io.photo.is_some() || state.tools.hidden || state.tools.pending.is_some() {
        state.tools.notice = Some("A file operation is in progress. Close again when it finishes.".into());
        return;
    }
    if review.active()
        && MessageDialog::new()
            .set_title("Close Studio")
            .set_description("Discard the current import review?")
            .set_buttons(MessageButtons::YesNo)
            .show()
            != MessageDialogResult::Yes
    {
        return;
    }
    if let Ok(actor) = subject.single() {
        if let Some(packed) = snapshot_if_changed(&bank, &actor.blueprint, io.saved) {
            let answer = MessageDialog::new()
                .set_title("Unsaved creature")
                .set_description(format!("Save all five forms of {} to the Sculptiary before closing?", packed.name))
                .set_buttons(MessageButtons::YesNoCancel)
                .show();
            match finish(answer, &packed, &state.save_path, &style) {
                Ok(true) => (),
                Ok(false) => return,
                Err(error) => {
                    MessageDialog::new()
                        .set_level(MessageLevel::Error)
                        .set_title("Could not save. Studio is still open.")
                        .set_description(error)
                        .show();
                    return;
                }
            }
        }
    }
    exit.write(AppExit::Success);
}

