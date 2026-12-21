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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quit_checks_all_forms_and_stashes_only_on_explicit_save() {
        let mut bank = StudioFormBank::new(CreatureBlueprint::preset_biped());
        let initial = bank.pack_for_save().digest();
        bank.active_form = CreatureFormId::Baby;
        assert!(snapshot_if_changed(&bank, &bank.baby, Some(initial)).is_none());
        let mut baby = bank.baby.clone();
        baby.name = "A change in the active form".into();
        let packed = snapshot_if_changed(&bank, &baby, Some(initial)).unwrap();
        bank.store_current(&baby);
        bank.active_form = CreatureFormId::AdultFemale;
        assert!(snapshot_if_changed(&bank, &bank.female, Some(initial)).is_some());
        assert!(snapshot_if_changed(&bank, &bank.female, Some(packed.digest())).is_none());
        let tmp = blender::Temp::new().unwrap();
        let base = tmp.0.join("studio.json");
        let theme = StudioTheme::default();
        assert!(!finish(MessageDialogResult::Cancel, &packed, &base, &theme).unwrap());
        assert!(finish(MessageDialogResult::No, &packed, &base, &theme).unwrap());
        assert!(!sculptiary_folder(&base).exists());
        assert!(finish(MessageDialogResult::Yes, &packed, &base, &theme).unwrap());
        let (cards, skip) = list(&base).unwrap();
        assert_eq!((cards.len(), skip), (1, 0));
        assert_eq!(read(&cards[0].path).unwrap(), packed);
        // A blocked destination must leave the document open.
        fs::write(tmp.0.join("blocked"), b"original").unwrap();
        assert!(finish(MessageDialogResult::Yes, &packed, &tmp.0.join("blocked/studio.json"), &theme).is_err());
    }
}
