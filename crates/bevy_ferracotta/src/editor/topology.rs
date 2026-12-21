//! Gesture state and the undo boundary for the shared topology operations.
use super::*;
pub(super) use ferracotta_core::topology::{
    delete, duplicate, mirror, mirror_in, place, spine, tip_for, unpair, Change,
};

pub(super) fn commit<T>(
    bp: &mut CreatureBlueprintComponent,
    history: &mut StudioHistory,
    edit: impl FnOnce(&mut CreatureBlueprint) -> Change<T>,
) -> Change<T> {
    let mut next = bp.blueprint.clone();
    let result = edit(&mut next)?;
    next.validate().map_err(|_| "That edit exceeds the creature or imported mesh limits")?;
    if next != bp.blueprint {
        history.push(std::mem::replace(&mut bp.blueprint, next));
        bp.mark_dirty();
    }
    Ok(result)
}

#[derive(Clone, Copy)]
pub(super) struct Section {
    pub id: u32,
    pub index: usize,
    pub start: Vec2,
}

pub(super) fn transplant(bp: &mut CreatureBlueprint, section: Section, drop: AttachmentAnchor) -> Change<u32> {
    ferracotta_core::topology::transplant(bp, section.id, section.index, drop)
}
