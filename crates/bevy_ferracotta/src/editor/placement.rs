//! One placement operation for hover and drop. Only a successful drop
//! crosses into the document, undo stack and personal part library.
use super::*;
use crate::runtime::PlacementPreview;
use ferracotta_core::blueprint::{MAX_SCALE, MIN_SCALE};
use ferracotta_core::{PartBlueprint, PartDescriptor};

#[derive(Clone, Copy)]
pub(super) struct Adjustment {
    scale: f32,
    turn: Vec2,
    pinned_at: Option<Vec2>,
}

impl Default for Adjustment {
    fn default() -> Self {
        Self { scale: 1., turn: Vec2::ZERO, pinned_at: None }
    }
}

impl Adjustment {
    pub fn pinned(self) -> bool {
        self.pinned_at.is_some()
    }
}

/// Read before picking so the last wheel step or turn is included in a drop.
pub(super) fn adjust(
    mut state: ResMut<StudioState>,
    windows: Query<&Window>,
    buttons: Res<ButtonInput<MouseButton>>,
    mut motion: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
) {
    let delta: Vec2 = motion.read().map(|ev| ev.delta).filter(|d| d.is_finite()).sum();
    let scroll = scaling::wheel_lines(wheel.read());
    if state.placing_part_id.is_none() || state.active_tab != StudioTab::Sculpt {
        state.tools.adjustment = None;
        return;
    }
    let cursor = windows.single().ok().and_then(|window| state.cursor(window));
    let blocked = state.tools.over_ui
        || state.tools.hidden
        || state.tools.gallery
        || state.tools.quick_help
        || state.tools.confirm_autogen
        || state.tools.import.is_some();
    let edit = state.tools.adjustment.get_or_insert_default();
    let Some(cursor) = cursor.filter(|_| !blocked) else {
        edit.pinned_at = None;
        return;
    };
    if scroll.is_finite() && scroll != 0. {
        edit.scale = (edit.scale * (scroll * 0.1).exp()).clamp(MIN_SCALE, MAX_SCALE);
    }
    let orbit = buttons.pressed(MouseButton::Right);
    let rotate = buttons.pressed(MouseButton::Middle);
    if rotate && !orbit {
        edit.turn += delta * 0.01;
    }
    // Mouse motion belongs to the turn, not to picking. Keep the last
    // surface contact until the pointer moves again after release.
    if rotate || orbit {
        edit.pinned_at = Some(cursor);
    } else if edit.pinned_at != Some(cursor) {
        edit.pinned_at = None;
    }
}

pub(super) struct Draft {
    pub blueprint: CreatureBlueprint,
    pub id: u32,
    pub mirrored: bool,
}

pub(super) fn draft(
    original: &CreatureBlueprint,
    sdf: &SpineSdf,
    desc: &PartDescriptor,
    recipe: Option<&PartBlueprint>,
    snap: HoverSnapTarget,
    single: bool,
    edit: Adjustment,
) -> topology::Change<Draft> {
    let eye = desc.default_role == ferracotta_core::PartRole::VisionOrgan;
    let symmetry = if single {
        SymmetryMode::Single
    } else if eye {
        SymmetryMode::BilateralX
    } else {
        desc.default_symmetry
    };
    // Cage offsets are stored in the node's rolled frame; the hit itself
    // is creature-local, so its x decides the side.
    let local_x = match &snap {
        HoverSnapTarget::Converted(hit) => Some(hit.position[0]),
        // A forward-facing head's +X axis points to the creature's -X side.
        // Orient side-specific ears in creature space, like a torso drop.
        HoverSnapTarget::Part { position, .. } if desc.default_role == ferracotta_core::PartRole::HearingOrgan => {
            Some(position[0])
        }
        _ => None,
    };
    let mut anchor = snap.anchor(sdf, desc.default_embed_depth);
    let mirrored_tip = match &anchor {
        AttachmentAnchor::LimbJoint { parent_mirrored: true, .. } => true,
        AttachmentAnchor::PartSurface { parent_attachment_id, parent_mirrored: true, .. } => {
            original.attachments.iter().any(|a| a.id == *parent_attachment_id && a.symmetry == SymmetryMode::BilateralX)
        }
        _ => false,
    };
    let left = symmetry == SymmetryMode::BilateralX
        && match &anchor {
            AttachmentAnchor::SdfSurface { radial_dir, .. } => radial_dir[0] < 0.,
            AttachmentAnchor::Cage { offset, .. } => local_x.map_or(offset[0] < 0., |x| x < 0.),
            AttachmentAnchor::PartSurface { parent_attachment_id, local_offset, .. } => {
                !original
                    .attachments
                    .iter()
                    .any(|a| a.id == *parent_attachment_id && a.symmetry == SymmetryMode::BilateralX)
                    && local_x.unwrap_or(local_offset[0]) < 0.
            }
            _ => false,
        };
    if left {
        topology::mirror_in(original, &mut anchor);
    }
    let mut blueprint = original.clone();
    let on_limb = matches!(anchor, AttachmentAnchor::LimbJoint { .. });
    let id = topology::place(&mut blueprint, desc, recipe.map(|r| &r.part), anchor, symmetry)?;
    let mirrored = left || mirrored_tip;
    let part = blueprint.attachments.iter_mut().find(|a| a.id == id).ok_or("Missing placed part")?;
    // Only a tip swap returns a whole limb when dropping onto a joint.
    if on_limb && part.limb_chain.is_some() {
        let mut tip = part.design.tip_transform.unwrap_or_default();
        tip.scale = (tip.scale * edit.scale).clamp(MIN_SCALE, MAX_SCALE);
        tip.pitch += edit.turn.y;
        tip.yaw += if mirrored && part.symmetry == SymmetryMode::BilateralX { -edit.turn.x } else { edit.turn.x };
        part.design.tip_transform = (tip != Default::default()).then_some(tip);
    } else {
        part.scale = part.scale.map(|s| (s * edit.scale).clamp(MIN_SCALE, MAX_SCALE));
        for (axis, radians) in [edit.turn.y, edit.turn.x].into_iter().enumerate() {
            if radians != 0. {
                gizmo::turn(part, axis, radians, mirrored);
            }
        }
    }
    // Placement normalizes both halves to the same anchor. Keep the eye's
    // original handedness under the cursor and reflect its partner instead.
    if eye && symmetry == SymmetryMode::BilateralX && mirrored {
        part.design.flipped = !part.design.flipped;
    }
    blueprint.validate().map_err(|_| "That edit exceeds the creature or imported mesh limits")?;
    Ok(Draft { blueprint, id, mirrored })
}

// Distance from the press is not clearance from the animal. A fast drag
// from an ankle can end far from the press but just miss the hip. Trace a
// cone around the cursor before offering to remove an attached part.
pub(super) fn near_body(sdf: &SpineSdf, heads: &[(Vec3, f32)], origin: Vec3, dir: Vec3, slope: f32) -> bool {
    for &(center, radius) in heads {
        let to = center - origin;
        let t = to.dot(dir).max(0.0);
        let closest = origin + dir * t;
        if closest.distance(center) <= radius + t * slope {
            return true;
        }
    }
    let (lo, hi) = sdf.bounds();
    let radius = Vec3::from_array(lo).abs().max(Vec3::from_array(hi).abs()).length();
    let far = (origin.length() + radius) / (1. - slope).max(0.01);
    let mut t = 0.;
    for _ in 0..48 {
        let gap = sdf.eval((origin + dir * t).to_array()) - t * slope;
        if gap < 0.002 {
            return true;
        }
        t += gap / (1. + slope);
        if t > far {
            return false;
        }
    }
    true
}

pub(super) fn remove(
    bp: &mut CreatureBlueprintComponent,
    state: &mut StudioState,
    history: &mut StudioHistory,
    id: u32,
    single: bool,
    first_edit: bool,
) {
    if first_edit {
        // The release can reach the tray before any intermediate frame
        // separates the pair. Only remove the side that was picked up.
        let result = topology::commit(bp, history, |doc| {
            let split = single && doc.attachments.iter().any(|a| a.id == id && a.symmetry == SymmetryMode::BilateralX);
            let target = if split { topology::unpair(doc, id, state.selected_mirrored)? } else { id };
            topology::delete(doc, target);
            Ok(())
        });
        if let Err(e) = result {
            state.tools.notice = Some(e.into());
        }
    } else {
        // An earlier move/unpair already owns the undo snapshot.
        topology::delete(&mut bp.blueprint, id);
        bp.mark_dirty();
    }
    state.selected_attachment = None;
    state.cancel_gesture();
}

pub(super) fn present(
    mut commands: Commands,
    state: Res<StudioState>,
    root: Query<(Entity, Option<&PlacementPreview>), With<StudioCreatureRoot>>,
) {
    let Ok((owner, previous)) = root.single() else { return };
    if let Some(v) = rigging::overlay(&state) {
        if previous.is_none_or(|p| !std::sync::Arc::ptr_eq(&p.0, v)) {
            commands.entity(owner).insert(PlacementPreview(v.clone()));
        }
        return;
    }
    let pending = state.tools.placement.as_ref().filter(|_| {
        state.placing_part_id.is_some()
            && state.hover_snap.is_some()
            && !state.tools.hidden
            && !state.tools.over_ui
            && state.active_tab == StudioTab::Sculpt
            && !state.tools.gallery
            && state.tools.import.is_none()
    });
    match pending {
        Some((bp, _)) if previous.is_none_or(|p| &p.0 != bp) => {
            commands.entity(owner).insert(PlacementPreview(bp.clone()));
        }
        None if previous.is_some() => {
            commands.entity(owner).remove::<PlacementPreview>();
        }
        _ => {}
    }
}
