//! Shared Bevy UI builders and change-guarded mutators to cut boilerplate and prevent layout churn.

#[cfg(feature = "gpu-runtime")]
use accesskit::{Action as AccessibleAction, Role};
use bevy::prelude::*;
#[cfg(feature = "gpu-runtime")]
use bevy::{a11y::AccessibilityNode, picking::Pickable, ui::FocusPolicy};

// Keep the change-detection wrapper intact until a write is necessary.
// Coercing it to &mut Text (or Node) marks every item changed on every frame.
pub(crate) fn set_text_if_changed(text: &mut Mut<Text>, next: &str) -> bool {
    if text.0 == next {
        return false;
    }
    next.clone_into(&mut text.0);
    true
}

pub(crate) fn set_display_if_changed(node: &mut Mut<Node>, next: Display) {
    if node.display != next {
        node.display = next;
    }
}

pub(crate) fn set_width_pct_if_changed(node: &mut Mut<Node>, pct: f32) {
    if node.width != Val::Percent(pct) {
        node.width = Val::Percent(pct);
    }
}

pub(crate) fn set_vis_if_changed(vis: &mut Mut<Visibility>, show: bool) {
    vis.set_if_neq(if show { Visibility::Visible } else { Visibility::Hidden });
}

/// Builds an AccessKit node with a role and label (adding `Click` for buttons).
#[cfg(feature = "gpu-runtime")]
pub(crate) fn a11y(role: Role, text: impl Into<Box<str>>) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(text);
    if matches!(role, Role::Button | Role::Tab | Role::CheckBox | Role::Switch) {
        node.add_action(AccessibleAction::Click);
    }
    AccessibilityNode(node)
}

/// Hidden non-interactive decoration bundle for labels and glyphs inside buttons.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn hidden_decor() -> (FocusPolicy, Pickable, AccessibilityNode) {
    let mut n = accesskit::Node::new(Role::Image);
    n.set_hidden();
    (FocusPolicy::Pass, Pickable::IGNORE, AccessibilityNode(n))
}

/// Flex row container `Node`.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn row(gap: f32, align: AlignItems, justify: JustifyContent) -> Node {
    Node {
        display: Display::Flex,
        flex_direction: FlexDirection::Row,
        column_gap: Val::Px(gap),
        align_items: align,
        justify_content: justify,
        ..default()
    }
}

/// Flex column container `Node`.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn column(gap: f32) -> Node {
    Node { display: Display::Flex, flex_direction: FlexDirection::Column, row_gap: Val::Px(gap), ..default() }
}

/// Framed panel bundle with background, border, padding, and corner radius.
#[cfg(feature = "gpu-runtime")]
pub(crate) fn panel(
    bg: Color,
    border: BorderColor,
    border_px: f32,
    radius_px: f32,
    pad_x: f32,
    pad_y: f32,
    gap: f32,
) -> (Node, BackgroundColor, BorderColor, FocusPolicy) {
    (
        Node {
            display: Display::Flex,
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(gap),
            padding: UiRect::axes(Val::Px(pad_x), Val::Px(pad_y)),
            border: UiRect::all(Val::Px(border_px)),
            border_radius: BorderRadius::all(Val::Px(radius_px)),
            ..default()
        },
        BackgroundColor(bg),
        border,
        FocusPolicy::Block,
    )
}

/// Text label bundle (non-picking, hidden from redundant a11y when nested inside a button).
#[cfg(feature = "gpu-runtime")]
pub(crate) fn label(text: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (Text::new(text), TextFont::from_font_size(size), TextColor(color), hidden_decor())
}

/// Text label bundle visible to screen readers (`Role::Label`).
#[cfg(feature = "gpu-runtime")]
pub(crate) fn live_label(text: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (Text::new(text), TextFont::from_font_size(size), TextColor(color))
}
