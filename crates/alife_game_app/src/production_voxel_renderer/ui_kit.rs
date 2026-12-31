//! Shared Bevy UI builders and change-guarded mutators to cut boilerplate and prevent layout churn.

use accesskit::{Action as AccessibleAction, Role, Toggled};
use bevy::{
    a11y::AccessibilityNode,
    ecs::message::MessageCursor,
    input::mouse::{MouseScrollUnit, MouseWheel},
    picking::{
        events::{PointerPress, PointerState},
        hover::{HoverMap, Hovered},
        pointer::{PointerButton, PointerId},
        Pickable,
    },
    prelude::*,
    ui::FocusPolicy,
};

pub(crate) use crate::tier_badge;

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

pub(crate) fn set_display_shown(node: &mut Mut<Node>, show: bool) {
    set_display_if_changed(node, if show { Display::Flex } else { Display::None });
}

pub(crate) fn set_width_pct_if_changed(node: &mut Mut<Node>, pct: f32) {
    if node.width != Val::Percent(pct) {
        node.width = Val::Percent(pct);
    }
}

pub(crate) fn set_vis_if_changed(vis: &mut Mut<Visibility>, show: bool) {
    vis.set_if_neq(if show { Visibility::Visible } else { Visibility::Hidden });
}

pub(crate) fn set_inherited_vis(vis: &mut Mut<Visibility>, show: bool) {
    vis.set_if_neq(if show { Visibility::Inherited } else { Visibility::Hidden });
}

pub(crate) fn set_shown(node: &mut Mut<Node>, vis: &mut Mut<Visibility>, show: bool) {
    set_display_shown(node, show);
    set_inherited_vis(vis, show);
}

pub(crate) fn set_a11y_hidden(node: &mut AccessibilityNode, hidden: bool) {
    if node.is_hidden() != hidden {
        if hidden {
            node.set_hidden();
        } else {
            node.clear_hidden();
        }
    }
}

pub(crate) fn set_a11y_toggled(node: &mut AccessibilityNode, on: bool) {
    let next = if on { Toggled::True } else { Toggled::False };
    if node.toggled() != Some(next) {
        node.set_toggled(next);
    }
}

pub(crate) fn set_a11y_disabled(node: &mut AccessibilityNode, disabled: bool) {
    if node.is_disabled() != disabled {
        if disabled {
            node.set_disabled();
        } else {
            node.clear_disabled();
        }
    }
}

pub(crate) fn set_a11y_label(node: &mut AccessibilityNode, label: &str) {
    if node.label() != Some(label) {
        node.set_label(label);
    }
}

pub(crate) fn set_a11y_desc(node: &mut AccessibilityNode, desc: Option<&str>) {
    if node.description() != desc {
        if let Some(d) = desc {
            node.set_description(d);
        } else {
            node.clear_description();
        }
    }
}

pub(crate) fn set_image_if_changed(img: &mut Mut<ImageNode>, handle: &Handle<Image>) {
    if img.image != *handle {
        img.image = handle.clone();
    }
}

pub(crate) fn paint_surface(bg: &mut Mut<BackgroundColor>, border: &mut Mut<BorderColor>, fill: Color, rim: Color) {
    bg.set_if_neq(BackgroundColor(fill));
    border.set_if_neq(BorderColor::all(rim));
}

pub(crate) fn overlay(bg: Color, z: i32) -> (Node, BackgroundColor, GlobalZIndex) {
    (
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            ..default()
        },
        BackgroundColor(bg),
        GlobalZIndex(z),
    )
}

pub(crate) fn spawn_child(world: &mut World, parent: Entity, bundle: impl Bundle) -> Entity {
    world.spawn((bundle, ChildOf(parent))).id()
}

pub(crate) fn wheel_scroll_delta(
    world: &World,
    cursor: &mut MessageCursor<MouseWheel>,
    window: Option<Entity>,
    line_px: f32,
    pixel_scale: f32,
) -> f32 {
    world.get_resource::<Messages<MouseWheel>>().map_or(0.0, |msgs| {
        cursor
            .read(msgs)
            .filter(|ev| ev.y.is_finite() && window.is_none_or(|w| ev.window == w))
            .map(|ev| match ev.unit {
                MouseScrollUnit::Line => ev.y * line_px,
                MouseScrollUnit::Pixel => ev.y * pixel_scale,
            })
            .sum()
    })
}

/// Builds an AccessKit node with a role and label (adding `Click` for buttons).
pub(crate) fn a11y(role: Role, text: impl Into<Box<str>>) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(text);
    if matches!(role, Role::Button | Role::Tab | Role::CheckBox | Role::Switch) {
        node.add_action(AccessibleAction::Click);
    }
    AccessibilityNode(node)
}

/// Hidden non-interactive decoration bundle for labels and glyphs inside buttons.
pub(crate) fn hidden_decor() -> (FocusPolicy, Pickable, AccessibilityNode) {
    let mut n = accesskit::Node::new(Role::Image);
    n.set_hidden();
    (FocusPolicy::Pass, Pickable::IGNORE, AccessibilityNode(n))
}

/// Flex row container `Node`.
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
pub(crate) fn column(gap: f32) -> Node {
    Node { display: Display::Flex, flex_direction: FlexDirection::Column, row_gap: Val::Px(gap), ..default() }
}

/// Framed panel bundle with background, border, padding, and corner radius.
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
pub(crate) fn label(text: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (Text::new(text), TextFont::from_font_size(size), TextColor(color), hidden_decor())
}

/// Text label bundle visible to screen readers (`Role::Label`).
pub(crate) fn live_label(text: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (Text::new(text), TextFont::from_font_size(size), TextColor(color))
}

/// Only UI controls block world gestures. A press must start on the control,
/// so dragging a held button across the menu cannot activate another control.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[require(Hovered)]
pub(crate) enum UiPointer {
    #[default]
    None,
    Hovered,
    Pressed,
}

pub(crate) fn update_pointer(
    mut presses: MessageReader<PointerPress>,
    pointers: Res<PointerState>,
    hover: Res<HoverMap>,
    parents: Query<&ChildOf>,
    mut active: Local<std::collections::HashMap<PointerId, Entity>>,
    mut controls: Query<(Entity, &Hovered, &mut UiPointer, Option<&InheritedVisibility>)>,
) {
    // A label can be the hit target. Only its closest control owns the press.
    let control_at =
        |target| std::iter::once(target).chain(parents.iter_ancestors(target)).find(|&e| controls.contains(e));
    active.retain(|id, control| {
        pointers.get(*id, PointerButton::Primary).is_some_and(|s| !s.pressing.is_empty())
            && hover.get(id).is_some_and(|hits| hits.keys().any(|&target| control_at(target) == Some(*control)))
    });
    for press in presses.read().filter(|p| p.button == PointerButton::Primary) {
        if let Some(control) = control_at(press.entity) {
            active.insert(press.pointer.id, control);
        }
    }
    for (entity, hovered, mut state, visible) in &mut controls {
        let next = if !hovered.get() || visible.is_some_and(|v| !v.get()) {
            UiPointer::None
        } else if active.values().any(|&e| e == entity) {
            UiPointer::Pressed
        } else {
            UiPointer::Hovered
        };
        state.set_if_neq(next);
    }
}
