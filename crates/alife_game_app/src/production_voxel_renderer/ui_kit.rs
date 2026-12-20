//! Shared Bevy UI builders and change-guarded mutators to cut boilerplate and prevent layout churn.

#[cfg(feature = "gpu-runtime")]
use accesskit::{Action as AccessibleAction, Role};
use alife_core::{BrainCapacityClass, BrainClassId, BrainScaleTier};
#[cfg(feature = "gpu-runtime")]
use bevy::{a11y::AccessibilityNode, picking::Pickable, ui::FocusPolicy};
use bevy::{
    picking::{
        events::{PointerPress, PointerState},
        hover::{HoverMap, Hovered},
        pointer::{PointerButton, PointerId},
    },
    prelude::*,
};

pub(crate) fn tier_badge(class_id: BrainClassId) -> &'static str {
    if class_id == BrainCapacityClass::N512_ID {
        "N512"
    } else if class_id == BrainCapacityClass::N1024_ID {
        "N1024"
    } else if class_id == BrainCapacityClass::N2048_ID {
        "N2048"
    } else if class_id == BrainScaleTier::Large4096.default_class_id() {
        "N4096"
    } else {
        "Unknown"
    }
}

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

#[test]
fn a_primary_press_belongs_to_the_control_where_it_started() {
    use bevy::{
        camera::NormalizedRenderTarget,
        picking::{backend::HitData, events::Pointer, pointer::Location},
    };
    let mut app = App::new();
    app.init_resource::<PointerState>()
        .init_resource::<HoverMap>()
        .add_message::<PointerPress>()
        .add_systems(PreUpdate, update_pointer);
    let panel = app.world_mut().spawn((UiPointer::None, Hovered(true))).id();
    let button = app.world_mut().spawn((UiPointer::None, Hovered(true), ChildOf(panel))).id();
    let label = app.world_mut().spawn(ChildOf(button)).id();
    let other = app.world_mut().spawn((UiPointer::None, Hovered(true))).id();
    let location = Location { target: NormalizedRenderTarget::None { width: 32, height: 32 }, position: Vec2::ZERO };
    let hit = HitData::new(Entity::PLACEHOLDER, 0.0, None, None);
    let press = |button| PointerPress {
        entity: label,
        pointer: Pointer::new(PointerId::Mouse, location.clone()),
        button,
        hit: hit.clone(),
        count: 1,
    };
    app.world_mut().write_message(press(PointerButton::Secondary));
    app.update();
    assert_eq!(app.world().get::<UiPointer>(button), Some(&UiPointer::Hovered));
    app.world_mut().write_message(press(PointerButton::Primary));
    app.update();
    assert_eq!(app.world().get::<UiPointer>(button), Some(&UiPointer::Pressed));
    assert_eq!(app.world().get::<UiPointer>(panel), Some(&UiPointer::Hovered));
    assert_eq!(app.world().get::<UiPointer>(other), Some(&UiPointer::Hovered));

    app.world_mut()
        .resource_mut::<PointerState>()
        .get_mut(PointerId::Mouse, PointerButton::Primary)
        .pressing
        .insert(label, (location, bevy::platform::time::Instant::now(), hit.clone()));
    app.world_mut().resource_mut::<HoverMap>().entry(PointerId::Mouse).or_default().insert(label, hit.clone());
    app.update();
    assert_eq!(app.world().get::<UiPointer>(button), Some(&UiPointer::Pressed));
    app.world_mut().resource_mut::<HoverMap>().insert(PointerId::Mouse, [(other, hit)].into_iter().collect());
    app.world_mut().entity_mut(button).insert(Hovered(false));
    app.update();
    assert_eq!(app.world().get::<UiPointer>(button), Some(&UiPointer::None));
    assert_eq!(app.world().get::<UiPointer>(other), Some(&UiPointer::Hovered));
}
