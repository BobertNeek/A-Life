//! Island controls use the same ink and paper as the sanctuary.
pub(super) use super::parchment::{
    border, button, decoration, label, AMBER, CORAL, HOVER, INK, PAPER as PANEL, SAGE, STONE as SEAM, WALNUT as BRONZE,
    WELL,
};
use super::{parchment, ui_kit::UiPointer};
use bevy::prelude::*;

pub(super) fn shadow() -> BoxShadow {
    BoxShadow::new(Color::srgba(0.12, 0.06, 0.03, 0.36), px(0), px(4), px(0), px(11))
}

pub(super) fn text(value: impl Into<String>, size: f32) -> impl Bundle {
    (Text::new(value), TextFont::from_font_size(size), TextColor(INK), decoration())
}

pub(super) fn icon(image: Handle<Image>, size: f32) -> impl Bundle {
    (
        ImageNode::new(image).with_color(INK),
        Node { width: px(size), height: px(size), flex_shrink: 0., ..default() },
        decoration(),
    )
}

pub(super) fn tooltip(world: &mut World, parent: Entity, label: &str, below: bool) -> Entity {
    let child = parchment::tooltip(world, parent, label, below);
    let container = world.get::<ChildOf>(child).unwrap().parent();
    world.entity_mut(child).insert(TextColor(INK));
    world.entity_mut(container).insert((BackgroundColor(PANEL), BorderColor::all(BRONZE), shadow()));
    child
}

pub(super) fn button_color(pointer: UiPointer, active: bool) -> Color {
    match pointer {
        UiPointer::Pressed => parchment::AMBER,
        UiPointer::Hovered => HOVER,
        UiPointer::None if active => parchment::GOLD,
        UiPointer::None => WELL,
    }
}
