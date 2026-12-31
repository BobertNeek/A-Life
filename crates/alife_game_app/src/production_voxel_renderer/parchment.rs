//! Parchment HUD surfaces and shared interaction styling.
use crate::production_voxel_renderer::ui_kit::UiPointer;
use accesskit::{Action, Role};
use bevy::{
    a11y::AccessibilityNode,
    picking::Pickable,
    prelude::*,
    ui::{BorderRadius, FocusPolicy, UiRect},
};

pub(crate) const PAPER: Color = Color::srgba_u8(251, 238, 214, 250);
pub(crate) const WALNUT: Color = Color::srgb_u8(90, 60, 40);
pub(crate) const INK: Color = Color::srgb_u8(46, 35, 26);
pub(crate) const SAGE: Color = Color::srgb_u8(89, 119, 65);
pub(super) const AMBER: Color = Color::srgb_u8(217, 147, 59);
pub(super) const CORAL: Color = Color::srgb_u8(201, 91, 72);
pub(crate) const STONE: Color = Color::srgb_u8(184, 151, 112);
pub(crate) const WELL: Color = Color::srgb_u8(244, 227, 200);
pub(crate) const HOVER: Color = Color::srgb_u8(245, 215, 169);

pub(crate) const MOSS: Color = Color::srgb_u8(52, 85, 47);
pub(crate) const RUST: Color = Color::srgb_u8(147, 51, 30);
pub(crate) const GOLD: Color = Color::srgb_u8(244, 199, 126);

/// Load the local book face once. Custom editor fonts and the built-in glyph
/// fallback must still work with no Windows font directory (e.g. on Linux).
pub(super) fn install_book_face(app: &mut App) {
    let Some(dir) = std::env::var_os("WINDIR") else { return };
    let Ok(data) = std::fs::read(std::path::PathBuf::from(dir).join("Fonts/georgia.ttf")) else { return };
    let Some(mut fonts) = app.world_mut().get_resource_mut::<Assets<Font>>() else { return };
    let book = fonts.add(Font::from_bytes(data));
    app.add_systems(
        PostUpdate,
        (move |mut added: Query<&mut TextFont, (With<Text>, Added<TextFont>)>| {
            for mut text in &mut added {
                if text.font == bevy::text::FontSource::default() {
                    text.font = bevy::text::FontSource::List(vec![book.clone().into(), default()]);
                }
            }
        })
        .before(bevy::ui::UiSystems::Content),
    );
}

/// Small paired branches frame a title. All marks ignore picking, including
/// the negative space between the leaves.
pub(super) fn heading(parent: &mut ChildSpawner, row: impl Bundle, title: impl Bundle) {
    parent
        .spawn((
            row,
            decoration(),
            Node {
                width: percent(100),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                column_gap: px(12),
                flex_shrink: 0.,
                ..default()
            },
        ))
        .with_children(|line| {
            sprig(line, false);
            line.spawn((title, TextLayout::justify(Justify::Center), Node { min_width: px(0), ..default() }));
            sprig(line, true);
        });
}

fn sprig(line: &mut ChildSpawner, mirrored: bool) {
    line.spawn((
        decoration(),
        Node { width: px(40), height: px(16), ..default() },
        UiTransform { scale: Vec2::new(if mirrored { -1. } else { 1. }, 1.), ..default() },
    ))
    .with_children(|branch| {
        for (x, y, w, h, angle) in [
            (0., 8., 40., 1., 5.),
            (0., 4., 10., 4., 15.),
            (10., 2., 11., 4., 40.),
            (10., 10., 10., 4., -25.),
            (22., 4., 9., 4., 47.),
            (22., 11., 8., 4., -22.),
        ] {
            branch.spawn((
                decoration(),
                BackgroundColor(if h == 1. { WALNUT } else { SAGE }),
                Node {
                    position_type: PositionType::Absolute,
                    left: px(x),
                    top: px(y),
                    width: px(w),
                    height: px(h),
                    border_radius: BorderRadius::all(px(4)),
                    ..default()
                },
                UiTransform::from_rotation(Rot2::degrees(angle)),
            ));
        }
    });
}

pub(super) fn label(role: Role, text: impl Into<Box<str>>) -> AccessibilityNode {
    let mut node = accesskit::Node::new(role);
    node.set_label(text);
    if role == Role::Button {
        node.add_action(Action::Click);
    }
    AccessibilityNode(node)
}

pub(super) fn decoration() -> (FocusPolicy, Pickable, AccessibilityNode) {
    let mut name = accesskit::Node::new(Role::Image);
    name.set_hidden();
    (FocusPolicy::Pass, Pickable::IGNORE, AccessibilityNode(name))
}

pub(super) fn border(width: f32, radius: f32) -> Node {
    Node { border: UiRect::all(Val::Px(width)), border_radius: BorderRadius::all(Val::Px(radius)), ..default() }
}

pub(super) fn button(width: f32, height: f32) -> Node {
    Node {
        width: Val::Px(width),
        height: Val::Px(height),
        flex_shrink: 0.0,
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        ..border(1.5, 8.)
    }
}

pub(crate) fn text(value: impl Into<String>, size: f32) -> impl Bundle {
    (Text::new(value), TextFont::from_font_size(size), TextColor(INK), decoration())
}

#[derive(Component)]
pub(super) struct Tooltip;

pub(super) fn tooltip(world: &mut World, parent: Entity, label: &str, below: bool) -> Entity {
    let position = Val::Percent(114.);
    let tip = world
        .spawn((
            Tooltip,
            Visibility::Hidden,
            GlobalZIndex(95),
            BackgroundColor(PAPER),
            BorderColor::all(WALNUT),
            decoration(),
            Node {
                position_type: PositionType::Absolute,
                top: if below { position } else { Val::Auto },
                bottom: if below { Val::Auto } else { position },
                right: if below { Val::Px(0.) } else { Val::Auto },
                align_self: AlignSelf::Center,
                padding: UiRect::axes(Val::Px(8.), Val::Px(3.)),
                ..border(1.5, 8.)
            },
            ChildOf(parent),
        ))
        .id();
    world.spawn((text(label, 13.), TextLayout::no_wrap(), ChildOf(tip))).id()
}

pub(super) fn sync_tooltips(
    settings: Option<Res<super::settings_runtime::PlayerSettingsState>>,
    dock: Option<Res<super::care_dock::State>>,
    #[cfg(feature = "gpu-runtime")] conversation: Option<Res<crate::ProductionConversationLineageUiState>>,
    parents: Query<(&UiPointer, Has<super::care_dock::ReliefKey>)>,
    mut tips: Query<(&ChildOf, &mut Visibility), With<Tooltip>>,
) {
    let show_hints = settings.is_none_or(|s| s.live_preview().gameplay.contextual_hints);
    let dock_covered = dock.is_some_and(|s| s.picker_open());
    // The composer shares the strip above the dock with these hints, even on a stationary hover.
    #[cfg(feature = "gpu-runtime")]
    let dock_covered = dock_covered || conversation.is_some_and(|s| s.blocks_world_shortcuts());
    for (parent, mut visible) in &mut tips {
        let hovered = parents
            .get(parent.parent())
            .is_ok_and(|(pointer, key)| *pointer == UiPointer::Hovered && !(key && dock_covered));
        let next = if show_hints && hovered { Visibility::Inherited } else { Visibility::Hidden };
        visible.set_if_neq(next);
    }
}
