//! Short confirmations stay clear of the pointer and of each station's UI.
use super::*;
use bevy::ui::FocusPolicy;

#[derive(Component)]
pub(crate) struct Notice(f32);

pub(crate) fn show(commands: &mut Commands, label: impl Into<String>) {
    let label = label.into();
    commands.queue(move |world: &mut World| {
        let old = world.query_filtered::<Entity, With<Notice>>().iter(world).next();
        if let Some(e) = old {
            world.despawn(e);
        }
        let font = world.get_resource::<bevy_ferracotta::editor::StudioFonts>().cloned().unwrap_or_default().bold;
        let rail = world
            .spawn((
                Notice(3.4),
                Pickable::IGNORE,
                FocusPolicy::Pass,
                Node {
                    position_type: PositionType::Absolute,
                    top: px(62.),
                    width: percent(100),
                    justify_content: JustifyContent::Center,
                    ..default()
                },
                GlobalZIndex(470),
            ))
            .id();
        world.spawn((
            Text::new(label),
            TextFont::from(font).with_font_size(16.),
            TextColor(Color::srgb_u8(255, 232, 192)),
            Node {
                padding: UiRect::axes(px(16.), px(8.)),
                max_width: percent(90),
                border: UiRect::all(px(1.)),
                border_radius: BorderRadius::all(px(10.)),
                ..default()
            },
            BackgroundColor(Color::srgba_u8(33, 22, 24, 243)),
            BorderColor::all(Color::srgb_u8(188, 112, 65)),
            ChildOf(rail),
            Pickable::IGNORE,
            FocusPolicy::Pass,
        ));
    });
}

pub(super) fn fade(
    mut commands: Commands,
    time: Res<Time<Real>>,
    mut notices: Query<(Entity, &mut Notice)>,
    workshop: Res<hearthling::ferracotta::kiln::Kiln>,
) {
    for (e, mut n) in &mut notices {
        n.0 -= time.delta_secs();
        if n.0 <= 0. || workshop.active() {
            commands.entity(e).try_despawn();
        }
    }
}
