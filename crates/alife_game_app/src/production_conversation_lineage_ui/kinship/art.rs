//! Embedded, scalable album signs and accessible controls.
use super::*;
use crate::production_voxel_renderer::ui_kit;
use bevy::{
    asset::RenderAssetUsages,
    image::{CompressedImageFormats, ImageSampler, ImageType},
};
use std::collections::BTreeMap;

const SIGN_BYTES: [(&str, &[u8]); 8] = [
    ("cameo", include_bytes!("../../../../../assets/ui/kinship/cameo.png")),
    ("family", include_bytes!("../../../../../assets/ui/kinship/family.png")),
    ("seed", include_bytes!("../../../../../assets/ui/kinship/seed.png")),
    ("veil", include_bytes!("../../../../../assets/ui/kinship/veil.png")),
    ("memorial", include_bytes!("../../../../../assets/ui/kinship/memorial.png")),
    ("previous", include_bytes!("../../../../../assets/ui/kinship/previous.png")),
    ("next", include_bytes!("../../../../../assets/ui/kinship/next.png")),
    ("close", include_bytes!("../../../../../assets/ui/speech_composer/cancel.png")),
];

#[derive(Resource, Clone)]
pub(super) struct Signs(BTreeMap<&'static str, Handle<Image>>);

pub(super) fn signs(world: &mut World) -> Signs {
    if let Some(art) = world.get_resource::<Signs>() {
        return art.clone();
    }
    world.init_resource::<Assets<Image>>();
    let mut images = world.resource_mut::<Assets<Image>>();
    let art = Signs(
        SIGN_BYTES
            .into_iter()
            .map(|(n, b)| {
                let img = Image::from_buffer(
                    b,
                    ImageType::Extension("png"),
                    CompressedImageFormats::NONE,
                    true,
                    ImageSampler::linear(),
                    RenderAssetUsages::default(),
                )
                .expect("embedded family sign");
                (n, images.add(img))
            })
            .collect(),
    );
    world.insert_resource(art.clone());
    art
}

pub(super) fn a11y(role: Role, label: &str) -> AccessibilityNode {
    let mut node = ui_kit::a11y(role, label);
    if role == Role::Dialog {
        node.0.set_modal();
    }
    node
}

pub(super) fn image(world: &mut World, parent: Entity, art: &Signs, icon: &str, w: f32, h: f32) {
    world.spawn((
        ImageNode::new(art.0[icon].clone()),
        Node { width: Val::Px(w), height: Val::Px(h), ..default() },
        ui_kit::hidden_decor(),
        ChildOf(parent),
    ));
}

pub(super) fn button(
    world: &mut World,
    parent: Entity,
    action: Control,
    art: &Signs,
    icon: &str,
    label: &str,
    size: f32,
) -> Entity {
    let id = world
        .spawn((
            Interaction::None,
            FocusPolicy::Block,
            action,
            Node {
                width: Val::Px(size),
                height: Val::Px(size),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                border_radius: BorderRadius::all(Val::Percent(36.)),
                ..default()
            },
            BackgroundColor(ink::WELL),
            a11y(Role::Button, label),
            ChildOf(parent),
        ))
        .id();
    image(world, id, art, icon, size * 0.60, size * 0.60);
    id
}
