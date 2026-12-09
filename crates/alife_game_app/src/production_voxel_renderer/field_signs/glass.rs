//! A fieldglass looks back at the last actual gift. It cannot give food, command
//! a carrier, or award a creature credit for an event the world didn't identify.
use super::super::*;
use bevy::{a11y::AccessibilityNode, prelude::*};

#[derive(Component)]
struct Lens;
#[derive(Component)]
struct Glyph;
#[derive(Component)]
struct OpticalMark;
#[derive(Resource)]
struct Marks([Handle<Image>; 2]);
pub(in crate::production_voxel_renderer) const SIGN_SECONDS: f32 = 3.6;
#[derive(Resource)]
struct Art([Handle<Image>; 4]);
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Condition {
    Food,
    Toy,
    Carried,
    Consumed,
}
impl Condition {
    fn art(self) -> (usize, &'static str) {
        match self {
            Self::Food => (0, "Look at the food you left"),
            Self::Toy => (1, "Look at the toy you left"),
            Self::Carried => (2, "Look at the resident carrying your gift"),
            Self::Consumed => (3, "Look where your food was consumed"),
        }
    }
}
struct Sighting {
    gift: WorldEntityId,
    point: Vec2,
    condition: Condition,
}

fn sighting(world: &alife_world::HeadlessWorld, last: Option<WorldEntityId>) -> Option<Sighting> {
    // Re-open the actual last harvested ID from a saved bed. If an explicitly
    // watched object disappeared, do not retarget the player to someone else's gift.
    let id = last.or_else(|| {
        world
            .ecology()
            .orchard_beds
            .iter()
            .filter(|b| b.last_fruit.is_some())
            .max_by_key(|b| (b.cycle_started.raw(), b.tile))?
            .last_fruit
    })?;
    let object = world.entity(id)?;
    let loose = match object.kind {
        WorldObjectKind::Food => Condition::Food,
        WorldObjectKind::Ball | WorldObjectKind::ActivityToy => Condition::Toy,
        _ => return None,
    };
    let (pos, condition) = if object.consumed {
        if loose != Condition::Food {
            return None;
        }
        (object.position, Condition::Consumed)
    } else if let Some(by) = object.carried_by {
        let record = world.organism_registry().get(by)?;
        let carrier = world.entity(record.world_entity_id())?;
        if carrier.organism_id != Some(by) || carrier.consumed || !record.lifecycle().is_alive() {
            return None;
        }
        (carrier.position, Condition::Carried)
    } else {
        // The god Hand can be transporting this object independently of a resident.
        if world.player_held_object() == Some(id) {
            return None;
        }
        (object.position, loose)
    };
    let point = Vec2::new(
        pos.x,
        if world.terrain().is_some() {
            pos.z
        } else {
            pos.y
        },
    );
    point.is_finite().then_some(Sighting {
        gift: id,
        point,
        condition,
    })
}

pub(in crate::production_voxel_renderer) fn current_point(
    world: &alife_world::HeadlessWorld,
    gift: WorldEntityId,
) -> Option<Vec2> {
    sighting(world, Some(gift)).map(|s| s.point)
}
pub(in crate::production_voxel_renderer) fn look(
    world: &alife_world::HeadlessWorld,
    selected: Option<StableVoxelObjectRef>,
    dock: &mut care_dock::State,
    follow: &mut Fvr04ProductionCreatureFollowResource,
) {
    if let Some(s) = sighting(world, dock.last_gift) {
        dock.garden_armed = false;
        dock.hand_focus = Some(care_dock::HandFocus {
            guard: selected,
            gift: Some(s.gift),
            point: s.point,
        });
        follow.enabled = false;
    }
}

macro_rules! signs {
    ($($name:literal),+ $(,)?)=>{[$((concat!("assets/ui/fieldglass/",$name,".png"),
        include_bytes!(concat!("../../../../../assets/ui/fieldglass/",$name,".png")).as_slice())),+]};
}
const IMAGES: [(&str, &[u8]); 4] = signs!("food", "toy", "carried", "consumed");
const MARK_IMAGES: [(&str, &[u8]); 2] = signs!("locator", "afterimage");
pub(in crate::production_voxel_renderer) fn spawn(world: &mut World, parent: Entity) {
    let art = IMAGES.map(|(_, b)| care_dock::decode_png(world, b));
    let (root, icon) = care_dock::spawn_accessory(
        world,
        parent,
        care_dock::Accessory::Fieldglass,
        art[0].clone(),
        "Fieldglass",
    );
    world.entity_mut(root).insert(Lens);
    world.entity_mut(icon).insert(Glyph);
    world.insert_resource(Art(art));
    let marks = MARK_IMAGES.map(|(_, b)| care_dock::decode_png(world, b));
    world.spawn((
        Name::new("Fieldglass optical mark"),
        OpticalMark,
        Node {
            position_type: PositionType::Absolute,
            width: Val::Px(64.),
            height: Val::Px(48.),
            ..default()
        },
        ImageNode::new(marks[0].clone()),
        Visibility::Hidden,
        GlobalZIndex(1),
        bevy::ui::FocusPolicy::Pass,
        bevy::picking::Pickable::IGNORE,
    ));
    world.insert_resource(Marks(marks));
}
pub(in crate::production_voxel_renderer) fn sync(world: &mut World, debug: bool) {
    let last = world.resource::<care_dock::State>().last_gift;
    let blocked = debug
        || world
            .get_resource::<menu::MenuState>()
            .is_some_and(menu::captures_input_state)
        || world
            .get_resource::<ProductionConversationLineageUiState>()
            .is_some_and(|s| s.blocks_world_shortcuts());
    let seen = (!blocked)
        .then(|| {
            world
                .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
                .and_then(|r| sighting(r.runtime.world(), last))
        })
        .flatten();
    sync_mark(world, seen.as_ref());
    let info = seen.map(|s| s.condition.art());
    if let Some((slot, _)) = info {
        let handle = world.resource::<Art>().0[slot].clone();
        for mut glyph in world
            .query_filtered::<&mut ImageNode, With<Glyph>>()
            .iter_mut(world)
        {
            if glyph.image != handle {
                glyph.image = handle.clone();
            }
        }
    }
    for (mut v, mut a, mut i) in world
        .query_filtered::<(&mut Visibility, &mut AccessibilityNode, &mut Interaction), With<Lens>>()
        .iter_mut(world)
    {
        if let Some((_, label)) = info {
            v.set_if_neq(Visibility::Inherited);
            a.clear_hidden();
            a.set_label(label);
        } else {
            v.set_if_neq(Visibility::Hidden);
            a.set_hidden();
            *i = Interaction::None;
        }
    }
}
// A consumed gift leaves no food mesh. Rather than invent a replacement,
// briefly register the fieldglass' own image against its recorded position.
fn sync_mark(world: &mut World, seen: Option<&Sighting>) {
    let target = seen.and_then(|s| {
        let (focus, age) = world.resource::<care_dock::State>().framing?;
        if focus.gift != Some(s.gift) {
            return None;
        }
        let p = Vec3::new(s.point.x, 0., s.point.y);
        let terrain = world.get_resource::<creature_grounding::RenderedTerrainSurface>()?;
        let at = Vec3::new(p.x, terrain.height(p)? + 0.04, p.z);
        let (camera, pose) = world
            .query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>()
            .single(world)
            .ok()?;
        let center = camera.world_to_viewport(pose, at).ok()?;
        let scale = world
            .get_resource::<bevy::ui::UiScale>()
            .map_or(1., |s| s.0);
        let icon = usize::from(s.condition == Condition::Consumed);
        let opacity = ((SIGN_SECONDS - age) / 0.65).clamp(0., 1.);
        Some((
            center / scale,
            world.resource::<Marks>().0[icon].clone(),
            opacity,
        ))
    });
    for (mut node, mut image, mut view) in world
        .query_filtered::<(&mut Node, &mut ImageNode, &mut Visibility), With<OpticalMark>>()
        .iter_mut(world)
    {
        if let Some((p, handle, opacity)) = &target {
            node.left = Val::Px(p.x - 32.);
            node.top = Val::Px(p.y - 32.);
            image.image = handle.clone();
            image.color = Color::WHITE.with_alpha(*opacity);
            view.set_if_neq(Visibility::Inherited);
        } else {
            view.set_if_neq(Visibility::Hidden);
        }
    }
}
