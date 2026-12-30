//! A fieldglass looks back at the last actual gift. It cannot give food, command
//! a carrier, or award a creature credit for an event the world didn't identify.
use super::super::*;
use bevy::prelude::*;

#[cfg(test)]
mod tests;

#[derive(Component)]
struct OpticalMark;
#[derive(Resource)]
struct Marks([Handle<Image>; 2]);
pub(in crate::production_voxel_renderer) const SIGN_SECONDS: f32 = 3.6;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Condition {
    Food,
    Toy,
    Carried(WorldEntityId),
    Consumed,
}
struct Sighting {
    gift: WorldEntityId,
    point: Vec2,
    condition: Condition,
}

impl Sighting {
    fn note(&self, world: &alife_world::HeadlessWorld) -> String {
        match self.condition {
            Condition::Food => match world.island_food(self.gift) {
                Some(f) if f.stage == alife_world::FoodStage::Spoiled => "The food has spoiled.".into(),
                Some(f) => {
                    let variety = f.visible_variety();
                    format!(
                        "{} · {}",
                        care_dock::food_name(variety),
                        care_dock::food_detail(variety, f.stage, f.bites_left, " left")
                    )
                }
                None => "Your food is here.".into(),
            },
            Condition::Toy => "Your toy is here.".into(),
            Condition::Carried(id) => {
                // Custody is visible even if no bite was witnessed. Only the
                // sealed world receipt can tell us who actually ate the food.
                let name = world.entity(id).map_or("A creature", |body| body.label.as_str());
                match world.island_food(self.gift) {
                    Some(f) => format!(
                        "{name} has the {} · {}",
                        care_dock::food_name(f.visible_variety()).to_ascii_lowercase(),
                        care_dock::food_detail(f.visible_variety(), f.stage, f.bites_left, " left")
                    ),
                    None => format!("{name} is carrying your gift."),
                }
            }
            // Spoilage also sets consumed, but leaves the last bite intact.
            Condition::Consumed => match world.island_food(self.gift) {
                Some(f) if f.bites_left == 0 => "Food eaten. This was its last spot.".into(),
                Some(f) if f.stage == alife_world::FoodStage::Composted => {
                    "Food gone. It turned to compost here.".into()
                }
                _ => "Food gone. This was its last spot.".into(),
            },
        }
    }
}

fn sighting(world: &alife_world::HeadlessWorld, last: Option<WorldEntityId>) -> Result<Sighting, &'static str> {
    const MISSING: &str = "Can’t find your last gift.";
    // Re-open the saved world's exact last player gift, falling back to a saved
    // orchard harvest only for prior saves that predate `last_player_gift`. If an
    // explicitly watched or recorded gift disappeared, do not retarget to another gift.
    let id = last
        .or_else(|| world.last_player_gift())
        .or_else(|| {
            world
                .ecology()
                .orchard_beds
                .iter()
                .filter(|b| b.last_fruit.is_some())
                .max_by_key(|b| (b.cycle_started.raw(), b.tile))?
                .last_fruit
        })
        .ok_or("No gift yet. Place food or offer a toy.")?;
    let Some(object) = world.entity(id) else {
        return Err(
            if world.island_dressing_state().is_some_and(|s| {
                s.satchel.get(&id.raw()).is_some_and(|item| {
                    matches!(
                        item.object.kind,
                        WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy
                    )
                })
            }) {
                "Your gift is in the satchel."
            } else {
                MISSING
            },
        );
    };
    let loose = match object.kind {
        WorldObjectKind::Food => Condition::Food,
        WorldObjectKind::Ball | WorldObjectKind::ActivityToy => Condition::Toy,
        _ => return Err(MISSING),
    };
    let (pos, condition) = if object.consumed {
        if loose != Condition::Food {
            return Err(MISSING);
        }
        (object.position, Condition::Consumed)
    } else if let Some(by) = object.carried_by {
        let record = world.organism_registry().get(by).ok_or(MISSING)?;
        let carrier = world.entity(record.world_entity_id()).ok_or(MISSING)?;
        if carrier.organism_id != Some(by) || carrier.consumed || !record.lifecycle().is_alive() {
            return Err(MISSING);
        }
        (carrier.position, Condition::Carried(carrier.id))
    } else {
        // The god Hand can be transporting this object independently of a resident.
        if world.player_held_object() == Some(id) {
            return Err("You’re already holding your gift.");
        }
        (object.position, loose)
    };
    let point = Vec2::new(pos.x, if world.terrain().is_some() { pos.z } else { pos.y });
    point.is_finite().then_some(Sighting { gift: id, point, condition }).ok_or(MISSING)
}

pub(in crate::production_voxel_renderer) fn current_point(
    world: &alife_world::HeadlessWorld,
    gift: WorldEntityId,
) -> Option<Vec2> {
    sighting(world, Some(gift)).ok().map(|s| s.point)
}

// A Find caption can outlive the first sighting. Re-read the same physical
// item without touching the camera, the selection or the bite watch.
pub(in crate::production_voxel_renderer) fn food_caption(
    world: &alife_world::HeadlessWorld,
    gift: WorldEntityId,
    paused: bool,
) -> Option<String> {
    use alife_world::FoodStage;
    let seen = sighting(world, Some(gift)).ok()?;
    let food = world.island_food(gift)?;
    let item = world.entity(gift)?;
    let mut text = seen.note(world);
    if seen.condition != Condition::Food
        || !matches!(food.stage, FoodStage::Fresh | FoodStage::Aging)
        || food.bites_left == 0
        || item.hazard_pain != 0.
        || !world.can_begin_player_hold(gift)
        || world.terrain().is_some_and(|t| !t.walkable(seen.point.x, seen.point.y))
    {
        return Some(text);
    }

    // The orchard offer button is single-use. Picking up with a right-click
    // still works while paused, including storing in the satchel.
    if paused && world.organism_registry().iter().any(|r| r.lifecycle().is_alive()) {
        text.push_str(" · Resume to watch");
    }
    let bag = world
        .island_dressing_state()
        .is_some_and(|s| s.editing_ball != Some(gift) && !s.satchel.contains_key(&gift.raw()))
        && world.autonomous_critter(gift).is_none()
        && item.organism_id.is_none();
    text.push_str(if bag {
        "\nRight-click to pick up. Click ground to place or the satchel to store."
    } else {
        "\nRight-click to pick up. Click clear ground to place."
    });
    Some(text)
}

pub(in crate::production_voxel_renderer) fn look(
    world: &alife_world::HeadlessWorld,
    selected: Option<StableVoxelObjectRef>,
    dock: &mut care_dock::State,
    follow: &mut Fvr04ProductionCreatureFollowResource,
) {
    match sighting(world, dock.last_gift) {
        Ok(s) => {
            dock.fieldglass_note(world, s.gift, s.note(world));
            dock.garden_armed = false;
            dock.hand_focus = Some(care_dock::HandFocus { guard: selected, gift: Some(s.gift), point: s.point });
            follow.enabled = false;
        }
        Err(note) => dock.garden_note(note),
    }
}

macro_rules! signs {
    ($($name:literal),+ $(,)?)=>{[$((concat!("assets/ui/fieldglass/",$name,".png"),
        include_bytes!(concat!("../../../../../assets/ui/fieldglass/",$name,".png")).as_slice())),+]};
}
const MARK_IMAGES: [(&str, &[u8]); 2] = signs!("locator", "afterimage");
pub(in crate::production_voxel_renderer) fn spawn(world: &mut World) {
    let marks = MARK_IMAGES.map(|(_, b)| care_dock::decode_png(world, b));
    world.spawn((
        Name::new("Fieldglass optical mark"),
        OpticalMark,
        Node { position_type: PositionType::Absolute, width: Val::Px(64.), height: Val::Px(48.), ..default() },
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
        || world.get_resource::<menu::MenuState>().is_some_and(menu::captures_input_state)
        || world.get_resource::<ProductionConversationLineageUiState>().is_some_and(|s| s.blocks_world_shortcuts());
    let seen = (!blocked)
        .then(|| {
            world
                .get_non_send::<ProductionGpuBrainRuntimeResource>()
                .and_then(|r| sighting(r.runtime.world(), last).ok())
        })
        .flatten();
    sync_mark(world, seen.as_ref());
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
        let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
        let icon = usize::from(s.condition == Condition::Consumed);
        let opacity = ((SIGN_SECONDS - age) / 0.65).clamp(0., 1.);
        Some((center / scale, world.resource::<Marks>().0[icon].clone(), opacity))
    });
    for (mut node, mut image, mut view) in
        world.query_filtered::<(&mut Node, &mut ImageNode, &mut Visibility), With<OpticalMark>>().iter_mut(world)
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
