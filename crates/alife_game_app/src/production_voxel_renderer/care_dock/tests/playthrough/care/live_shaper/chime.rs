//! Roll the second harvest into the arch built before the save.
use super::super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pear: WorldEntityId,
    arch: WorldEntityId,
    tile: VoxelTileCoord,
    phase: Phase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Frame,
    Open,
    Take,
    Place,
    Point,
    Aim,
    Release,
    Rolling,
    Contact(u64),
    Pause(u64),
    Filter(&'static str),
    FindGarden,
    HoverBed(Entity, alife_world::orchard::OrchardBed),
    VisitBed(alife_world::orchard::OrchardBed),
}

fn lane(w: &World, arch: WorldEntityId, radius: f32) -> VoxelTileCoord {
    let world = scene(w);
    let terrain = world.terrain().unwrap();
    let mut limits = terrain.limits();
    limits.body_radius = radius;
    let end = world.entity(arch).unwrap().position;
    let target = Vec2::new(end.x, end.z);
    // Prefer a broadside view. Check the whole sweep, including other instruments.
    [0, -1, 1, -2, 2, -3, 3, -4, 4]
        .into_iter()
        .flat_map(|z| (-5..=5).map(move |x| VoxelTileCoord::new(end.x.floor() as i32 + x, end.z.floor() as i32 + z)))
        .find(|tile| {
            let (x, z) = (tile.x as f32 + 0.5, tile.z as f32 + 0.5);
            let d = Vec2::new(x, z) - target;
            if !(3.4..4.8).contains(&d.length()) || !terrain.walkable(x, z) || world.island_water_at(x, z).is_some() {
                return false;
            }
            let start = Vec3f::new(x, ground(w, x, z).y, z);
            terrain.surface().resolve_move_with(start, end, limits).is_some()
                && world.object_snapshot_map().values().all(|o| {
                    if o.id == arch || o.consumed {
                        return true;
                    }
                    let p = Vec2::new(o.position.x, o.position.z) - target;
                    p.distance(d * (p.dot(d) / d.length_squared()).clamp(0., 1.)) > o.radius + radius + 0.3
                })
        })
        .expect("clear rolling lane to the built chimes")
}

pub(super) fn begin(walk: &Walk, w: &World) -> Stage {
    let world = scene(w);
    // A later planting can own the last piece number.
    let (id, saved) = super::saved_arch(walk.before.as_ref().unwrap());
    let v = world.village_snapshot();
    let p = &v.pieces[&id];
    assert_eq!(p, saved);
    assert_eq!(v.progress(id), 1.);
    let arch = world.entity_id(&format!("village-{id}")).expect("built arch body");
    assert_eq!(world.entity(arch).unwrap().kind, WorldObjectKind::ActivityToy);
    assert_eq!(world.island_care(arch).unwrap().kind, alife_world::island_dressing::IslandCareKind::WindChimes);
    assert!(feet(w, arch).xz().distance(Vec2::new(p.x, p.z)) < 0.01);

    let bag = &world.island_dressing_state().unwrap().satchel;
    assert_eq!(bag.len(), 2);
    let item = bag.values().next_back().unwrap();
    let pear = item.object.id;
    assert_ne!(Some(pear), walk.fruit);
    assert!(world.ecology().orchard_beds.iter().any(|b| Some(b.tile) == walk.bed && b.last_fruit == Some(pear)));
    assert_eq!(item.food.unwrap().stage, alife_world::FoodStage::Fresh);
    let tile = lane(w, arch, item.object.radius);
    eprintln!("rolling {pear:?} from {tile:?} to village-{id} ({arch:?})");
    Stage::LiveShaper(live_shaper::Step::Chime(Step { pear, arch, tile, phase: Phase::Frame }))
}

// The drawer projects descending object IDs. Both buttons have the same title.
fn newest(w: &mut World) -> Vec2 {
    let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
    let mut cells: Vec<_> = w
        .query::<(&bevy::a11y::AccessibilityNode, &bevy::ui::UiGlobalTransform, &InheritedVisibility)>()
        .iter(w)
        .filter(|(a, _, v)| v.get() && a.label().is_some_and(|s| s.starts_with("Take Lantern pear.")))
        .map(|(_, p, _)| p.affine().transform_point2(Vec2::ZERO) / scale)
        .collect();
    assert_eq!(cells.len(), 2);
    cells.sort_by(|a, b| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)));
    cells[0]
}

fn signs(w: &mut World, name: &str) -> Vec<Vec2> {
    w.query_filtered::<(&Name, &GlobalTransform, &ViewVisibility), With<Mesh3d>>()
        .iter(w)
        .filter(|(n, _, v)| n.as_str() == name && v.get())
        .map(|(_, tf, _)| tf.translation().xz())
        .collect()
}

pub(super) fn advance(walk: &Walk, step: Step, w: &mut World, c: &mut Controls, tick: u64) -> Stage {
    use Phase::*;
    let Step { pear, arch, tile, phase } = step;
    let wait = walk.stage;
    let start = ground(w, tile.x as f32 + 0.5, tile.z as f32 + 0.5);
    let end = feet(w, arch);
    let first = walk.fruit.unwrap();
    let bag = &scene(w).island_dressing_state().unwrap().satchel;
    assert_eq!(bag[&first.raw()].object.id, first);
    assert!(scene(w).entity(first).is_none());
    if !matches!(phase, Rolling | Contact(_) | Pause(_)) {
        assert!(paused(w) && tick == walk.entered);
    }
    let next = match phase {
        Frame => {
            let side = (end - start).xz().normalize().perp() * 6.;
            aim(w, (start + end) * 0.5 + Vec3::Y * 0.65, Vec3::new(side.x, 5.6, side.y));
            c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
            Open
        }
        Open if walk.frames < 2 || w.resource::<State>().captured => return wait,
        Open => {
            if !w.resource::<State>().drawer.open {
                c.tap(KeyCode::KeyX);
            }
            Take
        }
        Take if walk.frames < 3 || !w.resource::<State>().drawer.open => return wait,
        Take => {
            let at = newest(w);
            if c.at.distance(at) > 0.5 || !w.resource::<State>().captured {
                c.at = at;
                return wait;
            }
            c.click(at);
            Place
        }
        Place => {
            c.button = None;
            assert_eq!(scene(w).player_held_object(), Some(pear));
            assert_eq!(bag.len(), 1);
            c.at = position(w, start);
            if walk.frames < 3 || w.resource::<State>().captured {
                return wait;
            }
            let hand = w.resource::<god_hand::HandInteraction>();
            assert_eq!(hand.placement_valid, Some(true));
            assert!(hand.ground.is_some_and(|p| p.xz().distance(start.xz()) < 0.08));
            c.click(c.at);
            Point
        }
        Point if c.button.take().is_some() || walk.frames < 2 => return wait,
        Point => {
            let world = scene(w);
            assert!(world.can_roll_toy(pear));
            let fruit = world.entity(pear).unwrap();
            assert_eq!(fruit.kind, WorldObjectKind::Food);
            assert_eq!(world.island_food(pear).unwrap().stage, alife_world::FoodStage::Fresh);
            assert!(feet(w, pear).distance(start) < 0.08);
            assert!(toy_play::default_aim(world, fruit).distance((end - start).xz()) > 0.5);
            let center = live_food_projection::care_object_center(
                fruit,
                true,
                w.resource::<creature_grounding::RenderedTerrainSurface>(),
            );
            c.at = position(w, center);
            if walk.frames < 5 || w.resource::<State>().captured {
                return wait;
            }
            assert_eq!(
                w.resource::<Fvr03ProductionVoxelSelectionResource>().hovered.and_then(|s| s.stable_id),
                Some(pear)
            );
            shot(w, "48-pear-set-down");
            let to = position(w, end);
            assert!(c.at.distance(to) > 7.);
            // Down and first motion arrive together. Keep holding through the preview.
            c.button = Some(MouseButton::Right);
            c.drag_to = Some(to);
            Aim
        }
        Aim | Release if walk.frames < 2 => return wait,
        Aim => {
            assert_eq!(c.button, Some(MouseButton::Right));
            let pearls = signs(w, "Rattle aiming pearl");
            assert_eq!(pearls.len(), 5);
            for i in 1..=5 {
                let expected = feet(w, pear).xz().lerp(end.xz(), i as f32 / 6.);
                assert!(pearls.iter().any(|p| p.distance(expected) < 0.08), "off-target {pearls:?} at {expected:?}");
            }
            shot(w, "49-pear-aim");
            c.button = None;
            Release
        }
        Release => {
            assert!(signs(w, "Rattle aiming pearl").is_empty());
            assert!(feet(w, pear).distance(start) < 0.08);
            assert!(revisit::visible(w, |s| s.contains("Lantern pear roll queued. Resume time.")));
            shot(w, "49b-pear-waiting");
            c.tap(KeyCode::Space);
            Rolling
        }
        Rolling if tick == walk.entered => return wait,
        Rolling => {
            assert!(!paused(w));
            assert!(!revisit::visible(w, |s| s.contains("roll queued")));
            let p = feet(w, pear);
            let travel = (p - start).xz();
            let toward = (end - start).xz().normalize();
            assert!(travel.dot(toward) > 0.1 && travel.perp_dot(toward).abs() < 0.1, "wrong roll {p:?}");
            assert!(
                scene(w).last_chime_strike().is_none_or(|(t, _)| t.raw() <= walk.entered),
                "missed roll before contact"
            );
            shot(w, "50-pear-roll");
            Contact(walk.entered)
        }
        Contact(released) => {
            let world = scene(w);
            let Some((at, source)) = world.last_chime_strike().filter(|(at, _)| at.raw() > released) else {
                assert!(tick - released < 40, "pear at {:?} missed {end:?}", feet(w, pear));
                return wait;
            };
            assert_eq!(source, arch, "wrong instrument struck");
            assert_eq!(world.island_care(arch).unwrap().struck_at, Some(at));
            let contact = world.entity(pear).unwrap().radius + world.entity(arch).unwrap().radius;
            assert!((feet(w, pear).distance(end) - contact).abs() < 0.02);
            // Let the ripple open before freezing it. It expires after 25 ticks.
            if tick - at.raw() < 5 {
                return wait;
            }
            eprintln!("pear {pear:?} struck {arch:?} at {at:?}");
            c.tap(KeyCode::Space);
            Pause(at.raw())
        }
        Pause(_) if !paused(w) || walk.frames < 3 => return wait,
        Pause(at) => {
            assert_eq!(scene(w).last_chime_strike().map(|(t, id)| (t.raw(), id)), Some((at, arch)));
            assert!(signs(w, "Struck chime ripple").iter().any(|p| p.distance(end.xz()) < 0.02));
            shot(w, "51-built-chime-ripple");
            authority(w);
            click_hud(w, c, status_hud::Control::Map);
            Filter("Creatures")
        }
        // Return to a bed via the map without letting the mouse press tend it too.
        Filter(label) => {
            c.button = None;
            if walk.frames < 4 {
                return wait;
            }
            c.click(button(w, label));
            if label == "Creatures" {
                Filter("Shelters")
            } else {
                FindGarden
            }
        }
        FindGarden => {
            c.button = None;
            if walk.frames < 4 {
                return wait;
            }
            let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
            let pin = *w
                .resource::<bevy::ui::UiStack>()
                .uinodes
                .iter()
                .rev()
                .find(|&&e| {
                    w.get::<bevy::a11y::AccessibilityNode>(e)
                        .is_some_and(|a| matches!(a.label(), Some("Garden bed" | "Ripe garden bed")) && !a.is_hidden())
                        && w.get::<InheritedVisibility>(e).is_some_and(|v| v.get())
                })
                .expect("visible orchard pin");
            c.at = w.get::<bevy::ui::UiGlobalTransform>(pin).unwrap().affine().transform_point2(Vec2::ZERO) / scale;
            let node = w.get::<Node>(pin).unwrap();
            let (Val::Percent(x), Val::Percent(z)) = (node.left, node.top) else { panic!("map coordinates") };
            let terrain = scene(w).terrain().unwrap().surface();
            let center = Vec2::new(terrain.origin_x, terrain.origin_z)
                + Vec2::new(x * (terrain.width - 1) as f32, z * (terrain.depth - 1) as f32) * terrain.spacing * 0.01;
            let bed = scene(w)
                .ecology()
                .orchard_beds
                .iter()
                .find(|b| Vec2::new(b.tile.x as f32 + 0.5, b.tile.z as f32 + 0.5).distance(center) < 0.01)
                .expect("map pin projects the actual bed");
            HoverBed(pin, *bed)
        }
        HoverBed(pin, bed) => {
            use bevy::picking::{hover::HoverMap, pointer::PointerId};
            if walk.frames < 4 {
                return wait;
            }
            assert!(w.resource::<HoverMap>().get(&PointerId::Mouse).is_some_and(|hits| hits.contains_key(&pin)));
            shot(w, "52-garden-pin");
            c.click(c.at);
            VisitBed(bed)
        }
        VisitBed(bed) => {
            c.button = None;
            if walk.frames < 6 {
                return wait;
            }
            assert!(!menu::captures_input_state(w.resource::<menu::MenuState>()));
            let selection = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
            assert_eq!(orchard::soil_tile(selection), Some(bed.tile));
            assert!(scene(w).ecology().orchard_beds.contains(&bed), "visit tended the bed");
            assert!(!w.resource::<Fvr04ProductionCreatureFollowResource>().enabled);
            shot(w, "53-bed-selected");
            return super::boat::begin(w);
        }
    };
    Stage::LiveShaper(live_shaper::Step::Chime(Step { phase: next, ..step }))
}
