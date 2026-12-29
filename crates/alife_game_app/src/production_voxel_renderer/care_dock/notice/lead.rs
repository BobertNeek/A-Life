//! The leading hand stays on the creature. Mark the requested ground point
//! in screen space so a tall prop cannot hide it.
use super::*;

#[derive(Component)]
struct Target;

const RADIUS: f32 = 15.;

pub(super) fn spawn(world: &mut World) {
    let ring = world
        .spawn((
            Target,
            Name::new("Lead destination"),
            Node {
                position_type: PositionType::Absolute,
                left: px(0.),
                top: px(0.),
                width: px(2. * RADIUS),
                height: px(2. * RADIUS),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..skin::border(3., RADIUS)
            },
            BorderColor::all(skin::IVORY),
            BoxShadow::new(skin::PANEL, px(0), px(0), px(2), px(1)),
            GlobalZIndex(24),
            Visibility::Hidden,
            skin::decoration(),
        ))
        .id();
    world.spawn((
        Node { width: px(9.), height: px(9.), ..skin::border(2., 5.) },
        BorderColor::all(skin::PANEL),
        BackgroundColor(skin::AMBER),
        ChildOf(ring),
        skin::decoration(),
    ));
}

#[derive(Clone, Copy)]
pub(super) struct Sample {
    id: WorldEntityId,
    tick: u64,
    feet: Vec3f,
    yaw: f32,
    goal: Vec2,
    blocked: bool,
}

fn observe(scene: &alife_world::HeadlessWorld, goal: Vec2, last: Option<Sample>, paused: bool) -> Option<Sample> {
    if paused {
        return None;
    }
    let id = scene.led_creature()?;
    let body = scene.entity(id)?;
    let feet = body.position;
    let delta = goal - Vec2::new(feet.x, feet.z);
    if delta.length() <= 0.2 {
        return None;
    }
    let tick = scene.tick().raw();
    let yaw = body.body_yaw;
    // Even a tiny step or a turn is progress. Render frames between world
    // ticks cannot establish a stall or dismiss one already observed.
    let blocked = last.is_some_and(|s| {
        if s.id != id || s.feet != feet || s.yaw != yaw || s.goal.distance(goal) > 0.02 || tick < s.tick {
            return false;
        }
        if tick == s.tick {
            return s.blocked;
        }
        // Probe only the next stride, never a distant obstacle along the route.
        let step = delta.normalize() * 0.05;
        let ahead = Vec3f::new(feet.x + step.x, feet.y, feet.z + step.y);
        if scene.terrain().is_some() {
            scene.grounded_unladen_endpoint(feet, ahead).is_none()
        } else {
            !scene.route_segment_is_clear(feet, ahead)
        }
    });
    Some(Sample { id, tick, feet, yaw, goal, blocked })
}

fn target(world: &mut World) -> Option<(Vec2, Vec2)> {
    world.get_resource::<god_hand::HandInteraction>()?.leading?;
    if world.resource::<State>().captured {
        return None;
    }
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>();
    let window = world.query_filtered::<&Window, With<PrimaryWindow>>().single(world).ok()?;
    let (camera, pose) = cameras.single(world).ok()?;
    let viewport = camera_navigation::game_viewport(window, Some(camera));
    let cursor = camera_navigation::viewport_cursor(window, viewport);
    let ground = world.resource::<god_hand::HandInteraction>().lead_ground(cursor)?;
    let center = camera.world_to_viewport(pose, ground).ok()?;
    let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
    viewport.contains(center).then_some((center / scale, ground.xz()))
}

pub(super) fn sync(world: &mut World, hidden: bool, paused: bool) -> bool {
    let aim = if hidden { None } else { target(world) };
    let next = aim.and_then(|(_, goal)| {
        let scene = world.get_non_send::<ProductionGpuBrainRuntimeResource>()?.runtime.world();
        if scene.led_creature() != world.resource::<god_hand::HandInteraction>().leading {
            return None;
        }
        observe(scene, goal, world.resource::<State>().notice.lead, paused)
    });
    world.resource_mut::<State>().notice.lead = next;
    let stalled = next.is_some_and(|s| s.blocked);
    paint(world, aim.map(|(p, _)| p), stalled);
    stalled
}

fn paint(world: &mut World, center: Option<Vec2>, stalled: bool) {
    for (mut t, mut vis, mut border) in
        world.query_filtered::<(&mut UiTransform, &mut Visibility, &mut BorderColor), With<Target>>().iter_mut(world)
    {
        if let Some(center) = center {
            let p = center - Vec2::splat(RADIUS);
            t.set_if_neq(UiTransform::from_translation(bevy::ui::Val2::px(p.x, p.y)));
            border.set_if_neq(BorderColor::all(if stalled { skin::CORAL } else { skin::IVORY }));
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_stationary_lead_at_a_blocked_step_gets_advice() {
        let mut scene = alife_world::HeadlessScenarioBuilder::new(4105)
            .agent("walker", OrganismId(1), Vec3f::ZERO)
            .obstacle("rock", Vec3f::new(1.5, 0., 0.), 0.5)
            .build()
            .unwrap();
        let id = scene.entity_id("walker").unwrap();
        let goal = Vec2::X * 4.;
        assert!(scene.lead_by_hand(id, Vec3f::new(goal.x, 0., goal.y)));
        let mut last = observe(&scene, goal, None, false).unwrap();
        assert!(!last.blocked);
        assert!(!observe(&scene, goal, Some(last), false).unwrap().blocked);
        for _ in 0..60 {
            scene.try_advance_tick().unwrap();
            let now = observe(&scene, goal, Some(last), false).unwrap();
            if now.blocked {
                break;
            }
            last = now;
        }
        let now = observe(&scene, goal, Some(last), false).unwrap();
        assert!(now.blocked && now.feet.x > 0.74);
        assert_eq!(now.feet, last.feet);
        assert!(observe(&scene, goal, Some(now), false).unwrap().blocked);
        let paused = observe(&scene, goal, Some(now), true);
        assert!(paused.is_none());
        assert!(!observe(&scene, goal, paused, false).unwrap().blocked);

        let mut moving = last;
        moving.feet.x -= 0.0001;
        assert!(!observe(&scene, goal, Some(moving), false).unwrap().blocked);
        let turning = Sample { yaw: last.yaw + 0.1, ..last };
        assert!(!observe(&scene, goal, Some(turning), false).unwrap().blocked);
        assert!(observe(&scene, Vec2::X * (now.feet.x + 0.1), Some(now), false).is_none());
        assert!(!observe(&scene, Vec2::Y, Some(now), false).unwrap().blocked);
        let clear = Sample { goal: Vec2::Y, ..last };
        assert!(!observe(&scene, Vec2::Y, Some(clear), false).unwrap().blocked);
        scene.stop_leading();
        assert!(observe(&scene, goal, Some(now), false).is_none());
    }

    #[test]
    fn marker_centres_on_the_aim_without_taking_pointer_input() {
        let mut w = World::new();
        spawn(&mut w);
        let center = Vec2::new(230., 110.);
        paint(&mut w, Some(center), false);
        let e = w.query_filtered::<Entity, With<Target>>().single(&w).unwrap();
        assert_eq!(w.get::<Visibility>(e), Some(&Visibility::Inherited));
        assert_eq!(w.get::<UiTransform>(e), Some(&UiTransform::from_translation(bevy::ui::Val2::px(215., 95.))));
        for part in [e, w.get::<Children>(e).unwrap()[0]] {
            assert!(matches!(w.get::<FocusPolicy>(part), Some(FocusPolicy::Pass)));
            let pick = w.get::<bevy::picking::Pickable>(part).unwrap();
            assert!(!pick.is_hoverable && !pick.should_block_lower);
        }
        paint(&mut w, Some(center), true);
        assert_eq!(w.get::<BorderColor>(e), Some(&BorderColor::all(skin::CORAL)));
        paint(&mut w, None, false);
        assert_eq!(w.get::<Visibility>(e), Some(&Visibility::Hidden));
    }
}
