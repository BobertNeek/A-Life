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

#[derive(Clone, Copy, PartialEq)]
struct Aim {
    window: Entity,
    viewport: Rect,
    cursor: Vec2,
    center: Vec2,
    goal: Vec2,
}

#[derive(Clone, Copy)]
pub(super) struct Sample {
    id: WorldEntityId,
    organism: OrganismId,
    key: alife_world::PhysicalTrackingKey,
    tick: u64,
    feet: Vec3f,
    yaw: f32,
    aim: Aim,
    blocked: bool,
}

impl Sample {
    fn unchanged(&self, body: &alife_world::WorldObject, tick: u64, aim: Aim) -> bool {
        self.id == body.id
            && Some(self.organism) == body.organism_id
            && self.key == body.tracking_key
            && body.kind == WorldObjectKind::Agent
            && !body.consumed
            && body.carried_by.is_none()
            && self.aim == aim
            && tick >= self.tick
            && self.feet == body.position
            && self.yaw == body.body_yaw
    }
}

fn observe(scene: &alife_world::HeadlessWorld, aim: Aim, last: Option<Sample>) -> Option<Sample> {
    let id = scene.led_creature()?;
    let body = scene.entity(id)?;
    let organism = body.organism_id?;
    let feet = body.position;
    let delta = aim.goal - Vec2::new(feet.x, feet.z);
    if delta.length() <= 0.2 {
        return None;
    }
    let tick = scene.tick().raw();
    let yaw = body.body_yaw;
    // Even a tiny step or a turn is progress. Render frames between world
    // ticks cannot establish a stall or dismiss one already observed.
    let blocked = last.is_some_and(|s| {
        if !s.unchanged(body, tick, aim) {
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
    Some(Sample { id, organism, key: body.tracking_key, tick, feet, yaw, aim, blocked })
}

fn target(world: &mut World) -> Option<(WorldEntityId, Option<Aim>)> {
    let id = world.get_resource::<god_hand::HandInteraction>()?.leading?;
    let buttons = world.get_resource::<ButtonInput<MouseButton>>()?;
    if !buttons.pressed(MouseButton::Right)
        || buttons.pressed(MouseButton::Left)
        || buttons.just_released(MouseButton::Right)
        || world.resource::<State>().captured
        || !ordinary_world_input(world)
    {
        return None;
    }
    let mut cameras = world.query_filtered::<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>();
    let (entity, window) = world.query_filtered::<(Entity, &Window), With<PrimaryWindow>>().single(world).ok()?;
    let camera = cameras.single(world).ok();
    let viewport = camera_navigation::game_viewport(window, camera.map(|(c, _)| c));
    let cursor = camera_navigation::viewport_cursor(window, viewport)?;
    // The hand can already be guiding a creature before the drag leaves its origin.
    let aim = camera.and_then(|(camera, pose)| {
        let ground = world.resource::<god_hand::HandInteraction>().lead_ground(Some(cursor))?;
        let center = camera.world_to_viewport(pose, ground).ok()?;
        let scale = world.get_resource::<bevy::ui::UiScale>().map_or(1., |s| s.0);
        viewport.contains(center).then_some(Aim {
            window: entity,
            viewport,
            cursor,
            center: center / scale,
            goal: ground.xz(),
        })
    });
    Some((id, aim))
}

fn feedback(
    world: &World,
    id: WorldEntityId,
    aim: Option<Aim>,
    live: Option<&alife_world::HeadlessWorld>,
) -> (Option<Sample>, bool) {
    let last = world.resource::<State>().notice.lead.filter(|_| {
        !world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|b| b.just_pressed(MouseButton::Right))
    });
    if let Some(scene) = live {
        if scene.led_creature() != Some(id) {
            return (None, false);
        }
    } else if !world.get_resource::<ProductionGpuBrainAuthorityResource>().is_some_and(|a| a.telemetry.authoritative) {
        return (None, false);
    }
    let frame = world.get_resource::<LiveBrainPresentationFrameResource>().map(|f| &f.current);
    let next = aim.and_then(|aim| {
        if let Some(scene) = live {
            return observe(scene, aim, last);
        }
        // A worker frame can invalidate a stationary sample, never prove a blocked step.
        let frame = frame?;
        let body = frame.object(id)?;
        if frame.organism(id).is_some_and(|row| !status_hud::valid_row(id, row.organism_id, row)) {
            return None;
        }
        last.filter(|s| s.unchanged(body, frame.authoritative_world_tick.raw(), aim))
    });
    let sleeping = frame.is_some_and(|frame| {
        let Some(row) = frame.organism(id) else { return false };
        row.body.sleeping
            && status_hud::valid_row(id, row.organism_id, row)
            && row.object.carried_by.is_none()
            && frame.object(id) == Some(&row.object)
            && live.is_none_or(|s| {
                s.tick() == frame.authoritative_world_tick
                    && s.entity(id).is_some_and(|body| body.tracking_key == row.object.tracking_key)
                    && s.organism_registry().get(row.organism_id).is_some_and(|r| {
                        r.world_entity_id() == id && r.lifecycle().is_alive() && r.biochemistry().body.sleeping
                    })
            })
    });
    (next, sleeping)
}

pub(super) fn sync(world: &mut World, hidden: bool, paused: bool) -> (bool, bool) {
    let held = if hidden { None } else { target(world) };
    let (next, sleeping) = held.filter(|_| !paused).map_or((None, false), |(id, aim)| {
        let live = world.get_non_send::<ProductionGpuBrainRuntimeResource>().map(|r| r.runtime.world());
        feedback(world, id, aim, live)
    });
    world.resource_mut::<State>().notice.lead = next;
    let stalled = next.is_some_and(|s| s.blocked);
    paint(world, held.and_then(|(_, aim)| aim.map(|a| a.center)), stalled);
    (stalled, sleeping)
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
        let mut w = World::new();
        let aim = Aim {
            window: w.spawn_empty().id(),
            viewport: Rect::new(0., 0., 640., 360.),
            cursor: Vec2::new(300., 180.),
            center: Vec2::new(300., 180.),
            goal,
        };
        let mut last = observe(&scene, aim, None).unwrap();
        assert!(!last.blocked);
        assert!(!observe(&scene, aim, Some(last)).unwrap().blocked);
        for _ in 0..60 {
            scene.try_advance_tick().unwrap();
            let now = observe(&scene, aim, Some(last)).unwrap();
            if now.blocked {
                break;
            }
            last = now;
        }
        let now = observe(&scene, aim, Some(last)).unwrap();
        assert!(now.blocked && now.feet.x > 0.74);
        assert_eq!(now.feet, last.feet);
        assert!(observe(&scene, aim, Some(now)).unwrap().blocked);

        w.init_resource::<State>();
        w.resource_mut::<State>().notice.lead = Some(now);
        w.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&scene).unwrap());
        assert!(feedback(&w, id, Some(aim), None).0.is_none());
        let mut telemetry = crate::GpuBrainAuthorityTelemetry::pending("N2048");
        telemetry.authoritative = true;
        w.insert_resource(ProductionGpuBrainAuthorityResource { telemetry });
        w.resource_mut::<State>().notice.lead = Some(last);
        assert!(!feedback(&w, id, Some(aim), None).0.unwrap().blocked);
        assert!(feedback(&w, id, Some(aim), Some(&scene)).0.unwrap().blocked);
        w.resource_mut::<State>().notice.lead = Some(now);
        assert!(feedback(&w, id, Some(aim), None).0.unwrap().blocked);
        for changed in [
            Aim { goal: goal + Vec2::X * 0.001, ..aim },
            Aim { cursor: aim.cursor + Vec2::X, ..aim },
            Aim { window: w.spawn_empty().id(), ..aim },
        ] {
            assert!(feedback(&w, id, Some(changed), None).0.is_none());
        }
        assert!(feedback(&w, scene.entity_id("rock").unwrap(), Some(aim), None).0.is_none());
        assert!(feedback(&w, id, None, None).0.is_none());
        let tick = w.resource::<LiveBrainPresentationFrameResource>().current.authoritative_world_tick;
        w.resource_mut::<LiveBrainPresentationFrameResource>().current.authoritative_world_tick = Tick::ZERO;
        assert!(feedback(&w, id, Some(aim), None).0.is_none());
        w.resource_mut::<LiveBrainPresentationFrameResource>().current.authoritative_world_tick = tick;
        w.resource_mut::<State>().reset();
        assert!(feedback(&w, id, Some(aim), None).0.is_none());
        assert!(!feedback(&w, id, Some(aim), Some(&scene)).0.unwrap().blocked);

        let mut moving = last;
        moving.feet.x -= 0.0001;
        assert!(!observe(&scene, aim, Some(moving)).unwrap().blocked);
        let turning = Sample { yaw: last.yaw + 0.1, ..last };
        assert!(!observe(&scene, aim, Some(turning)).unwrap().blocked);
        let close = Aim { goal: Vec2::X * (now.feet.x + 0.1), ..aim };
        assert!(observe(&scene, close, Some(now)).is_none());
        let side = Aim { goal: Vec2::Y, ..aim };
        assert!(!observe(&scene, side, Some(now)).unwrap().blocked);
        let clear = Sample { aim: side, ..last };
        assert!(!observe(&scene, side, Some(clear)).unwrap().blocked);
        scene.stop_leading();
        assert!(feedback(&w, id, Some(aim), Some(&scene)).0.is_none());
        assert!(observe(&scene, aim, Some(now)).is_none());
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
