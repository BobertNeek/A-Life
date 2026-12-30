//! Finish the garden loop on a fresh process. The hand can set down the
//! original fruit, but only a resident can decide to eat it.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    Find,
    Open,
    Packed,
    Look,
    Widened,
    Retrieve(VoxelTileCoord),
    SetDown(VoxelTileCoord),
    Offer,
    Check(VoxelTileCoord),
    Fieldglass,
}

fn clear_patch(w: &mut World, at: Vec3) -> Option<VoxelTileCoord> {
    use bevy::ecs::system::RunSystemOnce;
    use bevy::picking::mesh_picking::ray_cast::{MeshRayCast, MeshRayCastSettings, RayCastVisibility};
    let mut patches = Vec::new();
    let world = scene(w);
    let objects = world.object_snapshot_map();
    for dz in -5..=5 {
        for dx in -5..=5 {
            let t = VoxelTileCoord::new(at.x.floor() as i32 + dx, at.z.floor() as i32 + dz);
            let (x, z) = (t.x as f32 + 0.5, t.z as f32 + 0.5);
            if (3.75..5.).contains(&(x - at.x).hypot(z - at.z))
                && world.terrain().unwrap().walkable(x, z)
                && world.island_water_at(x, z).is_none()
                && objects.values().all(|o| o.consumed || (x - o.position.x).hypot(z - o.position.z) > o.radius + 0.8)
            {
                patches.push((t, ground(w, x, z)));
            }
        }
    }
    // The hand can reach terrain behind the hearth. Require a clear view of
    // both the resident and the pear, with room beside the portrait for the grip.
    w.run_system_once(
        move |mut rays: MeshRayCast,
              obstacles: Query<(), With<PortraitObstacle>>,
              cameras: Query<(&Camera, &GlobalTransform), With<Fvr03ProductionVoxelCamera>>| {
            let (cam, tf) = cameras.single().unwrap();
            let view = cam.logical_viewport_rect().unwrap();
            let filter = |e| obstacles.contains(e);
            let settings =
                MeshRayCastSettings::default().with_visibility(RayCastVisibility::Visible).with_filter(&filter);
            let mut clear = |center: Vec3, width: f32| {
                [-width, 0., width].into_iter().all(|side| {
                    let p = center + tf.right() * side;
                    let Ok(pixel) = cam.world_to_viewport(tf, p) else { return false };
                    let Ok(ray) = cam.viewport_to_world(tf, pixel) else { return false };
                    rays.cast_ray(ray, &settings).first().is_none_or(|(_, hit)| hit.distance >= ray.origin.distance(p))
                })
            };
            if !clear(at + Vec3::Y * 0.45, 0.20) {
                return None;
            }
            patches
                .iter()
                .filter_map(|&(tile, p)| {
                    let uv = (cam.world_to_viewport(tf, p).ok()? - view.min) / view.size();
                    let side = (uv.x - 0.5).abs();
                    if !(0.14..0.40).contains(&side)
                        || !(0.34..0.80).contains(&uv.y)
                        || !clear(p + Vec3::Y * 0.16, 0.09)
                    {
                        return None;
                    }
                    Some((tile, (side - 0.25).hypot(uv.y - 0.62)))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(tile, _)| tile)
        },
    )
    .unwrap()
}

impl Walk {
    pub(super) fn serve(&mut self, step: Step, w: &mut World, c: &mut Controls) -> Stage {
        use Step::*;
        assert!(paused(w));
        let wait = self.stage;
        let island = scene(w).island_dressing_state().unwrap();
        let next = match step {
            Find => {
                let pear = island.satchel.values().next().unwrap().object.id;
                let bed = scene(w)
                    .ecology()
                    .orchard_beds
                    .iter()
                    .find(|b| b.last_fruit == Some(pear))
                    .expect("stored harvest");
                assert!(!bed.offered);
                self.bed = Some(bed.tile);
                self.fruit = Some(pear);
                c.tap(KeyCode::Home);
                Open
            }
            Open => {
                let id = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().stable_id.unwrap();
                self.who = Some(scene(w).organism_entity_ids().into_iter().find(|p| p.1 == id).unwrap());
                assert!(scene(w).orchard_offering(id).is_none(), "can't offer a packed pear");
                c.tap(KeyCode::KeyZ);
                Packed
            }
            Packed => {
                if self.frames < 3 {
                    return wait;
                }
                assert!(
                    w.query::<(&Text, &InheritedVisibility)>()
                        .iter(w)
                        .any(|(text, visible)| visible.get() && text.0.contains("gift is in the satchel")),
                    "the shortcut should explain where the packed pear is"
                );
                assert!(scene(w).player_held_object().is_none());
                c.at = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size() * 0.5;
                Look
            }
            Look | Widened => {
                if self.frames < 10 || w.resource::<Time<Real>>().elapsed_secs_f64() - self.since < 0.9 {
                    return wait;
                }
                let id = self.who.unwrap().1;
                let follow = w.resource::<Fvr04ProductionCreatureFollowResource>();
                assert!(follow.enabled && follow.target_stable_id == Some(id), "Home lost the recipient");
                if let Some(tile) = clear_patch(w, feet(w, id)) {
                    c.tap(KeyCode::KeyX);
                    Retrieve(tile)
                } else {
                    assert_eq!(step, Look, "no visible patch near {id:?} after zooming out");
                    // Back out of the close portrait once, keeping Follow on the same resident.
                    let lens = w.query_filtered::<&Projection, With<Fvr03ProductionVoxelCamera>>().single(w).unwrap();
                    c.wheel = if matches!(lens, Projection::Orthographic(_)) { -7. } else { -4. };
                    Widened
                }
            }
            Retrieve(tile) => {
                if self.frames < 4 {
                    return wait;
                }
                c.at = button(w, "Lantern pear");
                if self.frames == 4 {
                    return wait;
                }
                c.click(c.at);
                SetDown(tile)
            }
            SetDown(tile) => {
                c.button = None;
                let id = self.who.unwrap().1;
                assert!(island.satchel.is_empty());
                assert_eq!(scene(w).player_held_object(), self.fruit);
                assert!(scene(w).orchard_offering(id).is_none(), "can't offer fruit still held");
                let p = ground(w, tile.x as f32 + 0.5, tile.z as f32 + 0.5);
                if self.frames < 4 {
                    return wait;
                }
                c.at = position(w, p);
                if self.frames < 6 {
                    return wait;
                }
                let hand = w.resource::<god_hand::HandInteraction>();
                assert_eq!(hand.placement_valid, Some(true), "invalid pear preview at {tile:?}");
                assert!(
                    hand.ground.is_some_and(|hit| hit.xz().distance(p.xz()) < 0.12),
                    "pear cursor {:?} hit {:?}, expected {p:?}",
                    c.at,
                    hand.ground
                );
                if !w
                    .query::<(&Text, &InheritedVisibility)>()
                    .iter(w)
                    .any(|(text, visible)| visible.get() && text.0.contains("click the pear beside the satchel"))
                {
                    self.missed_cues.push("no serving hint for a retrieved pear");
                }
                shot(w, "23b-pear");
                c.click(c.at);
                Offer
            }
            Offer => {
                c.button = None;
                let id = self.who.unwrap().1;
                assert!(scene(w).player_held_object().is_none());
                let selected = w.resource::<Fvr03ProductionVoxelSelectionResource>().selected;
                assert_eq!(selected.and_then(|s| s.stable_id), Some(id), "placing the pear lost its recipient");
                assert_eq!(scene(w).orchard_offering(id), self.fruit, "set-down pear must remain eligible");
                assert!(matches!(orchard::plan(scene(w), selected), orchard::Plan::Offer(who) if who == id));
                let landing = harvest_tile(scene(w), id).expect("clear serving spot");
                // Use the same toolbar slot that just changed from tending to serving.
                // Move off the loose fruit first, then use an ordinary mouse press.
                let scale = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().scale_factor();
                let (pose, visible, action) = w.query_filtered::<(&bevy::ui::UiGlobalTransform, &InheritedVisibility, &bevy::a11y::AccessibilityNode), With<orchard::GardenTool>>().single(w).unwrap();
                assert!(visible.get());
                c.at = pose.affine().transform_point2(Vec2::ZERO) / scale;
                if self.frames < 3 {
                    return wait;
                }
                assert_eq!(action.label(), Some("Offer the nearest picked pear"));
                navigate::check_view(w, "serve view", feet(w, id) + Vec3::Y * 0.45, 0.20);
                shot(w, "23c-serve");
                c.click(c.at);
                Check(landing)
            }
            Check(landing) => {
                c.button = None;
                let pear = self.fruit.unwrap();
                let p = feet(w, pear);
                let target = Vec2::new(landing.x as f32 + 0.5, landing.z as f32 + 0.5);
                assert!(p.xz().distance(target) < 0.1, "pear at {p:?}, expected {target:?}");
                assert_eq!(w.resource::<State>().last_gift, Some(pear));
                assert!(scene(w).ecology().orchard_beds.iter().any(|b| b.last_fruit == Some(pear) && b.offered));
                assert!(!scene(w).entity(pear).unwrap().consumed);
                if self.frames < 3 {
                    return wait;
                }
                eprintln!("offered recovered harvest {pear:?} to {:?} at {target:?}", self.who.unwrap().1);
                shot(w, "24-offer");
                c.click(button(w, "Find pear"));
                Fieldglass
            }
            Fieldglass => {
                c.button = None;
                // PostUpdate turns the offer button press into a camera move.
                if self.frames == 0 {
                    return wait;
                }
                assert!(!w.resource::<Fvr05ProductionUxStateResource>().show_help);
                assert_eq!(
                    self.who.unwrap().1,
                    w.resource::<Fvr03ProductionVoxelSelectionResource>().selected.unwrap().stable_id.unwrap()
                );
                let pear = self.fruit.unwrap();
                let (target, age) = w.resource::<State>().framing.expect("Fieldglass follows the last offered pear");
                assert_eq!(target.gift, Some(pear));
                if age < 0.85 || self.frames < 3 {
                    return wait;
                }
                assert!(
                    w.query::<(&Text, &InheritedVisibility)>().iter(w).any(|(text, visible)| visible.get()
                        && text.0.starts_with("Lantern pear · Fresh · 1 bite left · Resume to watch")
                        && text.0.contains("Right-click to pick up")
                        && text.0.contains("satchel")),
                    "Fieldglass did not report the remaining pear"
                );
                let p = feet(w, pear);
                let at = position(w, p);
                let size = w.query_filtered::<&Window, With<PrimaryWindow>>().single(w).unwrap().size();
                assert!(at.distance(size * 0.5) < size.y * 0.16, "pear off center: {at:?}");
                let center = ground(w, p.x, p.z) + Vec3::Y * 0.16;
                navigate::check_view(w, "gift view", center, 0.09);
                shot(w, "25-fieldglass");
                c.click(button(w, "Resume"));
                return Stage::Revisit(revisit::Step::Watch);
            }
        };
        Stage::Serve(next)
    }
}
