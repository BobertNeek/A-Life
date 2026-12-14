//! The atlas projects live world geography and navigates the existing camera.
use super::*;
use crate::player_settings::ControllerSettings;
use bevy::tasks::{block_on, poll_once, AsyncComputeTaskPool, Task};
use bevy::ui::UiGlobalTransform;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::production_voxel_renderer) enum Filter {
    Creatures,
    Gardens,
    Shelters,
    Places,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::production_voxel_renderer) enum Pin {
    Creature(WorldEntityId),
    Egg(WorldEntityId),
    Garden(VoxelTileCoord),
    Shelter(WorldEntityId),
    Memorial(WorldEntityId),
    Place(alife_world::EcologyZoneId),
}

#[derive(Resource)]
pub(super) struct Atlas {
    filters: [bool; 4],
    binding: Option<alife_world::TerrainBinding>,
    refresh: Option<(
        Option<alife_world::TerrainBinding>,
        alife_core::Tick,
        [bool; 4],
    )>,
    pins: Vec<Marker>,
    portrait: Handle<Image>,
    chart_task: Option<Task<Image>>,
    island_chart: Option<Handle<Image>>,
    pub(super) cursor_uv: Option<Vec2>,
    wait_for_stick_release: bool,
}

impl Default for Atlas {
    fn default() -> Self {
        Self {
            filters: [true; 4],
            binding: None,
            refresh: None,
            pins: Vec::new(),
            portrait: Handle::default(),
            chart_task: None,
            island_chart: None,
            cursor_uv: None,
            wait_for_stick_release: false,
        }
    }
}

impl Atlas {
    pub(super) fn focus_row(&mut self) {
        self.cursor_uv = None;
        self.wait_for_stick_release = true;
    }
}

#[derive(Component)]
struct Chart;
#[derive(Component)]
struct Crosshair;
#[derive(Component)]
struct MarkerNode {
    urgent: bool,
}
#[derive(Component)]
struct RiverLabel;
#[derive(Component)]
struct FilterLamp(Filter);

#[derive(Clone, Debug, PartialEq)]
struct Marker {
    pin: Pin,
    label: String,
    accessible: String,
    uv: Vec2,
    urgent: bool,
    ripe: bool,
}

#[derive(Default, Resource)]
pub(in crate::production_voxel_renderer) struct Glide(Option<Travel>);

impl Glide {
    pub(in crate::production_voxel_renderer) fn cancel(&mut self) {
        self.0 = None;
    }

    #[cfg(test)]
    pub(in crate::production_voxel_renderer) fn test_trip(destination: Vec3) -> Self {
        Self(Some(Travel {
            destination,
            from_to: None,
            elapsed: 0.,
        }))
    }
}

struct Travel {
    destination: Vec3,
    from_to: Option<(Vec3, Vec3)>,
    elapsed: f32,
}

pub(super) fn mount(panel: &mut ChildSpawner) {
    panel
        .spawn(Node {
            width: Val::Percent(100.),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            column_gap: Val::Px(5.),
            ..default()
        })
        .with_children(|bar| {
            for (index, (action, label)) in MAP.iter().copied().enumerate() {
                let mut layout = paper::button(100., 36.);
                layout.width = Val::Percent(if action == Action::Back { 15.5 } else { 20. });
                bar.spawn((
                    MenuButton {
                        screen: Screen::Map,
                        action,
                        index,
                    },
                    Button,
                    FocusPolicy::Block,
                    accessible(Role::Button, label),
                    layout,
                    BackgroundColor(paper::WELL),
                    BorderColor::all(paper::STONE),
                ))
                .with_children(|button| {
                    if let Action::MapFilter(filter) = action {
                        button.spawn((
                            FilterLamp(filter),
                            BackgroundColor(paper::SAGE),
                            Node {
                                width: Val::Px(6.),
                                height: Val::Px(6.),
                                border_radius: BorderRadius::all(Val::Percent(50.)),
                                margin: UiRect::right(Val::Px(4.)),
                                ..default()
                            },
                            paper::decoration(),
                        ));
                    }
                    button.spawn((paper::text(label, 13.), TextLayout::new_with_no_wrap()));
                });
            }
        });
    panel
        .spawn((
            Chart,
            ImageNode::default(),
            Node {
                width: Val::Percent(100.),
                aspect_ratio: Some(1.),
                flex_shrink: 0.,
                ..paper::border(1.5, 8.)
            },
            BorderColor::all(paper::WALNUT),
            BackgroundColor(paper::WELL),
            FocusPolicy::Block,
            paper::label(Role::Image, "Island terrain"),
        ))
        .with_children(|chart| {
            chart
                .spawn((
                    RiverLabel,
                    Visibility::Hidden,
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Percent(42.5),
                        top: Val::Percent(62.5),
                        padding: UiRect::axes(Val::Px(5.), Val::Px(2.)),
                        border_radius: BorderRadius::all(Val::Px(4.)),
                        ..default()
                    },
                    BackgroundColor(paper::PAPER),
                    paper::label(Role::Label, "Silver-Run River"),
                    bevy::picking::Pickable::IGNORE,
                ))
                .with_children(|label| {
                    label.spawn((
                        paper::text("Silver Run", 13.),
                        TextLayout::new_with_no_wrap(),
                    ));
                });
            chart.spawn((
                Crosshair,
                Visibility::Hidden,
                ZIndex(3),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Percent(50.),
                    top: Val::Percent(50.),
                    width: Val::Px(14.),
                    height: Val::Px(14.),
                    margin: UiRect {
                        left: Val::Px(-7.),
                        top: Val::Px(-7.),
                        ..default()
                    },
                    border: UiRect::all(Val::Px(2.)),
                    border_radius: BorderRadius::all(Val::Percent(50.)),
                    ..default()
                },
                BackgroundColor(Color::srgba(1., 1., 1., 0.35)),
                BorderColor::all(paper::CORAL),
                paper::decoration(),
            ));
        });
}

fn project(surface: &alife_world::TerrainSurface, point: Vec2) -> Vec2 {
    let size = Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32) * surface.spacing;
    (point - Vec2::new(surface.origin_x, surface.origin_z)) / size
}

fn unproject(surface: &alife_world::TerrainSurface, uv: Vec2) -> Vec2 {
    Vec2::new(surface.origin_x, surface.origin_z)
        + uv * Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32) * surface.spacing
}

#[cfg(feature = "gpu-runtime")]
// The island relief and waterways are shared by all saves with this binding.
// Decode the source maps and shade the 768² chart during island loading.
// Only live markers and the cursor need to be refreshed on opening.
fn prepare_island_chart(world: &mut World) {
    let Some(atlas) = world.get_resource::<Atlas>() else {
        return;
    };
    if atlas.island_chart.is_some() {
        return;
    }
    if atlas.chart_task.is_none() {
        let Some(water) = world.get_resource::<island::water_surface::BakedWater>() else {
            return;
        };
        let elevations = water.map_elevations().to_vec();
        world.resource_mut::<Atlas>().chart_task =
            Some(AsyncComputeTaskPool::get().spawn(async move { chart_image(&elevations) }));
        return;
    }
    let image = world
        .resource_mut::<Atlas>()
        .chart_task
        .as_mut()
        .and_then(|task| block_on(poll_once(task)));
    if let Some(image) = image {
        let handle = world.resource_mut::<Assets<Image>>().add(image);
        let mut atlas = world.resource_mut::<Atlas>();
        atlas.chart_task = None;
        atlas.island_chart = Some(handle);
    }
}

fn chart_image(inland: &[f32]) -> Image {
    let terrain = alife_world::island_v2_terrain();
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    use image::{imageops::FilterType, GenericImageView};
    use island::water_surface::SIZE;
    let pigment = image::load_from_memory(include_bytes!(
        "../../../assets/landscape/island-v2/geology/pigment.png"
    ))
    .expect("approved island pigment")
    .resize_exact(SIZE, SIZE, FilterType::Triangle);
    let relief = image::load_from_memory(include_bytes!(
        "../../../assets/landscape/island-v2/geology/relief.png"
    ))
    .expect("approved island relief")
    .resize_exact(SIZE, SIZE, FilterType::Triangle);
    let surface = terrain.surface();
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for row in 0..SIZE {
        for col in 0..SIZE {
            let uv = (Vec2::new(col as f32, row as f32) + Vec2::splat(0.5)) / SIZE as f32;
            let at = unproject(surface, uv);
            let height = surface.bed_height(at.x, at.y).unwrap_or(0.);
            let [r, g, b, _] = pigment.get_pixel(col, row).0;
            let [nx, nz, _, _] = relief.get_pixel(col, row).0;
            let shade = ((nx as f32 - nz as f32) * 0.011).clamp(-0.30, 0.30);
            let is_contour = (height / 9.0).fract() < 0.024;
            let sea_edge = (-height / 28.).clamp(0., 1.);
            let sea = terrain.water_level().unwrap_or(0.);
            let water_height = inland[(row * SIZE + col) as usize];
            let color = if water_height > height && water_height > sea {
                let depth = (water_height - height).clamp(0., 4.) / 4.;
                [87. - depth * 27., 155. - depth * 30., 157. - depth * 22.]
            } else if height < sea {
                [
                    107. + sea_edge * 83.,
                    157. + sea_edge * 43.,
                    151. + sea_edge * 43.,
                ]
            } else {
                [r as f32, g as f32, b as f32]
                    .map(|tone| tone * (1.05 + shade) * if is_contour { 0.84 } else { 1. } + 14.)
            };
            rgba.extend(color.map(|tone| tone.clamp(0., 255.) as u8));
            rgba.push(255);
        }
    }
    Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

#[cfg(feature = "gpu-runtime")]
fn markers(world: &alife_world::HeadlessWorld, filters: [bool; 4]) -> Vec<Marker> {
    use alife_world::island_dressing::IslandCareKind;
    let Some(terrain) = world.terrain() else {
        return Vec::new();
    };
    let surface = terrain.surface();
    let tick = world.tick().raw();
    let mut markers = Vec::new();
    if filters[Filter::Places as usize] {
        for zone in &world.ecology().zones {
            let Some(climate) = &zone.microclimate else {
                continue;
            };
            markers.push(Marker {
                pin: Pin::Place(zone.id),
                label: climate.map_label.clone(),
                accessible: zone.label.clone(),
                uv: project(surface, Vec2::new(zone.center.x, zone.center.z)),
                urgent: false,
                ripe: false,
            });
        }
    }
    if filters[Filter::Gardens as usize] {
        for bed in &world.ecology().orchard_beds {
            let ripe = bed.stage(world.tick()) == alife_world::orchard::OrchardStage::Ripe;
            markers.push(Marker {
                pin: Pin::Garden(bed.tile),
                label: String::new(),
                accessible: if ripe {
                    "Ripe garden bed"
                } else {
                    "Garden bed"
                }
                .into(),
                uv: project(
                    surface,
                    Vec2::new(bed.tile.x as f32 + 0.5, bed.tile.z as f32 + 0.5),
                ),
                urgent: false,
                ripe,
            });
        }
    }
    if filters[Filter::Shelters as usize] {
        if let Some(dressing) = world.island_dressing_state() {
            for (&raw_id, care) in &dressing.care {
                let id = WorldEntityId(raw_id);
                let Some(object) = world.entity(id).filter(|o| !o.consumed) else {
                    continue;
                };
                let (pin, accessible) = match care.kind {
                    IslandCareKind::Nest => (Pin::Shelter(id), "Woven nest bed"),
                    IslandCareKind::Lantern => (Pin::Shelter(id), "Camp lantern"),
                    IslandCareKind::Incubator => (Pin::Shelter(id), "Egg incubator hearth"),
                    IslandCareKind::Memorial => (Pin::Memorial(id), "Memorial blossom stone"),
                    _ => continue,
                };
                markers.push(Marker {
                    pin,
                    label: String::new(),
                    accessible: accessible.into(),
                    uv: project(surface, Vec2::new(object.position.x, object.position.z)),
                    urgent: false,
                    ripe: matches!(
                        care.kind,
                        IslandCareKind::Lantern | IslandCareKind::Incubator
                    ),
                });
            }
        }
    }
    if filters[Filter::Creatures as usize] {
        if let Some(dressing) = world.island_dressing_state() {
            for (&raw_id, egg) in &dressing.eggs {
                let id = WorldEntityId(raw_id);
                let Some(object) = world.entity(id).filter(|o| !o.consumed) else {
                    continue;
                };
                let hatching = egg.hatch_at.raw().saturating_sub(tick) < 180;
                markers.push(Marker {
                    pin: Pin::Egg(id),
                    label: String::new(),
                    accessible: if hatching {
                        "Hearthling egg, hatching"
                    } else {
                        "Hearthling egg"
                    }
                    .into(),
                    uv: project(surface, Vec2::new(object.position.x, object.position.z)),
                    urgent: hatching,
                    ripe: true,
                });
            }
        }
        for row in world.presentation_snapshot().organisms {
            if !row.lifecycle.is_alive() || row.object.consumed {
                continue;
            }
            let urgent = status_hud::urgent_need(&row).is_some();
            let name = row.object.label;
            markers.push(Marker {
                pin: Pin::Creature(row.world_entity_id),
                accessible: if urgent {
                    format!("{name}, urgent")
                } else {
                    name
                },
                label: String::new(),
                uv: project(
                    surface,
                    Vec2::new(row.object.position.x, row.object.position.z),
                ),
                urgent,
                ripe: false,
            });
        }
    }
    markers.retain(|marker| marker.uv.cmpge(Vec2::ZERO).all() && marker.uv.cmple(Vec2::ONE).all());
    markers
}

fn mount_marker(
    world: &mut World,
    chart: Entity,
    marker: &Marker,
    index: usize,
    portrait: &Handle<Image>,
) {
    let place = matches!(marker.pin, Pin::Place(_));
    let creature = matches!(marker.pin, Pin::Creature(_));
    let egg = matches!(marker.pin, Pin::Egg(_));
    let memorial = matches!(marker.pin, Pin::Memorial(_));
    let fill = if place {
        paper::PAPER
    } else if egg {
        Color::srgb_u8(248, 224, 166)
    } else if memorial {
        Color::srgb_u8(216, 206, 224)
    } else if marker.ripe {
        paper::AMBER
    } else {
        paper::SAGE
    };
    let marker_ink = if marker.urgent {
        paper::CORAL
    } else {
        paper::WALNUT
    };
    let x = marker.uv.x * 100.;
    let y = marker.uv.y * 100.;
    let label_lift = if place && x > 76. { 24. } else { 0. };
    let dimension = if creature {
        27.
    } else if egg {
        18.
    } else {
        16.
    };
    let mut layout = if place {
        Node {
            height: Val::Px(22.),
            padding: UiRect::horizontal(Val::Px(6.)),
            align_items: AlignItems::Center,
            ..paper::border(1., 5.)
        }
    } else {
        let mut node = paper::button(dimension, dimension);
        if creature || egg {
            node.border_radius = BorderRadius::all(Val::Percent(50.));
        }
        node
    };
    layout.position_type = PositionType::Absolute;
    if place && x > 86. {
        layout.right = Val::Percent(100. - x);
    } else {
        layout.left = Val::Percent(x);
    }
    layout.top = Val::Percent(y);
    layout.margin.top = Val::Px(if place {
        -31. - label_lift
    } else {
        -dimension / 2.
    });
    if !place {
        layout.margin.left = Val::Px(-dimension / 2.);
    }
    world
        .spawn((
            MarkerNode {
                urgent: marker.urgent,
            },
            MenuButton {
                screen: Screen::Map,
                action: Action::MapPin(marker.pin),
                index,
            },
            Button,
            ChildOf(chart),
            ZIndex(if place { 1 } else { 2 }),
            accessible(Role::Button, &marker.accessible),
            FocusPolicy::Block,
            BackgroundColor(fill),
            BorderColor::all(marker_ink),
            layout,
        ))
        .with_children(|pin| {
            if creature {
                pin.spawn((
                    ImageNode::new(portrait.clone()),
                    Node {
                        width: Val::Px(20.),
                        height: Val::Px(20.),
                        border_radius: BorderRadius::all(Val::Percent(50.)),
                        ..default()
                    },
                    paper::decoration(),
                ));
            } else if place {
                pin.spawn((
                    paper::text(&marker.label, 13.),
                    TextLayout::new_with_no_wrap(),
                ));
                pin.spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        top: Val::Px(22. + label_lift),
                        width: Val::Px(6.),
                        height: Val::Px(6.),
                        border_radius: BorderRadius::all(Val::Percent(50.)),
                        ..default()
                    },
                    BackgroundColor(paper::INK),
                    paper::decoration(),
                ));
            }
        });
}

pub(super) fn sync(world: &mut World) {
    prepare_island_chart(world);
    if world.resource::<MenuState>().screen != Screen::Map {
        if let Some(mut atlas) = world.get_resource_mut::<Atlas>() {
            atlas.refresh = None;
            atlas.cursor_uv = None;
            atlas.wait_for_stick_release = false;
        }
        return;
    }
    let Some(chart) = world
        .query_filtered::<Entity, With<Chart>>()
        .iter(world)
        .next()
    else {
        return;
    };
    let cursor_uv = world.resource::<Atlas>().cursor_uv;
    for (mut node, mut visible) in world
        .query_filtered::<(&mut Node, &mut Visibility), With<Crosshair>>()
        .iter_mut(world)
    {
        if let Some(uv) = cursor_uv {
            node.left = Val::Percent(uv.x * 100.);
            node.top = Val::Percent(uv.y * 100.);
            visible.set_if_neq(Visibility::Inherited);
        } else {
            visible.set_if_neq(Visibility::Hidden);
        }
    }
    let filters = world.resource::<Atlas>().filters;
    #[cfg(feature = "gpu-runtime")]
    let (binding, refresh, image, markers) = if let Some(runtime) =
        world.get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
    {
        let live = runtime.runtime.world();
        let binding = live.terrain_binding();
        let refresh = Some((binding, live.tick(), filters));
        let image = if world.resource::<Atlas>().binding != binding {
            live.terrain()
                .filter(|terrain| !island::is_v2(terrain))
                .map(|terrain| garden_survey::overview(terrain.surface()))
        } else {
            None
        };
        let pins = (refresh != world.resource::<Atlas>().refresh).then(|| markers(live, filters));
        (binding, refresh, image, pins)
    } else {
        (None, None, None, Some(Vec::new()))
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let (binding, refresh, image, markers): (_, _, Option<Image>, Option<Vec<Marker>>) =
        (None, None, None, Some(Vec::new()));
    world.resource_mut::<Atlas>().refresh = refresh;
    if world.resource::<Atlas>().binding != binding {
        let handle = if binding == Some(alife_world::island_v2_terrain().binding()) {
            world.resource::<Atlas>().island_chart.clone()
        } else {
            image.map(|image| world.resource_mut::<Assets<Image>>().add(image))
        };
        // A player who skips the opening may arrive before the image is ready.
        // Leave the binding unset and retry next frame, without showing old art.
        world.resource_mut::<Atlas>().binding = handle.as_ref().and(binding);
        world.get_mut::<ImageNode>(chart).unwrap().image = handle.unwrap_or_default();
    }
    if let Some(markers) = markers.filter(|markers| world.resource::<Atlas>().pins != *markers) {
        let old = world
            .query_filtered::<Entity, With<MarkerNode>>()
            .iter(world)
            .collect::<Vec<_>>();
        for entity in old {
            world.despawn(entity);
        }
        if world.resource::<Atlas>().portrait == Handle::default() {
            let cameo = care_dock::decode_png(
                world,
                include_bytes!("../../../../../assets/ui/kinship/cameo.png"),
            );
            world.resource_mut::<Atlas>().portrait = cameo;
        }
        let portrait = world.resource::<Atlas>().portrait.clone();
        for (index, marker) in markers.iter().enumerate() {
            mount_marker(world, chart, marker, MAP.len() + index, &portrait);
        }
        let mut state = world.resource_mut::<MenuState>();
        state.map_pins = markers.iter().map(|marker| marker.pin).collect();
        state.selected = state.selected.min(MAP.len() + markers.len() - 1);
        world.resource_mut::<Atlas>().pins = markers;
    }
    let show_river = binding == Some(alife_world::island_v2_terrain().binding())
        && filters[Filter::Places as usize];
    for (mut visible, mut label) in world
        .query_filtered::<(&mut Visibility, &mut AccessibilityNode), With<RiverLabel>>()
        .iter_mut(world)
    {
        visible.set_if_neq(if show_river {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if show_river {
            label.clear_hidden();
        } else {
            label.set_hidden();
        }
    }
    for (lamp, mut background) in world
        .query::<(&FilterLamp, &mut BackgroundColor)>()
        .iter_mut(world)
    {
        background.set_if_neq(BackgroundColor(if filters[lamp.0 as usize] {
            paper::SAGE
        } else {
            paper::STONE
        }));
    }
    for (button, mut accessible) in world
        .query::<(&MenuButton, &mut AccessibilityNode)>()
        .iter_mut(world)
    {
        if let Action::MapFilter(filter) = button.action {
            accessible.set_toggled(if filters[filter as usize] {
                accesskit::Toggled::True
            } else {
                accesskit::Toggled::False
            });
        }
        if matches!(button.action, Action::MapPin(_)) {
            accessible.clear_hidden();
        }
    }
    let selected = world.resource::<MenuState>().selected;
    for (button, interaction, mut background, mut border) in world
        .query::<(
            &MenuButton,
            &Interaction,
            &mut BackgroundColor,
            &mut BorderColor,
        )>()
        .iter_mut(world)
    {
        if button.screen != Screen::Map || button.index >= MAP.len() {
            continue;
        }
        let base = match button.action {
            Action::MapFilter(filter) if filters[filter as usize] => Color::srgb_u8(225, 232, 212),
            Action::MapFilter(_) => Color::srgb_u8(230, 222, 209),
            _ => paper::WELL,
        };
        background.set_if_neq(BackgroundColor(base));
        border.set_if_neq(BorderColor::all(
            if cursor_uv.is_none() && button.index == selected {
                paper::WALNUT
            } else if *interaction == Interaction::Hovered {
                paper::SAGE
            } else {
                paper::STONE
            },
        ));
    }
    let pulse = (world.resource::<Time>().elapsed_secs() * 2.5).sin() * 0.2 + 0.80;
    for (marker, button, interaction, mut border) in world
        .query::<(&MarkerNode, &MenuButton, &Interaction, &mut BorderColor)>()
        .iter_mut(world)
    {
        let ink = if (cursor_uv.is_none() && button.index == selected)
            || *interaction == Interaction::Hovered
        {
            paper::AMBER
        } else if marker.urgent {
            paper::CORAL.with_alpha(pulse)
        } else {
            paper::WALNUT
        };
        border.set_if_neq(BorderColor::all(ink));
    }
}

fn point_on_chart(world: &mut World, cursor: Vec2) -> Option<Vec2> {
    let (node, transform) = world
        .query_filtered::<(&ComputedNode, &UiGlobalTransform), With<Chart>>()
        .iter(world)
        .next()?;
    if !node.contains_point(*transform, cursor) {
        return None;
    }
    Some(
        (transform.affine().inverse().transform_point2(cursor) / node.size() + Vec2::splat(0.5))
            .clamp(Vec2::ZERO, Vec2::ONE),
    )
}

// The map uses the physical right stick as a pointer. Camera inversion and
// pan/zoom swapping do not change UI directions.
fn pointer_stick(raw: Vec2, ctrl: &ControllerSettings) -> Vec2 {
    let inner = f32::from(ctrl.right_deadzone_inner.min(40)) / 100.;
    let outer = f32::from(ctrl.right_deadzone_outer.clamp(70, 100)) / 100.;
    Vec2::new(
        ctrl.response_curve.shape_axis(raw.x, inner, outer),
        -ctrl.response_curve.shape_axis(raw.y, inner, outer),
    )
}

pub(super) fn handle(
    world: &mut World,
    outcome: &mut InputOutcome,
    focused: bool,
    pressed: bool,
    cursor: Option<Vec2>,
) {
    let mut state = world.resource_mut::<MenuState>();
    let action = state.map_action.take();
    if state.screen != Screen::Map
        || state.release_gate
        || state.busy()
        || !focused
        || state.conversation_capture
    {
        return;
    }
    if let Some(Action::MapFilter(filter)) = action {
        if let Some(index) = MAP
            .iter()
            .position(|row| row.0 == Action::MapFilter(filter))
        {
            state.selected = index;
        }
        let mut atlas = world.resource_mut::<Atlas>();
        atlas.focus_row();
        atlas.filters[filter as usize] = !atlas.filters[filter as usize];
        return;
    }
    let dt = world
        .get_resource::<Time>()
        .map_or(0.016, |t| t.delta_secs())
        .min(0.05);
    let mut steer = Vec2::ZERO;
    if let Some(keys) = world.get_resource::<ButtonInput<KeyCode>>() {
        steer.x += f32::from(u8::from(keys.pressed(KeyCode::KeyD)))
            - f32::from(u8::from(keys.pressed(KeyCode::KeyA)));
        steer.y -= f32::from(u8::from(keys.pressed(KeyCode::KeyW)))
            - f32::from(u8::from(keys.pressed(KeyCode::KeyS)));
    }
    let mut pads = world.query::<&Gamepad>();
    let mut stick = Vec2::ZERO;
    if pads.iter(world).next().is_some() {
        let fallback;
        let ctrl = if let Some(settings) =
            world.get_resource::<super::settings_runtime::PlayerSettingsState>()
        {
            &settings.draft.controller
        } else {
            fallback = ControllerSettings::default();
            &fallback
        };
        for pad in pads.iter(world) {
            let direction = pointer_stick(pad.right_stick(), ctrl);
            if direction.length_squared() > stick.length_squared() {
                stick = direction;
            }
        }
    }
    // Row navigation owns focus until the held stick returns to neutral.
    // WASD is independent and takes precedence over incidental analog input.
    let Some(atlas) = world.get_resource::<Atlas>() else {
        return;
    };
    if atlas.wait_for_stick_release {
        if stick == Vec2::ZERO {
            world.resource_mut::<Atlas>().wait_for_stick_release = false;
        }
    } else if steer == Vec2::ZERO {
        steer = stick;
    }
    if action.is_none() && !pressed && steer != Vec2::ZERO {
        steer = steer.clamp_length_max(1.0);
        let selected = world.resource::<MenuState>().selected;
        let seed_uv = {
            let atlas = world.resource::<Atlas>();
            atlas.cursor_uv.unwrap_or_else(|| {
                selected
                    .checked_sub(MAP.len())
                    .and_then(|idx| atlas.pins.get(idx))
                    .map_or(Vec2::splat(0.5), |m| m.uv)
            })
        };
        let next_uv = (seed_uv + steer * dt * 0.55).clamp(Vec2::ZERO, Vec2::ONE);
        world.resource_mut::<Atlas>().cursor_uv = Some(next_uv);
    }
    let pin = if let Some(Action::MapPin(pin)) = action {
        Some(pin)
    } else {
        None
    };
    let crosshair_uv = if action == Some(Action::MapCursor) {
        world.resource_mut::<Atlas>().cursor_uv.take()
    } else if pin.is_none() && pressed {
        cursor.and_then(|cursor| point_on_chart(world, cursor))
    } else {
        None
    };
    if pin.is_none() && crosshair_uv.is_none() {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    {
        let Some(runtime) = world.get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        else {
            return;
        };
        let live = runtime.runtime.world();
        let Some(terrain) = live.terrain() else {
            return;
        };
        let surface = terrain.surface();
        let mut creature = None;
        let point = match pin {
            Some(Pin::Creature(id)) => {
                let Some(object) = live
                    .entity(id)
                    .filter(|object| !object.consumed && object.kind == WorldObjectKind::Agent)
                else {
                    return;
                };
                creature = Some(id);
                Vec2::new(object.position.x, object.position.z)
            }
            Some(Pin::Garden(tile)) => {
                if !live
                    .ecology()
                    .orchard_beds
                    .iter()
                    .any(|bed| bed.tile == tile)
                {
                    return;
                }
                Vec2::new(tile.x as f32 + 0.5, tile.z as f32 + 0.5)
            }
            Some(Pin::Egg(id) | Pin::Shelter(id) | Pin::Memorial(id)) => {
                let Some(object) = live.entity(id).filter(|object| !object.consumed) else {
                    return;
                };
                Vec2::new(object.position.x, object.position.z)
            }
            Some(Pin::Place(id)) => {
                let Some(zone) = live.ecology().zones.iter().find(|zone| zone.id == id) else {
                    return;
                };
                Vec2::new(zone.center.x, zone.center.z)
            }
            None => {
                let Some(uv) = crosshair_uv else { return };
                unproject(surface, uv)
            }
        };
        let altitude = surface
            .height(point.x, point.y)
            .unwrap_or(0.)
            .max(terrain.water_level().unwrap_or(f32::MIN));
        let selected = creature.map(|id| StableVoxelObjectRef {
            kind: StableVoxelRefKind::Creature,
            stable_id: Some(id),
            tile: None,
            chunk: VoxelChunkCoord::for_tile(
                16,
                VoxelTileCoord::new(point.x.floor() as i32, point.y.floor() as i32),
            ),
        });
        world
            .resource_mut::<Fvr03ProductionVoxelSelectionResource>()
            .selected = selected;
        let mut follow = world.resource_mut::<Fvr04ProductionCreatureFollowResource>();
        follow.enabled = creature.is_some();
        follow.target_stable_id = creature;
        world.resource_mut::<Glide>().0 = creature.is_none().then_some(Travel {
            destination: Vec3::new(point.x, altitude, point.y),
            from_to: None,
            elapsed: 0.,
        });
        if creature.is_some() {
            for mut projection in world
                .query_filtered::<&mut Projection, With<Fvr03ProductionVoxelCamera>>()
                .iter_mut(world)
            {
                if let Projection::Orthographic(camera) = &mut *projection {
                    if let ScalingMode::FixedVertical { viewport_height } = camera.scaling_mode {
                        camera.scale = camera_navigation::FIELD_HEIGHT / viewport_height;
                    }
                }
            }
        }
        outcome.resume = Some(world.resource_mut::<MenuState>().close(false));
    }
    #[cfg(not(feature = "gpu-runtime"))]
    let _ = (crosshair_uv, cursor, outcome);
}

pub(in crate::production_voxel_renderer) fn glide(
    mut glide: Option<ResMut<Glide>>,
    time: Res<Time>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut camera: Query<&mut Transform, With<Fvr03ProductionVoxelCamera>>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
) {
    let (Some(glide), Some(terrain), Ok(mut camera)) =
        (glide.as_deref_mut(), terrain, camera.single_mut())
    else {
        return;
    };
    let Some(travel) = &mut glide.0 else { return };
    let (from, to) = *travel.from_to.get_or_insert_with(|| {
        let current = island::focus_on_surface(&camera, terrain.0.surface());
        (
            camera.translation,
            camera.translation + travel.destination - current,
        )
    });
    travel.elapsed += time.delta_secs();
    let t = if ux.is_some_and(|ux| ux.settings.preferences.reduced_motion) {
        1.
    } else {
        (travel.elapsed / 0.65).min(1.)
    };
    camera.translation = from.lerp(to, t * t * (3. - 2. * t));
    if t >= 1. {
        glide.0 = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_stick_respects_custom_inner_outer_and_response_curve() {
        let mut controller = ControllerSettings {
            right_deadzone_inner: 40,
            right_deadzone_outer: 80,
            response_curve: crate::player_settings::StickResponseCurve::Linear,
            ..default()
        };
        assert_eq!(pointer_stick(Vec2::splat(0.35), &controller), Vec2::ZERO);
        let tilted = pointer_stick(Vec2::new(0.6, 0.8), &controller);
        assert!(tilted.distance(Vec2::new(0.5, -1.0)) < 0.00001);
        controller.right_deadzone_inner = 5;
        controller.response_curve = crate::player_settings::StickResponseCurve::Standard;
        let fine = pointer_stick(Vec2::new(0.20, 0.), &controller);
        assert!((fine.x - 0.04).abs() < 0.00001);
    }

    #[test]
    fn filter_confirm_beats_crosshair_and_held_stick_cannot_recapture_focus() {
        use bevy::input::gamepad::GamepadAxis;
        let mut world = World::new();
        world.init_resource::<Atlas>();
        world.insert_resource(MenuState {
            screen: Screen::Map,
            ..default()
        });
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadAxis::RightStickX, 1.);
        let id = world.spawn(pad).id();
        let frame =
            |world: &mut World| handle(world, &mut InputOutcome::default(), true, false, None);
        frame(&mut world);
        assert!(world.resource::<Atlas>().cursor_uv.unwrap().x > 0.5);

        // A single frame can contain an arrow and a confirm together.
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::ArrowRight);
        keys.press(KeyCode::Enter);
        world.resource_mut::<MenuState>().input_with_shortcuts(
            &keys,
            false,
            false,
            true,
            None,
            false,
            &[],
            true,
            false,
            LoadAvailability::Ready,
            MenuShortcuts {
                map_cursor: true,
                ..default()
            },
        );
        frame(&mut world);
        assert_eq!(world.resource::<MenuState>().selected, 1);
        assert!(!world.resource::<Atlas>().filters[Filter::Gardens as usize]);
        frame(&mut world);
        assert!(world.resource::<Atlas>().cursor_uv.is_none());

        // WASD remains usable even with a controller physically held to the right.
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::KeyW);
        world.insert_resource(keys);
        frame(&mut world);
        let uv = world.resource::<Atlas>().cursor_uv.unwrap();
        assert_eq!(uv.x, 0.5);
        assert!(uv.y < 0.5);
        world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        world.resource_mut::<Atlas>().focus_row();
        world
            .get_mut::<Gamepad>(id)
            .unwrap()
            .analog_mut()
            .set(GamepadAxis::RightStickX, 0.1);
        frame(&mut world);
        assert!(world.resource::<Atlas>().cursor_uv.is_none());
        world
            .get_mut::<Gamepad>(id)
            .unwrap()
            .analog_mut()
            .set(GamepadAxis::RightStickX, 1.);
        frame(&mut world);
        assert!(world.resource::<Atlas>().cursor_uv.unwrap().x > 0.5);
    }

    #[test]
    fn clicking_filter_changes_the_active_row_even_with_a_crosshair() {
        let mut world = World::new();
        world.insert_resource(Atlas {
            cursor_uv: Some(Vec2::splat(0.25)),
            ..default()
        });
        world.insert_resource(MenuState {
            screen: Screen::Map,
            map_action: Some(Action::MapFilter(Filter::Places)),
            ..default()
        });
        handle(&mut world, &mut InputOutcome::default(), true, true, None);
        assert_eq!(
            MAP[world.resource::<MenuState>().selected].0,
            Action::MapFilter(Filter::Places)
        );
        let atlas = world.resource::<Atlas>();
        assert!(atlas.cursor_uv.is_none());
        assert!(!atlas.filters[Filter::Places as usize]);
    }

    #[test]
    fn island_chart_uses_the_water_snapshot_in_row_major_order() {
        use island::water_surface::SIZE;
        let mut elevations = vec![f32::NEG_INFINITY; (SIZE * SIZE) as usize];
        let idx = (35 * SIZE + 17) as usize;
        elevations[idx] = 1000.;
        let image = chart_image(&elevations);
        assert_eq!(image.size(), UVec2::splat(SIZE));
        let bytes = image.data.unwrap();
        assert_eq!(&bytes[idx * 4..idx * 4 + 4], &[60, 125, 135, 255]);
        assert_ne!(&bytes[idx * 4 + 4..idx * 4 + 8], &[60, 125, 135, 255]);
    }

    #[test]
    fn baked_map_northwest_and_nursery_keep_their_world_coordinates() {
        let terrain = alife_world::island_v2_terrain();
        assert_eq!(project(terrain.surface(), Vec2::splat(-450.)), Vec2::ZERO);
        assert_eq!(project(terrain.surface(), Vec2::splat(450.)), Vec2::ONE);
        let nursery = Vec2::new(95., 185.);
        let uv = project(terrain.surface(), nursery);
        assert!(unproject(terrain.surface(), uv).distance(nursery) < 0.001);
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn atlas_pins_use_the_fourteen_world_zones_and_real_garden_beds() {
        let mut live = alife_world::HeadlessWorld::new(26);
        live.enable_island_v2_for_new_game().unwrap();
        let bed = VoxelTileCoord::new(95, 190);
        live.tend_orchard(bed).unwrap();
        let places = markers(&live, [false, false, false, true]);
        assert_eq!(places.len(), 14);
        assert!(places
            .iter()
            .all(|pin| (1..=2).contains(&pin.label.split_whitespace().count())));
        let beds = markers(&live, [false, true, false, false]);
        assert_eq!(beds.len(), live.ecology().orchard_beds.len());
        assert!(beds.iter().any(|marker| marker.pin == Pin::Garden(bed)));
        for planted in &live.ecology().orchard_beds {
            assert!(beds
                .iter()
                .any(|marker| marker.pin == Pin::Garden(planted.tile)));
        }
        let shelters = markers(&live, [false, false, true, false]);
        assert!(
            shelters
                .iter()
                .any(|marker| matches!(marker.pin, Pin::Shelter(_))),
            "island sanctuary should expose placed nests/lanterns/incubator on the Shelters filter"
        );
    }
}
