//! The atlas projects live world geography and navigates the existing camera.
use super::*;
use crate::player_settings::ControllerSettings;
use bevy::picking::{hover::HoverMap, pointer::PointerId};
#[cfg(feature = "gpu-runtime")]
use bevy::tasks::{block_on, poll_once, AsyncComputeTaskPool, Task};
use bevy::ui::UiGlobalTransform;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::production_voxel_renderer) enum Filter {
    Creatures,
    Gardens,
    Shelters,
    Places,
}

#[cfg_attr(
    not(any(feature = "gpu-runtime", test)),
    expect(dead_code, reason = "Only the live world populates map pins.")
)]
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
    refresh: Option<(Option<alife_world::TerrainBinding>, alife_core::Tick, [bool; 4])>,
    pins: Vec<Marker>,
    area: Option<MapArea>,
    portrait: Handle<Image>,
    #[cfg(feature = "gpu-runtime")]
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
            area: None,
            portrait: Handle::default(),
            #[cfg(feature = "gpu-runtime")]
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
struct ChartSurface;
#[derive(Component)]
struct Crosshair;
#[derive(Component)]
struct MarkerNode {
    urgent: bool,
}
#[derive(Component)]
struct PinReadout;
#[derive(Component)]
struct CaptionSlot;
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
        Self(Some(Travel { destination, from_to: None, elapsed: 0.0 }))
    }
}
struct Travel {
    destination: Vec3,
    from_to: Option<(Vec3, Vec3)>,
    elapsed: f32,
}

const BAR_HEIGHT: f32 = 36.0;
const BAR_ROW_GAP: f32 = 4.0;
const LABEL_SIZE: f32 = 13.0;
// A 27 px portrait centered on the chart edge must clear the controls and caption.
pub(super) const GAP: f32 = 14.0;

/// Fit the square independently of the space needed by the controls. Return the panel width.
pub(super) fn fit(world: &mut World, safe: Vec2, text_scale: f32) -> f32 {
    let frame = 2.0 * (14.0 + 2.0); // panel_node padding and border
    let available = (safe - Vec2::splat(frame + 12.0)).max(Vec2::ONE);
    let bar_width = available.x.min(600.0);
    // Allow a second row below the combined width of five labels, lamps, borders and gaps.
    let bar_height = if bar_width < 350.0 * text_scale { 2.0 * BAR_HEIGHT + BAR_ROW_GAP } else { BAR_HEIGHT };
    // Budget both 32-character names at full em width, plus the monospaced
    // pointer/focus prefixes, separator and two urgency suffixes. Keep it stable on hover.
    let font = LABEL_SIZE * text_scale;
    let ems = 2.0 * alife_world::MAX_AGENT_NAME_CHARS as f32 + 26.0;
    let lines = (ems * font / bar_width).ceil().clamp(2.0, 5.0);
    let caption = lines * (font * 1.2).ceil() + 4.0;
    let side = (available.y - bar_height - 2.0 * GAP - caption).clamp(1.0, 870.0 - frame).min(available.x);
    for mut node in world.query_filtered::<&mut Node, With<Chart>>().iter_mut(world) {
        if node.width != Val::Px(side) || node.height != Val::Px(side) {
            node.width = Val::Px(side);
            node.height = Val::Px(side);
        }
    }
    for mut node in world.query_filtered::<&mut Node, With<CaptionSlot>>().iter_mut(world) {
        if node.height != Val::Px(caption) {
            node.height = Val::Px(caption);
        }
    }
    let area = MapArea { side: (side - 3.0).max(1.0), width: bar_width.max(side), font };
    if let Some(mut atlas) = world.get_resource_mut::<Atlas>() {
        if atlas.area != Some(area) {
            atlas.area = Some(area);
            arrange_places(world);
        }
    }
    area.width + frame
}

pub(super) fn mount(panel: &mut ChildSpawner) {
    panel
        .spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            flex_wrap: FlexWrap::Wrap,
            row_gap: Val::Px(BAR_ROW_GAP),
            column_gap: Val::Px(5.0),
            ..default()
        })
        .with_children(|bar| {
            for (index, &(action, label)) in MAP.iter().enumerate() {
                // Size to the unwrapped label and lamp before distributing spare width.
                let layout = Node { width: Val::Auto, flex_grow: 1.0, ..paper::button(0.0, BAR_HEIGHT) };
                bar.spawn((
                    MenuButton { screen: Screen::Map, action, index },
                    UiPointer::None,
                    FocusPolicy::Block,
                    accessible(Role::Button, label),
                    layout,
                    BackgroundColor(paper::WELL),
                    BorderColor::all(paper::STONE),
                ))
                .with_children(|b| {
                    if let Action::MapFilter(f) = action {
                        b.spawn((
                            FilterLamp(f),
                            BackgroundColor(paper::SAGE),
                            Node {
                                width: Val::Px(6.0),
                                height: Val::Px(6.0),
                                border_radius: BorderRadius::all(Val::Percent(50.0)),
                                margin: UiRect::right(Val::Px(4.0)),
                                ..default()
                            },
                            paper::decoration(),
                        ));
                    }
                    b.spawn((paper::text(label, LABEL_SIZE), TextLayout::no_wrap()));
                });
            }
        });
    panel
        .spawn((
            Chart,
            Node {
                align_self: AlignSelf::Center,
                aspect_ratio: Some(1.0),
                flex_shrink: 0.0,
                ..paper::border(1.5, 8.0)
            },
            BorderColor::all(paper::WALNUT),
            BackgroundColor(paper::WELL),
            FocusPolicy::Block,
            paper::label(Role::Group, "Island terrain"),
        ))
        .with_children(|chart| {
            // Bevy derives ImageNode labels from direct text children whenever the
            // texture changes. Keep the named group and its controls independent.
            chart.spawn((
                ChartSurface,
                ImageNode::default(),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.),
                    top: Val::Px(0.),
                    width: Val::Percent(100.),
                    height: Val::Percent(100.),
                    border_radius: BorderRadius::all(Val::Px(6.5)),
                    ..default()
                },
                paper::decoration(),
            ));
            chart
                .spawn((
                    RiverLabel,
                    Visibility::Hidden,
                    Node {
                        position_type: PositionType::Absolute,
                        left: Val::Percent(42.5),
                        top: Val::Percent(62.5),
                        padding: UiRect::axes(Val::Px(5.0), Val::Px(2.0)),
                        border_radius: BorderRadius::all(Val::Px(4.0)),
                        ..default()
                    },
                    BackgroundColor(paper::PAPER),
                    paper::label(Role::Label, "Silver-Run River"),
                    bevy::picking::Pickable::IGNORE,
                ))
                .with_children(|l| {
                    l.spawn((paper::text("Silver Run", 13.0), TextLayout::no_wrap()));
                });
            chart.spawn((
                Crosshair,
                Visibility::Hidden,
                ZIndex(3),
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Percent(50.0),
                    top: Val::Percent(50.0),
                    width: Val::Px(14.0),
                    height: Val::Px(14.0),
                    margin: UiRect { left: Val::Px(-7.0), top: Val::Px(-7.0), ..default() },
                    border: UiRect::all(Val::Px(2.0)),
                    border_radius: BorderRadius::all(Val::Percent(50.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.35)),
                BorderColor::all(paper::CORAL),
                paper::decoration(),
            ));
        });
    panel
        .spawn((
            CaptionSlot,
            Node {
                width: Val::Percent(100.0),
                flex_shrink: 0.0,
                overflow: Overflow::clip(),
                align_items: AlignItems::Center,
                justify_content: JustifyContent::Center,
                ..default()
            },
            paper::decoration(),
        ))
        .with_children(|line| {
            line.spawn((
                PinReadout,
                paper::text("", LABEL_SIZE),
                Node { width: Val::Percent(100.0), min_width: Val::Px(0.0), ..default() },
                TextLayout::new(Justify::Center, bevy::text::LineBreak::WordOrCharacter),
            ));
        });
}

#[cfg(any(feature = "gpu-runtime", test))]
fn project(surface: &alife_world::TerrainSurface, pt: Vec2) -> Vec2 {
    let size = Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32) * surface.spacing;
    (pt - Vec2::new(surface.origin_x, surface.origin_z)) / size
}
#[cfg(any(feature = "gpu-runtime", test))]
fn unproject(surface: &alife_world::TerrainSurface, uv: Vec2) -> Vec2 {
    Vec2::new(surface.origin_x, surface.origin_z)
        + uv * Vec2::new((surface.width - 1) as f32, (surface.depth - 1) as f32) * surface.spacing
}

#[cfg(feature = "gpu-runtime")]
fn prepare_island_chart(world: &mut World) {
    let Some(atlas) = world.get_resource::<Atlas>() else { return };
    if atlas.island_chart.is_some() {
        return;
    }
    if atlas.chart_task.is_none() {
        let Some(water) = world.get_resource::<island::water_surface::BakedWater>() else { return };
        let elevations = water.map_elevations().to_vec();
        world.resource_mut::<Atlas>().chart_task =
            Some(AsyncComputeTaskPool::get().spawn(async move { chart_image(&elevations) }));
        return;
    }
    if let Some(img) = world.resource_mut::<Atlas>().chart_task.as_mut().and_then(|t| block_on(poll_once(t))) {
        let handle = world.resource_mut::<Assets<Image>>().add(img);
        let mut atlas = world.resource_mut::<Atlas>();
        atlas.chart_task = None;
        atlas.island_chart = Some(handle);
    }
}

#[cfg(feature = "gpu-runtime")]
fn chart_image(inland: &[f32]) -> Image {
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    use image::{imageops::FilterType, GenericImageView};
    use island::water_surface::SIZE;
    let terrain = alife_world::island_v2_terrain();
    let pigment = image::load_from_memory(include_bytes!("../../../assets/landscape/island-v2/geology/pigment.png"))
        .expect("approved island pigment")
        .resize_exact(SIZE, SIZE, FilterType::Triangle);
    let relief = image::load_from_memory(include_bytes!("../../../assets/landscape/island-v2/geology/relief.png"))
        .expect("approved island relief")
        .resize_exact(SIZE, SIZE, FilterType::Triangle);
    let surface = terrain.surface();
    let sea = terrain.water_level().unwrap_or(0.0);
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for row in 0..SIZE {
        for col in 0..SIZE {
            let at = unproject(surface, (Vec2::new(col as f32, row as f32) + Vec2::splat(0.5)) / SIZE as f32);
            let h = surface.bed_height(at.x, at.y).unwrap_or(0.0);
            let [r, g, b, _] = pigment.get_pixel(col, row).0;
            let [nx, nz, _, _] = relief.get_pixel(col, row).0;
            let shade = ((nx as f32 - nz as f32) * 0.011).clamp(-0.30, 0.30);
            let wh = inland[(row * SIZE + col) as usize];
            let color = if wh > h && wh > sea {
                let d = (wh - h).clamp(0.0, 4.0) / 4.0;
                [87.0 - d * 27.0, 155.0 - d * 30.0, 157.0 - d * 22.0]
            } else if h < sea {
                let e = (-h / 28.0).clamp(0.0, 1.0);
                [107.0 + e * 83.0, 157.0 + e * 43.0, 151.0 + e * 43.0]
            } else {
                let contour = if (h / 9.0).fract() < 0.024 { 0.84 } else { 1.0 };
                [r as f32, g as f32, b as f32].map(|t| t * (1.05 + shade) * contour + 14.0)
            };
            rgba.extend(color.map(|t| t.clamp(0.0, 255.0) as u8));
            rgba.push(255);
        }
    }
    Image::new(
        Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

#[cfg(any(feature = "gpu-runtime", test))]
fn markers(world: &alife_world::HeadlessWorld, filters: [bool; 4]) -> Vec<Marker> {
    use alife_world::island_dressing::IslandCareKind;
    let Some(terrain) = world.terrain() else { return Vec::new() };
    let surface = terrain.surface();
    let tick = world.tick().raw();
    let mut out = Vec::new();
    if filters[Filter::Places as usize] {
        for z in &world.ecology().zones {
            if let Some(c) = &z.microclimate {
                out.push(Marker {
                    pin: Pin::Place(z.id),
                    label: c.map_label.clone(),
                    accessible: z.label.clone(),
                    uv: project(surface, Vec2::new(z.center.x, z.center.z)),
                    urgent: false,
                    ripe: false,
                });
            }
        }
    }
    if filters[Filter::Gardens as usize] {
        for bed in &world.ecology().orchard_beds {
            let ripe = bed.stage(world.tick()) == alife_world::orchard::OrchardStage::Ripe;
            out.push(Marker {
                pin: Pin::Garden(bed.tile),
                label: String::new(),
                accessible: if ripe { "Ripe garden bed" } else { "Garden bed" }.into(),
                uv: project(surface, Vec2::new(bed.tile.x as f32 + 0.5, bed.tile.z as f32 + 0.5)),
                urgent: false,
                ripe,
            });
        }
    }
    if filters[Filter::Shelters as usize] {
        if let Some(d) = world.island_dressing_state() {
            for (&raw_id, care) in &d.care {
                let id = WorldEntityId(raw_id);
                let Some(obj) = world.entity(id).filter(|o| !o.consumed) else { continue };
                let (pin, acc) = match care.kind {
                    IslandCareKind::Nest => (Pin::Shelter(id), "Woven nest bed"),
                    IslandCareKind::Lantern => (Pin::Shelter(id), "Camp lantern"),
                    IslandCareKind::Incubator => (Pin::Shelter(id), "Kiln • Load a clay ball to fire it"),
                    IslandCareKind::Memorial => (Pin::Memorial(id), "Memorial blossom stone"),
                    _ => continue,
                };
                out.push(Marker {
                    pin,
                    label: String::new(),
                    accessible: acc.into(),
                    uv: project(surface, Vec2::new(obj.position.x, obj.position.z)),
                    urgent: false,
                    ripe: matches!(care.kind, IslandCareKind::Lantern | IslandCareKind::Incubator),
                });
            }
        }
    }
    if filters[Filter::Creatures as usize] {
        if let Some(d) = world.island_dressing_state() {
            for (&raw_id, egg) in &d.eggs {
                let id = WorldEntityId(raw_id);
                let Some(obj) = world.entity(id).filter(|o| !o.consumed) else { continue };
                let hatching = egg.hatch_at.raw().saturating_sub(tick) < 180;
                out.push(Marker {
                    pin: Pin::Egg(id),
                    label: String::new(),
                    accessible: if hatching { "Clay ball, awakening" } else { "Clay ball" }.into(),
                    uv: project(surface, Vec2::new(obj.position.x, obj.position.z)),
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
            let accessible = if urgent { format!("{}, urgent", row.object.label) } else { row.object.label };
            out.push(Marker {
                pin: Pin::Creature(row.world_entity_id),
                accessible,
                label: String::new(),
                uv: project(surface, Vec2::new(row.object.position.x, row.object.position.z)),
                urgent,
                ripe: false,
            });
        }
    }
    out.retain(|m| m.uv.cmpge(Vec2::ZERO).all() && m.uv.cmple(Vec2::ONE).all());
    out
}

// Logical pixels, relative to the centre of the chart. Its side can be much
// smaller than the panel, leaving room for names on either side of the map.
#[derive(Clone, Copy, PartialEq)]
struct MapArea {
    side: f32,
    width: f32,
    font: f32,
}

fn pin_size(pin: Pin) -> f32 {
    match pin {
        Pin::Creature(_) => 27.0,
        Pin::Egg(_) => 18.0,
        _ => 16.0,
    }
}

impl MapArea {
    fn project(self, uv: Vec2) -> Vec2 {
        (uv - Vec2::splat(0.5)) * self.side
    }

    fn arrange(self, pins: &[Marker]) -> (Vec<Rect>, bool) {
        let area =
            Rect::from_center_size(Vec2::ZERO, (Vec2::new(self.width, self.side) - Vec2::splat(4.0)).max(Vec2::ZERO));
        let places = || pins.iter().enumerate().filter(|(_, m)| matches!(m.pin, Pin::Place(_)));
        let mut boxes: Vec<_> = pins
            .iter()
            .map(|m| {
                let size = if matches!(m.pin, Pin::Place(_)) { 6.0 } else { pin_size(m.pin) };
                Rect::from_center_size(self.project(m.uv), Vec2::splat(size))
            })
            .collect();
        let clear = |rect: Rect, taken: &[Rect]| {
            let padded = Rect::from_center_size(rect.center(), rect.size() + Vec2::splat(6.0));
            area.contains(rect.min) && area.contains(rect.max) && taken.iter().all(|r| padded.intersect(*r).is_empty())
        };

        // Reserve an actual clickable target for every place before expanding
        // any labels. A resident can be exactly on the nursery's coordinates.
        for (i, m) in places() {
            let anchor = std::mem::replace(&mut boxes[i], Rect::EMPTY);
            let at = anchor.center();
            let target = move |p| Rect::from_center_size(p, Vec2::splat(pin_size(m.pin)));
            let mut rect = target(at);
            if !clear(rect, &boxes) {
                // Only displaced targets need a search. Stable row order breaks ties.
                let cells = (area.size() / 8.0).as_ivec2();
                let distance = |r: &Rect| r.center().distance_squared(at);
                rect = (0..cells.y)
                    .flat_map(|y| {
                        (0..cells.x)
                            .map(move |x| target(area.min + Vec2::new(x as f32, y as f32) * 8.0 + Vec2::splat(8.0)))
                    })
                    .filter(|r| clear(*r, &boxes))
                    .min_by(|a, b| distance(a).total_cmp(&distance(b)))
                    .unwrap_or(rect);
                boxes.push(anchor);
            }
            boxes[i] = rect;
        }

        for (i, m) in places() {
            let at = self.project(m.uv);
            // Default mono font advances by about 0.60 em. Include the border,
            // both six-pixel insets and a rounding allowance.
            let w = (m.label.chars().count() as f32 * self.font * 0.61).ceil() + 16.0;
            let size = Vec2::new(w, 22.0);
            let outward = if at.x < 0.0 { -1.0 } else { 1.0 };
            let compact = boxes[i];
            boxes[i] = Rect::from_center_size(at, Vec2::splat(6.0));
            let label = [8.0, 20.0, 32.0]
                .into_iter()
                .flat_map(|gap| {
                    let x = outward * (w * 0.5 + gap);
                    let y = 11.0 + gap;
                    [(x, 0.), (-x, 0.), (0., -y), (0., y), (x, -11.), (x, 11.), (-x, -11.), (-x, 11.)]
                        .map(|(dx, dy)| Rect::from_center_size(at + Vec2::new(dx, dy), size))
                })
                .find(|r| clear(*r, &boxes));
            if let Some(label) = label {
                boxes.push(boxes[i]); // keep the anchor clear of later labels
                boxes[i] = label;
            } else {
                boxes[i] = compact;
            }
        }
        // Silver Run is also named in the lake button's full readout.
        let start = self.project(Vec2::new(0.425, 0.625));
        let river = Rect::from_corners(start, start + Vec2::new(self.font * 6.1 + 12.0, self.font * 1.2 + 6.0));
        let show_river = clear(river, &boxes);
        boxes.truncate(pins.len());
        (boxes, show_river)
    }
}

fn arrange_places(world: &mut World) {
    let atlas = world.resource::<Atlas>();
    let Some(area) = atlas.area else { return };
    let (boxes, river) = area.arrange(&atlas.pins);
    for mut node in world.query_filtered::<&mut Node, With<RiverLabel>>().iter_mut(world) {
        set_display_if_changed(&mut node, if river { Display::Flex } else { Display::None });
    }
    let places: Vec<_> = world
        .query_filtered::<(Entity, &MenuButton), With<MarkerNode>>()
        .iter(world)
        .filter(|(_, b)| matches!(b.action, Action::MapPin(Pin::Place(_))))
        .map(|(e, b)| (e, b.index - MAP.len()))
        .collect();
    for (entity, i) in places {
        let rect = boxes[i];
        let compact = rect.height().round() < 22.0;
        let offset = rect.min + Vec2::splat(area.side * 0.5);
        let mut node = world.get_mut::<Node>(entity).unwrap();
        node.left = Val::Px(offset.x);
        node.top = Val::Px(offset.y);
        node.width = Val::Px(rect.width());
        node.height = Val::Px(rect.height().round());
        node.border_radius = BorderRadius::all(Val::Px(if compact { 8.0 } else { 5.0 }));
        let parts = world.get::<Children>(entity).unwrap();
        let (text, dot) = (parts[0], parts[1]);
        set_display_if_changed(
            &mut world.get_mut::<Node>(text).unwrap(),
            if compact { Display::None } else { Display::Flex },
        );
        let anchor = if compact { rect.center() } else { area.project(world.resource::<Atlas>().pins[i].uv) };
        let offset = anchor - rect.min - Vec2::splat(4.0); // one-pixel border + dot radius
        let mut node = world.get_mut::<Node>(dot).unwrap();
        node.left = Val::Px(offset.x);
        node.top = Val::Px(offset.y);
    }
}

fn mount_marker(world: &mut World, chart: Entity, m: &Marker, index: usize, portrait: &Handle<Image>) {
    let (place, creature, egg, memorial) = (
        matches!(m.pin, Pin::Place(_)),
        matches!(m.pin, Pin::Creature(_)),
        matches!(m.pin, Pin::Egg(_)),
        matches!(m.pin, Pin::Memorial(_)),
    );
    let fill = if place {
        paper::PAPER
    } else if egg {
        Color::srgb_u8(248, 224, 166)
    } else if memorial {
        Color::srgb_u8(216, 206, 224)
    } else if m.ripe {
        paper::AMBER
    } else {
        paper::SAGE
    };
    let (x, y) = (m.uv.x * 100.0, m.uv.y * 100.0);
    let dim = pin_size(m.pin);
    let mut layout = if place {
        Node { align_items: AlignItems::Center, justify_content: JustifyContent::Center, ..paper::border(1.0, 5.0) }
    } else {
        let mut n = paper::button(dim, dim);
        if creature || egg {
            n.border_radius = BorderRadius::all(Val::Percent(50.0));
        }
        n
    };
    layout.position_type = PositionType::Absolute;
    layout.left = Val::Percent(x);
    layout.top = Val::Percent(y);
    if !place {
        layout.margin.top = Val::Px(-dim / 2.0);
        layout.margin.left = Val::Px(-dim / 2.0);
    }
    world
        .spawn((
            MarkerNode { urgent: m.urgent },
            MenuButton { screen: Screen::Map, action: Action::MapPin(m.pin), index },
            UiPointer::None,
            ChildOf(chart),
            ZIndex(if place { 1 } else { 2 }),
            accessible(Role::Button, &m.accessible),
            FocusPolicy::Block,
            BackgroundColor(fill),
            BorderColor::all(if m.urgent { paper::CORAL } else { paper::WALNUT }),
            layout,
        ))
        .with_children(|pin| {
            if creature {
                pin.spawn((
                    ImageNode::new(portrait.clone()),
                    Node {
                        width: Val::Px(20.0),
                        height: Val::Px(20.0),
                        border_radius: BorderRadius::all(Val::Percent(50.0)),
                        ..default()
                    },
                    paper::decoration(),
                ));
            } else if place {
                pin.spawn((paper::text(&m.label, LABEL_SIZE), TextLayout::no_wrap()));
                pin.spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        width: Val::Px(6.0),
                        height: Val::Px(6.0),
                        border_radius: BorderRadius::all(Val::Percent(50.0)),
                        ..default()
                    },
                    BackgroundColor(paper::INK),
                    paper::decoration(),
                ));
            }
        });
}

fn refresh_pin_rows(state: &mut MenuState, pins: &[Marker]) {
    // The row number can be reused by a different creature on the very next snapshot.
    if let Some(index) = state.selected.checked_sub(MAP.len()) {
        state.selected = state
            .map_pins
            .get(index)
            .and_then(|pin| pins.iter().position(|m| m.pin == *pin))
            .map_or(0, |i| MAP.len() + i);
    }
    state.map_pins = pins.iter().map(|m| m.pin).collect();
}

type PinRow<'a> =
    (Entity, &'a MenuButton, &'a UiPointer, &'a AccessibilityNode, &'a Node, &'a Visibility, &'a InheritedVisibility);

fn visible_pin(state: &MenuState, row: PinRow<'_>) -> Option<Pin> {
    let (_, button, _, acc, node, visibility, inherited) = row;
    let Action::MapPin(pin) = button.action else { return None };
    let index = button.index.checked_sub(MAP.len())?;
    (button.screen == Screen::Map
        && state.map_pins.get(index) == Some(&pin)
        && inherited.get()
        && *visibility != Visibility::Hidden
        && node.display != Display::None
        && !acc.is_hidden()
        && !acc.is_disabled())
    .then_some(pin)
}

fn sync_pin_readout(world: &mut World) {
    let mut buttons = world.query_filtered::<PinRow, With<MarkerNode>>();
    let state = world.resource::<MenuState>();
    let mut pointer = None;
    let mut focus = None;
    if state.screen == Screen::Map && !state.release_gate && !state.busy() && !state.conversation_capture {
        // Picking already resolves clipping and stacking. UiPointer alone can include a second pointer.
        let hits = world.get_resource::<HoverMap>().and_then(|map| map.get(&PointerId::Mouse));
        let on_row = world.resource::<Atlas>().cursor_uv.is_none();
        for row in buttons.iter(world) {
            let Some(pin) = visible_pin(state, row) else { continue };
            let (entity, button, interaction, acc, ..) = row;
            let Some(name) = acc.label() else { continue };
            if *interaction != UiPointer::None && hits.is_some_and(|h| h.contains_key(&entity)) {
                pointer = Some((pin, name));
            }
            if on_row && button.index == state.selected {
                focus = Some((pin, name));
            }
        }
    }
    let caption = match (pointer, focus) {
        (Some((a, hovered)), Some((b, selected))) if a != b => format!("Pointer · {hovered}     Focus · {selected}"),
        (Some((_, name)), _) => name.to_owned(),
        (None, Some((_, name))) => format!("Focus · {name}"),
        (None, None) => String::new(),
    };
    for mut text in world.query_filtered::<&mut Text, With<PinReadout>>().iter_mut(world) {
        crate::production_voxel_renderer::ui_kit::set_text_if_changed(&mut text, &caption);
    }
}

pub(super) fn sync(world: &mut World) {
    #[cfg(feature = "gpu-runtime")]
    prepare_island_chart(world);
    if world.resource::<MenuState>().screen != Screen::Map {
        if let Some(mut a) = world.get_resource_mut::<Atlas>() {
            a.refresh = None;
            a.cursor_uv = None;
            a.wait_for_stick_release = false;
        }
        return;
    }
    let Some(chart) = world.query_filtered::<Entity, With<Chart>>().iter(world).next() else { return };
    let cursor_uv = world.resource::<Atlas>().cursor_uv;
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<Crosshair>>().iter_mut(world) {
        if let Some(uv) = cursor_uv {
            node.left = Val::Percent(uv.x * 100.0);
            node.top = Val::Percent(uv.y * 100.0);
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    let filters = world.resource::<Atlas>().filters;
    #[cfg(feature = "gpu-runtime")]
    let (binding, refresh, image, markers) = if let Some(rt) = world.get_non_send::<ProductionGpuBrainRuntimeResource>()
    {
        let live = rt.runtime.world();
        let b = live.terrain_binding();
        let r = Some((b, live.tick(), filters));
        let img = (world.resource::<Atlas>().binding != b)
            .then(|| live.terrain().filter(|t| !island::is_v2(t)).map(|t| garden_survey::overview(t.surface())))
            .flatten();
        let pins = (r != world.resource::<Atlas>().refresh).then(|| markers(live, filters));
        (b, r, img, pins)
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
            image.map(|i| world.resource_mut::<Assets<Image>>().add(i))
        };
        world.resource_mut::<Atlas>().binding = handle.as_ref().and(binding);
        world.query_filtered::<&mut ImageNode, With<ChartSurface>>().single_mut(world).unwrap().image =
            handle.unwrap_or_default();
    }
    if let Some(pins) = markers.filter(|m| world.resource::<Atlas>().pins != *m) {
        for e in world.query_filtered::<Entity, With<MarkerNode>>().iter(world).collect::<Vec<_>>() {
            world.despawn(e);
        }
        if world.resource::<Atlas>().portrait == Handle::default() {
            let cameo = care_dock::decode_png(world, include_bytes!("../../../../../assets/ui/kinship/cameo.png"));
            world.resource_mut::<Atlas>().portrait = cameo;
        }
        let portrait = world.resource::<Atlas>().portrait.clone();
        for (i, m) in pins.iter().enumerate() {
            mount_marker(world, chart, m, MAP.len() + i, &portrait);
        }
        refresh_pin_rows(&mut world.resource_mut::<MenuState>(), &pins);
        world.resource_mut::<Atlas>().pins = pins;
        arrange_places(world);
        // The layout pass may already have focused the old, now despawned button.
        sync_menu_focus(world);
    }
    let show_river = binding == Some(alife_world::island_v2_terrain().binding()) && filters[Filter::Places as usize];
    for (mut vis, mut lbl) in
        world.query_filtered::<(&mut Visibility, &mut AccessibilityNode), With<RiverLabel>>().iter_mut(world)
    {
        vis.set_if_neq(if show_river { Visibility::Inherited } else { Visibility::Hidden });
        if lbl.is_hidden() == show_river {
            if show_river {
                lbl.clear_hidden();
            } else {
                lbl.set_hidden();
            }
        }
    }
    for (lamp, mut bg) in world.query::<(&FilterLamp, &mut BackgroundColor)>().iter_mut(world) {
        bg.set_if_neq(BackgroundColor(if filters[lamp.0 as usize] { paper::SAGE } else { paper::STONE }));
    }
    for (btn, mut acc) in world.query::<(&MenuButton, &mut AccessibilityNode)>().iter_mut(world) {
        if let Action::MapFilter(f) = btn.action {
            acc.set_toggled(if filters[f as usize] { accesskit::Toggled::True } else { accesskit::Toggled::False });
        }
        if matches!(btn.action, Action::MapPin(_)) && acc.is_hidden() {
            acc.clear_hidden();
        }
    }
    sync_pin_readout(world);
    let selected = world.resource::<MenuState>().selected;
    for (btn, int, mut bg, mut border) in
        world.query::<(&MenuButton, &UiPointer, &mut BackgroundColor, &mut BorderColor)>().iter_mut(world)
    {
        if btn.screen != Screen::Map || btn.index >= MAP.len() {
            continue;
        }
        let base = match btn.action {
            Action::MapFilter(f) if filters[f as usize] => Color::srgb_u8(225, 232, 212),
            Action::MapFilter(_) => Color::srgb_u8(230, 222, 209),
            _ => paper::WELL,
        };
        bg.set_if_neq(BackgroundColor(base));
        border.set_if_neq(BorderColor::all(if cursor_uv.is_none() && btn.index == selected {
            paper::WALNUT
        } else if *int == UiPointer::Hovered {
            paper::SAGE
        } else {
            paper::STONE
        }));
    }
    let pulse = (world.resource::<Time>().elapsed_secs() * 2.5).sin() * 0.2 + 0.80;
    for (m, btn, int, mut border) in
        world.query::<(&MarkerNode, &MenuButton, &UiPointer, &mut BorderColor)>().iter_mut(world)
    {
        let ink = if (cursor_uv.is_none() && btn.index == selected) || *int == UiPointer::Hovered {
            paper::AMBER
        } else if m.urgent {
            paper::CORAL.with_alpha(pulse)
        } else {
            paper::WALNUT
        };
        border.set_if_neq(BorderColor::all(ink));
    }
}

fn garden_pin_visible(world: &mut World, tile: VoxelTileCoord, pressed: bool) -> bool {
    let mut buttons = world.query_filtered::<PinRow, With<MarkerNode>>();
    let state = world.resource::<MenuState>();
    let atlas = world.resource::<Atlas>();
    let hits = world.get_resource::<HoverMap>().and_then(|map| map.get(&PointerId::Mouse));
    // A pointer or accessibility click need not be on the keyboard's focused row.
    atlas.filters[Filter::Gardens as usize]
        && buttons.iter(world).any(|row| {
            let (entity, button, interaction, ..) = row;
            visible_pin(state, row) == Some(Pin::Garden(tile))
                && atlas.pins.get(button.index - MAP.len()).is_some_and(|m| m.pin == Pin::Garden(tile))
                && (!pressed || (*interaction == UiPointer::Pressed && hits.is_some_and(|h| h.contains_key(&entity))))
        })
}

#[cfg(feature = "gpu-runtime")]
fn garden_soil(live: &alife_world::HeadlessWorld, tile: VoxelTileCoord) -> Option<StableVoxelObjectRef> {
    // Like Visit Bed, reject an expired bed even when the soil is still plantable.
    (live.orchard_gesture(tile)? != alife_world::orchard::OrchardGesture::Sow).then(|| orchard::selected_soil(tile))
}

fn point_on_chart(world: &mut World, cursor: Vec2) -> Option<Vec2> {
    let (node, tf) = world.query_filtered::<(&ComputedNode, &UiGlobalTransform), With<Chart>>().iter(world).next()?;
    node.contains_point(*tf, cursor).then(|| {
        (tf.affine().inverse().transform_point2(cursor) / node.size() + Vec2::splat(0.5)).clamp(Vec2::ZERO, Vec2::ONE)
    })
}

fn pointer_stick(raw: Vec2, ctrl: &ControllerSettings) -> Vec2 {
    let (inner, outer) = (
        f32::from(ctrl.right_deadzone_inner.min(40)) / 100.0,
        f32::from(ctrl.right_deadzone_outer.clamp(70, 100)) / 100.0,
    );
    Vec2::new(ctrl.response_curve.shape_axis(raw.x, inner, outer), -ctrl.response_curve.shape_axis(raw.y, inner, outer))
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
    if state.screen != Screen::Map || state.release_gate || state.busy() || !focused || state.conversation_capture {
        return;
    }
    if let Some(Action::MapFilter(f)) = action {
        if let Some(i) = MAP.iter().position(|r| r.0 == Action::MapFilter(f)) {
            state.selected = i;
        }
        let mut atlas = world.resource_mut::<Atlas>();
        atlas.focus_row();
        atlas.filters[f as usize] = !atlas.filters[f as usize];
        return;
    }
    let dt = world.get_resource::<Time>().map_or(0.016, Time::delta_secs).min(0.05);
    let mut steer = Vec2::ZERO;
    if let Some(kb) = world.get_resource::<ButtonInput<KeyCode>>() {
        steer.x += f32::from(u8::from(kb.pressed(KeyCode::KeyD))) - f32::from(u8::from(kb.pressed(KeyCode::KeyA)));
        steer.y -= f32::from(u8::from(kb.pressed(KeyCode::KeyW))) - f32::from(u8::from(kb.pressed(KeyCode::KeyS)));
    }
    let mut stick = Vec2::ZERO;
    let mut pads = world.query::<&Gamepad>();
    if pads.iter(world).next().is_some() {
        let fallback;
        let ctrl = if let Some(s) = world.get_resource::<super::settings_runtime::PlayerSettingsState>() {
            &s.draft.controller
        } else {
            fallback = ControllerSettings::default();
            &fallback
        };
        for pad in pads.iter(world) {
            let d = pointer_stick(pad.right_stick(), ctrl);
            if d.length_squared() > stick.length_squared() {
                stick = d;
            }
        }
    }
    let Some(atlas) = world.get_resource::<Atlas>() else { return };
    if atlas.wait_for_stick_release {
        if stick == Vec2::ZERO {
            world.resource_mut::<Atlas>().wait_for_stick_release = false;
        }
    } else if steer == Vec2::ZERO {
        steer = stick;
    }
    if action.is_none() && !pressed && steer != Vec2::ZERO {
        let sel = world.resource::<MenuState>().selected;
        let seed_uv = {
            let a = world.resource::<Atlas>();
            a.cursor_uv.unwrap_or_else(|| {
                sel.checked_sub(MAP.len()).and_then(|i| a.pins.get(i)).map_or(Vec2::splat(0.5), |m| m.uv)
            })
        };
        world.resource_mut::<Atlas>().cursor_uv =
            Some((seed_uv + steer.clamp_length_max(1.0) * dt * 0.55).clamp(Vec2::ZERO, Vec2::ONE));
    }
    let pin = match action {
        // A rejected pin press must not fall through to free travel on the chart.
        Some(Action::MapPin(Pin::Garden(t))) if !garden_pin_visible(world, t, pressed) => return,
        Some(Action::MapPin(p)) => Some(p),
        _ => None,
    };
    let crosshair_uv = if action == Some(Action::MapCursor) {
        world.resource_mut::<Atlas>().cursor_uv.take()
    } else if pin.is_none() && pressed {
        cursor.and_then(|c| point_on_chart(world, c))
    } else {
        None
    };
    if pin.is_none() && crosshair_uv.is_none() {
        return;
    }

    #[cfg(feature = "gpu-runtime")]
    {
        let Some(rt) = world.get_non_send::<ProductionGpuBrainRuntimeResource>() else { return };
        let live = rt.runtime.world();
        let Some(terrain) = live.terrain() else { return };
        let surface = terrain.surface();
        let mut creature = None;
        let mut soil = None;
        let pt = match pin {
            Some(Pin::Creature(id)) => {
                let Some(o) = live.entity(id).filter(|o| !o.consumed && o.kind == WorldObjectKind::Agent) else {
                    return;
                };
                creature = Some(id);
                Vec2::new(o.position.x, o.position.z)
            }
            Some(Pin::Garden(t)) => {
                let Some(bed) = garden_soil(live, t) else { return };
                soil = Some(bed);
                Vec2::new(t.x as f32 + 0.5, t.z as f32 + 0.5)
            }
            Some(Pin::Egg(id) | Pin::Shelter(id) | Pin::Memorial(id)) => {
                let Some(o) = live.entity(id).filter(|o| !o.consumed) else { return };
                Vec2::new(o.position.x, o.position.z)
            }
            Some(Pin::Place(id)) => {
                let Some(z) = live.ecology().zones.iter().find(|z| z.id == id) else { return };
                Vec2::new(z.center.x, z.center.z)
            }
            None => unproject(surface, crosshair_uv.unwrap()),
        };
        let alt = surface.height(pt.x, pt.y).unwrap_or(0.0).max(terrain.water_level().unwrap_or(f32::MIN));
        world.resource_mut::<Fvr03ProductionVoxelSelectionResource>().selected = creature
            .map(|id| StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(id),
                tile: None,
                chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(pt.x.floor() as i32, pt.y.floor() as i32)),
            })
            .or(soil);
        let mut follow = world.resource_mut::<Fvr04ProductionCreatureFollowResource>();
        follow.enabled = creature.is_some();
        follow.target_stable_id = creature;
        world.resource_mut::<Glide>().0 = creature.is_none().then_some(Travel {
            destination: Vec3::new(pt.x, alt, pt.y),
            from_to: None,
            elapsed: 0.0,
        });
        if creature.is_some() {
            for mut proj in world.query_filtered::<&mut Projection, With<Fvr03ProductionVoxelCamera>>().iter_mut(world)
            {
                if let Projection::Orthographic(cam) = &mut *proj {
                    if let ScalingMode::FixedVertical { viewport_height } = cam.scaling_mode {
                        cam.scale = camera_navigation::FIELD_HEIGHT / viewport_height;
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
    let (Some(glide), Some(terrain), Ok(mut cam)) = (glide.as_deref_mut(), terrain, camera.single_mut()) else {
        return;
    };
    let Some(tr) = &mut glide.0 else { return };
    let (from, to) = *tr.from_to.get_or_insert_with(|| {
        let cur = island::focus_on_surface(&cam, terrain.0.surface());
        (cam.translation, cam.translation + tr.destination - cur)
    });
    tr.elapsed += time.delta_secs();
    let t = if ux.is_some_and(|u| u.settings.preferences.reduced_motion) { 1.0 } else { (tr.elapsed / 0.65).min(1.0) };
    cam.translation = from.lerp(to, t * t * (3.0 - 2.0 * t));
    if t >= 1.0 {
        glide.0 = None;
    }
}

#[cfg(test)]
mod pin_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn garden_click_requires_the_visible_pin_on_its_current_row() {
        use bevy::picking::backend::HitData;
        let tile = VoxelTileCoord::new(95, 190);
        let bed = Marker {
            pin: Pin::Garden(tile),
            label: String::new(),
            accessible: "Garden bed".into(),
            uv: Vec2::splat(0.5),
            urgent: false,
            ripe: false,
        };
        let mut world = World::new();
        world.insert_resource(MenuState { screen: Screen::Map, map_pins: vec![bed.pin], ..default() });
        let chart = world.spawn(Chart).id();
        mount_marker(&mut world, chart, &bed, MAP.len(), &Handle::default());
        world.insert_resource(Atlas { pins: vec![bed], ..default() });
        let button = world.query_filtered::<Entity, With<MarkerNode>>().single(&world).unwrap();
        world.get_mut::<AccessibilityNode>(button).unwrap().clear_hidden();
        world.entity_mut(button).insert((InheritedVisibility::VISIBLE, UiPointer::Pressed));
        assert!(!garden_pin_visible(&mut world, tile, true));
        let hit = HitData::new(Entity::PLACEHOLDER, 0.0, None, None);
        world.init_resource::<HoverMap>();
        world.resource_mut::<HoverMap>().insert(PointerId::Mouse, [(button, hit)].into_iter().collect());
        assert!(garden_pin_visible(&mut world, tile, true)); // keyboard focus is still on the filter
        world.entity_mut(button).insert(UiPointer::Hovered);
        assert!(!garden_pin_visible(&mut world, tile, true));
        world.resource_mut::<MenuState>().selected = MAP.len();
        assert!(garden_pin_visible(&mut world, tile, false));
        world.resource_mut::<Atlas>().filters[Filter::Gardens as usize] = false;
        assert!(!garden_pin_visible(&mut world, tile, false));
        world.resource_mut::<Atlas>().filters[Filter::Gardens as usize] = true;
        world.entity_mut(button).insert(Visibility::Hidden);
        assert!(!garden_pin_visible(&mut world, tile, false));
        world.entity_mut(button).insert(Visibility::Inherited);
        world.get_mut::<AccessibilityNode>(button).unwrap().set_disabled();
        assert!(!garden_pin_visible(&mut world, tile, false));
        world.get_mut::<AccessibilityNode>(button).unwrap().clear_disabled();
        world.resource_mut::<MenuState>().map_pins[0] = Pin::Garden(VoxelTileCoord::new(96, 190));
        assert!(!garden_pin_visible(&mut world, tile, false));
    }

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn garden_visit_selects_the_real_bed_without_tending_it() {
        use alife_world::orchard::OrchardGesture;
        let mut live = alife_world::HeadlessWorld::new(18);
        let tile = VoxelTileCoord::new(4, 3);
        assert_eq!(live.orchard_gesture(tile), Some(OrchardGesture::Sow));
        assert_eq!(garden_soil(&live, tile), None);
        live.tend_orchard(tile).unwrap();
        for (ticks, expected) in [(80, OrchardGesture::Water), (360, OrchardGesture::Pick)] {
            for _ in 0..ticks {
                live.try_advance_tick().unwrap();
            }
            let selected = garden_soil(&live, tile);
            assert_eq!(selected, Some(orchard::selected_soil(tile)));
            assert!(matches!(orchard::plan(&live, selected), orchard::Plan::Soil(t, g) if t == tile && g == expected));
        }
    }

    #[test]
    fn map_stick_curve_and_filter_focus_priority_work() {
        let ctrl = ControllerSettings {
            right_deadzone_inner: 40,
            right_deadzone_outer: 80,
            response_curve: crate::player_settings::StickResponseCurve::Linear,
            ..default()
        };
        assert_eq!(pointer_stick(Vec2::splat(0.35), &ctrl), Vec2::ZERO);
        assert!(pointer_stick(Vec2::new(0.6, 0.8), &ctrl).distance(Vec2::new(0.5, -1.0)) < 1e-4);

        let mut world = World::new();
        world.insert_resource(Atlas { cursor_uv: Some(Vec2::splat(0.25)), ..default() });
        world.insert_resource(MenuState {
            screen: Screen::Map,
            map_action: Some(Action::MapFilter(Filter::Places)),
            ..default()
        });
        handle(&mut world, &mut InputOutcome::default(), true, true, None);
        assert!(world.resource::<Atlas>().cursor_uv.is_none());
        assert!(!world.resource::<Atlas>().filters[Filter::Places as usize]);
    }

    #[test]
    fn island_chart_projection_and_world_zone_pins_align() {
        let terrain = alife_world::island_v2_terrain();
        assert_eq!(project(terrain.surface(), Vec2::splat(-450.0)), Vec2::ZERO);
        assert_eq!(project(terrain.surface(), Vec2::splat(450.0)), Vec2::ONE);
        let nursery = Vec2::new(95.0, 185.0);
        assert!(unproject(terrain.surface(), project(terrain.surface(), nursery)).distance(nursery) < 0.001);

        #[cfg(feature = "gpu-runtime")]
        {
            let mut live = alife_world::HeadlessWorld::new(26);
            live.enable_island_v2_for_new_game().unwrap();
            let bed = VoxelTileCoord::new(95, 190);
            live.tend_orchard(bed).unwrap();
            assert_eq!(markers(&live, [false, false, false, true]).len(), 14);
            assert!(markers(&live, [false, true, false, false]).iter().any(|m| m.pin == Pin::Garden(bed)));
            assert!(markers(&live, [false, false, true, false]).iter().any(|m| matches!(m.pin, Pin::Shelter(_))));
        }
    }
}
