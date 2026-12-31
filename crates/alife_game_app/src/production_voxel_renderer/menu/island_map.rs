//! The atlas projects live world geography and navigates the existing camera.
use super::*;
use crate::player_settings::ControllerSettings;
use bevy::picking::{hover::HoverMap, pointer::PointerId};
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
    refresh: Option<(Option<alife_world::TerrainBinding>, alife_core::Tick, [bool; 4])>,
    pins: Vec<Marker>,
    area: Option<MapArea>,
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
            area: None,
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
        (self.cursor_uv, self.wait_for_stick_release) = (None, true);
    }
}

macro_rules! markers { ($($n:ident),+ $(,)?) => { $(#[derive(Component)] struct $n;)+ }; }
markers!(Chart, ChartSurface, Crosshair, PinReadout, CaptionSlot, RiverLabel);
#[derive(Component)]
struct MarkerNode {
    urgent: bool,
}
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
}
struct Travel {
    destination: Vec3,
    from_to: Option<(Vec3, Vec3)>,
    elapsed: f32,
}

const BAR_HEIGHT: f32 = 36.0;
const BAR_ROW_GAP: f32 = 4.0;
const LABEL_SIZE: f32 = 13.0;
pub(super) const GAP: f32 = 14.0;

fn circle_node(size: f32) -> Node {
    Node { width: px(size), height: px(size), border_radius: BorderRadius::all(percent(50)), ..default() }
}

/// Fit the square independently of the space needed by the controls. Return the panel width.
pub(super) fn fit(world: &mut World, safe: Vec2, text_scale: f32) -> f32 {
    let frame = 2.0 * (14.0 + 2.0);
    let available = (safe - Vec2::splat(frame + 12.0)).max(Vec2::ONE);
    let bar_width = available.x.min(600.0);
    let bar_height = if bar_width < 350.0 * text_scale { 2.0 * BAR_HEIGHT + BAR_ROW_GAP } else { BAR_HEIGHT };
    let font = LABEL_SIZE * text_scale;
    let lines = ((2.0 * alife_world::MAX_AGENT_NAME_CHARS as f32 + 26.0) * font / bar_width).ceil().clamp(2.0, 5.0);
    let caption = lines * (font * 1.2).ceil() + 4.0;
    let side = (available.y - bar_height - 2.0 * GAP - caption).clamp(1.0, 870.0 - frame).min(available.x);
    for mut node in world.query_filtered::<&mut Node, With<Chart>>().iter_mut(world) {
        if (node.width, node.height) != (px(side), px(side)) {
            (node.width, node.height) = (px(side), px(side));
        }
    }
    for mut node in world.query_filtered::<&mut Node, With<CaptionSlot>>().iter_mut(world) {
        if node.height != px(caption) {
            node.height = px(caption);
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
            width: percent(100),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            flex_wrap: FlexWrap::Wrap,
            row_gap: px(BAR_ROW_GAP),
            column_gap: px(5),
            ..default()
        })
        .with_children(|bar| {
            for (index, &(action, label)) in MAP.iter().enumerate() {
                bar.spawn((
                    MenuButton { screen: Screen::Map, action, index },
                    UiPointer::None,
                    FocusPolicy::Block,
                    accessible(Role::Button, label),
                    Node { width: Val::Auto, flex_grow: 1.0, ..paper::button(0.0, BAR_HEIGHT) },
                    BackgroundColor(paper::WELL),
                    BorderColor::all(paper::STONE),
                ))
                .with_children(|b| {
                    if let Action::MapFilter(f) = action {
                        b.spawn((
                            FilterLamp(f),
                            BackgroundColor(paper::SAGE),
                            Node { margin: UiRect::right(px(4)), ..circle_node(6.0) },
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
            chart.spawn((
                ChartSurface,
                ImageNode::default(),
                Node {
                    position_type: PositionType::Absolute,
                    left: px(0),
                    top: px(0),
                    width: percent(100),
                    height: percent(100),
                    border_radius: BorderRadius::all(px(6.5)),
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
                        left: percent(42.5),
                        top: percent(62.5),
                        padding: UiRect::axes(px(5), px(2)),
                        border_radius: BorderRadius::all(px(4)),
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
                    left: percent(50),
                    top: percent(50),
                    margin: UiRect { left: px(-7), top: px(-7), ..default() },
                    border: UiRect::all(px(2)),
                    ..circle_node(14.0)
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
                width: percent(100),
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
                Node { width: percent(100), min_width: px(0), ..default() },
                TextLayout::new(Justify::Center, bevy::text::LineBreak::WordOrCharacter),
            ));
        });
}

fn surface_bounds(s: &alife_world::TerrainSurface) -> (Vec2, Vec2) {
    (Vec2::new(s.origin_x, s.origin_z), Vec2::new((s.width - 1) as f32, (s.depth - 1) as f32) * s.spacing)
}
fn project(s: &alife_world::TerrainSurface, pt: Vec2) -> Vec2 {
    let (o, sz) = surface_bounds(s);
    (pt - o) / sz
}
fn unproject(s: &alife_world::TerrainSurface, uv: Vec2) -> Vec2 {
    let (o, sz) = surface_bounds(s);
    o + uv * sz
}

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
        (atlas.chart_task, atlas.island_chart) = (None, Some(handle));
    }
}

fn chart_image(inland: &[f32]) -> Image {
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    use image::{imageops::FilterType, GenericImageView};
    use island::water_surface::SIZE;
    let terrain = alife_world::island_v2_terrain();
    let load =
        |bytes: &[u8], msg| image::load_from_memory(bytes).expect(msg).resize_exact(SIZE, SIZE, FilterType::Triangle);
    let pigment =
        load(include_bytes!("../../../assets/landscape/island-v2/geology/pigment.png"), "approved island pigment");
    let relief =
        load(include_bytes!("../../../assets/landscape/island-v2/geology/relief.png"), "approved island relief");
    let (surface, sea) = (terrain.surface(), terrain.water_level().unwrap_or(0.0));
    let mut rgba = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for row in 0..SIZE {
        for col in 0..SIZE {
            let at = unproject(surface, (Vec2::new(col as f32, row as f32) + Vec2::splat(0.5)) / SIZE as f32);
            let h = surface.bed_height(at.x, at.y).unwrap_or(0.0);
            let ([r, g, b, _], [nx, nz, _, _]) = (pigment.get_pixel(col, row).0, relief.get_pixel(col, row).0);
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

fn markers(world: &alife_world::HeadlessWorld, filters: [bool; 4]) -> Vec<Marker> {
    use alife_world::island_dressing::IslandCareKind;
    let Some(terrain) = world.terrain() else { return Vec::new() };
    let (surface, tick) = (terrain.surface(), world.tick().raw());
    let mut out = Vec::new();
    let mut push = |pin, label: String, accessible: String, pos: Vec2, urgent, ripe| {
        let uv = project(surface, pos);
        if uv.cmpge(Vec2::ZERO).all() && uv.cmple(Vec2::ONE).all() {
            out.push(Marker { pin, label, accessible, uv, urgent, ripe });
        }
    };
    if filters[Filter::Places as usize] {
        for z in &world.ecology().zones {
            if let Some(c) = &z.microclimate {
                push(
                    Pin::Place(z.id),
                    c.map_label.clone(),
                    z.label.clone(),
                    Vec2::new(z.center.x, z.center.z),
                    false,
                    false,
                );
            }
        }
    }
    if filters[Filter::Gardens as usize] {
        for bed in &world.ecology().orchard_beds {
            let ripe = bed.stage(world.tick()) == alife_world::orchard::OrchardStage::Ripe;
            push(
                Pin::Garden(bed.tile),
                String::new(),
                if ripe { "Ripe garden bed" } else { "Garden bed" }.into(),
                Vec2::new(bed.tile.x as f32 + 0.5, bed.tile.z as f32 + 0.5),
                false,
                ripe,
            );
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
                push(
                    pin,
                    String::new(),
                    acc.into(),
                    Vec2::new(obj.position.x, obj.position.z),
                    false,
                    matches!(care.kind, IslandCareKind::Lantern | IslandCareKind::Incubator),
                );
            }
        }
    }
    if filters[Filter::Creatures as usize] {
        if let Some(d) = world.island_dressing_state() {
            for (&raw_id, egg) in &d.eggs {
                let id = WorldEntityId(raw_id);
                let Some(obj) = world.entity(id).filter(|o| !o.consumed) else { continue };
                let hatching = egg.hatch_at.raw().saturating_sub(tick) < 180;
                push(
                    Pin::Egg(id),
                    String::new(),
                    if hatching { "Clay ball, awakening" } else { "Clay ball" }.into(),
                    Vec2::new(obj.position.x, obj.position.z),
                    hatching,
                    true,
                );
            }
        }
        for row in world.presentation_snapshot().organisms {
            if !row.lifecycle.is_alive() || row.object.consumed {
                continue;
            }
            let urgent = status_hud::urgent_need(&row).is_some();
            let accessible = if urgent { format!("{}, urgent", row.object.label) } else { row.object.label };
            push(
                Pin::Creature(row.world_entity_id),
                String::new(),
                accessible,
                Vec2::new(row.object.position.x, row.object.position.z),
                urgent,
                false,
            );
        }
    }
    out
}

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
                Rect::from_center_size(
                    self.project(m.uv),
                    Vec2::splat(if matches!(m.pin, Pin::Place(_)) { 6.0 } else { pin_size(m.pin) }),
                )
            })
            .collect();
        let clear = |rect: Rect, taken: &[Rect]| {
            let padded = Rect::from_center_size(rect.center(), rect.size() + Vec2::splat(6.0));
            area.contains(rect.min) && area.contains(rect.max) && taken.iter().all(|r| padded.intersect(*r).is_empty())
        };
        for (i, m) in places() {
            let anchor = std::mem::replace(&mut boxes[i], Rect::EMPTY);
            let at = anchor.center();
            let target = move |p| Rect::from_center_size(p, Vec2::splat(pin_size(m.pin)));
            let mut rect = target(at);
            if !clear(rect, &boxes) {
                let cells = (area.size() / 8.0).as_ivec2();
                rect = (0..cells.y)
                    .flat_map(|y| {
                        (0..cells.x)
                            .map(move |x| target(area.min + Vec2::new(x as f32, y as f32) * 8.0 + Vec2::splat(8.0)))
                    })
                    .filter(|r| clear(*r, &boxes))
                    .min_by(|a, b| a.center().distance_squared(at).total_cmp(&b.center().distance_squared(at)))
                    .unwrap_or(rect);
                boxes.push(anchor);
            }
            boxes[i] = rect;
        }
        for (i, m) in places() {
            let at = self.project(m.uv);
            let w = (m.label.chars().count() as f32 * self.font * 0.61).ceil() + 16.0;
            let (size, outward, compact) = (Vec2::new(w, 22.0), if at.x < 0.0 { -1.0 } else { 1.0 }, boxes[i]);
            boxes[i] = Rect::from_center_size(at, Vec2::splat(6.0));
            let label = [8.0, 20.0, 32.0]
                .into_iter()
                .flat_map(|gap| {
                    let (x, y) = (outward * (w * 0.5 + gap), 11.0 + gap);
                    [(x, 0.), (-x, 0.), (0., -y), (0., y), (x, -11.), (x, 11.), (-x, -11.), (-x, 11.)]
                        .map(|(dx, dy)| Rect::from_center_size(at + Vec2::new(dx, dy), size))
                })
                .find(|r| clear(*r, &boxes));
            if let Some(label) = label {
                boxes.push(boxes[i]);
                boxes[i] = label;
            } else {
                boxes[i] = compact;
            }
        }
        let start = self.project(Vec2::new(0.425, 0.625));
        let show_river =
            clear(Rect::from_corners(start, start + Vec2::new(self.font * 6.1 + 12.0, self.font * 1.2 + 6.0)), &boxes);
        boxes.truncate(pins.len());
        (boxes, show_river)
    }
}

fn arrange_places(world: &mut World) {
    let atlas = world.resource::<Atlas>();
    let Some(area) = atlas.area else { return };
    let (boxes, river) = area.arrange(&atlas.pins);
    for mut node in world.query_filtered::<&mut Node, With<RiverLabel>>().iter_mut(world) {
        set_display_shown(&mut node, river);
    }
    let places: Vec<_> = world
        .query_filtered::<(Entity, &MenuButton), With<MarkerNode>>()
        .iter(world)
        .filter(|(_, b)| matches!(b.action, Action::MapPin(Pin::Place(_))))
        .map(|(e, b)| (e, b.index - MAP.len()))
        .collect();
    for (entity, i) in places {
        let rect = boxes[i];
        let (compact, offset) = (rect.height().round() < 22.0, rect.min + Vec2::splat(area.side * 0.5));
        let mut node = world.get_mut::<Node>(entity).unwrap();
        (node.left, node.top, node.width, node.height, node.border_radius) = (
            px(offset.x),
            px(offset.y),
            px(rect.width()),
            px(rect.height().round()),
            BorderRadius::all(px(if compact { 8.0 } else { 5.0 })),
        );
        let parts = world.get::<Children>(entity).unwrap();
        let (text, dot) = (parts[0], parts[1]);
        set_display_shown(&mut world.get_mut::<Node>(text).unwrap(), !compact);
        let anchor = if compact { rect.center() } else { area.project(world.resource::<Atlas>().pins[i].uv) };
        let dot_pos = anchor - rect.min - Vec2::splat(4.0);
        let mut dot_node = world.get_mut::<Node>(dot).unwrap();
        (dot_node.left, dot_node.top) = (px(dot_pos.x), px(dot_pos.y));
    }
}

fn mount_marker(world: &mut World, chart: Entity, m: &Marker, index: usize, portrait: &Handle<Image>) {
    let (place, creature, egg) =
        (matches!(m.pin, Pin::Place(_)), matches!(m.pin, Pin::Creature(_)), matches!(m.pin, Pin::Egg(_)));
    let fill = match m.pin {
        Pin::Place(_) => paper::PAPER,
        Pin::Egg(_) => Color::srgb_u8(248, 224, 166),
        Pin::Memorial(_) => Color::srgb_u8(216, 206, 224),
        _ if m.ripe => paper::AMBER,
        _ => paper::SAGE,
    };
    let dim = pin_size(m.pin);
    let mut layout = if place {
        Node { align_items: AlignItems::Center, justify_content: JustifyContent::Center, ..paper::border(1.0, 5.0) }
    } else {
        let mut n = paper::button(dim, dim);
        if creature || egg {
            n.border_radius = BorderRadius::all(percent(50));
        }
        (n.margin.top, n.margin.left) = (px(-dim / 2.0), px(-dim / 2.0));
        n
    };
    (layout.position_type, layout.left, layout.top) =
        (PositionType::Absolute, percent(m.uv.x * 100.0), percent(m.uv.y * 100.0));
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
                pin.spawn((ImageNode::new(portrait.clone()), circle_node(20.0), paper::decoration()));
            } else if place {
                pin.spawn((paper::text(&m.label, LABEL_SIZE), TextLayout::no_wrap()));
                pin.spawn((
                    Node { position_type: PositionType::Absolute, ..circle_node(6.0) },
                    BackgroundColor(paper::INK),
                    paper::decoration(),
                ));
            }
        });
}

fn refresh_pin_rows(state: &mut MenuState, pins: &[Marker]) {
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

fn visible_pin(state: &MenuState, (_, button, _, acc, node, visibility, inherited): PinRow<'_>) -> Option<Pin> {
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
    let (mut pointer, mut focus) = (None, None);
    if state.screen == Screen::Map && !state.release_gate && !state.busy() && !state.conversation_capture {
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
        set_text_if_changed(&mut text, &caption);
    }
}

pub(super) fn sync(world: &mut World) {
    prepare_island_chart(world);
    if world.resource::<MenuState>().screen != Screen::Map {
        if let Some(mut a) = world.get_resource_mut::<Atlas>() {
            (a.refresh, a.cursor_uv, a.wait_for_stick_release) = (None, None, false);
        }
        return;
    }
    let Some(chart) = world.query_filtered::<Entity, With<Chart>>().iter(world).next() else { return };
    let (cursor_uv, filters) = {
        let a = world.resource::<Atlas>();
        (a.cursor_uv, a.filters)
    };
    for (mut node, mut vis) in world.query_filtered::<(&mut Node, &mut Visibility), With<Crosshair>>().iter_mut(world) {
        if let Some(uv) = cursor_uv {
            (node.left, node.top) = (percent(uv.x * 100.0), percent(uv.y * 100.0));
            vis.set_if_neq(Visibility::Inherited);
        } else {
            vis.set_if_neq(Visibility::Hidden);
        }
    }
    let (binding, refresh, image, markers) = if let Some(rt) = world.get_non_send::<BrainRuntime>() {
        let live = rt.runtime.world();
        let (b, a) = (live.terrain_binding(), world.resource::<Atlas>());
        let r = Some((b, live.tick(), filters));
        let img = (a.binding != b)
            .then(|| live.terrain().filter(|t| !island::is_v2(t)).map(|t| garden_survey::overview(t.surface())))
            .flatten();
        let pins = (r != a.refresh).then(|| markers(live, filters));
        (b, r, img, pins)
    } else {
        (None, None, None, Some(Vec::new()))
    };

    let v2_binding = Some(alife_world::island_v2_terrain().binding());
    world.resource_mut::<Atlas>().refresh = refresh;
    if world.resource::<Atlas>().binding != binding {
        let handle = if binding == v2_binding {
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
        sync_menu_focus(world);
    }
    let show_river = binding == v2_binding && filters[Filter::Places as usize];
    for (mut vis, mut lbl) in
        world.query_filtered::<(&mut Visibility, &mut AccessibilityNode), With<RiverLabel>>().iter_mut(world)
    {
        set_inherited_vis(&mut vis, show_river);
        set_a11y_hidden(&mut lbl, !show_river);
    }
    for (lamp, mut bg) in world.query::<(&FilterLamp, &mut BackgroundColor)>().iter_mut(world) {
        bg.set_if_neq(BackgroundColor(if filters[lamp.0 as usize] { paper::SAGE } else { paper::STONE }));
    }
    for (btn, mut acc) in world.query::<(&MenuButton, &mut AccessibilityNode)>().iter_mut(world) {
        if let Action::MapFilter(f) = btn.action {
            set_a11y_toggled(&mut acc, filters[f as usize]);
        }
        if matches!(btn.action, Action::MapPin(_)) {
            set_a11y_hidden(&mut acc, false);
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
        let rim = if cursor_uv.is_none() && btn.index == selected {
            paper::WALNUT
        } else if *int == UiPointer::Hovered {
            paper::SAGE
        } else {
            paper::STONE
        };
        paint_surface(&mut bg, &mut border, base, rim);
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
    let (state, atlas) = (world.resource::<MenuState>(), world.resource::<Atlas>());
    let hits = world.get_resource::<HoverMap>().and_then(|map| map.get(&PointerId::Mouse));
    atlas.filters[Filter::Gardens as usize]
        && buttons.iter(world).any(|row| {
            let (entity, button, interaction, ..) = row;
            visible_pin(state, row) == Some(Pin::Garden(tile))
                && atlas.pins.get(button.index - MAP.len()).is_some_and(|m| m.pin == Pin::Garden(tile))
                && (!pressed || (*interaction == UiPointer::Pressed && hits.is_some_and(|h| h.contains_key(&entity))))
        })
}

fn garden_soil(live: &alife_world::HeadlessWorld, tile: VoxelTileCoord) -> Option<StableVoxelObjectRef> {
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
    let mut steer = world.get_resource::<ButtonInput<KeyCode>>().map_or(Vec2::ZERO, |kb| {
        let k = |c| f32::from(u8::from(kb.pressed(c)));
        Vec2::new(k(KeyCode::KeyD) - k(KeyCode::KeyA), k(KeyCode::KeyS) - k(KeyCode::KeyW))
    });
    let mut stick = Vec2::ZERO;
    let mut pads = world.query::<&Gamepad>();
    if pads.iter(world).next().is_some() {
        let fallback = ControllerSettings::default();
        let ctrl = world
            .get_resource::<super::settings_runtime::PlayerSettingsState>()
            .map_or(&fallback, |s| &s.draft.controller);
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

    {
        let Some(rt) = world.get_non_send::<BrainRuntime>() else { return };
        let live = rt.runtime.world();
        let Some(terrain) = live.terrain() else { return };
        let surface = terrain.surface();
        let (mut creature, mut soil) = (None, None);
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
        world.resource_mut::<VoxelSelection>().selected = creature
            .map(|id| StableVoxelObjectRef {
                kind: StableVoxelRefKind::Creature,
                stable_id: Some(id),
                tile: None,
                chunk: VoxelChunkCoord::for_tile(16, VoxelTileCoord::new(pt.x.floor() as i32, pt.y.floor() as i32)),
            })
            .or(soil);
        let mut follow = world.resource_mut::<CreatureFollow>();
        (follow.enabled, follow.target_stable_id) = (creature.is_some(), creature);
        world.resource_mut::<Glide>().0 = creature.is_none().then_some(Travel {
            destination: Vec3::new(pt.x, alt, pt.y),
            from_to: None,
            elapsed: 0.0,
        });
        if creature.is_some() {
            for mut proj in world.query_filtered::<&mut Projection, With<VoxelCamera>>().iter_mut(world) {
                if let Projection::Orthographic(cam) = &mut *proj {
                    if let ScalingMode::FixedVertical { viewport_height } = cam.scaling_mode {
                        cam.scale = camera_navigation::FIELD_HEIGHT / viewport_height;
                    }
                }
            }
        }
        outcome.resume = Some(world.resource_mut::<MenuState>().close(false));
    }
}

pub(in crate::production_voxel_renderer) fn glide(
    mut glide: Option<ResMut<Glide>>,
    time: Res<Time>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    mut camera: Query<&mut Transform, With<VoxelCamera>>,
    ux: Option<Res<PlayState>>,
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
