import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::{view, lights},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

import package::shaders::island_sky_light::{sky_noise, sky_hash};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var pigment: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var pigment_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var relief: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var relief_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var root_map: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var root_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var contact_normal: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var contact_normal_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var contact_roughness: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(109) var contact_roughness_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(110) var<uniform> terrain_tuning: vec4<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(111) var ground: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(112) var ground_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(113) var<uniform> bounds: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(114) var garden_cover: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(115) var garden_sampler: sampler;

struct MeadowCover {
    focus: vec4<f32>,
    rows: array<vec4<u32>,11>,
    edits: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(116) var<uniform> meadow: MeadowCover;
@group(constants::MATERIAL_BIND_GROUP) @binding(117) var edit_mask: texture_2d<f32>;

// Undo the exact quarter turn of the live cell. The two extra grass tiers
// disappear inside their mesh cutoffs, so their contact must fade there too.
fn root_contact(pos: vec2<f32>, footprint: f32) -> f32 {
    let reach = meadow.focus.z;
    let range = distance(pos,meadow.focus.xy);
    if range >= reach || footprint >= 0.057 {
        return 0.0;
    }
    let size = meadow.focus.w;
    let cell = floor(pos / size + 0.5);
    let side = vec2<i32>(11);
    let slot = vec2<u32>((vec2<i32>(cell) % side + side) % side);
    let row = meadow.rows[slot.y];
    if (row.x & (1u << slot.x)) == 0u {
        return 0.0;
    }
    let turn = (row.y >> (slot.x * 2u)) & 3u;
    let offset = pos - cell*size;
    let local = select(offset,vec2(-offset.y,offset.x),(turn & 1u) != 0u)
        * select(1.0,-1.0,(turn & 2u) != 0u);
    let sample_uv = local / (size + 1.0) + 0.5;
    var growth = 1.0;
    if meadow.edits.z > 0.0 {
        let edit_uv = (pos - meadow.edits.xy) * meadow.edits.z;
        let edit = textureSampleLevel(edit_mask, garden_sampler, edit_uv, 0.0).rg;
        growth = (1.0 - smoothstep(0.12,0.39,edit.r)) * (1.0 - smoothstep(0.0,0.04,edit.g));
    }
    let shade = textureSampleLevel(root_map,root_sampler,sample_uv,0.0).rgb;
    let ends = min(vec3(reach,13.0,7.0),vec3(reach));
    let layers = 1.0 - smoothstep(0.61*ends,ends,vec3(range));
    let edge = max(abs(local.x),abs(local.y));
    let feather = 1.0 - smoothstep(0.5*size-0.066,0.5*size,edge);
    return min(0.76,dot(shade*layers,vec3(0.61,0.62,0.24)))
        * growth * feather * (1.0 - smoothstep(0.018,0.057,footprint));
}

const TURN: mat2x2<f32> = mat2x2<f32>(
    vec2(0.798636, 0.601815), vec2(-0.601815, 0.798636),
);

// The cuts below the summit alternate between grid-aligned faces. Turn both
// wall projections across the grid so neither collapses along a switchback.
// The normal and tangent axes must follow the same turn as the coordinates.
fn wall_frame(v: vec3<f32>) -> vec3<f32> {
    let xz = TURN * v.xz;
    return vec3(xz.x, v.y, xz.y);
}

struct Contact {
    contrast: f32,
    slope: vec2<f32>,
    orm: vec3<f32>,
}

// Pass unwrapped gradients so a cell boundary cannot select a different mip.
fn atlas_contact(slot: vec2<f32>, p: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, with_orm: bool) -> Contact {
@if(VERTEX_UVS_B) {
    let fold = fract(p * 0.5) * 2.0 - 1.0;
    let sign = select(vec2(1.0), vec2(-1.0), fold > vec2(0.0));
    let scale = 0.216;
    let uv = slot * 0.25 + 0.017 + (1.0 - abs(fold)) * scale;
    let gx = dx * sign * scale;
    let gy = dy * sign * scale;
    let orient = sign * smoothstep(vec2(0.0), vec2(0.08), 1.0 - abs(fold))
        * smoothstep(vec2(0.0), vec2(0.08), abs(fold));
} @else {
    // On exposed stone a reflected fracture looks like a paired ink blot.
    // The tile carrier in build_island_pbr_terrain.atlas repeats from texel
    // centre 4 to 251. Wrap there, preserving the direction of the relief.
    let scale = 247.0 / 1024.0;
    var tile = slot;
    var orient = vec2(1.0);
    if slot.y == 2.0 || slot.x == 3.0 {
        // Slots 6–8 share the same border, including under a half turn.
        // Step between cuts on both axes to avoid adjacent duplicate veins.
        let cell = floor(p);
        let pick = fract((cell.x-cell.y+slot.x-slot.y+0.5) / 3.0);
        tile = select(vec2(2.0,1.0),vec2(3.0,1.0),pick > 0.333);
        tile = select(tile,vec2(0.0,2.0),pick > 0.666);
        orient = select(vec2(1.0),vec2(-1.0),sky_hash(cell + slot) > 0.5);
    }
    let uv = tile * 0.25 + 0.125 + (fract(p) - 0.5) * orient * scale;
    let gx = dx * orient * scale;
    let gy = dy * orient * scale;
}
    let bump = textureSampleGrad(contact_normal, contact_normal_sampler, uv, gx, gy);
    // Distant banks need only the normal and its packed luminance. Even the
    // grass/gravel crossfade uses at most two atlas reads for the bank.
    var orm = vec3(1.0);
    if with_orm {
        orm = textureSampleGrad(contact_roughness, contact_roughness_sampler, uv, gx, gy).rgb;
    }
    // Alpha holds the baked linear luminance. The neutral dye is sRGB 199.
    let contrast = clamp(bump.a / 0.571, 0.49, 1.69);
    return Contact(contrast, (bump.xy * 2.0 - 1.0) * orient, orm);
}

fn contact_tap(slot: vec2<f32>, p: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> Contact {
    return atlas_contact(slot,p,dx,dy,true);
}

fn blend_contact(a: Contact, b: Contact, w: f32) -> Contact {
    return Contact(mix(a.contrast, b.contrast, w), mix(a.slope, b.slope, w), mix(a.orm, b.orm, w));
}

fn contact_pair(slot_a: vec2<f32>, slot_b: vec2<f32>, p: vec2<f32>,
                dx: vec2<f32>, dy: vec2<f32>, w: f32) -> Contact {
    let a = contact_tap(slot_a, p, dx, dy);
    if w <= 0.0 {
        return a;
    }
    var b = contact_tap(slot_b, TURN * p * 1.63 + vec2(0.37, 1.16),
        TURN * dx * 1.63, TURN * dy * 1.63);
    b.slope = transpose(TURN) * b.slope;
    return blend_contact(a, b, w);
}

// Project each exposed face independently. Blending coordinates instead makes
// the mip level and texture scale depend on how fast the face turns.
fn wall_contact(p: vec3<f32>, dx: vec3<f32>, dy: vec3<f32>,
                n: vec3<f32>, east: vec3<f32>, south: vec3<f32>, with_orm: bool) -> Contact {
    let side = smoothstep(0.11, 0.89, n.x*n.x / max(0.001, dot(n.xz,n.xz)));
    var face: Contact;
    var bump: vec3<f32>;
    if side < 1.0 {
        face = atlas_contact(vec2(3.0, 1.0), p.xy, dx.xy, dy.xy, with_orm);
        bump = vec3(face.slope, 0.0);
    }
    if side > 0.0 {
        let other = atlas_contact(vec2(0.0, 2.0), p.zy, dx.zy, dy.zy, with_orm);
        face = blend_contact(face, other, side);
        bump = mix(bump, vec3(0.0,other.slope.y,other.slope.x), side);
    }
    face.slope = vec2(dot(bump,east),dot(bump,south));
    return face;
}

// The central differences stored at vertices pick up the alternating
// slopes of the summit's switchbacks. On steep ground, fit a broader
// plane to the height field, independent of chunk tessellation.
fn cliff_normal(uv: vec2<f32>, cells: vec2<f32>, normal: vec3<f32>) -> vec3<f32> {
    let steep = 1.0 - smoothstep(0.53,0.82,normal.y);
    if steep <= 0.0 {
        return normal;
    }
    // Four bilinear taps, each halfway between four adjacent heights.
    // Decode differences directly from the two linear height bytes.
    let d = vec2(1.5) / cells;
    let nw = textureSampleLevel(ground,ground_sampler,uv - d,0.0).rg;
    let ne = textureSampleLevel(ground,ground_sampler,uv + vec2(d.x,-d.y),0.0).rg;
    let sw = textureSampleLevel(ground,ground_sampler,uv + vec2(-d.x,d.y),0.0).rg;
    let se = textureSampleLevel(ground,ground_sampler,uv + d,0.0).rg;
    let units = vec2(256.0,1.0) * (255.0 / 128.0);
    let delta = vec2(dot(nw+sw-ne-se,units),dot(nw+ne-sw-se,units)) / (4.0*d*bounds.zw);
    let plane = normalize(vec3(delta.x,1.0,delta.y));
    // Keep sharp ridge crests where averaging opposite faces flattens them.
    let same_side = smoothstep(0.44,0.85,dot(plane,normal));
    return normalize(mix(normal,plane,same_side * steep));
}

@if(VERTEX_UVS_B) {
struct Paving {
    color: vec3<f32>,
    slope: vec2<f32>,
    mortar: f32,
    chip: f32,
}

// The walkable pavilion has an open base. Lay split stone directly on
// that surface so it follows the bed under the benches at every terrain LOD.
fn pavilion_stone(local: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>, pixel: f32) -> Paving {
    // Continuous mineral detail chips the edges without changing which
    // course a pixel belongs to. Keep derivatives independent of the joints.
    let cut = TURN * local * 0.76;
    let grain = atlas_contact(vec2(2.0,2.0),cut,TURN*dx*0.76,TURN*dy*0.76,false);
    let wear = grain.contrast - 1.0;
    let row = floor(local.y / 0.52);
    let run = sky_hash(vec2(row, 6.3));
    let span = vec2(0.66 + 0.49*run,0.52);
    let course = local / span + vec2(sky_hash(vec2(8.4,row)),0.0);
    let block = floor(course);
    let offset = (fract(course) - 0.5) * span;
    let edge = 0.5*span - abs(offset);
    // A small uneven chamfer catches firelight on both sides of a joint.
    let bevel = 0.024 + 0.017*run;
    let distance_to_joint = min(edge.x,edge.y) + 0.019*wear;
    let resolved = 1.0 - smoothstep(0.022,0.14,pixel);
    let gap = resolved * (1.0 - smoothstep(0.003,0.013+0.44*pixel,distance_to_joint));
    let lip = (1.0 - smoothstep(vec2(0.001),vec2(bevel+pixel),edge + 0.016*wear))
        * sign(offset) * resolved;
    let slope = lip * 0.63 + transpose(TURN)*grain.slope * 0.87;
    let hue = sky_hash(block + vec2(37.4,14.8));
    let ash = 1.0 - smoothstep(0.56,1.87,length(local+vec2(0.0,2.13))+wear*0.28);
    let contrast = clamp(1.0+1.32*wear,0.54,1.48) * (1.0-0.71*gap) * (1.0-0.44*ash);
    let stone = mix(vec3(0.23,0.171,0.119),vec3(0.47,0.348,0.207),hue);
    return Paving(stone * contrast,slope,gap,wear);
}
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in, front);
    var bounce = vec3(0.0);
@if(VERTEX_UVS_B) {
    let world_pos = in.world_position.xyz;
    // Height texels represent grid points. Geography spans the centres of
    // the two outer samples, regardless of which LOD has the geographic UVs.
    let grid_uv = (world_pos.xz - bounds.xy) / bounds.zw;
    let cells = vec2<f32>(textureDimensions(ground));
    let geo_uv = (grid_uv * cells - 0.5) / (cells - 1.0);
    let land = textureSample(pigment, pigment_sampler, geo_uv).rgb;
    // The survey camera is backed away for clipping. Match the visible
    // height used by island::viewing_eye instead of its artificial altitude.
    var range = distance(view.world_position,world_pos);
    if view.clip_from_view[3].w == 1.0 {
        range = 2.0 / abs(view.clip_from_view[1].y);
    }
    let near = 1.0 - smoothstep(33.0,94.0,range);
    let ground_mask = textureSample(ground, ground_sampler, grid_uv);
    let unshaded = ground_mask.a;
    var bed = 0.0;
    if terrain_tuning.w > 0.0 {
        let garden_uv = (world_pos.xz - terrain_tuning.yz) * terrain_tuning.w;
        bed = textureSampleLevel(garden_cover,garden_sampler,garden_uv,0.0).r;
    }
    let understory = (1.0 - unshaded) * terrain_tuning.x;
    let leaf = smoothstep(0.0,0.09,land.g - land.r*0.86);
    let soil = mix(land, vec3(0.096,0.057,0.026), 0.53 * understory * leaf);
    // Slow shifts from deep grass to sun-dried clearings. Keep the
    // geological tint visible through both, including far terrain LODs.
    let grass_variation = sin(dot(world_pos.xz,vec2(0.18,0.24)) + land.r*8.0)
        * sin(dot(world_pos.xz,vec2(-0.33,0.13)) + land.g*7.0);
    // Break up open turf at the scale of turf banks, well above the size
    // of the contact atlas. Use the local geology to displace the patches.
    let patches = sin(dot(world_pos.xz,vec2(0.47,-0.35)) + land.g * 13.0)
        * sin(dot(world_pos.xz,vec2(0.26,0.63)) + grass_variation * 2.7);
    let dry = smoothstep(-0.13,0.96,grass_variation + patches * 0.25);
    let pasture = mix(vec3(0.183,0.233,0.157),vec3(0.53,0.373,0.146),dry);
    let geographic = soil * mix(vec3(1.0),pasture,leaf) * (1.0 - 0.45 * understory);
    let relief_normal = textureSample(relief, relief_sampler, geo_uv).rgb * 2.0 - 1.0;
    let n = cliff_normal(grid_uv,cells,normalize(surface.world_normal));
    // Smooth lighting spans the lip of a cut. Limit how far its slope can
    // pull the overhead trail texture down the face, or stone up onto the path.
    let world_dx = dpdx(world_pos);
    let world_dy = dpdy(world_pos);
    let area = cross(world_dx,world_dy);
    let facet = area * inverseSqrt(max(dot(area,area),1e-20));
    let face_up = abs(facet.y);
    let projection_up = clamp(n.y,face_up - 0.10,face_up + 0.15);
    // The cascades scale the normal bias by the shadow texel size.
    // Extend the bias on steep, smooth-shaded faces where a single coarse
    // triangle otherwise darkens most of its neighbour at grazing angles.
    let escarpment = (1.0 - smoothstep(0.52,0.79,n.y)) * smoothstep(12.0,40.0,range);
    surface.world_normal = mix(surface.world_normal, n * 11.0, escarpment);
    let east = normalize(vec3(1.0, 0.0, 0.0) - n * n.x + vec3(0.0, 0.0, 0.001));
    let south = cross(east, n);
    // Horizontal relief smears into vertical combs on the sides of the
    // plateau. Use the side projections below for that part of the slope.
    let planar = smoothstep(0.61,0.94,projection_up);
    let broad_normal = normalize(n * max(0.48,relief_normal.z)
        + (east * relief_normal.x + south * relief_normal.y) * planar);
    surface.material.base_color = vec4(geographic, 1.0);
    surface.N = broad_normal;

    // The small warp breaks up mirror seams in the contact atlas. Anchor
    // it to world space so this texture stays put when the camera moves.
    // About 9 mm per texel on the turf. Keep the rock projection independent.
    let warp = vec2(patches,grass_variation);
    let p = world_pos.xz / 1.97 + warp * 0.045;
    // Do not warp cliff coordinates with the overhead pigment map. A single
    // row of grass along a switchback otherwise drags across the entire cut.
    let fold = sin(dot(world_pos.xz,vec2(0.15,0.092)));
    let seam = world_pos.y + dot(world_pos.xz,vec2(0.061,-0.089)) + 0.71 * fold;
    let stone_uv = world_pos.xz / 3.85 + vec2(fold,-fold) * 0.074;
    let stone_dx = dpdx(stone_uv);
    let stone_dy = dpdy(stone_uv);
    let dx = dpdx(p);
    let dy = dpdy(p);
    let greenery = max(geographic.g - geographic.r, 0.0);
    // High shelves expose stone even where the cliff levels off.
    let shelf = smoothstep(32.0,66.0,world_pos.y) * (1.0 - 0.78 * leaf);
    let rock = max(shelf, smoothstep(0.10, 0.30, 1.0 - projection_up - greenery * 0.6));
    let cliff = smoothstep(0.08, 0.33, 1.0 - projection_up) * rock;
    // At threefold stretch even the colour map leaves long vertical streaks.
    let stain = smoothstep(0.49,0.70,projection_up);
    // Larger blocks on the wall, with a slight incline along the bedding.
    let cut = wall_frame(world_pos);
    // The lighting normal can point down the next switchback. Keep the
    // projection close to the visible face so the rock grain never runs
    // edge-on across a steep fold. The tangent frame still lights smoothly.
    let outward = select(-facet,facet,facet.y >= 0.0);
    let wall_n = wall_frame(mix(n,outward,0.84 * (1.0-smoothstep(0.38,0.76,face_up))));
    let wall_east = wall_frame(east);
    let wall_south = wall_frame(south);
    // Vary the fault line with elevation too. A purely horizontal offset
    // leaves mirror-symmetric seams running from the valley to the rim.
    let slip = sin(1.09*seam + 0.76*cut.x - 0.58*cut.z + fold);
    let wall = vec3(cut.x + 0.23*fold + 0.18*slip, 1.42*seam, cut.z - 0.31*fold - 0.15*slip)
        * (vec3(1.61, 1.0, 1.61) / 7.25);
    let wall_dx = dpdx(wall);
    let wall_dy = dpdy(wall);
    // Filter by metres per pixel, independent of atlas warp and projection.
    let footprint = max(length(world_dx),length(world_dy));
    let reach = mix(near, 1.0 - smoothstep(67.0,121.0,range), rock);
    // Cover the centimetre-scale texture with metre-scale detail as the
    // camera climbs. Use unwrapped derivatives even inside material branches.
    let bank_uv = TURN * (world_pos.xz / 19.7 + warp * 0.019);
    let bank_dx = dpdx(bank_uv);
    let bank_dy = dpdy(bank_uv);
    let scree_uv = TURN * (world_pos.xz / 14.3 + vec2(fold,-fold) * 0.034);
    let scree_dx = dpdx(scree_uv);
    let scree_dy = dpdy(scree_uv);
    let ledge = vec3(cut.x,1.23*seam,cut.z) / 24.6;
    let ledge_dx = dpdx(ledge);
    let ledge_dy = dpdy(ledge);
    // Cross-cut the larger beds with smaller fractures at a different dip.
    let joint = vec3(cut.x + cut.y*0.37,
        cut.y - 0.24*cut.x + 0.33*cut.z, cut.z - cut.y*0.42) / 11.8;
    let joint_dx = dpdx(joint);
    let joint_dy = dpdy(joint);
    let strength = reach * (1.0 - smoothstep(0.029, 0.19 + 0.14 * rock, footprint));
    let broad_roughness = mix(0.84, 0.68, rock);
    let tide = (1.0 - smoothstep(0.11, 1.1, world_pos.y)) * (1.0 - rock);
    // Atmosphere lowers the contact material roughness in rain. Retain a
    // drier layer under cover and let the exposed low parts collect a film.
    let rainfall = 1.0 - smoothstep(0.66,0.99,surface.material.perceptual_roughness);
    let weather_roughness = mix(surface.material.perceptual_roughness, 0.38, tide);
    surface.material.perceptual_roughness = weather_roughness * broad_roughness;
    let strata_wave = sin(seam * 1.65) + 0.45 * sin(seam * 3.7);
    let strata = mix(1.0, clamp(0.92 + 0.11 * strata_wave, 0.78, 1.12), cliff * rock);
    let ao = clamp(terrain_tuning.x, 0.0, 1.0);
    if strength > 0.0 {
        let noise = sin(dot(world_pos.xz, vec2(0.141, 0.063))
                        + 0.7 * sin(dot(world_pos.xz, vec2(0.058, -0.091))));
        // When the high-frequency layer is below pixel scale, the base
        // substrate alone describes the visible topography.
        let turf_texel = 1.97 / (0.216 * 1024.0);
        let secondary_texels = footprint * 1.63 / turf_texel;
        let weight = 0.5 + 0.35 * noise;
        var detail: Contact;
        if rock < 1.0 {
            detail = contact_pair(vec2(0.0, 0.0), vec2(2.0, 0.0), p, dx, dy,
                weight * (1.0 - smoothstep(1.8, 4.0, secondary_texels)));
        }
        if rock > 0.0 {
            var stone: Contact;
            if cliff < 1.0 {
                stone = contact_pair(vec2(3.0, 1.0), vec2(0.0, 2.0),
                    stone_uv, stone_dx, stone_dy,
                    weight * (1.0 - smoothstep(0.019,0.044,footprint)));
            }
            if cliff > 0.0 {
                var face = wall_contact(wall, wall_dx, wall_dy, wall_n, wall_east, wall_south, true);
                // Cross the bedding with finer tilted fractures. Sample only
                // the packed normal/luminance, retaining the base roughness.
                let chips = 1.0 - smoothstep(0.018,0.067,footprint);
                if chips > 0.0 {
                    let fine = wall_contact(joint*7.3,joint_dx*7.3,joint_dy*7.3,
                        wall_n,wall_east,wall_south,false);
                    let intensity = chips * (0.64 + 0.26*slip);
                    face.contrast = face.contrast + intensity*(fine.contrast-1.0);
                    face.slope += intensity*fine.slope;
                }
                stone = blend_contact(stone, face, cliff);
            }
            detail = blend_contact(detail, stone, rock);
        }
        // Let the edge of each patch follow the clover and the compressed
        // ground between plants. Fine grit remains visible through the gaps.
        let mat = leaf * (1.0 - rock) * strength;
        let roots = (1.0 - smoothstep(0.54,0.96,detail.contrast + 0.105 * patches
            - 0.114 * dry - 0.39 * understory - 0.68 * bed)) * mat;
        let grain = 1.0 - smoothstep(1.6,4.0,footprint * 3.24 / turf_texel);
        var grit = Contact(1.0,vec2(0.0),vec3(1.0));
        if grain > 0.0 && mat > 0.0 {
            let grit_uv = TURN * p * 3.24;
            let fine_detail = atlas_contact(vec2(1.0,1.0),grit_uv,TURN * dx * 3.24,TURN * dy * 3.24,false);
            grit = blend_contact(grit,fine_detail,grain);
        }
        let gravel = clamp(1.0 + 1.45 * (grit.contrast - 1.0),0.66,1.40);
        let humus = mix(vec3(0.043,0.021,0.010),vec3(0.139,0.079,0.030),dry);
        // Separate the yellow-green ridges of moss from dark soil below.
        // Modulate pigment independently of the surface's geometric normal.
        let tips = smoothstep(0.97,1.52,detail.contrast + 0.23 * (grit.contrast - 1.0));
        // Exposed rock takes its colour from the same warm and cool minerals
        // as the projecting blocks, with the original soil along the trail.
        let mineral = mix(vec3(0.112,0.129,0.148),vec3(0.238,0.184,0.139),
            smoothstep(0.53,1.46,detail.contrast + 0.11*fold));
        let exposed = mix(geographic, mineral, cliff * (1.0 - 0.28 * stain));
        // Cool the recessed leaves, leaving warmer edges in direct light.
        let jade = mix(vec3(0.48,0.68,0.62),vec3(0.73,0.69,0.42),dry);
        let foliage = mix(jade,vec3(0.87,0.98,0.57),tips);
        let vegetation = exposed * strata * mix(vec3(1.0),foliage,mat);
        let litter = mix(vegetation,humus, max(0.52 * roots, smoothstep(0.08,0.87,bed)));
        let flecks = mix(1.0,gravel,0.53 * mat + 0.42 * roots);
        // Preserve mineral variation on steep walls where the atlas clips easily.
        let contrast_gain = 0.86 + 0.68 * rock - 0.29 * cliff;
        let recess = mix(1.0, clamp(1.0 + (detail.contrast - 1.0) * contrast_gain,0.53,1.43),strength);
        surface.material.base_color = vec4(litter * flecks * recess, 1.0);
        surface.material.perceptual_roughness = weather_roughness * mix(broad_roughness, detail.orm.g, strength);
        if rainfall > 0.0 {
            let wet = rainfall * unshaded * (1.0 - bed) * strength;
            let film = wet * smoothstep(0.83,0.99,n.y) * (1.0 - smoothstep(0.68,1.07,detail.contrast));
            surface.material.base_color = vec4(surface.material.base_color.rgb *
                (1.0 - 0.19 * wet - 0.13 * film),1.0);
            surface.material.perceptual_roughness = mix(surface.material.perceptual_roughness,
                0.43, film);
        }
        // The atlas packs millimetre-scale pits. Once several glints fit in
        // one pixel, widen the highlight instead of outlining every pit.
        let unresolved = smoothstep(0.003,0.033,footprint);
        let rough_floor = mix(0.36,0.56,unresolved) + 0.07 * mat;
        surface.material.perceptual_roughness = max(surface.material.perceptual_roughness, rough_floor);
        surface.diffuse_occlusion *= mix(1.0, detail.orm.r, strength * 0.44 * ao);
        if mat > 0.0 && ao > 0.0 && ground_mask.b > 0.65 {
            let grass = smoothstep(0.65,0.98,ground_mask.b) * smoothstep(0.06,0.64,unshaded)
                * (1.0 - smoothstep(0.04,0.58,bed));
            let shade = root_contact(world_pos.xz,footprint) * grass * mat * ao;
            surface.material.base_color = vec4(surface.material.base_color.rgb * (1.0 - shade),1.0);
        }
        let slope = (0.86 + 0.28 * cliff + 0.12 * mat) * detail.slope * (1.0 - 0.42 * unresolved)
            + transpose(TURN) * grit.slope * (0.29 * mat + 0.16 * roots);
        surface.N = normalize(broad_normal + strength * (east * slope.x + south * slope.y));
    }
    surface.material.base_color = vec4(surface.material.base_color.rgb * (1.0 - 0.33 * tide), 1.0);
    // Tight contact near a raised bed even when the sun shadow falls away.
    let frame = smoothstep(0.49,0.99,bed);
    var color = surface.material.base_color.rgb * (1.0 - 0.44 * frame);
    let middle = smoothstep(13.0,61.0,range);
    if middle > 0.0 {
        let distant_mix = max(1.0 - reach, middle * (1.0 - strength));
        let turf = leaf * (1.0 - rock);
        var distant = vec3(0.0);
        if distant_mix > 0.0 {
            // The canopy footprint survives the end of the sun's shadow cascades.
            // Dry shoulders separate exposed ground from cooler grass in hollows.
            // The near blades share a periodic clumping function. At island
            // scale that would stamp rows of yellow circles across the valley.
            // Vary meadow colour over several catchments instead, following the
            // underlying soil, contour lines and the edge of the woodland.
            var straw = dry;
            if turf > 0.0 && reach < 1.0 {
                let basin = sky_noise(world_pos.xz * 0.026 + vec2(-0.062,0.037)*world_pos.y);
                let field = sky_noise(TURN * world_pos.xz * 0.109 + vec2(basin,land.g)*1.72);
                let aridity = 0.56 * basin + 0.38 * field + 0.06 * dry
                    - 0.17 * understory + 0.38 * (land.r - land.g);
                straw = mix(dry,smoothstep(0.35,0.79,aridity),smoothstep(0.0,0.28,1.0-reach));
            }
            let ochre = mix(vec3(0.30,0.46,0.43),vec3(0.91,0.74,0.40),straw);
            let forest = mix(land,soil,0.81) * (1.0 - 0.61 * understory);
            // The sun reaches the smooth terrain behind the jutting beds even
            // beyond the last cascade. Carry weathered talus into these gaps
            // instead of exposing a bright strip of hillside under each ledge.
            let talus = smoothstep(0.025,0.24,1.0-n.y + 0.085*slip)
                * smoothstep(19.0,54.0,world_pos.y) * (1.0 - 0.68*leaf);
            let shale = mix(vec3(0.078,0.086,0.096),vec3(0.176,0.142,0.109),
                smoothstep(-1.2,1.2,slip+0.47*fold));
            distant = mix(forest * mix(vec3(1.0),ochre,turf),shale,0.74 * talus);
        }
        var relief_delta = vec2(0.0);
        let resolved = 1.0 - smoothstep(0.35,1.74,footprint);
        if cliff < 1.0 && resolved > 0.0 {
            // Use gravel on exposed shelves, retaining the meadow on flats.
            // Blend samples so a sharp change of grade cannot smear either.
            var bank: Contact;
            if rock < 1.0 {
                bank = atlas_contact(vec2(1.0,0.0),bank_uv,bank_dx,bank_dy,false);
            }
            if rock > 0.0 {
                let scree = atlas_contact(vec2(0.0,3.0),scree_uv,scree_dx,scree_dy,false);
                bank = blend_contact(bank,scree,rock);
            }
            if distant_mix > 0.0 {
                let carpet = (bank.contrast - 1.0) * resolved * (1.0 - cliff);
                distant *= clamp(1.0 + 0.95 * carpet,0.49,1.59);
                distant *= mix(vec3(1.0),vec3(1.17,1.08,0.82),turf * smoothstep(0.04,0.41,carpet));
            }
            relief_delta += transpose(TURN) * bank.slope * (0.63 * resolved * (1.0 - cliff));
        }
        if cliff > 0.0 && resolved > 0.0 {
            let ledges = wall_contact(ledge,ledge_dx,ledge_dy,wall_n,wall_east,wall_south,false);
            // Cold fissures, warmer ledge faces and pockets of vegetation
            // on the shelves. Keep paths and the pale summit visible.
            var block = ledges.contrast - 1.0;
            let joint_weight = 1.0 - smoothstep(0.13,0.55,footprint);
            if joint_weight > 0.0 {
                let faults = wall_contact(joint,joint_dx,joint_dy,wall_n,wall_east,wall_south,false);
                block = mix(block,faults.contrast - 1.0,0.39 * joint_weight);
                relief_delta += faults.slope * (0.69 * joint_weight * cliff);
            }
            if distant_mix > 0.0 {
                let crack = 1.0 - smoothstep(-0.48,-0.03,block + 0.07 * strata_wave);
                let lichen = smoothstep(0.47,0.82,n.y) * smoothstep(0.05,0.39,grass_variation - block)
                    * (1.0 - smoothstep(72.0,119.0,world_pos.y));
                let granite = mix(vec3(0.087,0.101,0.119),vec3(0.244,0.201,0.155),
                    smoothstep(-0.37,0.40,block + 0.063 * strata_wave + 0.08 * fold));
                let outcrop = mix(granite,vec3(0.089,0.118,0.048),lichen*0.61);
                let strata_tint = mix(land,outcrop,1.0 - 0.16 * stain) * strata * (1.0 - 0.46 * crack);
                distant = mix(distant,strata_tint,cliff * resolved);
            }
            relief_delta += ledges.slope * (cliff * 0.74 * resolved);
        }
        // At grazing angles the contact atlas can disappear well before the
        // distance cutoff. Let the larger beds fill that interval as well.
        if distant_mix > 0.0 {
            color = mix(color,distant,distant_mix);
        }
        surface.N = normalize(surface.N + middle * (east * relief_delta.x + south * relief_delta.y));
    }
    // Keep the low banks cool and the ridgeline dry. Use the same pigment
    // at all view distances, including the gaps between the near blades.
    let hillside = smoothstep(-0.63,0.84,patches+0.64*grass_variation+0.65*n.x-0.82*understory);
    let glaze_turf = mix(vec3(0.58,0.68,0.81),vec3(1.04,0.89,0.62),hillside);
    color *= mix(vec3(1.0),glaze_turf,leaf*(1.0-rock)*(1.0-tide));
    surface.material.base_color = vec4(color,1.0);
    surface.diffuse_occlusion *= (1.0 - 0.37 * understory) * (1.0 - 0.68 * frame * ao);
    surface.diffuse_occlusion *= mix(1.0, mix(0.86, 1.0, clamp(n.y, 0.0, 1.0)), ao * 0.65);
    // PAVILION_XZ and the post footprint also drive the grass clearing.
    let yard = world_pos.xz - vec2(95.0,185.0);
    let outside = abs(yard) - vec2(3.8,3.1);
    let verge = max(outside.x,outside.y);
    if verge < 0.30 {
        let flag = pavilion_stone(yard,world_dx.xz,world_dy.xz,footprint);
        let floor_weight = 1.0 - smoothstep(-0.14,0.22,verge+0.12*flag.chip);
        let floor_normal = normalize(n + east*flag.slope.x + south*flag.slope.y);
        surface.N = normalize(mix(surface.N,floor_normal,floor_weight));
        surface.material.base_color = vec4(mix(color,flag.color,floor_weight),1.0);
        surface.material.perceptual_roughness = mix(surface.material.perceptual_roughness,
            0.71+0.18*flag.mortar,floor_weight);
        // Contact under the fixed timber trestles and granite shoes of
        // hearth_pavilion.glb. Keep moveable nests out of this mask.
        let post = length(abs(yard) - vec2(3.45,2.84));
        let bench = vec2(abs(yard.x)-3.12,yard.y+0.39);
        let foot = length(abs(bench)-vec2(0.205,0.97));
        let seat = length(max(abs(bench)-vec2(0.22,1.08),vec2(0.0)));
        let contact = max(0.79 * (1.0-smoothstep(0.28,0.79,post)),
            0.49 * (1.0-smoothstep(0.04,0.24,foot)) + 0.32 * (1.0-smoothstep(0.0,0.65,seat)));
        let light = (1.0-contact*ao) * (1.0-0.49*flag.mortar*ao);
        surface.diffuse_occlusion = mix(surface.diffuse_occlusion,vec3(light),floor_weight);
    }
} @else {
@if(VERTEX_COLORS) {
    // Loose glTF stones carry baked cavity shade and a cylindrical UV.
    // Fractured cliff blocks instead carry linear reflectance and spray
    // proximity. Both use the same geological atlas in metres.
    let pos = in.world_position.xyz;
    let n = normalize(surface.world_normal);
    let top = smoothstep(0.34,0.86,abs(n.y));
    let p = vec3(pos.x + 0.12*pos.y, pos.y*1.16 - 0.10*pos.x + 0.07*pos.z,
        pos.z - 0.16*pos.y);
    let weather = sky_noise(p.xz * 0.54 + p.y*vec2(-0.54,0.37));
    let warp = sky_noise(p.xz*1.78 + p.y*vec2(0.48,1.11));
@if(VERTEX_UVS_A) {
    let spray = 0.0;
    let seam_scale = 0.81;
    let chip_scale = 3.72;
    let matrix = mix(vec3(0.055,0.065,0.086),vec3(0.145,0.124,0.102),
        smoothstep(0.16,0.83,weather*0.77 + warp*0.23));
    let tint = in.color.rgb * matrix;
} @else {
    let spray = in.color.a;
    let seam_scale = 0.214;
    let chip_scale = 1.36;
    let tint = in.color.rgb;
}
    // Let bedding drift across adjacent columns without shearing the grain.
    let cut = p * seam_scale + vec3(0.135*weather,0.042*warp,0.108*weather);
    let dx = dpdx(cut);
    let dy = dpdy(cut);
    let pos_dx = dpdx(pos);
    let pos_dy = dpdy(pos);
    let pixel = max(length(pos_dx),length(pos_dy));
    let east = normalize(vec3(1.0,0.0,0.0) - n*n.x + vec3(0.0,0.0,0.0003));
    let south = cross(east,n);
    var stone: Contact;
    if top > 0.0 {
        stone = contact_tap(vec2(0.0,2.0),cut.xz,dx.xz,dy.xz);
        stone.slope = vec2(dot(stone.slope,east.xz),dot(stone.slope,south.xz));
    }
    if top < 1.0 {
        let wall = wall_contact(cut,dx,dy,n,east,south,true);
        stone = blend_contact(wall,stone,top);
    }
    // Turn the finer cleavage across the main beds. The second projection
    // covers the soft tile borders of the first, including on dry pillars.
    let visible = 1.0 - smoothstep(0.012,0.076,pixel);
    var grit = 0.0;
    var pits = vec2(0.0);
    if visible > 0.0 {
        let q = wall_frame(pos) * chip_scale + vec3(0.37,0.13,0.72);
        let qx = wall_frame(pos_dx) * chip_scale;
        let qy = wall_frame(pos_dy) * chip_scale;
        let e = wall_frame(east);
        let s = wall_frame(south);
        var flake: Contact;
        if top < 1.0 {
            flake = wall_contact(q,qx,qy,wall_frame(n),e,s,false);
        }
        if top > 0.0 {
            var crust = atlas_contact(vec2(3.0,1.0),q.xz,qx.xz,qy.xz,false);
            crust.slope = vec2(dot(crust.slope,e.xz),dot(crust.slope,s.xz));
            flake = blend_contact(flake,crust,top);
        }
        grit = visible * (flake.contrast-1.0);
        pits = flake.slope * visible;
    }
    let stain = smoothstep(0.21,0.82,weather + 0.29*(warp-0.5));
    let joint = 1.0 - smoothstep(0.52,0.91,stone.contrast+0.061*warp);
    let bedding = pos.y + pos.x*0.17 - pos.z*0.13 + 0.21*weather + 0.057*warp;
    let mineral = (1.0 - smoothstep(0.009,0.041+pixel,abs(fract(bedding*0.68)-0.5)))
        * stain * (1.0-smoothstep(0.014,0.083,pixel));
    let facet = tint * mix(vec3(0.58,0.71,0.83),vec3(1.16,1.04,0.92),stain);
    let specks = smoothstep(0.84,1.05,warp + 0.32*grit + 0.14*stone.contrast);
    let rock = facet + vec3(0.074,0.065,0.05)*mineral + vec3(0.063,0.073,0.041)*specks;
    let rain = 1.0 - smoothstep(0.66,0.99,surface.material.perceptual_roughness);
    let wet = max(spray * (0.82+0.18*warp),rain*0.77);
    // Patchy growth follows the fractures onto shoulders, leaving dry crowns
    // bare. Spray sustains a darker moss below the lip of each fall.
    let cap = smoothstep(0.28,0.85,n.y) * (1.0-smoothstep(69.0,119.0,pos.y));
    let growth = 0.53*weather + 0.37*warp + 0.18*grit + 0.13*joint + 0.12*spray;
    // The base of each gorge is scoured clean at its pool elevation
    // (CHUTES in island/falls.rs). Keep a ragged moss line above it.
    let pool_y = select(19.16,select(29.75,47.35,pos.z < -166.0),pos.z < -128.0);
    let splash = spray * (1.0 - smoothstep(0.18,1.65,
        pos.y-pool_y+0.49*(warp-0.5)+0.38*grit));
@if(VERTEX_UVS_A) {
    // Broken cushions on upward faces, with pale lichen at the dry edge.
    let close = top * (1.0 - smoothstep(0.003,0.016,pixel));
    var tuft = 0.0;
    if close > 0.0 {
        let grain = atlas_contact(vec2(1.0,1.0),TURN * pos.xz * 8.7,
            TURN * pos_dx.xz * 8.7,TURN * pos_dy.xz * 8.7,false);
        tuft = (grain.contrast - 1.0) * close;
        let curl = transpose(TURN) * grain.slope;
        pits += vec2(dot(curl,east.xz),dot(curl,south.xz)) * close;
    }
    let fleece = smoothstep(0.33,0.85,n.y + 0.21*grit + 0.36*(warp-0.5));
    let mat = fleece * smoothstep(0.32,0.65,growth + 0.11*joint + 0.29*tuft);
    let lichen = smoothstep(0.79,1.19,warp + 0.43*grit + 0.21*tuft) * (1.0 - mat);
    let moss = mix(vec3(0.012,0.026,0.009),vec3(0.098,0.136,0.029),
        smoothstep(0.31,0.91,growth + 0.34*grit + 0.5*tuft)) * in.color.rgb * (1.0 - 0.27*wet);
    let glaze = mix(vec3(1.0),vec3(1.59,1.74,1.03),lichen);
} @else {
    let mat = cap * smoothstep(0.41,0.68,growth) * (1.0-0.95*splash);
    let moss = mix(vec3(0.031,0.061,0.017),vec3(0.162,0.189,0.056),stain) * (1.0 - 0.29*wet);
    let glaze = mix(vec3(1.0),vec3(0.46,0.66,0.74),splash);
}
    let relief = clamp(1.0 + 1.14*(stone.contrast-1.0) + 0.76*grit,0.34,1.92);
    let granite = mix(rock*glaze*(1.0-0.49*wet),moss,0.89*mat);
    surface.material.base_color = vec4(granite*relief*(1.0-0.41*joint),1.0);
    let slick = clamp(0.46 + 0.21*joint + 0.27*grit,0.32,0.64);
    surface.material.perceptual_roughness = mix(0.84,mix(0.29,slick,splash),wet*(1.0-0.84*mat));
    surface.diffuse_occlusion *= mix(1.0,stone.orm.r*(1.0-0.45*joint),terrain_tuning.x);
    let gain = (0.94+0.66*visible) * (1.0-smoothstep(0.12,0.57,pixel));
    let grain = stone.slope*(1.0-0.28*visible) + pits*(0.53 + 0.20*splash);
    surface.N = normalize(n + gain*(grain.x*east + grain.y*south));
@if(!VERTEX_UVS_A) {
    // Light reflected off the scree reaches the front of exposed rock.
    // Use the real sun colour and exposure so the shaded faces lose their
    // warmth in storms and at night. Retain deep joints and wet recesses.
    if lights.n_directional_lights > 0u {
        let sun = lights.directional_lights[0];
        let shade = 1.0 - smoothstep(0.0,0.54,dot(surface.N,sun.direction_to_light));
        let exposed = smoothstep(-0.66,0.18,n.y) * (1.0-0.74*joint) * (1.0-0.56*spray);
        let reflected = mix(vec3(0.89,0.94,1.0),vec3(1.0,0.82,0.64),stain);
        bounce = surface.material.base_color.rgb * reflected * sun.color.rgb * view.exposure
            * (0.045 * shade * exposed * (0.68 + 0.56*weather));
    }
}
}
}
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, apply_pbr_lighting(surface) + vec4(bounce,0.0));
    return out;
}
