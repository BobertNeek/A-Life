#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::view,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var pigment: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var pigment_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var relief: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var relief_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var contact_pigment: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(105) var contact_pigment_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(106) var contact_normal: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(107) var contact_normal_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(108) var contact_roughness: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(109) var contact_roughness_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(110) var<uniform> terrain_tuning: vec4<f32>;

@group(#{MATERIAL_BIND_GROUP}) @binding(111) var ground: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(112) var ground_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(113) var<uniform> bounds: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(114) var garden_cover: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(115) var garden_sampler: sampler;

const TURN: mat2x2<f32> = mat2x2<f32>(
    vec2(0.798636, 0.601815), vec2(-0.601815, 0.798636),
);

struct Contact {
    contrast: f32,
    slope: vec2<f32>,
    orm: vec3<f32>,
}

// Each atlas slot has an authored border. Mirror within the inset interior and
// supply unwrapped gradients so that folds cannot select a different mip.
fn contact_tap(slot: vec2<f32>, p: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> Contact {
    let fold = fract(p * 0.5) * 2.0 - 1.0;
    let sign = select(vec2(1.0), vec2(-1.0), fold > vec2(0.0));
    let scale = 0.216;
    let uv = slot * 0.25 + 0.017 + (1.0 - abs(fold)) * scale;
    let gx = dx * sign * scale;
    let gy = dy * sign * scale;
    let dye = textureSampleGrad(contact_pigment, contact_pigment_sampler, uv, gx, gy).rgb;
    let bump = textureSampleGrad(contact_normal, contact_normal_sampler, uv, gx, gy).xy;
    let orm = textureSampleGrad(contact_roughness, contact_roughness_sampler, uv, gx, gy).rgb;
    // The contact atlas is a high-pass dye over sRGB 199. Recover its contrast
    // in linear light without blending in the neutral atlas background.
    let contrast = clamp(dot(dye, vec3(0.2126, 0.7152, 0.0722)) / 0.571, 0.63, 1.45);
    let normal_fade = smoothstep(vec2(0.0), vec2(0.08), 1.0 - abs(fold))
        * smoothstep(vec2(0.0), vec2(0.08), abs(fold));
    return Contact(contrast, (bump * 2.0 - 1.0) * sign * normal_fade, orm);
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

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in, front);
#ifdef VERTEX_UVS_B
    let land = textureSample(pigment, pigment_sampler, in.uv_b).rgb;
    let world_pos = in.world_position.xyz;
    // The distant meshes use the catchment map directly. Return to that
    // pigment before exchanging chunks, including when viewed from above.
    let range = distance(view.world_position,world_pos);
    let near = 1.0 - smoothstep(33.0,94.0,range);
    let unshaded = textureSample(ground, ground_sampler, (world_pos.xz - bounds.xy)/bounds.zw).a;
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
    let relief_normal = textureSample(relief, relief_sampler, in.uv_b).rgb * 2.0 - 1.0;
    let n = normalize(surface.world_normal);
    let east = normalize(vec3(1.0, 0.0, 0.0) - n * n.x + vec3(0.0, 0.0, 0.001));
    let south = cross(east, n);
    let broad_normal = normalize(n * relief_normal.z + east * relief_normal.x + south * relief_normal.y);
    surface.material.base_color = vec4(geographic, 1.0);
    surface.N = broad_normal;

    // The small warp breaks up mirror seams in the contact atlas. Anchor
    // it to world space so this texture stays put when the camera moves.
    let p = world_pos.xz / 3.85 + vec2(patches,grass_variation) * 0.05;
    let dx = dpdx(p);
    let dy = dpdy(p);
    let cliff = smoothstep(0.22, 0.58, 1.0 - n.y);
    let horiz = (world_pos.x * abs(n.z) + world_pos.z * abs(n.x)) / (abs(n.x) + abs(n.z) + 1e-4);
    let p_wall = vec2(horiz, world_pos.y * 1.15) / 4.7;
    let dx_wall = dpdx(p_wall);
    let dy_wall = dpdy(p_wall);
    let p_rock = mix(p, p_wall, cliff);
    let dx_rock = mix(dx, dx_wall, cliff);
    let dy_rock = mix(dy, dy_wall, cliff);
    let foot_xz = 3.85 * max(length(dx), length(dy));
    let foot_wall = 4.7 * max(length(dx_wall), length(dy_wall));
    let footprint = mix(foot_xz, foot_wall, cliff);
    let strength = near * (1.0 - smoothstep(0.029, 0.19, footprint));
    let greenery = max(geographic.g - geographic.r, 0.0);
    let rock = smoothstep(0.10, 0.30, 1.0 - n.y - greenery * 0.6);
    let broad_roughness = mix(0.84, 0.68, rock);
    let tide = (1.0 - smoothstep(0.11, 1.1, world_pos.y)) * (1.0 - rock);
    let weather_roughness = mix(surface.material.perceptual_roughness, 0.38, tide);
    surface.material.perceptual_roughness = weather_roughness * broad_roughness;
    // Subtle world-space geological rock strata on steep cliffs so vertical faces
    // stay crisp and banded even beyond close-detail fade range.
    let strata_wave = sin(world_pos.y * 1.65 + sin(world_pos.x * 0.19 + world_pos.z * 0.17) * 1.45)
        + 0.45 * sin(world_pos.y * 3.7 + world_pos.x * 0.11 - world_pos.z * 0.13);
    let strata = mix(1.0, clamp(0.92 + 0.11 * strata_wave, 0.78, 1.12), cliff * rock);
    let ao = clamp(terrain_tuning.x, 0.0, 1.0);
    if strength > 0.0 {
        let noise = sin(dot(world_pos.xz, vec2(0.141, 0.063))
                        + 0.7 * sin(dot(world_pos.xz, vec2(0.058, -0.091))));
        // When the high-frequency layer is below pixel scale, the base
        // substrate alone describes the visible topography.
        let weight = (0.5 + 0.35 * noise) * (1.0 - smoothstep(0.019,0.044,footprint));
        // Slope and geographic pigment are continuous across triangles. Blend
        // the two substrates independently of the flat per-face atlas ID, using
        // single-tap wall projection on steep cliff faces to avoid UV stretching.
        var detail: Contact;
        if rock <= 0.0 {
            detail = contact_pair(vec2(0.0, 0.0), vec2(2.0, 0.0), p, dx, dy, weight);
        } else if rock >= 1.0 {
            detail = contact_pair(vec2(3.0, 1.0), vec2(0.0, 2.0), p_rock, dx_rock, dy_rock, weight);
        } else {
            detail = blend_contact(
                contact_pair(vec2(0.0, 0.0), vec2(2.0, 0.0), p, dx, dy, weight),
                contact_pair(vec2(3.0, 1.0), vec2(0.0, 2.0), p_rock, dx_rock, dy_rock, weight), rock);
        }
        // Let the edge of each patch follow the clover and the compressed
        // ground between plants. Fine grit remains visible through the gaps.
        let mat = leaf * (1.0 - rock) * strength;
        let roots = (1.0 - smoothstep(0.68,0.994,detail.contrast + 0.105 * patches
            - 0.117 * dry - 0.33 * understory - 0.68 * bed)) * mat;
        let grain = 1.0 - smoothstep(0.008,0.022,footprint);
        var grit = Contact(1.0,vec2(0.0),vec3(1.0));
        if grain > 0.0 && mat > 0.0 {
            let grit_uv = TURN * p * 3.24;
            let fine_detail = contact_tap(vec2(1.0,1.0),grit_uv,TURN * dx * 3.24,TURN * dy * 3.24);
            grit = blend_contact(grit,fine_detail,grain);
        }
        let gravel = clamp(1.0 + 2.7 * (grit.contrast - 1.0),0.48,1.72);
        let humus = mix(vec3(0.043,0.021,0.010),vec3(0.139,0.079,0.030),dry);
        // Separate the yellow-green ridges of moss from dark soil below.
        // Modulate pigment independently of the surface's geometric normal.
        let tips = smoothstep(1.03,1.34,detail.contrast) * mat;
        let vegetation = geographic * strata * mix(vec3(1.0),vec3(1.21,1.14,0.78),tips);
        let litter = mix(vegetation,humus, max(0.78 * roots, smoothstep(0.08,0.87,bed)));
        let flecks = mix(1.0,gravel,(0.26 * mat + 0.65 * roots));
        let recess = mix(1.0, clamp(detail.contrast * 1.58 - 0.58,0.36,1.54),strength);
        surface.material.base_color = vec4(litter * flecks * recess, 1.0);
        surface.material.perceptual_roughness = weather_roughness * mix(broad_roughness, detail.orm.g, strength);
        surface.diffuse_occlusion *= mix(1.0, detail.orm.r, strength * 0.65 * ao);
        let slope = 1.21 * detail.slope + transpose(TURN) * grit.slope * (0.34 * mat + 0.61 * roots);
        surface.N = normalize(broad_normal + strength * (east * slope.x + south * slope.y));
    } else if cliff * rock > 0.0 {
        surface.material.base_color = vec4(geographic * strata, 1.0);
    }
    surface.material.base_color = vec4(surface.material.base_color.rgb * (1.0 - 0.33 * tide), 1.0);
    // Tight contact near a raised bed even when the sun shadow falls away.
    let frame = smoothstep(0.49,0.99,bed);
    surface.material.base_color = vec4(mix(land,surface.material.base_color.rgb * (1.0 - 0.44 * frame),near),1.0);
    surface.diffuse_occlusion *= mix(1.0,(1.0 - 0.37 * understory) * (1.0 - 0.68 * frame * ao),near);
    surface.diffuse_occlusion *= mix(1.0, mix(0.86, 1.0, clamp(n.y, 0.0, 1.0)), ao * 0.65);
#endif
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, apply_pbr_lighting(surface));
    return out;
}
