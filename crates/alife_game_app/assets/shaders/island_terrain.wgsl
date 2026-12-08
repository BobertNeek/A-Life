#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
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
    var b = contact_tap(slot_b, TURN * p * 1.63 + vec2(0.37, 1.16),
        TURN * dx * 1.63, TURN * dy * 1.63);
    b.slope = transpose(TURN) * b.slope;
    return blend_contact(a, b, w);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in, front);
#ifdef VERTEX_UVS_B
    let geographic = textureSample(pigment, pigment_sampler, in.uv_b).rgb;
    let relief_normal = textureSample(relief, relief_sampler, in.uv_b).rgb * 2.0 - 1.0;
    let n = normalize(surface.world_normal);
    let east = normalize(vec3(1.0, 0.0, 0.0) - n * n.x + vec3(0.0, 0.0, 0.001));
    let south = cross(east, n);
    let broad_normal = normalize(n * relief_normal.z + east * relief_normal.x + south * relief_normal.y);
    surface.material.base_color = vec4(geographic, 1.0);
    surface.N = broad_normal;

    let world_pos = in.world_position.xyz;
    let p = world_pos.xz / 4.7;
    let dx = dpdx(p);
    let dy = dpdy(p);
    let footprint = 4.7 * max(length(dx), length(dy));
    let strength = 1.0 - smoothstep(0.025, 0.22, footprint);
    let greenery = max(geographic.g - geographic.r, 0.0);
    let rock = smoothstep(0.10, 0.30, 1.0 - n.y - greenery * 0.6);
    let broad_roughness = mix(0.84, 0.65, rock);
    let weather_roughness = surface.material.perceptual_roughness;
    surface.material.perceptual_roughness = weather_roughness * broad_roughness;
    if strength > 0.0 {
        let noise = sin(dot(world_pos.xz, vec2(0.141, 0.063))
                        + 0.7 * sin(dot(world_pos.xz, vec2(0.058, -0.091))));
        let weight = 0.5 + 0.35 * noise;
        // Slope and geographic pigment are continuous across triangles. Blend
        // the two substrates independently of the flat per-face atlas ID.
        var detail: Contact;
        if rock <= 0.0 {
            detail = contact_pair(vec2(0.0, 0.0), vec2(2.0, 0.0), p, dx, dy, weight);
        } else if rock >= 1.0 {
            detail = contact_pair(vec2(3.0, 1.0), vec2(0.0, 2.0), p, dx, dy, weight);
        } else {
            detail = blend_contact(
                contact_pair(vec2(0.0, 0.0), vec2(2.0, 0.0), p, dx, dy, weight),
                contact_pair(vec2(3.0, 1.0), vec2(0.0, 2.0), p, dx, dy, weight), rock);
        }
        surface.material.base_color = vec4(geographic * mix(1.0, detail.contrast, strength * 0.64), 1.0);
        surface.material.perceptual_roughness = weather_roughness * mix(broad_roughness, detail.orm.g, strength);
        surface.diffuse_occlusion *= mix(1.0, detail.orm.r, strength * 0.65);
        surface.N = normalize(broad_normal + strength * 0.48
            * (east * detail.slope.x + south * detail.slope.y));
    }
#endif
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, apply_pbr_lighting(surface));
    return out;
}
