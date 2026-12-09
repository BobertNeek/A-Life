#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    forward_io::{VertexOutput, FragmentOutput},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
}

struct IslandTerrainUniform {
    // xy = island world origin XZ, zw = island world span XZ
    origin_span: vec4<f32>,
    // x = detail tile frequency (1 / metres), y = ao strength, z = turf micro-detail strength, w = detail flags (bit 0 = albedo, bit 1 = normal)
    detail_params: vec4<f32>,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> terrain: IslandTerrainUniform;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var terrain_ao_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var terrain_ao_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var detail_albedo_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var detail_albedo_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(105) var detail_normal_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(106) var detail_normal_sampler: sampler;

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let d = dot(p3, p3.yzx + vec3<f32>(33.33));
    let shifted = p3 + vec3<f32>(d);
    return fract((shifted.xx + shifted.yz) * shifted.zy);
}

struct HexTap {
    o1: vec2<f32>,
    o2: vec2<f32>,
    o3: vec2<f32>,
    w: vec3<f32>,
}

fn hex_grid_weights(uv: vec2<f32>) -> HexTap {
    let skew = mat2x2<f32>(
        vec2<f32>(1.0, 0.0),
        vec2<f32>(-0.57735027, 1.15470054),
    );
    let skewed = skew * (uv * 3.4641016);
    let cell = floor(skewed);
    let local = fract(skewed);

    let v1 = cell;
    let v2 = cell + select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), local.x > local.y);
    let v3 = cell + vec2<f32>(1.0, 1.0);

    var w = select(
        vec3<f32>(1.0 - local.y, local.y - local.x, local.x),
        vec3<f32>(1.0 - local.x, local.x - local.y, local.y),
        local.x > local.y,
    );
    w = pow(max(w, vec3<f32>(0.0001)), vec3<f32>(2.5));
    w = w / (w.x + w.y + w.z);

    return HexTap(hash22(v1), hash22(v2), hash22(v3), w);
}

fn sample_hex_albedo(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>, h: HexTap) -> vec3<f32> {
    let c1 = textureSampleGrad(detail_albedo_texture, detail_albedo_sampler, uv + h.o1, duv_dx, duv_dy).rgb;
    let c2 = textureSampleGrad(detail_albedo_texture, detail_albedo_sampler, uv + h.o2, duv_dx, duv_dy).rgb;
    let c3 = textureSampleGrad(detail_albedo_texture, detail_albedo_sampler, uv + h.o3, duv_dx, duv_dy).rgb;
    return c1 * h.w.x + c2 * h.w.y + c3 * h.w.z;
}

fn sample_hex_normal(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>, h: HexTap) -> vec3<f32> {
    let n1 = textureSampleGrad(detail_normal_texture, detail_normal_sampler, uv + h.o1, duv_dx, duv_dy).xyz * 2.0 - 1.0;
    let n2 = textureSampleGrad(detail_normal_texture, detail_normal_sampler, uv + h.o2, duv_dx, duv_dy).xyz * 2.0 - 1.0;
    let n3 = textureSampleGrad(detail_normal_texture, detail_normal_sampler, uv + h.o3, duv_dx, duv_dy).xyz * 2.0 - 1.0;
    return normalize(n1 * h.w.x + n2 * h.w.y + n3 * h.w.z);
}

@fragment
fn fragment(
    vertex_output: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    let v_in = vertex_output;
    var pbr_input = pbr_input_from_standard_material(v_in, is_front);

    let world_xz = v_in.world_position.xz;
    let uv = world_xz * terrain.detail_params.x;
    let duv_dx = dpdx(uv);
    let duv_dy = dpdy(uv);
    let hex = hex_grid_weights(uv);

    let flags = u32(terrain.detail_params.w + 0.5);
    if (flags & 1u) != 0u {
        let detail_rgb = sample_hex_albedo(uv, duv_dx, duv_dy, hex);
        pbr_input.material.base_color = vec4<f32>(
            pbr_input.material.base_color.rgb * detail_rgb,
            pbr_input.material.base_color.a,
        );
    }

    if (flags & 2u) != 0u {
        let detail_n = sample_hex_normal(uv, duv_dx, duv_dy, hex);
        let n_geom = normalize(pbr_input.world_normal);
        let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n_geom.z) > 0.95);
        let tangent = normalize(cross(up_ref, n_geom));
        let bitangent = cross(n_geom, tangent);
        pbr_input.N = normalize(tangent * detail_n.x + bitangent * detail_n.y + n_geom * max(detail_n.z, 0.25));
    }

    // Sample startup-baked terrain horizon AO, cavity, turf mask, and macro variation.
    let ao_uv = clamp((world_xz - terrain.origin_span.xy) / terrain.origin_span.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let baked = textureSample(terrain_ao_texture, terrain_ao_sampler, ao_uv);
    let horizon_ao = mix(1.0, baked.r, terrain.detail_params.y);
    let cavity = baked.g;
    let turf_mask = baked.b;
    let macro_var = baked.a;

    // Ground valleys and crevices through diffuse occlusion + subtle cool valley tinting.
    pbr_input.diffuse_occlusion *= vec3<f32>(horizon_ao);
    pbr_input.specular_occlusion *= mix(1.0, horizon_ao, 0.65);

    // Subtle macro tonal variation + micro-turf blade grain on grassy slopes so meadows
    // stay visually rich beyond the batched grass culling distance.
    let macro_lift = 0.94 + macro_var * 0.12;
    let cavity_shade = 0.92 + cavity * 0.14;
    let blade_grain = (sin(world_xz.x * 4.3 + world_xz.y * 2.7) * cos(world_xz.x * 2.1 - world_xz.y * 5.1)) * 0.5;
    let turf_modulation = 1.0 + blade_grain * turf_mask * terrain.detail_params.z;

    pbr_input.material.base_color = vec4<f32>(
        pbr_input.material.base_color.rgb * macro_lift * cavity_shade * turf_modulation,
        pbr_input.material.base_color.a,
    );

    var out: FragmentOutput;
    if (pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr_input);
    } else {
        out.color = pbr_input.material.base_color;
    }
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
