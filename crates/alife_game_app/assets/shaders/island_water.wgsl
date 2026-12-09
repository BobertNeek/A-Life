#import bevy_pbr::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    forward_io::{VertexOutput, FragmentOutput},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT,
}

struct IslandWaterUniform {
    // xy = shore UV origin world XZ, zw = shore UV world span XZ
    origin_span: vec4<f32>,
    // x = animation phase (radians), y = wave strength, z = ripple strength, w = ripple scale (1/metres)
    wave_params: vec4<f32>,
    // rgb = linear breaking foam color, a = max foam blend
    foam_color: vec4<f32>,
    // x = shallow depth normalization (metres), y = shore distance normalization (metres), z = river flow speed, w = unused
    field_params: vec4<f32>,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> water: IslandWaterUniform;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var shore_sdf_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var shore_sdf_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var ripple_normal_texture: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var ripple_normal_sampler: sampler;

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    let d = dot(p3, p3.yzx + vec3<f32>(33.33));
    let shifted = p3 + vec3<f32>(d);
    return fract((shifted.xx + shifted.yz) * shifted.zy);
}

// 3-tap hexagonal stochastic texture sampling with continuous screen-space derivatives
// so tile borders never produce visible grid repetition or mip seams.
fn sample_hex_normal(
    uv: vec2<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>,
) -> vec3<f32> {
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
    // Sharpen weights slightly while preserving smooth blending across hex boundaries.
    w = pow(max(w, vec3<f32>(0.0001)), vec3<f32>(2.0));
    w = w / (w.x + w.y + w.z);

    let o1 = hash22(v1);
    let o2 = hash22(v2);
    let o3 = hash22(v3);

    let n1 = textureSampleGrad(ripple_normal_texture, ripple_normal_sampler, uv + o1, duv_dx, duv_dy).xyz * 2.0 - 1.0;
    let n2 = textureSampleGrad(ripple_normal_texture, ripple_normal_sampler, uv + o2, duv_dx, duv_dy).xyz * 2.0 - 1.0;
    let n3 = textureSampleGrad(ripple_normal_texture, ripple_normal_sampler, uv + o3, duv_dx, duv_dy).xyz * 2.0 - 1.0;

    return normalize(n1 * w.x + n2 * w.y + n3 * w.z);
}

@fragment
fn fragment(
    vertex_output: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    let v_in = vertex_output;
    var pbr_input = pbr_input_from_standard_material(v_in, is_front);

    let phase = water.wave_params.x;
    let wave_strength = water.wave_params.y;
    let ripple_strength = water.wave_params.z;
    let ripple_scale = water.wave_params.w;

    let world_xz = v_in.world_position.xz;
    let sdf_uv = clamp((world_xz - water.origin_span.xy) / water.origin_span.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let sdf = textureSample(shore_sdf_texture, shore_sdf_sampler, sdf_uv);

    let depth_m = sdf.r * water.field_params.x;
    let shore_dist_m = sdf.g * water.field_params.y;
    let raw_grad = sdf.ba * 2.0 - 1.0;
    let grad_len = length(raw_grad);
    let shore_dir = select(vec2<f32>(0.0, 1.0), raw_grad / grad_len, grad_len > 0.05);

    // Near-shore wave envelope: waves organize and compress as they approach dry land.
    let near_shore = 1.0 - smoothstep(10.0, 48.0, shore_dist_m);
    let shallow_band = 1.0 - smoothstep(0.15, 7.5, depth_m);
    let shore_envelope = near_shore * (0.25 + 0.75 * shallow_band);

    // Lateral break-up along the shoreline so wave trains bend naturally rather than pulsing uniformly.
    let along_shore = vec2<f32>(-shore_dir.y, shore_dir.x);
    let lateral = dot(world_xz, along_shore);
    let bend = sin(lateral * 0.09 + world_xz.x * 0.03) * 0.85 + cos(lateral * 0.045 - world_xz.y * 0.025) * 0.55;

    // Wavelength compresses in shallower water (shoaling).
    let shoal_coord = shore_dist_m * (0.42 + 0.35 * shallow_band);
    let wave_arg = shoal_coord + phase * 1.65 + bend;
    let primary_wave = sin(wave_arg);
    let secondary_wave = sin(shoal_coord * 1.72 + phase * 2.25 - bend * 0.65);

    // Breaking foam crests right at the swash zone plus receding lace trails.
    let swash_zone = smoothstep(0.0, 0.09, depth_m) * (1.0 - smoothstep(0.35, 3.8, depth_m)) * near_shore;
    let crest = pow(max(0.0, primary_wave * 0.65 + secondary_wave * 0.35), 2.2);
    let outer_breaker = smoothstep(1.2, 6.5, shore_dist_m) * (1.0 - smoothstep(6.5, 20.0, shore_dist_m)) * near_shore;
    let breaker_line = pow(max(0.0, primary_wave), 4.0) * outer_breaker * 0.45;
    let lace = 0.55 + 0.45 * sin(world_xz.x * 0.53 + world_xz.y * 0.41 + phase * 0.7);
    let dynamic_foam = clamp((swash_zone * (0.30 + 0.70 * crest) + breaker_line) * lace * water.foam_color.a, 0.0, 0.88);

    // Subtle river flow drift along the inland channel (near_shore & shallow inland z in [-400, 200]).
    let river_flow = vec2<f32>(0.0, water.field_params.z) * (1.0 - smoothstep(8.0, 28.0, shore_dist_m));

    // Dual-layer hexagonal stochastic ripple normals so water never shows square tiling seams.
    let base_uv = world_xz * ripple_scale;
    let duv_dx = dpdx(base_uv);
    let duv_dy = dpdy(base_uv);

    let drift_a = (shore_dir * 0.055 + vec2<f32>(0.032, 0.021) + river_flow) * phase;
    let drift_b = (along_shore * 0.042 + vec2<f32>(-0.024, 0.037) + river_flow * 0.6) * phase;
    let ripple_a = sample_hex_normal(base_uv + drift_a, duv_dx, duv_dy);
    let ripple_b = sample_hex_normal(base_uv * 1.47 - drift_b, duv_dx * 1.47, duv_dy * 1.47);
    let ripple_n = normalize(vec3<f32>(
        (ripple_a.xy + ripple_b.xy) * 0.5 * ripple_strength,
        1.0,
    ));

    // Add gentle SDF wave-slope normal tilt perpendicular to shoreline.
    let wave_slope = (cos(wave_arg) * 0.75 + cos(shoal_coord * 1.72 + phase * 2.25 - bend * 0.65) * 0.35)
        * shore_envelope * wave_strength;
    let world_n = normalize(vec3<f32>(
        ripple_n.x + shore_dir.x * wave_slope,
        1.0,
        ripple_n.y + shore_dir.y * wave_slope,
    ));

    // Blend subtle sun-catching turquoise lift on wave fronts and matte whitewater on foam crests.
    let crest_tint = vec3<f32>(0.04, 0.12, 0.14) * max(0.0, primary_wave) * shore_envelope * 0.25;
    let base_rgb = pbr_input.material.base_color.rgb + crest_tint;
    pbr_input.material.base_color = vec4<f32>(
        mix(base_rgb, water.foam_color.rgb, dynamic_foam),
        pbr_input.material.base_color.a,
    );
    pbr_input.material.perceptual_roughness = mix(
        pbr_input.material.perceptual_roughness,
        0.78,
        dynamic_foam * 0.85,
    );
    pbr_input.N = normalize(mix(world_n, vec3<f32>(0.0, 1.0, 0.0), dynamic_foam * 0.55));

    var out: FragmentOutput;
    if (pbr_input.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        out.color = apply_pbr_lighting(pbr_input);
    } else {
        out.color = pbr_input.material.base_color;
    }
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
