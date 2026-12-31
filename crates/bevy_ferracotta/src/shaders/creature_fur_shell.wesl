import bevy_pbr::render::{
    forward_io::{Vertex, FragmentOutput},
    mesh_functions,
    skinning,
    mesh_view_bindings::{view, lights},
    pbr_functions::main_pass_post_lighting_processing,
    pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND},
    view_transformations::position_world_to_clip,
};

// Seamless directional combed fur-lock / feather-plume map:
//   R = tapered lock + guard-hair height [0..1]
//   G = per-lock tonal variation [0..1]
//   B = cross-lock normal slope [-1..1] mapped to [0..1]
//   A = macro clump envelope [0..1]
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var strand_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var strand_sampler: sampler;
// x = max fur length (m), y = tiling frequency, z = comb sweep droop, w = total shell layers
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> fur_params: vec4<f32>;
// x = feather_mode (0 = fur, 1 = feathers), y = tip_lightness, z = velvet_rim, w = density
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var<uniform> fur_style: vec4<f32>;
// Up to 8 face-feature clearance spheres in local mesh space: xyz = center, w = radius (0 = unused).
// Smoothly parts fur around eyes, noses & snouts so facial features stay crisp and unobstructed.
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var<uniform> face_clearance: array<vec4<f32>, 8>;

struct FurVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec4<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) local_position: vec3<f32>,
    @location(3) local_normal: vec3<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) color: vec4<f32>,
    @location(6) comb: vec3<f32>,
    @location(7) local_flow: vec3<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(105) var<uniform> tips: vec4<f32>;

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-8));
}

fn clearance_factor(local_p: vec3<f32>) -> f32 {
    var factor = 1.0;
    for (var i = 0u; i < 8u; i += 1u) {
        let sphere = face_clearance[i];
        if sphere.w > 0.001 {
            let d = length(local_p - sphere.xyz) / sphere.w;
            factor = min(factor, smoothstep(0.75, 1.55, d));
        }
    }
    return factor;
}

// Anatomical combing direction in local creature space: sweeps smoothly downward & tailward (+Z),
// flaring gently around flanks/cheeks so fur locks lay sleekly like a real mammal coat.
fn anatomical_comb_dir(local_p: vec3<f32>, local_n: vec3<f32>) -> vec3<f32> {
    let lift = smoothstep(0.17, 0.57, local_p.z);
    let cheek = smoothstep(0.72, 1.1, local_p.y);
    let side = clamp(local_p.x * 6.0, -1.0, 1.0);
    let base_flow = vec3<f32>(side * (0.12 + 0.78 * cheek), -0.86 + lift * 1.68, 0.52 + 0.28 * lift);
    let tang = base_flow - local_n * dot(base_flow, local_n);
    return unit(tang + vec3<f32>(0.0, -0.001, 0.001));
}

@vertex
fn vertex(raw: Vertex) -> FurVertexOutput {
    var out: FurVertexOutput;
    let instanced = fur_params.w < 0.0;
    let index = select(raw.instance_index, raw.instance_index >> 5u, instanced);
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, index);
@if(SKINNED) {
    let model = skinning::skin_model(in.joint_indices, in.joint_weights, index);
    let n = unit(skinning::skin_normals(model, in.normal));
} @else {
    let model = mesh_functions::get_world_from_local(index);
    let n = unit(mesh_functions::mesh_normal_local_to_world(in.normal, index));
}
    let world_p = mesh_functions::mesh_position_local_to_world(model, vec4<f32>(in.position, 1.0));

    let tag = mesh_functions::get_tag(index);
    let depth = select(f32(tag & 0xffffu) / max(f32(tag >> 16u), 1.0),
        f32((raw.instance_index & 31u) + 1u) / max(f32(tag), 1.0), instanced);
    let layer = clamp(depth, 0.04, 1.0);

    var mesh_fur_mask = 1.0;
@if(VERTEX_UVS_A) {
    // Negative v reserves a continuous grooming mask. Positive UVs are unmodified.
    mesh_fur_mask = clamp(1.0 + in.uv.y, 0.0, 1.0);
}
    let clear = clearance_factor(in.position) * mesh_fur_mask;
    let max_len = fur_params.x * clear;
    let droop = fur_params.z;

    let local_n = unit(in.normal);
    var local_comb = anatomical_comb_dir(in.position, local_n);
@if(VERTEX_UVS_B) {
    // Keep the comb tangent before rotating, or a degenerate fallback shrinks it.
    local_comb = unit(local_comb - local_n * dot(local_comb, local_n));
    local_comb = local_comb * cos(in.uv_b.y) + cross(local_n, local_comb) * sin(in.uv_b.y);
}
    out.local_flow = local_comb;
    let world_comb = unit((model * vec4<f32>(local_comb, 0.0)).xyz);
    let world_comb_t = unit(world_comb - n * dot(world_comb, n) + vec3<f32>(0.0, -0.001, 0.0));

    // Quadratic combed arc: inner shells stand plump, outer tips sweep sleekly downward & back.
    out.comb = world_comb_t;
    // Distance along the surface normal scales by |det| / |cofactor * n|, the
    // inverse-transpose reciprocal, so nonuniform scale cannot bulge the loft.
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let cof0 = cross(c1, c2);
    let det = dot(c0, cof0);
    let cof_n = length(cof0 * local_n.x + cross(c2, c0) * local_n.y + cross(c0, c1) * local_n.z);
    let n_scale = select(1.0, abs(det) / max(cof_n, 1e-10), cof_n > 1e-8 && abs(det) > 1e-10);
    let loft = max_len * layer * n_scale;
    let sweep = loft * (0.37 + 0.74 * layer) * droop;
    let offset = n * loft + world_comb_t * sweep;

    out.world_position = world_p + vec4<f32>(offset, 0.0);
    out.world_normal = n;
    out.local_position = in.position;
    out.local_normal = local_n;
    out.position = position_world_to_clip(out.world_position.xyz);
    // Pack layer in uv.x and face-clearance mask in uv.y so cleared areas discard cleanly!
    out.uv = vec2<f32>(layer, clear);
@if(VERTEX_COLORS) {
    out.color = in.color;
} @else {
    out.color = vec4<f32>(0.80, 0.55, 0.36, 1.0);
}
    return out;
}

// Consistent downward/tailward V-axis triplanar lookup so combed locks flow smoothly across every plane!
fn triplanar_strand(pos: vec3<f32>, blend: vec3<f32>, tiling: f32) -> vec4<f32> {
    // Explicit LOD: these calls follow a non-uniform discard, where implicit
    // derivatives are undefined. Skip near-zero axes (blend uses pow 5).
    var acc = vec4<f32>(0.0);
    if blend.x > 0.005 {
        acc += textureSampleLevel(strand_tex, strand_sampler, vec2<f32>(pos.z, -pos.y) * tiling, 0.0) * blend.x;
    }
    if blend.y > 0.005 {
        acc += textureSampleLevel(strand_tex, strand_sampler, vec2<f32>(pos.x, pos.z) * tiling, 0.0) * blend.y;
    }
    if blend.z > 0.005 {
        acc += textureSampleLevel(strand_tex, strand_sampler, vec2<f32>(pos.x, -pos.y) * tiling, 0.0) * blend.z;
    }
    return acc;
}

@fragment
fn fragment(in: FurVertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let layer = clamp(in.uv.x, 0.04, 1.0);
    let clear = clamp(in.uv.y, 0.0, 1.0);
    if clear < 0.12 {
        discard;
    }

    // Double-sided shells: back faces of open ears, wings and fins face away.
    let facing = select(-1.0, 1.0, is_front);
    let n = unit(in.world_normal) * facing;
    let local_n = unit(in.local_normal) * facing;
    let abs_n = abs(local_n);
    let n2 = abs_n * abs_n;
    let pow_n = n2 * n2 * abs_n;
    let blend = pow_n / max(pow_n.x + pow_n.y + pow_n.z, 1e-5);

    let tiling = fur_params.y;
    let density = fur_style.w;
    let feather_mode = fur_style.x;

    // Curve sample coordinates smoothly along the local comb direction so each lock visibly
    // arches downward & tailward across all 20 shells (zero felt-dot static on front-facing chests!).
    let local_comb = unit(in.local_flow);
    let curve_shift = -local_comb * (layer * layer * fur_params.x * clear * 0.21);
    let sample_pos = in.local_position + curve_shift;

    let s_lock = triplanar_strand(sample_pos, blend, tiling);
    let s_macro = triplanar_strand(sample_pos * 0.68 + vec3<f32>(0.17, 0.09, 0.23), blend, tiling);

    let strand_height = mix(
        s_lock.r * 0.86 + s_macro.a * 0.14,
        s_macro.r * 0.68 + s_lock.a * 0.32,
        feather_mode
    ) * min(1.0, clear * 2.4);

    // Crisp tapered hair tips with tight alpha transition so locks read as real fur, never mist.
    let threshold = pow(layer, 0.86) * mix(0.96, 0.58, density);
    let coverage = smoothstep(threshold - 0.068, threshold + 0.045, strand_height);
    if coverage < 0.16 {
        discard;
    }

    let pigment = in.color.rgb;

    // Warm subsurface root ambient occlusion -> sunlit guard-hair tips (warm rich shadows, not gray mud).
    let depth_t = pow(layer, 0.70);
    let warm_root = pigment * mix(vec3<f32>(0.66, 0.57, 0.52), vec3<f32>(1.0, 1.0, 1.0), depth_t);
    let tip_lift = 1.0 + fur_style.y * 0.20 * layer * layer;
    // Deepen valleys between overlapping fur locks so every combed tuft has crisp 3D depth.
    let lock_relief = mix(0.87, 1.10, smoothstep(0.18, 0.88, s_lock.a * 0.70 + s_macro.a * 0.30));
    let lock_tone = mix(0.84, 1.12, s_lock.g);
    let tip_mask = smoothstep(0.45, 0.98, layer + (s_macro.g - 0.5) * 0.48);
    let base_rgb = mix(warm_root * tip_lift, tips.rgb, tip_mask * mix(0.045, 0.64, feather_mode)) * lock_relief * lock_tone;

    // Perturb shading normal across each lock's cross-slope so front-facing fur locks catch directional light!
    let world_comb = unit(in.comb);
    let lock_bitan = unit(cross(n, world_comb) + vec3<f32>(0.001, 0.0, 0.0));
    let slope_x = (s_lock.b * 2.0 - 1.0) * 0.31 * (0.45 + 0.55 * layer);
    let tuft_n = unit(n + lock_bitan * slope_x - world_comb * (0.14 * layer));

    let v = unit(view.world_position - in.world_position.xyz);
    let rim = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 1e-5), 2.8);
    let hemi = mix(vec3<f32>(0.34, 0.31, 0.36), vec3<f32>(1.14, 1.10, 1.04), tuft_n.y * 0.5 + 0.5);
    var lit_rgb = base_rgb * hemi * 0.35;

    for (var i = 0u; i < lights.n_directional_lights; i += 1u) {
        let light = lights.directional_lights[i];
        let l = unit(light.direction_to_light);
        let wrap = clamp((dot(tuft_n, l) + 0.32) / 1.32, 0.0, 1.0);
        let h = unit(v + l);
        // v == -l leaves no half vector; suppress the spike opposite the light.
        let spec_gate = step(1e-5, dot(v + l, v + l));
        // Dual-lobe Kajiya-Kay / Marschner hair specular along the combed tangent!
        let th_primary = dot(world_comb, h);
        let spec_primary = pow(clamp(1.0 - th_primary * th_primary, 1e-5, 1.0), 22.0) * wrap * (0.28 + 0.72 * layer) * spec_gate;
        let shifted_t = unit(world_comb + tuft_n * 0.22);
        let th_secondary = dot(shifted_t, h);
        let spec_secondary = pow(clamp(1.0 - th_secondary * th_secondary, 1e-5, 1.0), 9.0) * wrap * (0.20 + 0.80 * layer) * spec_gate;

        let back_scatter = pow(clamp(dot(-v, l) * 0.5 + 0.5, 1e-5, 1.0), 2.4) * rim;
        // Bevy supplies linear colour times illuminance. Apply exposure once.
        let radiance = light.color.rgb * view.exposure * 0.124;
        let primary_tint = mix(base_rgb, vec3<f32>(1.0, 0.95, 0.88), 0.65);
        let secondary_tint = mix(base_rgb, pigment * 1.25, 0.65);
        lit_rgb += base_rgb * radiance * (wrap * 0.94 + back_scatter * fur_style.z * 0.58 * layer)
            + primary_tint * radiance * spec_primary * 0.085
            + secondary_tint * radiance * spec_secondary * 0.065;
    }

    let halo_tint = mix(base_rgb, vec3<f32>(0.65, 0.89, 1.0), 0.42);
    lit_rgb += halo_tint * rim * fur_style.z * (0.09 + 0.27 * layer);

    // Fade the roots near trimmed edges as well as shortening the tips.
    // Otherwise the first visible layer leaves a line across a cheek.
    let opacity = smoothstep(0.12, 0.48, clear);
    let alpha = clamp(opacity * coverage * mix(0.98, 0.72, layer * layer), 0.0, 1.0);
    var pbr = pbr_input_new();
    pbr.world_position = in.world_position;
    pbr.world_normal = tuft_n;
    pbr.N = tuft_n;
    pbr.V = v;
    pbr.material.flags = STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND;
    pbr.material.base_color = vec4<f32>(base_rgb, alpha);

    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr, vec4<f32>(lit_rgb, alpha));
    return out;
}
