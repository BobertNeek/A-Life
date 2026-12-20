import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_functions,
    mesh_view_bindings::{view, lights, globals},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
};

// Procedural tileable micro-detail map:
//   R = height / AO micro-shade [0..1]
//   G = roughness modulation [0..1]
//   B = normal tangent X [0..1] -> [-1..1]
//   A = normal tangent Y [0..1] -> [-1..1]
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var detail_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var detail_sampler: sampler;
// x = triplanar tiling scale, y = bump strength, z = velvet rim strength, w = iridescence/sheen
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> params: vec4<f32>;

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-8));
}

fn triplanar_sample(pos: vec3<f32>, blend: vec3<f32>, tiling: f32) -> vec4<f32> {
    let sx = textureSample(detail_tex, detail_sampler, pos.zy * tiling);
    let sy = textureSample(detail_tex, detail_sampler, pos.xz * tiling);
    let sz = textureSample(detail_tex, detail_sampler, pos.xy * tiling);
    return sx * blend.x + sy * blend.y + sz * blend.z;
}

fn triplanar_normal(pos: vec3<f32>, n: vec3<f32>, blend: vec3<f32>, tiling: f32, strength: f32) -> vec3<f32> {
    let tx = textureSample(detail_tex, detail_sampler, pos.zy * tiling).ba * 2.0 - 1.0;
    let ty = textureSample(detail_tex, detail_sampler, pos.xz * tiling).ba * 2.0 - 1.0;
    let tz = textureSample(detail_tex, detail_sampler, pos.xy * tiling).ba * 2.0 - 1.0;

    let nx = vec3<f32>(n.x, n.y + tx.y * strength, n.z + tx.x * strength);
    let ny = vec3<f32>(n.x + ty.x * strength, n.y, n.z + ty.y * strength);
    let nz = vec3<f32>(n.x + tz.x * strength, n.y + tz.y * strength, n.z);

    return unit(nx * blend.x + ny * blend.y + nz * blend.z);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    pbr.material.base_color = alpha_discard(pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);

    // Recover mesh-local coordinates and normal so textures stay rock-solid locked to the
    // creature during breathing, movement, and turntable rotation (zero texture swimming!).
    let model = mesh_functions::get_world_from_local(in.instance_index);
    let c0 = model[0].xyz;
    let c1 = model[1].xyz;
    let c2 = model[2].xyz;
    let d = in.world_position.xyz - model[3].xyz;
    // Reciprocal basis handles nonuniform scale and shear from nested transforms.
    let cof0 = cross(c1, c2);
    let cof1 = cross(c2, c0);
    let cof2 = cross(c0, c1);
    let det = dot(c0, cof0);
    let inv_det = sign(det) / max(abs(det), 1e-10);
    let sample_pos = vec3<f32>(dot(d, cof0), dot(d, cof1), dot(d, cof2)) * inv_det;
    let world_n = unit(pbr.N);
    let local_n = unit(vec3<f32>(
        dot(world_n, c0),
        dot(world_n, c1),
        dot(world_n, c2),
    ));
    let abs_n = abs(local_n);
    let pow_n = pow(abs_n, vec3<f32>(4.0));
    let blend = pow_n / max(pow_n.x + pow_n.y + pow_n.z, 1e-5);

    let tiling = params.x;
    let bump = params.y;
    let velvet = params.z;
    let irid = params.w;

    let detail = triplanar_sample(sample_pos, blend, tiling);
    // Negative velvet values specify pigment contrast on fired clay.
    // Flecks of dark grog should read as colour, not deep craters.
    let clay = max(0., -velvet);
    let pigment = pbr.material.base_color.rgb;
    var enamel = 0.0;
@if(VERTEX_UVS_A) {
    enamel = select(0., 1., in.uv.x < -0.5);
}
    let speckle = smoothstep(0.04, 0.56, detail.r);
    let ao_mod = mix(mix(0.76, 1.14, detail.r), 0.26 + 0.42 * speckle + 0.70 * detail.r, clay);
    pbr.material.base_color = vec4<f32>(pigment * mix(ao_mod, 1.07, enamel), pbr.material.base_color.a);

    // Modulate roughness with per-texel micro-roughness.
    pbr.material.perceptual_roughness = clamp(
        pbr.material.perceptual_roughness * mix(0.75, 1.25, detail.g),
        0.08,
        0.98
    );

    // Apply triplanar micro-bump in local space, then transform back to world space.
    let local_bumped = triplanar_normal(sample_pos, local_n, blend, tiling, bump * (1. - enamel));
    pbr.N = unit((cof0 * local_bumped.x + cof1 * local_bumped.y + cof2 * local_bumped.z) * inv_det);

    pbr.material.perceptual_roughness = mix(pbr.material.perceptual_roughness, 0.31, enamel);

    // The second UV channel carries a local wetness mask. Rain-like streaks
    // flow along the downhill tangent and disappear from level surfaces.
    var wet = select(0.0, 1.0, params.w > 0.40 && params.w < 0.50);
@if(VERTEX_UVS_B) {
    wet = max(wet, in.uv_b.x);
    // Emission is intrinsic to the insert. Pigment changes and surface
    // overrides can never light the surrounding shell or its grate.
    let heat = max(-in.uv_b.x, 0.);
    // Flames are made of light. They shed the flecked clay response
    // as they get hotter, while the firebox still shows its texture.
    let glow = heat * pigment * vec3<f32>(1.56, 1.02, 0.20);
    pbr.material.emissive = vec4<f32>(pbr.material.emissive.rgb + glow, pbr.material.emissive.a);
    pbr.material.base_color = vec4<f32>(pbr.material.base_color.rgb * (1.0 - smoothstep(0.48, 1.2, heat)), pbr.material.base_color.a);
}
    if wet > 0.001 {
        let descent = vec3<f32>(0.0, -1.0, 0.0) + world_n * world_n.y;
        let ribs = cos(sample_pos.x * 91.0 + sample_pos.z * 68.0 + detail.b * 2.0);
        let waves = sin(sample_pos.y * 48.0 + globals.time * 2.1 + ribs);
        pbr.N = unit(pbr.N + descent * (waves * 0.065 * wet));
        pbr.material.perceptual_roughness = mix(pbr.material.perceptual_roughness, 0.09, wet);
        pbr.material.base_color = vec4<f32>(pbr.material.base_color.rgb * (1.0 - 0.22 * wet),pbr.material.base_color.a);
    }

    var out: FragmentOutput;
    var lit = apply_pbr_lighting(pbr);

    // Soft fur velvet rim & optional iridescent beetle sheen.
    let v = unit(view.world_position - in.world_position.xyz);
    let fresnel = pow(1.0 - clamp(dot(pbr.N, v), 0.0, 1.0), 2.8);
    if velvet > 0.01 {
        let warm_rim = mix(pbr.material.base_color.rgb, vec3<f32>(0.96, 0.86, 0.72), 0.36);
        lit = vec4<f32>(lit.rgb + warm_rim * fresnel * velvet * 0.34, lit.a);
    }
    if irid > 0.01 {
        let shift = 0.5 + 0.5 * cos(vec3<f32>(0.0, 2.094, 4.188) + fresnel * 4.5 + sample_pos.y * 2.0);
        lit = vec4<f32>(lit.rgb + shift * fresnel * irid * 0.28, lit.a);
    }

    out.color = main_pass_post_lighting_processing(pbr, lit);
    return out;
}
