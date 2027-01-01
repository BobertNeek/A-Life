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
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var detail_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var detail_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var<uniform> profiles: array<vec4<f32>, 24>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> params: vec4<f32>;

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-8));
}

fn triplanar_sample(id: i32, pos: vec3<f32>, blend: vec3<f32>, tiling: f32) -> vec4<f32> {
    let sx = textureSample(detail_tex, detail_sampler, pos.zy * tiling, id);
    let sy = textureSample(detail_tex, detail_sampler, pos.xz * tiling, id);
    let sz = textureSample(detail_tex, detail_sampler, pos.xy * tiling, id);
    return sx * blend.x + sy * blend.y + sz * blend.z;
}

fn triplanar_normal(id: i32, pos: vec3<f32>, n: vec3<f32>, blend: vec3<f32>, tiling: f32, strength: f32) -> vec3<f32> {
    let tx = textureSample(detail_tex, detail_sampler, pos.zy * tiling, id).ba * 2.0 - 1.0;
    let ty = textureSample(detail_tex, detail_sampler, pos.xz * tiling, id).ba * 2.0 - 1.0;
    let tz = textureSample(detail_tex, detail_sampler, pos.xy * tiling, id).ba * 2.0 - 1.0;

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
    // sign(0) is 0, which would zero the sample position and the normal.
    let singular = abs(det) < 1e-8;
    let inv_det = select(1.0, -1.0, det < 0.0) / max(abs(det), 1e-10);
    let sample_pos = vec3<f32>(dot(d, cof0), dot(d, cof1), dot(d, cof2)) * inv_det;
    let world_n = unit(pbr.N);
    let local_n = unit(vec3<f32>(
        dot(world_n, c0),
        dot(world_n, c1),
        dot(world_n, c2),
    ));
    let abs_n = abs(local_n);
    let n2 = abs_n * abs_n;
    let pow_n = n2 * n2;
    let blend = pow_n / max(pow_n.x + pow_n.y + pow_n.z, 1e-5);

    var base_id = i32(params.x);
@if(VERTEX_UVS_A && !SKINNED) {
    // Keep inherited scales off thin membranes and inlays. Only change
    // the substrate so an explicit material stroke can still cover it.
    base_id = select(base_id, 4, base_id == 3 && in.uv.y < -1.5);
}
    var id = base_id;
    var coverage = 0.0;
@if(VERTEX_COLORS && VERTEX_UVS_A && VERTEX_UVS_B) {
    coverage = saturate(1.0 - in.color.a);
    if coverage > 0.001 {
        id = clamp(i32(round(in.uv.x / coverage)), 0, 11);
    }
    pbr.material.base_color.a = 1.0;
}
    let base = profiles[base_id];
    let overlay_profile = profiles[id];
    let response = mix(profiles[12 + base_id], profiles[12 + id], coverage);
    let velvet = mix(base.z, overlay_profile.z, coverage);
    let irid = mix(base.w, overlay_profile.w, coverage);
    pbr.material.perceptual_roughness = response.x;
    pbr.material.metallic = response.y;
    pbr.material.reflectance *= response.z;
    let weather = response.w;
    var detail = mix(triplanar_sample(base_id, sample_pos, blend, base.x), triplanar_sample(id, sample_pos, blend, overlay_profile.x), coverage);
    var belly = 0.;
    var slope = 0.;
@if(VERTEX_UVS_A && SKINNED) {
    if base_id == 3 && in.uv.y < -1. {
        // Wide overlapping scutes follow the throat around to the underside.
        // Slightly bow each rim away from the midline.
        belly = smoothstep(0., 0.74, -in.uv.y - 1.) * (1. - coverage);
        let t = fract((sample_pos.y - sample_pos.z + 1.8 * sample_pos.x * sample_pos.x) * base.x * 4.5);
        let lip = smoothstep(0., 0.15, t);
        let shade = smoothstep(0.53, 1., t);
        let height = 0.18 + 0.53 * lip - 0.18 * t - 0.35 * shade;
        detail.r = mix(detail.r, height, belly);
        slope = base.y * (0.4 * shade - 0.75 * (1. - lip));
    }
}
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
    // Bark fissures trap light. Keep the outer flakes close to the chosen pigment.
    let bark = mix(select(0., 1., base_id == 8), select(0., 1., id == 8), coverage);
    let bark_ao = 0.16 + 0.50 * smoothstep(0.08, 0.54, detail.r) + 0.60 * detail.r;
    let scales = mix(select(0., 1., base_id == 3), select(0., 1., id == 3), coverage);
    let scale_ao = 0.40 + 0.36 * smoothstep(0.10, 0.50, detail.r) + 0.46 * detail.r;
    let shade = mix(mix(ao_mod, bark_ao, bark), scale_ao, scales);
    pbr.material.base_color = vec4<f32>(pigment * mix(shade, 1.07, enamel), pbr.material.base_color.a);

    // Modulate roughness with per-texel micro-roughness.
    pbr.material.perceptual_roughness = clamp(
        pbr.material.perceptual_roughness * mix(0.75, 1.25, detail.g),
        0.08,
        0.98
    );

    // Apply triplanar micro-bump in local space, then transform back to world space.
    var local_bumped = unit(mix(
        triplanar_normal(base_id, sample_pos, local_n, blend, base.x, base.y * (1. - enamel)),
        triplanar_normal(id, sample_pos, local_n, blend, overlay_profile.x, overlay_profile.y * (1. - enamel)), coverage));
    let plate_n = unit(local_n + vec3<f32>(3.6 * sample_pos.x, 1., -1.) * slope);
    local_bumped = mix(local_bumped, plate_n, belly);
    pbr.N = select(unit((cof0 * local_bumped.x + cof1 * local_bumped.y + cof2 * local_bumped.z) * inv_det), world_n, singular);

    pbr.material.perceptual_roughness = mix(pbr.material.perceptual_roughness, 0.31, enamel);

    // Glaze smooths clay. A positive weathering setting reveals crazing or oxidized metal.
    let worn = max(0.0, weather);
    let polish = max(0.0, -weather);
    let alloy = mix(select(0., 1., base_id == 11), select(0., 1., id == 11), coverage);
    let grain = sin(dot(sample_pos, vec3<f32>(32., 17., 53.)) + detail.r * 3.);
    let crack = (1. - smoothstep(0.0, 0.11, abs(grain))) * worn * clay;
    let oxide = smoothstep(0.24, 0.84, grain * 0.45 + detail.r) * worn * alloy;
    let aged = mix(pbr.material.base_color.rgb * (1. - 0.68 * crack), vec3<f32>(0.09,0.28,0.20), oxide);
    pbr.material.base_color = vec4<f32>(aged, 1.);
    pbr.material.metallic *= 1. - oxide;
    pbr.material.perceptual_roughness = clamp(pbr.material.perceptual_roughness + worn * 0.19 + oxide * 0.33 - polish * 0.52, 0.055, 0.99);

    // The second UV channel carries a local wetness mask. Rain-like streaks
    // flow along the downhill tangent and disappear from level surfaces.
    let gel = mix(select(0., 1., base_id == 5), select(0., 1., id == 5), coverage);
    var wet = gel;
@if(VERTEX_UVS_B) {
    wet = max(wet, in.uv_b.x);
    // Emission is intrinsic to the insert. Pigment changes and surface
    // overrides can never light the surrounding shell or its grate.
    let heat = max(-in.uv_b.x, 0.);
    // Radiant inserts are never wet, even on a slick creature.
    wet *= 1.0 - step(0.001, heat);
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
        pbr.material.perceptual_roughness = mix(pbr.material.perceptual_roughness, clamp(response.x * 0.72,0.055,0.18), wet);
        pbr.material.base_color = vec4<f32>(pbr.material.base_color.rgb * (1.0 - 0.22 * wet),pbr.material.base_color.a);
    }

    var out: FragmentOutput;
    var lit = apply_pbr_lighting(pbr);

    // Soft fur velvet rim & optional iridescent beetle sheen.
    let v = unit(view.world_position - in.world_position.xyz);
    let fresnel = pow(max(1.0 - clamp(dot(pbr.N, v), 0.0, 1.0), 1e-5), 2.8);
    // A thin sky reflection follows the smooth silhouette. Keep the ground-facing
    // surfaces dark, avoid painted outlines on fur or already luminous materials.
    let horizon = smoothstep(-0.17,0.48,world_n.y);
    let sky_edge = pow(1.0 - clamp(dot(world_n,v),0.0,1.0),4.0) * horizon;
    let sky_gain = (1.0-clamp(velvet+gel+irid,0.0,1.0))*sky_edge;
    lit = vec4<f32>(lit.rgb + sky_gain*mix(pigment,vec3<f32>(0.50,0.74,0.98),0.68)*0.14,lit.a);
    // Simulate depth with a bright gel rim over opaque skin.
    let scatter = gel * (0.13 + 0.6 * fresnel) * (0.55 + detail.r);
    lit = vec4<f32>(lit.rgb + scatter * mix(pigment, vec3<f32>(0.72,0.94,1.),fresnel),lit.a);
    if velvet > 0.01 {
        let warm_rim = mix(pbr.material.base_color.rgb, vec3<f32>(0.96, 0.86, 0.72), 0.36);
        lit = vec4<f32>(lit.rgb + warm_rim * fresnel * velvet * (0.12+0.26*horizon), lit.a);
    }
    if irid > 0.01 {
        let shift = 0.5 + 0.5 * cos(vec3<f32>(0.0, 2.094, 4.188) + fresnel * 4.5 + sample_pos.y * 2.0);
        lit = vec4<f32>(lit.rgb + shift * fresnel * irid * 0.28, lit.a);
    }

    lit.a = 1.0;
    out.color = main_pass_post_lighting_processing(pbr, lit);
    return out;
}
