import bevy_pbr::render::{
    clustered_forward as clustering,
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    mesh_functions,
    mesh_view_bindings::{view, lights, clustered_lights},
    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
    pbr_functions::main_pass_post_lighting_processing,
    pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT},
    shadows::fetch_directional_shadow,
    skinning,
    view_transformations::position_world_to_clip,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var flow_map: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var flow_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var groom_details: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var detail_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var dye: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var dye_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var<uniform> pigment: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var<uniform> authored_lengths: u32;

struct FurClearance {
    center: vec4<f32>,
    radii: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var<uniform> face_clearance: array<FurClearance, 3>;

fn protected_clearance(position: vec3<f32>, shape: FurClearance) -> f32 {
    let distance_from_center = length((position - shape.center.xyz) / shape.radii.xyz);
    return mix(1.0, smoothstep(0.79, 1.65, distance_from_center), shape.center.w);
}

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-10));
}

fn unit2(v: vec2<f32>) -> vec2<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-10));
}

fn fur_depth(tag: u32) -> vec3<f32> {
    return vec3(
        f32((tag >> 8u) & 15u) / 8.0,
        f32(tag & 255u) / 255.0,
        f32((tag >> 12u) & 255u) / 255.0,
    );
}

@vertex
fn vertex(raw: Vertex) -> VertexOutput {
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(in.instance_index);
@if(SKINNED) {
    let posed_model = skinning::skin_model(in.joint_indices, in.joint_weights, in.instance_index);
    let n = unit(skinning::skin_normals(posed_model, in.normal));
} @else {
    let posed_model = model;
    let n = unit(mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index));
}
    let p = mesh_functions::mesh_position_local_to_world(posed_model, vec4(in.position, 1.0));
    let flow = textureSampleLevel(flow_map, flow_sampler, in.uv, 0.0).rgb;
    let details = textureSampleLevel(groom_details, detail_sampler, in.uv, 0.0).rgb;
    let coat_length = clamp(details.g * mix(0.82, 1.18, details.b), 0.0, 1.0);
    let fur_length = select(flow.b * 0.75, coat_length, authored_lengths != 0u);
    let state = fur_depth(mesh_functions::get_tag(in.instance_index));
    let layer = state.x;
    let wet = state.y;
    let fade = state.z;
    let fur_clearance = min(protected_clearance(in.position, face_clearance[0]),
        min(protected_clearance(in.position, face_clearance[1]),
            protected_clearance(in.position, face_clearance[2])));
    let loft = 0.050 * fur_length * layer * fade * fur_clearance * (1.0 - 0.73 * wet);
    let pattern = flow.rg * 2.0 - 1.0;
    let axis = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(n.y) > 0.98);
    var t = unit(cross(axis, n));
    var sign = 1.0;
@if(VERTEX_TANGENTS) {
    let tang = mesh_functions::mesh_tangent_local_to_world(posed_model, in.tangent, in.instance_index);
    t = unit(tang.xyz - n * dot(n, tang.xyz));
    sign = tang.w;
    out.world_tangent = tang;
}
    let b = cross(n, t) * sign;
    let comb = unit(pattern.x * t + pattern.y * b);
    let gravity = vec3(0.0, -1.0, 0.0) + n * n.y;
    let tip = n * loft + loft * layer * (0.47 * comb + gravity * mix(0.15, 0.44, wet));
    out.world_position = p + vec4(tip, 0.0);
    out.world_normal = n;
    out.position = position_world_to_clip(out.world_position.xyz);
    out.uv = in.uv;
@if(VERTEX_UVS_B) {
    out.uv_b = in.uv_b;
}
@if(VERTEX_COLORS) {
    out.color = vec4(in.color.rgb, fur_clearance);
}
    out.instance_index = in.instance_index;
@if(VISIBILITY_RANGE_DITHER) {
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(in.instance_index, model[3]);
}
    return out;
}

fn jitter(cell: vec2<f32>) -> f32 {
    var p = fract(vec3(cell.xyx) * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let state = fur_depth(mesh_functions::get_tag(in.instance_index));
    let layer = state.x;
    let wet = state.y;
    let fade = state.z;
    let groom = textureSample(flow_map, flow_sampler, in.uv).rgb;
    let details = textureSample(groom_details, detail_sampler, in.uv).rgb;
    let length_mask = select(groom.b * 0.75, details.g, authored_lengths != 0u);
    let clump = select(0.5, details.b, authored_lengths != 0u);
    let flow = unit2(groom.rg * 2.0 - 1.0 + vec2(0.0001, 0.0));
    let uv = in.uv - flow * layer * mix(0.0018, 0.0030, wet);
    let grid = uv * mix(188.0, 140.0, wet);
    let cell = floor(grid);
    let rand = jitter(cell);
    let offset = vec2(rand, jitter(cell + vec2(17.7, 41.3))) * 0.41 - 0.205;
    let strand = fract(grid) - 0.5 - offset;
    let narrow = dot(strand, vec2(-flow.y, flow.x));
    let along = dot(strand, flow);
    let tapered = mix(0.42, 0.135, layer) * mix(1.0, 1.32, wet);
    let hair = length(vec2(narrow, along * mix(0.24, 0.16, wet)));
    let smooth_edge = clamp(fwidth(hair) * 1.15, 0.028, 0.26);
    let strand_mask = 1.0 - smoothstep(tapered - smooth_edge, tapered + smooth_edge, hair);
    let tip = mix(rand, clump, 0.35);
    let uneven_tips = (1.0 - smoothstep(0.50 + tip * 0.34, 0.88 + tip * 0.20, layer))
        * (1.0 - 0.32 * layer * layer);
    let grow = smoothstep(0.035, 0.40, min(groom.b, length_mask * 1.35));
    var coverage = strand_mask * uneven_tips * grow * fade;
    var albedo = textureSample(dye, dye_sampler, in.uv).rgb * pigment.rgb;
@if(VERTEX_COLORS) {
    albedo *= in.color.rgb;
    coverage *= in.color.a;
}
    // A longer travel path through the volume closes up the grazing gaps.
    let n = unit(in.world_normal);
    let v = unit(view.world_position - in.world_position.xyz);
    let facing = max(dot(n, v), 0.0);
    let rim = pow(1.0 - facing, 2.0);
    let edge = mix(0.32, 1.0, smoothstep(0.0, 0.22, facing));
    let alpha = coverage * mix(0.26, 0.35, rim) * edge * mix(1.0, 0.72, wet);
    if alpha < 0.010 {
        discard;
    }
    let root_occlusion = mix(0.55, 1.15, layer) * mix(1.0, 0.75, wet);
    let fur_color = albedo * root_occlusion * mix(0.85, 1.13, rand);
    var light = lights.ambient_color.rgb * view.exposure;
    var tip_light = vec3<f32>(0.0);
    let view_z = (view.view_from_world * in.world_position).z;
    if lights.n_directional_lights > 0u {
        let key = lights.directional_lights[0];
        let l = key.direction_to_light;
        var shadow = 1.0;
        if (key.flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
            shadow = fetch_directional_shadow(0u, in.world_position + vec4(l * 0.012, 0.0), n, view_z, in.position.xy);
        }
        let key_color = key.color.rgb * view.exposure * shadow;
        light += key_color * (0.12 + 0.29 * max(dot(n, l), 0.0));
        tip_light += key_color * pow(max(dot(-v, l), 0.0), 1.6);
    }
    let cluster = clustering::view_fragment_cluster_index(in.position.xy, view_z, view.clip_from_view[3].w == 1.0);
    let range = clustering::unpack_clusterable_object_index_ranges(cluster);
    let end = min(range.first_point_light_index_offset + 4u, range.first_spot_light_index_offset);
    for (var j = range.first_point_light_index_offset; j < end; j += 1u) {
        let fire = clustered_lights.data[clustering::get_clusterable_object_id(j)];
        let towards = fire.position_radius.xyz - in.world_position.xyz;
        let d2 = max(0.16, dot(towards, towards));
        let window = max(0.0, 1.0 - pow(d2 * fire.color_inverse_square_range.w, 2.0));
        let energy = fire.color_inverse_square_range.rgb * (view.exposure * window * window / d2);
        let l = unit(towards);
        light += energy * (0.16 + 0.36 * max(0.0, dot(l, n)));
        tip_light += energy * (0.35 + 0.85 * max(0.0, dot(-v, l)));
    }
    let tips = tip_light * mix(albedo, vec3(0.72, 0.52, 0.32), 0.33)
        * rim * mix(0.1, 0.38, layer) * (1.0 - wet * 0.77);
    let wet_glints = tip_light * pow(rim, 2.5) * wet * 0.08;
    var surface = pbr_input_new();
    surface.world_position = in.world_position;
    surface.material.flags = STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND | STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, vec4(fur_color * light + tips + wet_glints, alpha));
    return out;
}
