import bevy_pbr::render::{
    forward_io::{Vertex, FragmentOutput},
    mesh_functions, skinning,
    mesh_view_bindings::{view, lights},
    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
    shadows::fetch_directional_shadow,
    pbr_functions::main_pass_post_lighting_processing,
    pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT},
    view_transformations::position_world_to_clip,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> pigment: vec4<f32>;

struct Filament {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec4<f32>,
    @location(1) curve: vec3<f32>,
    @location(2) axis: vec3<f32>,
}

// The groom exports four-sided tubes with a split UV seam. Open one
// longitudinal strip into a camera-facing ribbon, preserving every original
// bend and skin weight. The remaining faces lie along the positive edge.
@vertex
fn vertex(raw: Vertex) -> Filament {
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
@if(SKINNED) {
    let model = skinning::skin_model(in.joint_indices, in.joint_weights, in.instance_index);
} @else {
    let model = mesh_functions::get_world_from_local(in.instance_index);
}
    let p = mesh_functions::mesh_position_local_to_world(model,vec4(in.position,1.0));
    let clip = position_world_to_clip(p.xyz);
    @if(VERTEX_TANGENTS)
    let tangent = normalize((model * vec4(in.tangent.xyz,0.0)).xyz);
    @else
    let tangent = normalize(model[0].xyz);
    let camera = normalize(view.world_position - p.xyz);
    let side = cross(tangent, camera);
    let width = max(0.00001, 2.0 * abs(clip.w) / (view.main_pass_viewport.w * abs(view.clip_from_view[1].y)));
    let taper = 1.0 - smoothstep(0.0,1.0,in.uv.x);
    let radius = min(2.8, (0.000082 + 0.00031*taper) * length(model[0].xyz) / width);
    let sign = select(-1.0,1.0,in.uv.y > 0.0);
    let across = side * inverseSqrt(max(dot(side,side),0.00001));
    let edge = p + vec4(across * (sign * (radius+1.0) * width),0.0);
    return Filament(position_world_to_clip(edge.xyz), p, vec3(in.uv,radius), tangent);
}

@fragment
fn fragment(in: Filament) -> FragmentOutput {
    if in.curve.y > 0.25 { discard; }
    // Integrate the subpixel width over a soft pixel footprint. A whisker
    // narrows continuously with distance instead of breaking into dots.
    let r = in.curve.z;
    let x = abs(in.curve.y * 8.0 - 1.0) * (r + 1.0);
    let coverage = smoothstep(-0.87,0.87,x+r) - smoothstep(-0.87,0.87,x-r);
    let ends = smoothstep(0.0,0.16,in.curve.x) * (1.0-smoothstep(0.70,1.0,in.curve.x));
    let opacity = coverage * ends * 0.64;
    if opacity < 0.002 { discard; }
    let v = normalize(view.world_position - in.world.xyz);
    var energy = lights.ambient_color.rgb * view.exposure * 1.75;
    if lights.n_directional_lights > 0u {
        let key = lights.directional_lights[0];
        let l = key.direction_to_light;
        var shadow = 1.0;
        if (key.flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
            let z = (view.view_from_world * in.world).z;
            shadow = fetch_directional_shadow(0u,in.world + vec4(l*0.004,0.0),v,z, in.position.xy);
        }
        let along = dot(in.axis,normalize(l+v));
        energy += key.color.rgb * view.exposure * shadow *
            (0.11 + 0.11 * pow(max(0.0,1.0-along*along),10.0));
    }
    var surface = pbr_input_new();
    surface.world_position = in.world;
    surface.material.flags = STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND | STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface,vec4(pigment.rgb * energy / (1.0+0.28*energy),opacity));
    return out;
}
