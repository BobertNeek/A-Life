#import bevy_pbr::{
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    mesh_functions,
    mesh_view_bindings::{globals, view},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    view_transformations::position_world_to_clip,
}

struct WindUniform {
    bounds: vec4<f32>,
    focus: vec4<f32>,
    settings: vec4<f32>,
    sunlight: vec4<f32>,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> wind: WindUniform;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var height_field: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var height_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var pigment: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var pigment_sampler: sampler;

@vertex
fn vertex(in: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(in.instance_index);
    var position = mesh_functions::mesh_position_local_to_world(model, vec4(in.position, 1.0));
    let instanced_grass = wind.settings.x > 1.5;
    let grass = wind.settings.x > 0.5;
    var anchor = clamp(abs(in.position.y) * 0.19 + 0.15, 0.10, 1.0);
    var height = 1.0;
    if instanced_grass {
        let uv = (position.xz - wind.bounds.xy) / wind.bounds.zw;
        let bed = textureSampleLevel(height_field, height_sampler, uv, 0.0);
        let bed_y = dot(bed.rg * 255.0, vec2(256.0, 1.0)) / 128.0 - 128.0;
        let fade = 1.0 - smoothstep(28.0, 45.0, distance(position.xz, wind.focus.xz));
        height = fade * smoothstep(0.22, 0.76, bed.b);
        position.y = bed_y - 0.037 + in.position.y * height;
#ifdef VERTEX_COLORS
        anchor = in.color.a * height;
#endif
    } else if grass {
        anchor = 0.13 + 0.08 * sin(dot(position.xz, vec2(1.3, 0.6)));
    }
    let time = globals.time;
    let gust = sin(time * 1.17 - dot(position.xz, vec2(0.105, 0.079)));
    let flutter = sin(time * 2.43 + dot(position.xz, vec2(0.81, 0.42)));
    let sway = (gust * 0.75 + flutter * 0.25) * anchor * (0.07 + wind.settings.y * 0.25);
    position += vec4(sway, 0.0, sway * 0.54, 0.0);
    out.world_position = position;
    out.position = position_world_to_clip(position.xyz);
#ifdef VERTEX_NORMALS
    let normal = mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index);
    out.world_normal = normalize(select(normal, mix(normal, vec3(0.0, 1.0, 0.0), 0.88), grass));
#endif
#ifdef VERTEX_UVS_A
    out.uv = in.uv;
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = in.uv_b;
#endif
#ifdef VERTEX_TANGENTS
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(model, in.tangent, in.instance_index);
#endif
#ifdef VERTEX_COLORS
    out.color = vec4(in.color.rgb, 1.0);
    if instanced_grass {
        let soil_uv = (position.xz - wind.bounds.xy) / wind.bounds.zw;
        let soil = textureSampleLevel(pigment, pigment_sampler, soil_uv, 0.0).rgb;
        let top = in.color.rgb;
        let flower = smoothstep(0.50, 0.82, max(top.r, top.b));
        out.color = vec4(mix(mix(soil * 0.92, top * vec3(0.52, 0.58, 0.48), 0.26 + 0.57 * in.color.a), top, flower), 1.0);
    }
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = in.instance_index;
#endif
#ifdef VISIBILITY_RANGE_DITHER
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(in.instance_index, model[3]);
#endif
    return out;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in, is_front || wind.settings.x > 0.5);
    surface.material.base_color = alpha_discard(surface.material, surface.material.base_color);
    let light = wind.sunlight.xyz;
    let through = max(0.0, -dot(surface.N, light));
    let ray = normalize(view.world_position - in.world_position.xyz);
    let behind = pow(max(0.0, dot(-ray, light)), 3.0);
    let scatter = (through * 0.45 + behind * 0.55) * wind.settings.z * wind.sunlight.w;
    var color = apply_pbr_lighting(surface);
    color += vec4(surface.material.base_color.rgb * vec3(1.0, 0.79, 0.38) * scatter, 0.0);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, color);
    return out;
}
