#import bevy_pbr::{
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    mesh_functions,
    mesh_view_bindings::{globals, view},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    view_transformations::position_world_to_clip,
}
#import alife::island_sky_light::sky_noise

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
    let distant = wind.settings.x < -0.5;
#ifdef VERTEX_UVS_A
    // The far forest shares one mesh. Clip whole crowns at the same range
    // used for streaming the individual trees, with no per-tree CPU work.
    if distant && distance(in.uv, wind.focus.xz) < wind.settings.z {
        out.position = vec4(0.0, 0.0, -1.0, 1.0);
        return out;
    }
#ifdef VERTEX_COLORS
    if distant {
        // UV0 is the root position on the shared forest mesh. Keep trunk
        // vertices fixed and vary the height and lateral spread of each tier.
        let radial = position.xz - in.uv;
        let crown = smoothstep(0.4, 1.5, length(radial));
        let phase = dot(in.uv, vec2(0.331,0.923)) + position.y;
        let cluster = sin(dot(radial,vec2(1.72,2.06)) + phase);
        position += vec4(radial.x * 0.13, 0.87, radial.y * 0.13, 0.0) * cluster * crown;
    }
#endif
#endif
    let instanced_grass = wind.settings.x > 1.5;
    let grass = wind.settings.x > 0.5;
    var anchor = clamp(abs(in.position.y) * 0.19 + 0.15, 0.10, 1.0);
    var height = 1.0;
    var soil = vec3(1.0);
    var openness = 1.0;
    if instanced_grass {
        let uv = (position.xz - wind.bounds.xy) / wind.bounds.zw;
        let bed = textureSampleLevel(height_field, height_sampler, uv, 0.0);
        let bed_y = dot(bed.rg * 255.0, vec2(256.0, 1.0)) / 128.0 - 128.0;
        let reach = max(0.01, wind.settings.w - 5.0);
        let fade = 1.0 - smoothstep(reach * 0.66, reach, distance(position.xz, wind.focus.xz));
        soil = textureSampleLevel(pigment, pigment_sampler, uv, 0.0).rgb;
        let growth = smoothstep(-0.009, 0.048, soil.g - soil.r * 0.86);
        openness = bed.a;
        let tuft = sin(dot(position.xz, vec2(1.68, 0.74))) * sin(dot(position.xz, vec2(-0.54, 2.34)));
        height = fade * smoothstep(0.65, 0.98, bed.b) * growth
            * smoothstep(0.06, 0.64, openness) * (1.02 + 0.46 * tuft);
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
    let sway = (gust * 0.75 + flutter * 0.25) * anchor * select(wind.settings.y * 0.32, 0.0, distant);
    position += vec4(sway, 0.0, sway * 0.54, 0.0);
    out.world_position = position;
    out.position = position_world_to_clip(position.xyz);
#ifdef VERTEX_NORMALS
    let normal = mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index);
    out.world_normal = normalize(select(normal, mix(normal, vec3(0.0, 1.0, 0.0), 0.78), grass));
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
        let top = in.color.rgb;
        let flower = smoothstep(0.45, 0.79, max(top.r, top.b));
        // Dark folded roots, sunlit tips. Keep the petal dyes independent of the soil.
        let dry = smoothstep(0.03,0.87,sin(dot(position.xz,vec2(0.18,0.24)) + soil.r*8.0)
            * sin(dot(position.xz,vec2(-0.33,0.13)) + soil.g*7.0));
        let tip = top * mix(vec3(0.41,0.60,0.64),vec3(1.38,0.72,0.47),dry);
        let blade = mix(soil * vec3(0.14,0.22,0.22), tip, 0.18 + 0.78 * in.color.a)
            * mix(0.24, 1.04, in.color.a) * mix(0.58, 1.0, openness);
        // A zero height still leaves the triangle's horizontal footprint.
        // Carry growth to the fragment stage to cull those star-shaped slivers.
        out.color = vec4(mix(blade, top, flower), min(1.0, height * 4.0));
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
#ifdef VERTEX_COLORS
    if wind.settings.x > 1.5 && in.color.a < 0.46 {
        discard;
    }
#endif
    var surface = pbr_input_from_standard_material(in, is_front || wind.settings.x > 0.5);
    surface.material.base_color = alpha_discard(surface.material, surface.material.base_color);
#ifdef VERTEX_UVS_A
    if wind.settings.x < -0.5 {
        // Break up the broad facets at the scale of boughs, filtering out
        // gaps before a cluster becomes smaller than a screen pixel.
        let pos = in.world_position.xyz;
        let bough = pos.xz * 0.79 + pos.y * vec2(0.61,-0.73);
        let area = max(length(dpdx(bough)),length(dpdy(bough)));
        let visibility = 1.0 - smoothstep(0.27,1.2,area);
        let cluster = 0.71 * sky_noise(bough) + 0.29 * sky_noise(bough * 2.26);
        let leaf = smoothstep(0.29,0.74,cluster);
        let edge = 1.0 - abs(dot(surface.N,surface.V));
        let crown = smoothstep(0.38,1.15,length(pos.xz - in.uv));
        if cluster < (0.105 + edge * 0.32) * visibility * crown {
            discard;
        }
        let tint = mix(vec3(0.36,0.49,0.50),vec3(1.57,1.38,0.90),leaf);
        surface.material.base_color = vec4(surface.material.base_color.rgb *
            mix(vec3(1.0),tint,visibility * crown),1.0);
    }
#endif
    let leaves = wind.settings.x > -0.5 && wind.settings.x < 0.5;
    if wind.settings.x > 1.5 {
        // The broad face of a blade and its curled edges catch different
        // amounts of skylight even inside a single clump.
        let grain = sin(dot(in.world_position.xz, vec2(133.0,57.0)) + in.world_position.y * 8.0);
        let crease = 1.0 - smoothstep(0.9,3.0,fwidth(grain));
        surface.material.base_color = vec4(surface.material.base_color.rgb * (0.95 + 0.13 * grain * crease),1.0);
    }
    if leaves {
        let dye = surface.material.base_color.rgb;
        let chroma = smoothstep(0.0, 0.07, dye.g - dye.r * 0.86);
        let canopy = 0.5 + 0.5 * sin(dot(in.world_position.xyz, vec3(0.73, 1.17, 0.53)));
        surface.material.base_color = vec4(dye * mix(vec3(1.0),
            mix(vec3(0.67,0.86,0.72), vec3(1.12,1.14,0.82),canopy),chroma),surface.material.base_color.a);
    }
    let light = wind.sunlight.xyz;
    let through = max(0.0, -dot(surface.N, light));
    let ray = normalize(view.world_position - in.world_position.xyz);
    let behind = pow(max(0.0, dot(-ray, light)), 3.0);
    let scatter = (through * 0.54 + behind * 0.72) * max(0.0, select(wind.settings.z, 0.0, wind.settings.x < -0.5)) * wind.sunlight.w;
    var color = apply_pbr_lighting(surface);
    color += vec4(surface.material.base_color.rgb * vec3(1.0, 0.79, 0.38) * scatter, 0.0);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, color);
    return out;
}
