#import bevy_pbr::{
    mesh_bindings::mesh,
    mesh_functions,
    forward_io::{Vertex, VertexOutput},
    view_transformations::position_world_to_clip,
}

struct GroundcoverWindUniform {
    // x = wind phase (radians), y = sway amplitude (metres), z = gust spatial frequency, w = unused
    params: vec4<f32>,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> wind: GroundcoverWindUniform;

@vertex
fn vertex(vertex_in: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(vertex_in.instance_index);

#ifdef VERTEX_NORMALS
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex_in.normal,
        vertex_in.instance_index,
    );
#endif

#ifdef VERTEX_POSITIONS
    var world_position = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex_in.position, 1.0),
    );

#ifdef VERTEX_UVS_A
    // uv.x = normalized blade height above grounded base (0 at root, 1 at tip)
    // uv.y = per-clump phase offset
    let height_weight = clamp(vertex_in.uv.x, 0.0, 1.0);
    let bend = height_weight * height_weight;
    let clump_phase = vertex_in.uv.y;
    let phase = wind.params.x;
    let amp = wind.params.y;
    let freq = wind.params.z;

    let gust = sin(world_position.x * freq + world_position.z * freq * 0.72 + phase)
        + 0.45 * cos(world_position.x * freq * 1.9 - world_position.z * freq * 1.35 + phase * 1.6 + clump_phase);
    let flutter = 0.25 * sin(phase * 2.7 + clump_phase * 6.2831853);
    let sway_x = (gust * 0.78 + flutter) * amp * bend;
    let sway_z = (gust * 0.42 - flutter * 0.6) * amp * bend;

    world_position.x += sway_x;
    world_position.z += sway_z;
    world_position.y -= (sway_x * sway_x + sway_z * sway_z) * 0.35;
#endif

    out.world_position = world_position;
    out.position = position_world_to_clip(out.world_position.xyz);
#endif

#ifdef VERTEX_UVS_A
    out.uv = vertex_in.uv;
#endif
#ifdef VERTEX_UVS_B
    out.uv_b = vertex_in.uv_b;
#endif
#ifdef VERTEX_TANGENTS
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(
        world_from_local,
        vertex_in.tangent,
        vertex_in.instance_index,
    );
#endif
#ifdef VERTEX_COLORS
    out.color = vertex_in.color;
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = vertex_in.instance_index;
#endif
#ifdef VISIBILITY_RANGE_DITHER
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        vertex_in.instance_index,
        world_from_local[3],
    );
#endif

    return out;
}
