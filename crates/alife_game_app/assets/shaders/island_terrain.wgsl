#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::view,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var pigment: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var pigment_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var relief: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var relief_sampler: sampler;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in, front);
#ifdef VERTEX_UVS_B
    let geographic = textureSample(pigment, pigment_sampler, in.uv_b).rgb;
    let relief_normal = textureSample(relief, relief_sampler, in.uv_b).rgb * 2.0 - 1.0;
    let contact = surface.material.base_color;
    // Micropigment and packed contact roughness use the authored UV0.
    // At distance, the same geographic layer used by the mid and far chunks takes over.
    let derivatives = max(length(dpdx(in.world_position.xyz)), length(dpdy(in.world_position.xyz)));
    let macro_weight = mix(0.22, 1.0, smoothstep(0.025, 0.40, derivatives));
    surface.material.base_color = vec4(mix(contact.rgb, geographic, macro_weight), contact.a);
    let n = normalize(surface.world_normal);
    let east = normalize(vec3(1.0, 0.0, 0.0) - n * n.x + vec3(0.0, 0.0, 0.001));
    let south = cross(east, n);
    let broad_normal = normalize(n * relief_normal.z + east * relief_normal.x + south * relief_normal.y);
    surface.N = normalize(mix(surface.N, broad_normal, macro_weight * 0.86));
#endif
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, apply_pbr_lighting(surface));
    return out;
}
