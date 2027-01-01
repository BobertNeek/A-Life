// A level pool is still. On a grade, the geometric normal points downhill.
// Carry ribbons down the drop and feather the whitewater into the shore.
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::globals,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> froth: f32;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in,front);
    let n = normalize(in.world_normal);
    let p = in.world_position.xyz;
    let fall = smoothstep(0.045,0.45,length(n.xz));
    let axis = n.xz / max(length(n.xz),0.001);
    let across = dot(p.xz,vec2(-axis.y,axis.x));
    let along = dot(p.xz,axis) - p.y * 0.7;
    let phase = along * 9.0 - globals.time * (5.5 + 7.0 * fall);
    let threads = sin(phase + sin(across * 14.0)) * cos(across * 27.0 + 0.37 * sin(phase));
    let fine = 1.0-smoothstep(0.45,2.8,fwidth(phase));
    let streak = smoothstep(0.04,0.40,surface.material.base_color.a) * fall * froth * (0.18 + 0.82 * fine * smoothstep(-0.14,0.78,threads));
    let margin = surface.material.base_color.a + 0.019*sin(dot(p.xz,vec2(11.7,8.4))+globals.time*1.6);
    let edge_width = min(0.055,fwidth(margin));
    let fringe = 1.0-smoothstep(0.009,0.043+edge_width,abs(margin-0.155));
    let foam = max(streak,fringe*froth*(0.25+0.45*smoothstep(-0.45,0.51,threads)));
    surface.material.base_color = mix(surface.material.base_color, vec4(0.68,0.93,0.92,0.97),foam);
    surface.material.perceptual_roughness += 0.35 * foam;
    let ripple = sin(dot(p.xz,vec2(5.2,8.5)) - globals.time*1.7 + sin(p.z*4.1));
    let wake = cos(dot(p.xz,vec2(-9.1,3.2)) - globals.time*1.1);
    surface.N = normalize(surface.N + vec3(axis.x,0.0,axis.y)*(0.08*threads*fall*fine)
        + vec3(ripple,0.0,wake)*0.032);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface,apply_pbr_lighting(surface));
    return out;
}
