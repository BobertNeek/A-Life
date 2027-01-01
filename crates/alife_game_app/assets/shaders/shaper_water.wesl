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
    // A torn, advancing edge reads as water against the bank. Avoid a
    // uniform outline that would expose the square simulation cells.
    let drift = globals.time * 0.87;
    let roll = sin(4.2*p.x + sin(p.z*3.9) + drift) * cos(5.8*p.z - drift*0.56);
    let cap = sin(dot(p.xz,vec2(17.7,9.4)) + 1.8*sin(p.z*11.3) + 1.6*drift);
    let margin = surface.material.base_color.a + 0.071*roll + 0.024*cap;
    let edge_width = min(0.056,fwidth(margin));
    let fringe = 1.0-smoothstep(0.014,0.057+edge_width,abs(margin-0.223));
    let lace = smoothstep(-0.25,0.70,roll+0.32*cap);
    let foam = max(streak,fringe*froth*lace*0.67);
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
