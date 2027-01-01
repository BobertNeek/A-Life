// The Shaper's wheel. Every submesh uses the same world-space origin and
// height so a door, a roof and its fittings stay together through the pull.
import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    mesh_functions,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    view_transformations::position_world_to_clip,
};

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> bed: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<uniform> mold: vec4<f32>;

fn turn(a: f32) -> mat2x2<f32> {
    let c = cos(a);
    let s = sin(a);
    return mat2x2<f32>(vec2(c,s),vec2(-s,c));
}

@vertex
fn vertex(raw: Vertex) -> VertexOutput {
    let v = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(v.instance_index);
    let original = mesh_functions::mesh_position_local_to_world(model,vec4(v.position,1.0));
    let offset = original.xyz - bed.xyz;
    let local = turn(mold.w) * offset.xz / mold.xy;
    let t = bed.w;
    let level = clamp(offset.y/mold.z,0.0,1.0);
    // Hold long struts and the adjoining roof course in the same frame.
    // The soft lip rolls over the rising surface in the fragment pass.
    let wheel = smoothstep(0.0,0.58,t);
    let soft = 1.0-smoothstep(0.04,0.52,t);
    let spread = 1.0-soft*0.14+0.032*sin(6.28*wheel);
    let twist = 0.17*soft;
    let pull = turn(twist)*local*spread;
    let xz = turn(-mold.w)*(pull*mold.xy);
    let y = offset.y*(0.58+0.42*wheel) - 0.031*soft;
    let pos = bed.xyz+vec3(xz.x,y,xz.y);
    out.world_position = vec4(pos,1.0);
    out.position = position_world_to_clip(pos);
@if(VERTEX_NORMALS) {
    let n = mesh_functions::mesh_normal_local_to_world(v.normal,v.instance_index);
    let curl = turn(twist)*n.xz;
    out.world_normal = normalize(vec3(curl.x,n.y+0.35*soft,curl.y));
}
@if(VERTEX_TANGENTS) {
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(model,v.tangent,v.instance_index);
}
@if(VERTEX_UVS_A) { out.uv = v.uv; }
@if(VERTEX_UVS_B) { out.uv_b = v.uv_b; }
@if(VERTEX_COLORS) { out.color = v.color; }
@if(VERTEX_OUTPUT_INSTANCE_INDEX) { out.instance_index = v.instance_index; }
@if(VISIBILITY_RANGE_DITHER) {
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(v.instance_index,model[3]);
}
    return out;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in,front);
    surface.material.base_color = alpha_discard(surface.material.flags,surface.material.alpha_cutoff,surface.material.base_color);
    let p = in.world_position.xyz-bed.xyz;
    let q = turn(mold.w)*p.xz/mold.xy;
    let t = bed.w;
    let y = p.y/mold.z;
    let wobble = 0.039*sin(q.x*3.5+q.y*2.4) + 0.022*cos(q.y*6.1-q.x*4.6);
    let zone = clamp(y+wobble+0.049*length(q),0.0,1.0);
    let kiln = (t-0.695)*3.94 - zone;
    let dry = smoothstep(0.01,0.145,kiln);
    let edge = 1.0-smoothstep(0.012,0.079,abs(kiln));
    let heat = 1.0-smoothstep(0.03,0.20,abs(kiln));
    let pull = 1.0-smoothstep(0.5,0.70,t);
    let ridge = 0.074*sin(q.x*2.65+q.y*2.27+13.0*t) + 0.049*cos(q.y*3.85-q.x*2.12-17.0*t);
    // Stagger neighbouring blocks within a course. The small reveal
    // offsets die out before the firing front reaches the finished roof.
    let course = floor(max(p.y,0.0)*3.4);
    let block = floor((p.x+p.z)*1.55+0.5*course);
    let order = fract(sin(block*31.27+course*11.39)*4375.17);
    let joint = 1.0-smoothstep(0.0,0.08,fract(max(p.y,0.0)*3.4));
    let below = 1.47*t+0.026-(y+0.48*ridge*pull+0.082*order*pull);
    let lip = 1.0-smoothstep(0.01,0.108,below);
    let raw = p.y*32.0+2.7*sin(2.2*p.x+1.74*p.z-t*7.4)+1.36*cos(p.z*4.3-t*5.2);
    let detail = 1.0-smoothstep(0.7,3.1,fwidth(raw));
    let stroke = sin(raw)*detail;
    let dust = sin(p.z*75.0+p.y*58.0)*sin(p.x*102.0-p.y*87.0)*detail;
    let variegation = 0.50+0.13*stroke+0.26*sin(y*8.1+3.7*q.x+1.7*q.y);
    let clay = mix(vec3(0.148,0.032,0.016),vec3(0.405,0.108,0.042),variegation);
    let wet = clay*(1.0-0.22*joint*pull)*(1.0+0.092*dust)*mix(0.62,1.0,smoothstep(0.0,0.23,y));
    let tint = mix(wet,surface.material.base_color.rgb,dry);
    surface.material.base_color = vec4(tint,surface.material.base_color.a);
    surface.material.perceptual_roughness = mix(0.47+0.057*stroke,surface.material.perceptual_roughness,dry);
    surface.material.metallic *= dry;
    let groove = 0.059*stroke+0.043*dust;
    let n = normalize(in.world_normal+groove*vec3(0.41,1.0,0.34)+vec3(0.0,0.82*lip,0.0));
    surface.N = normalize(mix(n,surface.N,dry));
    let fired = vec3(1.44,0.164,0.012)*heat*heat + vec3(3.36,1.15,0.102)*edge
            + vec3(1.83,0.458,0.058)*lip*lip*pull;
    if below < 0.0 && t < 0.69 { discard; }
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface,apply_pbr_lighting(surface)+vec4(fired,0.0));
    return out;
}
