#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::globals,
    pbr_functions::main_pass_post_lighting_processing,
    pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT},
}
#import alife::island_sky_light::sky_noise

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> radiance: vec4<f32>;

// Each tongue narrows, curls and breaks as it rises. Vary its fuel at
// the base before advecting the disturbance up through the flame.
fn plume(p: vec2<f32>, t: f32, center: f32, width: f32, height: f32) -> f32 {
    let age = t - 0.83*p.y;
    let phase = 13.7*center;
    let pulse = sin(4.3*age+phase) * 0.145 + sin(9.7*age-2.1*phase) * 0.087;
    let h = p.y / (height * (1.0 + pulse));
    let sway = 0.095 * sin(phase + age*5.1) + 0.044*sin(phase-7.3*age);
    let x = (p.x - center*(1.0-0.42*h) - h*sway) / width;
    return 1.0 - h - abs(x) * (0.77 + 0.32*h);
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    let uv = in.uv;
    // Offset the two crossed log planes so the flames don't move in lockstep.
    let time = globals.time + 2.71*abs(in.world_normal.x);
    let p = vec2(uv.x-0.5,1.0-uv.y);
    let flow = vec2(5.6*p.x,3.3*p.y - 3.4*time);
    let wave = sky_noise(flow) - 0.5;
    let curl = sky_noise(flow*2.27 + wave*1.7 + vec2(1.7,time)) - 0.5;
    let eddy = sky_noise(flow*5.81 + curl*2.62) - 0.5;
    let wobble = (wave + 0.53*curl + 0.22*eddy) * (0.055 + p.y*0.34);
    let q = vec2(p.x + wobble, p.y - 0.12*curl);
    let middle = plume(q,time,0.036,0.148,0.80);
    let left = plume(q,time,-0.195,0.138,0.49);
    let right = plume(q,time,0.242,0.106,0.59);
    let shape = max(max(middle,left),right) + 0.38*wave + 0.29*curl + 0.19*eddy;
    let envelope = (1.0-smoothstep(0.39,0.50,abs(p.x))) *
        (1.0-smoothstep(0.80,1.0,p.y)) * smoothstep(0.0,0.12,p.y);
    let aa = clamp(fwidth(shape)*0.69,0.028,0.26);
    let flame = smoothstep(-0.05-aa,0.18+aa,shape);
    let halo = smoothstep(-0.63,0.09,shape);
    let alpha = envelope * (0.12*halo + 0.81*flame);
    let core = smoothstep(0.16,0.84,shape-0.26*p.y+0.20*eddy);
    let streak = smoothstep(0.016,0.30,abs(shape-0.19+curl*0.14));
    let density = (0.59+0.41*core) * (1.0-0.21*streak) + 0.21*eddy;
    let heat = mix(vec3(1.5,0.10,0.006),radiance.rgb,smoothstep(-0.14,0.49,shape));
    let color = heat * density * mix(vec3(1.0),vec3(1.8,4.1,13.5),core);
    var surface = pbr_input_new();
    surface.world_position = in.world_position;
    surface.material.flags = STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND | STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, vec4(color,alpha));
    return out;
}
