import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::{globals, view},
    pbr_functions::main_pass_post_lighting_processing,
    pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT},
};
import package::shaders::island_sky_light::sky_noise;

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> radiance: vec4<f32>;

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
    let clock = globals.time;
    let time = clock + 2.71*abs(in.world_normal.x);
    // Keep the same beat as the pavilion point light. The slower changes
    // in fuel feed both the brightness and the height of the flame.
    let fuel = sky_noise(vec2(clock*3.1,1.23)) - 0.5;
    let pulse = 0.14*sin(clock*11.3) + 0.085*sin(clock*20.7) + 0.23*fuel;
    let p = vec2(uv.x-0.5,1.0-uv.y);
    let flow = vec2(5.6*p.x,3.3*p.y - 3.4*time);
    let wave = sky_noise(flow) - 0.5;
    let curl = sky_noise(flow*2.27 + wave*1.7 + vec2(1.7,time)) - 0.5;
    // Stretch fine folds along the updraft.
    let eddy = sky_noise(flow*vec2(6.9,3.1) + curl*2.62 + vec2(wave*2.0,0.0)) - 0.5;
    let wobble = (wave + 0.53*curl + 0.22*eddy) * (0.055 + p.y*0.34);
    let q = vec2(p.x + wobble, p.y*(1.0 - 0.20*fuel) - 0.12*curl);
    let middle = plume(q,time,0.036,0.148,0.80);
    let left = plume(q,time,-0.195,0.138,0.49);
    let right = plume(q,time,0.242,0.106,0.59);
    let detail = 1.0 - smoothstep(0.012,0.045,fwidth(p.x));
    // Narrow twisting filaments advect with the rising gases. Leave the
    // coarse plume intact when the camera backs out of the pavilion.
    let stream = vec2(q.x*48.0 + curl*2.3, p.y*10.0 - 9.1*time + eddy);
    let fine = (sky_noise(stream) - 0.5) * detail;
    let shape = max(max(middle,left),right) + 0.38*wave + 0.29*curl + 0.19*eddy + 0.13*fine;
    let envelope = (1.0-smoothstep(0.39,0.50,abs(p.x))) *
        (1.0-smoothstep(0.80,1.0,p.y)) * smoothstep(0.0,0.12,p.y);
    let aa = clamp(fwidth(shape)*0.69,0.028,0.26);
    let flame = smoothstep(-0.05-aa,0.18+aa,shape);
    let halo = smoothstep(-0.63,0.09,shape);
    let fold = eddy * detail + 0.56*fine;
    let body = 0.10*halo + flame*(0.74 + 0.16*fold - 0.20*p.y);
    // A brighter folded sheet catches the eye inside the translucent orange edge.
    let rim = 1.0-smoothstep(0.012,0.105+aa,abs(shape-0.22+0.19*curl+0.16*fold));
    let core = smoothstep(0.16,0.84,shape-0.32*p.y+0.44*fold+0.15*rim);
    let density = 0.43 + 0.36*core + 0.25*rim + 0.31*fold;
    let heat = mix(vec3(1.5,0.10,0.006),radiance.rgb,smoothstep(-0.14,0.49,shape-0.14*p.y));
    let tongue = heat * density * mix(vec3(1.0),vec3(1.8,4.1,13.5),core);

    // Pockets of heat stay on the fuel as the tongues lift away from it.
    let coal = mix(0.5,sky_noise(p*vec2(23.0,15.0)+7.2),detail);
    let ember = smoothstep(0.26,0.87,coal+0.22*wave);
    let bed = (1.0-smoothstep(0.10,0.32,p.y)) * (0.12+0.56*ember);
    let glow = radiance.rgb * vec3(0.78,0.31,0.10) * (0.32+0.68*ember);
    let coal_weight = bed*(1.0-body);
    // The back of the fire is offset along the view ray. Its thinner,
    // independently rising folds show through breaks in the front sheet.
    let eye = view.world_position.xz - in.world_position.xz;
    let direction = eye * inverseSqrt(max(dot(eye,eye),0.0001));
    let tangent = vec2(in.world_normal.z,-in.world_normal.x);
    let offset = dot(direction,tangent) * 0.125;
    let rear_p = vec2(p.x - offset - 0.061*wave + 0.029*eddy, p.y+0.016);
    let drift = sky_noise(rear_p*vec2(13.5,5.6)-vec2(0.7,4.2*time)) - 0.5;
    let rear = max(plume(rear_p,time-0.37,-0.118,0.122,0.69),
                   plume(rear_p,time-0.37,0.139,0.128,0.57)) + drift*0.56 + 0.19*curl;
    let ribbon = 1.0 - smoothstep(0.0,0.14+aa,abs(rear-0.14+0.21*fold));
    let rear_weight = (0.32*smoothstep(-0.12-aa,0.28+aa,rear) + 0.33*ribbon)
        * (1.0-body-coal_weight);
    let fire = body + coal_weight + rear_weight;
    let lit = glow*((1.0+0.25*pulse)*coal_weight) + tongue*((1.0+pulse)*body)
        + radiance.rgb*vec3(1.07,0.63,0.21)*(0.60+0.43*ribbon+0.25*drift)*rear_weight;

    // Thin exhaust drifts more slowly than the burning gases. Only reveal it
    // in the gaps above the fire, leaving the stonework visible through it.
    let draft = sky_noise(vec2(8.0*p.x + 0.9*wave, 3.2*p.y - 1.37*time));
    let wisp = p.x + 0.28*(draft-0.5) + 0.12*curl;
    let smoke = 0.105 * smoothstep(0.35,0.78,p.y) * (1.0-smoothstep(0.02,0.23,abs(wisp)))
        * smoothstep(0.25,0.78,draft+0.32*wave) * (1.0-fire);
    let haze = vec3(0.19,0.155,0.13) + vec3(0.36,0.12,0.02)*halo*(1.0+pulse);
    let opacity = fire + smoke;
    let color = (lit + haze*smoke) / max(opacity,0.0001);

    // Suppress the thin vertical seam where one crossed plane turns edge-on.
    let facing = abs(dot(direction,in.world_normal.xz));
    let alpha = envelope * opacity * smoothstep(0.25,0.60,facing);
    var surface = pbr_input_new();
    surface.world_position = in.world_position;
    surface.material.flags = STANDARD_MATERIAL_FLAGS_ALPHA_MODE_BLEND | STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, vec4(color,alpha));
    return out;
}
