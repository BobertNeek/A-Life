#import bevy_pbr::{
    forward_io::Vertex,
    mesh_functions,
    mesh_view_bindings::{globals, view, fog},
    view_transformations::position_world_to_clip,
}
#ifdef DISTANCE_FOG
#import bevy_pbr::pbr_functions::apply_fog
#endif
#import alife::island_sky_light::{SkyLight, sky_gradient, sky_noise}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> light: SkyLight;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var waves: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var wave_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(3) var<uniform> quality: u32;

struct Flow {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) data: vec4<f32>,
    @location(3) alpha: f32,
}

@vertex
fn vertex(in: Vertex) -> Flow {
    var out: Flow;
    let model = mesh_functions::get_world_from_local(in.instance_index);
    var p = mesh_functions::mesh_position_local_to_world(model,vec4(in.position,1.0)).xyz;
    let time = globals.time;
    let r = in.color.xyz;
    let kind = in.color.w;
    let uv = in.uv;
    let range = distance(model[3].xyz,view.world_position);
    out.data = in.color;
    out.uv = uv;
    out.alpha = 1.0;
    if kind < 1.5 {
        // Travel time increases linearly along the strip. Its vertices
        // descend quadratically so highlights accelerate under gravity.
        let clock = uv.y*r.z - time;
        let jitter = sin(clock*10.6 + 19.2*r.x + uv.x*r.y*2.7)
            + 0.38*sin(23.7*clock + 37.3*r.x + 6.4*uv.x*r.y);
        let free = smoothstep(0.0,0.48,uv.y);
        p.x += free * (0.094*jitter + 0.12*sin(5.11*clock + 21.0*r.x));
        p.z += (0.016 + 0.092*free) * jitter;
        p.y += 0.045*smoothstep(0.0,0.06,uv.y)*sin(17.21*clock + uv.x*4.0 + 9.0*r.x);
        if kind > 0.5 {
            out.alpha = 1.0 - smoothstep(73.0,178.0,range);
        }
    } else {
        let mist = kind < 2.5;
        let life = select(0.48+0.91*r.y,1.37+1.98*r.x,mist);
        let age = fract(time/life + r.x);
        let angle = 6.2831853*r.z;
        let dir = vec3(cos(angle),0.0,sin(angle));
        let right = view.world_from_view[0].xyz;
        let up = view.world_from_view[1].xyz;
        let near = 1.0 - smoothstep(36.0,select(86.0,160.0,mist),range);
        out.alpha = near * smoothstep(0.0,0.13,age) * (1.0-smoothstep(0.48,1.0,age));
        if mist {
            p += dir*age*2.47 + vec3(age*0.87,age*(2.1+2.74*r.y),0.47+age*1.6);
            p += (right*uv.x*1.22 + up*uv.y)*(0.47+1.25*r.y+1.41*age);
            out.data.y = age;
        } else {
            // v = g * life / 2, so the drops return to the water at age 1.
            let t = age*life;
            let velocity = dir*(0.72+2.05*r.x)+vec3(0.0,0.0,1.54);
            p += velocity*t + vec3(0.0,4.905*t*(life-t),0.0);
            let streak = velocity + vec3(0.0,4.905*(life-2.0*t),0.0);
            let local = vec2(dot(streak,right),dot(streak,up));
            let speed = length(local);
            let axis = select(vec2(0.0,1.0),local/max(0.0001,speed),speed>0.0001);
            let radius = 0.012+0.031*r.z;
            p += uv.x*radius*(axis.y*right-axis.x*up)
                + uv.y*(radius + speed*0.015)*(axis.x*right+axis.y*up);
            if quality == 0u || (quality == 1u && r.x > 0.42) {
                out.alpha = 0.0;
            }
        }
        if near <= 0.0 {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
    }
    out.world = p;
    out.position = position_world_to_clip(p);
    return out;
}

@fragment
fn fragment(in: Flow) -> @location(0) vec4<f32> {
    let kind = in.data.w;
    let t = globals.time;
    let uv = in.uv;
    let day = light.weather.x;
    let sun = day * (1.0-light.weather.z*0.79);
    let white = mix(vec3(0.038,0.066,0.13),vec3(1.19,1.42,1.49),day);
    let eye = normalize(view.world_position - in.world);
    var color = white;
    var alpha = in.alpha;
    let face = cross(dpdx(in.world),dpdy(in.world));
    let side = uv.x*in.data.y;
    let fly = uv.y*in.data.z - t;
    let wet = vec2(side*0.39 + 5.7*in.data.x,fly*0.72);
    let ripple = textureSample(waves,wave_sampler,wet);
    let froth = textureSample(waves,wave_sampler,wet*vec2(3.7,2.48) + vec2(0.09*t,0.21*t));
    let width = fwidth(side);
    if kind < 1.5 {
        let ribbon = kind > 0.5;
        let churn = smoothstep(0.0,0.74,uv.y);
        let curl = (ripple.r + 0.47*froth.g - 0.735) * (0.24 + 0.87*churn);
        let channels = vec2(side*1.83 + 71.0*in.data.x + curl,fly*4.81);
        let band = sky_noise(channels);
        let fine = sky_noise(channels*vec2(4.7,3.81)+vec2(ripple.b*0.67,band));
        // Advect broken flecks in free fall. In the shear layer a narrow
        // core feeds short-lived eddies and spindrift along either edge.
        let plume = sky_noise(channels * vec2(2.11,2.67) + vec2(17.3,3.81));
        let grit = sky_noise(channels * vec2(12.0,9.6)+vec2(fine,band));
        let bubbles = mix(grit,0.5,smoothstep(0.016,0.081,width));
        let separation = mix(fine,0.5,smoothstep(0.07,0.29,width));
        let noise = 0.24*band + 0.20*separation + 0.16*plume + 0.16*bubbles
            + 0.14*ripple.a + 0.10*froth.a;
        let beaten = smoothstep(0.08,0.9,uv.y);
        let air = smoothstep(0.39,0.66,noise + 0.088*beaten + 0.061*kind - 0.042);
        let edge = 1.0-abs(uv.x);
        let tear = (0.60-noise) * (0.67 + 1.35*kind + 0.41*beaten);
        alpha *= smoothstep(-0.012,0.23+0.16*kind,edge-tear);
        if ribbon {
            alpha *= smoothstep(0.0,0.18,uv.y) * smoothstep(0.394,0.605,noise) * 0.76;
        } else {
            alpha *= mix(0.26,0.89,air) * (1.0 - beaten*smoothstep(0.0,0.19,0.51-noise));
        }
        // Fade through the pool surface in metres, independent of drop height.
        let pool_height = (1.0-uv.y*uv.y)*4.905*in.data.z*in.data.z - 0.48;
        alpha *= smoothstep(-0.22,0.04,pool_height);
        let geometric = face / max(length(face),0.00000001);
        let normal = normalize(geometric * select(-1.0,1.0,dot(geometric,eye)>0.0)
            + vec3(ripple.r-0.5,0.26*(froth.g-0.5),ripple.g-0.5));
        let reflection = sky_gradient(light, reflect(-eye,normal));
        let grazing = pow(1.0-clamp(dot(eye,normal),0.0,1.0),3.0);
        let glint = pow(max(0.0,dot(normal,normalize(eye+light.key_direction.xyz))),48.0);
        let core = mix(vec3(0.002,0.019,0.033),vec3(0.008,0.194,0.192),day);
        let clear = mix(core,reflection,0.09+0.64*grazing);
        color = mix(clear,white * (0.19+0.47*separation+0.28*plume+0.32*bubbles),air);
        color += white * sun * (glint*1.44 + 0.53*smoothstep(0.54,0.74,noise+0.20*(bubbles-0.5)));
    } else if kind < 2.5 {
        let puff = uv*1.36 + vec2(in.data.x*34.0,in.data.y*1.32);
        let billow = 0.64*sky_noise(puff)+0.36*sky_noise(puff*3.12);
        alpha *= (1.0-smoothstep(0.13,0.98,length(uv)+0.45*(0.49-billow)))
            * (0.025+0.14*billow);
        color = white*(0.78+0.22*billow);
    } else {
        alpha *= (1.0-smoothstep(0.17,1.0,dot(uv,uv))) * 0.88;
        color = white*(0.88+0.92*sun*in.data.z);
    }
#ifdef DISTANCE_FOG
    color = apply_fog(fog,vec4(color,1.0),in.world,view.world_position).rgb;
#endif
    return vec4(color,clamp(alpha,0.0,1.0));
}
