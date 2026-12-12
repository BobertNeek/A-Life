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
    @location(4) slope: f32,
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
    var range: f32;
    if view.clip_from_view[3][3] == 1.0 {
        // Match island_water's visible height so camera backoff cannot hide spray.
        range = 2.0 / abs(view.clip_from_view[1][1]);
    } else {
        range = distance(model[3].xyz,view.world_position);
    }
    out.data = in.color;
    out.uv = uv;
    out.alpha = 1.0;
    out.slope = 0.0;
    if kind < 1.5 {
        // CHUTES in falls.rs, split at the same reaches as island_water.
        // Each cross section spans X, so only the downstream run and the
        // vertical velocity set its pitch. Detached jets travel farther.
        let z = model[3].z;
        let run = select(8.65,select(8.05,10.0,z < -166.0),z < -128.0)
            + kind*(0.36+1.65*r.x);
        let approach = select(0.159,0.043,z < -128.0);
        out.slope = select(9.81*r.z*r.z*uv.y/run,approach,uv.y < 0.0);
        // Travel time increases linearly along the strip. Its vertices
        // descend quadratically so highlights accelerate under gravity.
        let clock = uv.y*r.z - time;
        let jitter = sin(clock*10.6 + 19.2*r.x + uv.x*r.y*2.7)
            + 0.38*sin(23.7*clock + 37.3*r.x + 6.4*uv.x*r.y);
        let free = smoothstep(0.0,0.48,uv.y);
        p.x += free * (0.094*jitter + 0.12*sin(5.11*clock + 21.0*r.x));
        p.z += 0.108*free*jitter;
        p.y += 0.045*smoothstep(0.0,0.18,uv.y)*sin(17.21*clock + uv.x*4.0 + 9.0*r.x);
        if kind > 0.5 {
            out.alpha = 1.0 - smoothstep(73.0,178.0,range);
        }
    } else {
        let mist = kind < 2.5;
        let airborne = kind > 3.5;
        let seed = select(r.x,kind-4.0,airborne);
        let near = 1.0 - smoothstep(36.0,select(86.0,160.0,mist),range);
        if near <= 0.0 || (!mist && (quality == 0u || (quality == 1u && seed > 0.42))) {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
        let splash_life = 0.39+0.84*r.y*r.y;
        let life = select(select(splash_life,1.37+1.98*seed,mist),0.24+0.25*seed,airborne);
        // Decouple birth phase from lifetime to avoid synchronized pulses.
        let age = fract(time/life + fract(13.71*seed));
        let right = view.world_from_view[0].xyz;
        let up = view.world_from_view[1].xyz;
        out.alpha = near * smoothstep(0.0,0.13,age) * (1.0-smoothstep(0.48,1.0,age));
        let angle = 6.2831853*r.z;
        let dir = vec3(cos(angle),0.0,sin(angle));
        if mist {
            p += dir*age*2.47 + vec3(age*0.87,age*(1.6+2.25*r.y),0.47+age*1.6);
            p += (right*uv.x*1.22 + up*uv.y)*(0.38+1.07*r.y+1.24*age);
            out.data.y = age;
        } else {
            // Pool droplets rebound upwards. Spray shed by the curtain
            // inherits its forward and downward velocity at release.
            let t = age*life;
            let rebound = dir*(0.72+2.05*seed)+vec3(0.0,4.905*life,1.54);
            let velocity = select(rebound,r,airborne);
            p += velocity*t - vec3(0.0,4.905*t*t,0.0);
            let streak = velocity - vec3(0.0,9.81*t,0.0);
            let local = vec2(dot(streak,right),dot(streak,up));
            let speed = length(local);
            let axis = select(vec2(0.0,1.0),local/max(0.0001,speed),speed>0.0001);
            let size = fract(37.71*seed);
            let radius = (0.008+0.016*size*size)*select(1.0,0.68,airborne);
            let exposure = select(0.004,0.0022,airborne);
            p += uv.x*radius*(axis.y*right-axis.x*up)
                + uv.y*(radius + speed*exposure)*(axis.x*right+axis.y*up);
            out.data.z = size;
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
    var eye: vec3<f32>;
    if view.clip_from_view[3][3] == 1.0 {
        eye = view.world_from_view[2].xyz;
    } else {
        eye = normalize(view.world_position - in.world);
    }
    var color = white;
    var alpha = in.alpha;
    let side = uv.x*in.data.y;
    let fly = uv.y*in.data.z - t;
    // Take derivatives before branching so spray needs no wave texture reads.
    let wet = vec2(side*0.34 + 5.7*in.data.x,fly*0.54);
    let dx = dpdx(wet);
    let dy = dpdy(wet);
    let river = vec2(in.world.x,in.world.z-0.83*in.world.y-3.82*t)*0.105;
    let river_dx = dpdx(river);
    let river_dy = dpdy(river);
    let width = fwidth(side);
    if kind < 1.5 {
        let ribbon = kind > 0.5;
        let roll = smoothstep(0.035,0.43,uv.y);
        var ripple = textureSampleGrad(waves,wave_sampler,wet,dx,dy);
        if uv.y < 0.22 {
            // Match island_water's world-space current at the crest. Blend
            // samples, never clocks, so the pattern cannot stretch over time.
            let swell = textureSampleGrad(waves,wave_sampler,river,river_dx,river_dy);
            ripple = mix(swell,ripple,smoothstep(0.0,0.22,uv.y));
        }
        let detail = vec2(3.7,2.1);
        let froth = textureSampleGrad(waves,wave_sampler,wet*detail,dx*detail,dy*detail);
        let churn = smoothstep(0.0,0.74,uv.y);
        let curl = (ripple.r + 0.28*froth.g - 0.64) * (0.14 + 0.66*churn);
        let channels = vec2(side*1.83 + 71.0*in.data.x + curl,fly*3.28);
        let band = sky_noise(channels);
        let fine = sky_noise(channels*vec2(4.7,3.4)+vec2(ripple.b*0.51,band));
        // Larger coherent tongues of water survive between the finer foam.
        let plume = sky_noise(channels * vec2(0.68,0.47) + vec2(17.3,3.81));
        let grit = sky_noise(channels * vec2(12.0,6.8)+vec2(fine,band));
        let bubbles = mix(grit,0.5,smoothstep(0.016,0.081,width));
        let separation = mix(fine,0.5,smoothstep(0.07,0.29,width));
        let noise = 0.20*band + 0.16*separation + 0.24*plume + 0.16*bubbles
            + 0.14*ripple.a + 0.10*froth.a;
        let beaten = smoothstep(0.32,0.94,uv.y);
        let shear = smoothstep(0.42,0.94,abs(uv.x)) * (1.0-roll);
        let air = smoothstep(0.365,0.67,noise + 0.115*roll + 0.04*beaten
            + 0.06*kind + 0.087*shear - 0.136);
        let edge = 1.0-abs(uv.x);
        // Keep even bright foam transparent at the cut edge of each strip.
        // The fine current breaks up the fringe as the jets fan out.
        let fray = kind*roll*(0.18+0.28*beaten)*(0.5-separation);
        let tear = max(0.0,(0.60-noise)*(0.67+1.35*kind+0.41*beaten)+fray);
        alpha *= smoothstep(0.0,0.23+0.16*kind,edge-tear);
        if ribbon {
            alpha *= smoothstep(0.045,0.24,uv.y) * smoothstep(0.394,0.605,noise) * 0.76;
        } else {
            alpha *= smoothstep(-0.08,0.015,uv.y) * mix(mix(0.76,0.31,roll),0.89,air)
                * (1.0 - beaten*smoothstep(0.0,0.19,0.51-noise));
        }
        // Fade through the pool surface in metres, independent of drop height.
        let pool_height = (1.0-uv.y*uv.y)*4.905*in.data.z*in.data.z - 0.48;
        alpha *= smoothstep(-0.22,0.04,pool_height);
        // Interpolate the ballistic slope before normalizing, so reflections
        // flow across the triangles. Round the narrow jets after release.
        let curl_side = kind*uv.x*roll*(0.38-0.20*beaten);
        let surface = normalize(vec3(0.0,1.0,in.slope)) + vec3(curl_side,0.0,0.0);
        let normal = normalize(surface + vec3(ripple.r-0.5,0.26*(froth.g-0.5),ripple.g-0.5)
            * (0.28+0.72*roll));
        let reflection = sky_gradient(light, reflect(-eye,normal));
        let grazing = pow(1.0-min(abs(dot(eye,normal)),1.0),3.0);
        let glint = pow(max(0.0,dot(normal,normalize(eye+light.key_direction.xyz))),48.0);
        let core = mix(vec3(0.002,0.019,0.033),vec3(0.005,0.142,0.147),day);
        let clear = mix(core*(0.72+0.56*ripple.a),reflection,0.055+0.56*grazing);
        color = mix(clear,white * (0.19+0.47*separation+0.28*plume+0.32*bubbles),air);
        color += white * sun * (glint*1.44 + (0.09+0.38*air)*smoothstep(0.54,0.74,noise+0.20*(bubbles-0.5)));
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
