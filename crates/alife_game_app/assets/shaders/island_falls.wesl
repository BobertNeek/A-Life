import bevy_pbr::render::{
    forward_io::Vertex,
    mesh_functions,
    mesh_view_bindings::{globals, view},
    view_transformations::position_world_to_clip,
};

@if(DISTANCE_FOG)
import bevy_pbr::render::{mesh_view_bindings::fog, pbr_functions::apply_fog};
import package::shaders::island_sky_light::{SkyLight, sky_gradient, sky_noise};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> light: SkyLight;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var waves: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var wave_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var<uniform> quality: u32;

struct Flow {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) data: vec4<f32>,
    @location(3) alpha: f32,
    @location(4) slope: f32,
    @location(5) fold: vec2<f32>,
}

@vertex
fn vertex(raw: Vertex) -> Flow {
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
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
    out.fold = vec2(0.0);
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
        // Recover the transverse profile built by Jets::stream. The wide
        // curtain has 16 spans, enough to resolve the main corrugation.
        // Leave its higher harmonic to the ripples to avoid faceted glints.
        let span = uv.x*r.y*(1.0 + uv.y*(0.25 + 0.12*sin(15.0*r.x + 8.0*uv.y)));
        let phase = span*4.1 + 13.0*r.x + 1.6*uv.y;
        let release = clamp(uv.y/0.18,0.0,1.0);
        let lateral = (0.21+0.79*uv.y)*out.slope + 0.34*(1.0-uv.y);
        // X component of the normal to the sloping, fluted surface, and
        // signed exposure of the ridge. Both vanish at the shared lip.
        out.fold = vec2(-0.738*cos(phase)*lateral, sin(phase)) * release;
        p.x += free * (0.094*jitter + 0.12*sin(5.11*clock + 21.0*r.x));
        p.z += 0.108*free*jitter;
        p.y += 0.045*smoothstep(0.0,0.18,uv.y)*sin(17.21*clock + uv.x*4.0 + 9.0*r.x);
        if kind > 0.5 {
            // The flow pinches into packets as it gathers speed. Keep the
            // centre of a packet coherent across the strip's five vertices.
            let pulse = sin(clock*13.7 + r.x*28.4) + 0.48*sin(clock*22.8 + r.x*65.1);
            p.x += free * (0.09*pulse + uv.x*r.y*(0.12*pulse - 0.05));
            p.z += free * (0.12*pulse + 0.18*(1.0-uv.x*uv.x));
            out.alpha = 1.0 - smoothstep(73.0,178.0,range);
        }
    } else {
        let source = p;
        let channel = kind == 2.25 || kind == 3.25;
        let mist = kind < 2.5;
        let airborne = kind > 3.5;
        let seed = select(r.x,kind-4.0,airborne);
        let near = 1.0 - smoothstep(36.0,select(86.0,160.0,mist),range);
        if near <= 0.0 || (!mist && (quality == 0u || (quality == 1u && seed > 0.42))) {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
        let splash_life = 0.39+0.84*r.y*r.y;
        // Reuse part of the mist budget as short bursts of whitewater
        // just above the plunge pool. The finer mist drifts away slowly.
        let burst = mist && seed < 0.58;
        let mist_life = select(1.37+1.98*seed,0.57+0.53*r.y,burst);
        let life = select(select(splash_life,mist_life,mist),0.24+0.25*seed,airborne);
        // Decouple birth phase from lifetime to avoid synchronized pulses.
        let age = fract(time*select(1.0,1.77,channel)/life + fract(13.71*seed));
        let right = view.world_from_view[0].xyz;
        let up = view.world_from_view[1].xyz;
        out.alpha = near * smoothstep(0.0,0.13,age) * (1.0-smoothstep(0.48,1.0,age));
        let angle = 6.2831853*r.z;
        let dir = vec3(cos(angle),0.0,sin(angle));
        if burst {
            let arc = age * (1.0-age);
            p += dir*age*0.93 + vec3(0.0,4.905*life*life*arc,age*1.41);
            p += (right*uv.x + up*uv.y*(1.48-0.84*age))*(0.26+0.32*r.y+0.54*age);
            out.data.y = age;
        } else if mist {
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
            let radius = (0.01+0.019*size*size)*select(1.0,0.79,airborne);
            let exposure = select(0.004,0.0022,airborne);
            p += uv.x*radius*(axis.y*right-axis.x*up)
                + uv.y*(radius + speed*exposure)*(axis.x*right+axis.y*up);
            out.data.z = size;
        }
        if channel {
            p = source + (p-source)*select(0.32,0.22,mist);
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
    let wet = vec2(side*0.34 + 5.7*in.data.x,fly*1.33);
    let dx = dpdx(wet);
    let dy = dpdy(wet);
    let river = vec2(in.world.x,in.world.z-0.83*in.world.y-3.82*t)*0.105;
    let river_dx = dpdx(river);
    let river_dy = dpdy(river);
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
        // Warp the two smaller scales of the shared, mipmapped wave
        // field in flight space. All three accelerate with the same jet.
        let detail = vec2(3.67,3.19);
        let curl = (ripple.rg-0.5)*(0.025+0.12*roll);
        let froth = textureSampleGrad(waves,wave_sampler,wet*detail+curl,dx*detail,dy*detail);
        let grain = vec2(8.9,8.3);
        let spray = textureSampleGrad(waves,wave_sampler,wet*grain+curl+0.07*froth.rg,dx*grain,dy*grain);
        let plume = ripple.a;
        let bubbles = spray.g;
        let separation = froth.r;
        let noise = 0.19*ripple.g + 0.18*separation + 0.25*plume + 0.21*bubbles
            + 0.09*spray.a + 0.08*froth.a;
        let beaten = smoothstep(0.32,0.94,uv.y);
        let shear = smoothstep(0.42,0.94,abs(uv.x)) * (1.0-roll);
        let crest = in.fold.y;
        let air = smoothstep(0.40,0.72,noise + 0.103*roll + 0.057*beaten
            + (0.056-0.029*kind)*crest
            + 0.027*kind + 0.087*shear - 0.119);
        let edge = 1.0-abs(uv.x);
        // Keep even bright foam transparent at the cut edge of each strip.
        // The fine current breaks up the fringe as the jets fan out.
        let fray = kind*roll*((0.35+0.52*beaten)*(0.5-separation) + 0.37*(0.5-bubbles));
        let tear = max(0.0,(0.60-noise)*(0.67+1.35*kind+0.41*beaten)+fray);
        alpha *= smoothstep(0.0,0.23+0.16*kind,edge-tear);
        if ribbon {
            let scatter = noise + roll*(0.13*(bubbles-0.5) + 0.09*(separation-0.5));
            alpha *= smoothstep(0.045,0.24,uv.y) * smoothstep(0.40,0.66,scatter) * 0.70;
        } else {
            alpha *= smoothstep(-0.08,0.015,uv.y) * mix(mix(0.72,0.47,roll),0.86,air)
                * (1.0 - beaten*smoothstep(0.0,0.19,0.51-noise));
        }
        // Fade through the pool surface in metres, independent of drop height.
        let pool_height = (1.0-uv.y*uv.y)*4.905*in.data.z*in.data.z - 0.48;
        alpha *= smoothstep(-0.22,0.04,pool_height);
        // Interpolate the ballistic slope before normalizing, so reflections
        // flow across the triangles. Round the narrow jets after release.
        let curl_side = kind*uv.x*roll*(0.38-0.20*beaten);
        let surface = normalize(vec3(in.fold.x,1.0,in.slope)) + vec3(curl_side,0.0,0.0);
        let normal = normalize(surface + vec3(ripple.r-0.5,0.26*(froth.g-0.5),ripple.g-0.5)
            * (0.28+0.72*roll));
        let reflection = sky_gradient(light, reflect(-eye,normal));
        let grazing = pow(1.0-min(abs(dot(eye,normal)),1.0),3.0);
        let glint = pow(max(0.0,dot(normal,normalize(eye+light.key_direction.xyz))),48.0);
        let core = mix(vec3(0.002,0.019,0.033),vec3(0.006,0.185,0.204),day);
        let clear = mix(core*(0.72+0.56*ripple.a),reflection,0.055+0.56*grazing);
        // Light penetrates the thin lip. Recessed folds and the deep
        // column below it receive progressively more cool skylight.
        // Detached jets catch open sky while the sheet behind them sits
        // in their shade. Break up the ridges as the water aerates.
        let exposure = (0.16*crest + roll*(0.30*kind-0.13))*(1.0-0.51*beaten);
        let lit = clamp(0.46 + 0.46*dot(normal,light.key_direction.xyz)
            + 0.31*(plume-0.5) - 0.23*beaten + exposure,0.0,1.0);
        let tint = mix(vec3(0.31,0.52,0.62),vec3(1.07,1.0,0.94),lit);
        color = mix(clear,white * tint * (0.11+0.54*separation+0.23*plume+0.44*bubbles),air);
        let sparkle = smoothstep(0.59,0.79,noise+0.34*(bubbles-0.5));
        color += white * sun * (glint*1.44 + (0.05+0.36*air)*sparkle);
    } else if kind < 2.5 {
        let puff = uv*1.36 + vec2(in.data.x*34.0,in.data.y*1.32);
        let billow = 0.64*sky_noise(puff)+0.36*sky_noise(puff*3.12);
        let burst = in.data.x < 0.58;
        let rim = length(uv) + select(0.45,0.96,burst)*(0.49-billow);
        let density = select(0.023+0.093*billow,0.04+0.55*billow,burst);
        alpha *= (1.0-smoothstep(0.11,0.97,rim))*density*(1.0-smoothstep(0.67,1.0,length(uv)));
        color = white*(0.47+0.55*billow+0.13*uv.y);
        // Subtle sunlit afternoon rainbow prism across the drifting Mist Falls spray.
        if !burst {
            let afternoon = smoothstep(0.10, 0.45, light.key_direction.x) * smoothstep(0.50, 0.85, sun);
            if afternoon > 0.001 {
                let sun_dir = normalize(light.key_direction.xyz);
                let anti = dot(eye, sun_dir);
                let band = clamp((anti - 0.68) / 0.13, 0.0, 1.0);
                let arch = sin(band * 3.14159265) * smoothstep(0.68, 0.71, anti) * (1.0 - smoothstep(0.79, 0.82, anti));
                let prism = vec3(
                    1.0 - smoothstep(0.05, 0.55, band),
                    sin(band * 3.14159265),
                    smoothstep(0.45, 0.95, band),
                );
                color = mix(color, color + prism * 0.55, arch * afternoon * 0.48);
                alpha = min(1.0, alpha + arch * afternoon * 0.045 * (1.0 - smoothstep(0.25, 0.95, rim)));
            }
        }
    } else {
        alpha *= (1.0-smoothstep(0.17,1.0,dot(uv,uv))) * 0.88;
        color = white*(0.88+0.92*sun*in.data.z);
    }
@if(DISTANCE_FOG) {
    color = apply_fog(fog,vec4(color,1.0),in.world,view.world_position, in.position.xy).rgb;
}
    return vec4(color,clamp(alpha,0.0,1.0));
}
