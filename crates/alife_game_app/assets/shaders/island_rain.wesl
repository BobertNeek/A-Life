import bevy_pbr::render::{
    forward_io::Vertex, mesh_functions,
    mesh_view_bindings::{globals,view},
    view_transformations::position_world_to_clip,
};

struct RainCover {
    pavilion: vec4<f32>,
    bridge: vec4<f32>,
    banks: vec4<f32>,
    tree_den: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> bounds: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var heights: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var height_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var<uniform> cover: RainCover;

struct Drop {
    @builtin(position) position: vec4<f32>,
    // Local coordinates, opacity and bead separation (-1 streak, -2 ground spray).
    @location(0) shape: vec4<f32>,
}

// Height, splash strength and openness below the canopy. A bead shed by
// the thatch starts below the roof and falls directly onto the ground.
fn obstruction(xz: vec2<f32>, runoff: bool) -> vec3<f32> {
    let pavilion = cover.pavilion;
    let delta = abs(xz - pavilion.xy);
    let deck = xz - cover.bridge.xy;
    if !runoff && all(delta < vec2(4.29,3.72)) {
        let hip = clamp(min((4.29 - delta.x) / 1.98,1.0 - delta.y / 3.72),0.0,1.0);
        return vec3(mix(pavilion.z,pavilion.w,hip) - 0.28*sin(3.14159*hip) + 0.08,0.0,1.0);
    }
    if all(abs(deck) <= cover.bridge.zw) {
        let plank = 0.5 + 0.5*deck/cover.bridge.zw;
        let banks = mix(cover.banks.xy,cover.banks.zw,plank.y);
        let arch = mix(banks.x,banks.y,plank.x) + 2.78*plank.x*(1.0-plank.x);
        return vec3(arch+0.008,0.78,1.0);
    }
    let uv = (xz - bounds.xy) / bounds.zw;
    let bed = textureSampleLevel(heights,height_sampler,uv,0.0);
    let height = dot(bed.rg * 255.0,vec2(256.0,1.0))/128.0 - 128.0;
    if all(abs(xz - cover.tree_den.xy) <= cover.tree_den.zw) {
        return vec3(height+4.6,0.0,1.0);
    }
    // The water material handles its own waves. Don't spray submerged banks.
    let open = select(bed.a,1.0,runoff);
    return vec3(max(0.0,height),smoothstep(0.55,0.94,bed.b)*open,open);
}

fn seeds(i: f32) -> vec4<f32> {
    let a = fract(i * vec4(0.1031,0.1030,0.0973,0.1099));
    let p = a + dot(a, a.wzxy + 33.33);
    return fract((p.xxyz + p.yzzw) * p.zywx);
}

struct Flight {
    tip: vec3<f32>,
    speed: f32,
    drift: vec2<f32>,
    fade: f32,
}

// Follow the four scalloped edges in build_sanctuary_props.py. Runoff
// repeatedly collects on the same straw tips, then accelerates as it falls.
fn eave_drop(r: vec4<f32>, face: u32) -> Flight {
    let pavilion = cover.pavilion;
    let u = 0.025+0.95*r.x;
    let along = 2.0*u-1.0;
    let side = select(-1.0,1.0,face == 1u || face == 2u);
    let end = (face & 1u) != 0u;
    // The roof generator maps its horizontal Y axis to negative world Z.
    let edge = select(vec2(-side*4.12*along,-side*3.55),vec2(side*4.12,-side*3.55*along),end);
    let ridge = select(-side*2.14*along,side*2.14,end);
    let outward = normalize(edge-vec2(ridge,0.0));
    let scallop = sin(3.14159*u)*(0.06*cos(7.0*u)+0.075*sin(29.0*u));
    let lip = pavilion.z-0.07 + 0.10*along*along + 0.055*sin(3.14159*u)*sin(19.0*u+f32(face));
    let period = 1.24+1.53*r.y;
    let age = fract(globals.time/period+r.z)*period;
    let flow = outward*(0.23+0.18*r.w);
    let xz = pavilion.xy+edge + outward*(scallop+0.055) + flow*age;
    let y = lip-0.21 - age*(0.48+4.905*age);
    let speed = 0.48+9.81*age;
    return Flight(vec3(xz.x,y,xz.y),speed,flow/speed,smoothstep(0.0,0.065,age));
}

fn shower_drop(r: vec4<f32>, focus: vec3<f32>, radius: f32) -> Flight {
    let speed = mix(7.4,11.2,r.w);
    // Wrap an absolute falling column around the focus. A pan only replaces
    // drops at the faded perimeter. Nearby rain remains fixed to the world.
    let lower = focus.y - 7.0;
    let cycle = r.z - (globals.time * speed + lower) / 23.0;
    let y = lower + 23.0 * fract(cycle);
    // Nearby drops lean with the same gust. Sample at the trajectory's
    // sea-level crossing so its direction stays fixed through the splash.
    let gust = sin(1.37*(r.z-floor(cycle))*23.0/speed);
    let drift = vec2(0.225,0.085) + gust*vec2(0.053,-0.029) + (r.zy-0.5)*0.060;
    let source = r.xy + floor(cycle)*vec2(0.618034,0.414214);
    let local = (fract(source - (focus.xz + drift*y)/(2.0*radius) + 0.5) - 0.5)*2.0;
    let xz = focus.xz + local*radius;
    let edge = max(abs(local.x),abs(local.y));
    let fade = (1.0-smoothstep(0.76,0.99,edge)) * (1.0-smoothstep(12.0,16.0,y-focus.y))
        * smoothstep(0.0,1.5,y-lower);
    return Flight(vec3(xz.x,y,xz.y),speed,drift,fade);
}

// A few impacts throw a short, broken crown across the contact plane. Sample
// the four corners only for these close splashes, keeping them on the slope.
fn ground_spray(uv: vec2<f32>, contact: vec3<f32>, phase: f32, angle: f32,
                pixel: f32, opacity: f32, runoff: bool) -> Drop {
    let axis = vec2(cos(angle),sin(angle));
    let radius = min(0.014+0.056*sqrt(phase),14.0*pixel);
    let xz = contact.xz + (axis*uv.x+vec2(-axis.y,axis.x)*uv.y)*radius;
    let bed = obstruction(xz,runoff);
    let y = clamp(bed.x,contact.y-0.07,contact.y+0.07) + 0.009 + 0.056*phase*(1.0-phase);
    let fade = 1.0-smoothstep(0.08,0.78,phase);
    return Drop(position_world_to_clip(vec3(xz.x,y,xz.y)),vec4(uv,opacity*fade,-2.0));
}

@vertex
fn vertex(raw: Vertex) -> Drop {
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
    var out: Drop;
    out.position = vec4(0.0,0.0,-1.0,1.0);
    let model = mesh_functions::get_world_from_local(in.instance_index);
    if in.position.z > model[0].x {
        return out;
    }
    let focus = model[3].xyz;
    let pavilion = cover.pavilion;
    let ortho = view.clip_from_view[3][3] == 1.0;
    let index = in.position.z * 8192.0;
    let r = seeds(index);
    let runoff = (u32(index) & 127u) == 1u;
    var drop: Flight;
    if runoff {
        let range = distance(focus.xz,pavilion.xy);
        if range >= 38.0 { return out; }
        drop = eave_drop(r,(u32(index) >> 7u) & 3u);
        drop.fade *= 1.0-smoothstep(18.0,38.0,range);
    } else if !ortho && (u32(index) & 3u) == 0u {
        // A shallow viewing angle can put the focus beyond the whole shower.
        // Wrap a quarter of the same budget ahead of the eye, in world space.
        let range = distance(view.world_position,focus);
        if range >= 78.0 { return out; }
        // A tight garden view samples very little of the broad shower. Keep
        // one in four of these local drops in the first few metres. Fixed
        // radii keep the trajectories world-anchored as the camera zooms.
        let close = (u32(index) & 15u) == 0u;
        let ahead = select(7.0,3.2,close);
        let radius = select(10.5,2.25,close);
        drop = shower_drop(r,view.world_position-view.world_from_view[2].xyz*ahead,radius);
        drop.fade *= 1.0-smoothstep(45.0,78.0,range);
    } else {
        drop = shower_drop(r,focus,model[2].z*1.16);
    }
    let center = drop.tip;
    let xz = center.xz;
    let y = center.y;
    let drift = drop.drift;
    let speed = drop.speed;
    let to_eye = view.world_position - center;
    let depth = dot(to_eye,view.world_from_view[2].xyz);
    if depth < 1.3 || drop.fade <= 0.0 {
        return out;
    }
    // Don't let wind-blown drops reappear downwind after striking the roof.
    if !runoff && y < pavilion.z && all(abs(xz-drift*(pavilion.z-y)-pavilion.xy) < vec2(4.12,3.55)) {
        return out;
    }
    let ground = obstruction(xz,runoff);
    let fall = ground.x - y;
    let lifetime = 0.14 + 0.075*r.w;
    if fall > speed*lifetime*1.35 {
        return out;
    }
    let visible = drop.fade*smoothstep(1.3,4.6,depth);
    let pixel = 2.0 * select(depth,1.0,ortho) / (view.viewport.w * abs(view.clip_from_view[1][1]));
    if fall >= 0.0 {
        if ground.y <= 0.0 || pixel >= 0.032 {
            return out;
        }
        // Rewind the wind drift to the hit. Intersect the slope between the
        // two samples so the impact stays fixed as the streak passes below it.
        let hit = obstruction(xz - drift*fall,runoff);
        let travel = fall*fall / max(fall+ground.x-hit.x,0.0001);
        // The eave drops are still accelerating when they reach the soil.
        let hit_speed = sqrt(max(0.0,speed*speed-19.62*travel));
        let age = select(travel/speed,2.0*travel/(speed+hit_speed),runoff);
        if hit.y <= 0.0 || age >= lifetime || abs(ground.x-hit.x) > 0.8 {
            return out;
        }
        let contact = xz - drift*speed*age;
        let angle = 6.283185*r.x;
        let exposure = visible*hit.y*(1.0-smoothstep(0.012,0.032,pixel));
        // Use different bits from the field and roof selectors above.
        if ((u32(index) >> 9u) & 3u) == 0u {
            if age >= 0.78*lifetime { return out; }
            let point = vec3(contact.x,y+travel,contact.y);
            return ground_spray(in.position.xy,point,age/lifetime,angle,pixel,exposure*0.26,runoff);
        }
        // Reuse the spent streak's quad for two beads on short ballistic arcs.
        let lift = 0.012 + 4.905*age*(lifetime-age);
        let origin = vec3(contact.x,y+travel+lift,contact.y);
        let split = vec3(0.36*cos(angle),0.11,0.36*sin(angle));
        let right = view.world_from_view[0].xyz;
        let up = view.world_from_view[1].xyz;
        let projected = vec2(dot(split,right),dot(split,up));
        let spread = length(projected);
        let axis = projected / max(spread,0.00001);
        let size = clamp(0.009+0.005*r.w,1.15*pixel,2.6*pixel);
        let gap = age*spread/size;
        let uv = in.position.xy * vec2(1.0+gap,1.0);
        let offset = (axis*uv.x + vec2(-axis.y,axis.x)*uv.y)*size;
        out.position = position_world_to_clip(origin + right*offset.x + up*offset.y);
        let fade = 1.0-smoothstep(0.36,1.0,age/lifetime);
        out.shape = vec4(uv,exposure*fade*(0.24+0.22*r.w),gap);
        return out;
    }
    let upward = normalize(vec3(-drift.x,1.0,-drift.y));
    let eye = select(normalize(to_eye),view.world_from_view[2].xyz,ortho);
    let side = normalize(cross(upward,eye) + vec3(0.00001,0.0,0.0));
    // Anchor the shutter trail behind the leading tip all the way to contact.
    // Larger, faster drops catch more light. Keep near-lens trails bounded.
    let width = max(pixel * (1.0+0.22*r.w),select(0.002+0.0015*r.w,0.006,runoff));
    let half_length = min(0.011 * speed, pixel * (7.0 + 7.0*r.w));
    let offset = upward*half_length*(in.position.y+1.0) + side*width*in.position.x;
    out.position = position_world_to_clip(center+offset);
    let opacity = min(0.44,(0.0024+0.0022*r.w)/width)*(0.54+0.46*r.w);
    let canopy = mix(ground.z,1.0,smoothstep(2.5,6.5,-fall));
    let strength = select(opacity*canopy,min(0.53,0.006/width),runoff);
    out.shape = vec4(in.position.xy,visible*strength,-1.0);
    return out;
}

@fragment
fn fragment(in: Drop) -> @location(0) vec4<f32> {
    if in.shape.w < -1.5 {
        let p = in.shape.xy;
        let lobes = p.y*(3.0*p.x*p.x-p.y*p.y);
        let rim = 1.0-smoothstep(0.0,0.24,abs(length(p)-0.68-0.16*lobes));
        let spray = smoothstep(-0.19,0.22,lobes+0.12*p.x);
        return vec4(0.63,0.78,0.89,in.shape.z*rim*spray);
    }
    if in.shape.w >= 0.0 {
        let d = vec2(abs(in.shape.x)-in.shape.w,in.shape.y);
        let bead = 1.0-smoothstep(0.0,1.0,dot(d,d));
        let gleam = mix(0.63,1.0,smoothstep(-0.65,0.65,in.shape.x));
        return vec4(0.66,0.80,0.91,in.shape.z * bead * gleam);
    }
    let along = 0.5 + 0.5 * in.shape.y;
    let taper = (1.0-smoothstep(0.01,1.0,along))*smoothstep(0.0,0.21,along);
    let core = 1.0-smoothstep(0.0,1.0,abs(in.shape.x)*(1.0+0.45*along));
    let glint = core * (1.0-smoothstep(0.0,0.25,abs(along-0.18)));
    let tint = mix(vec3(0.53,0.68,0.82),vec3(0.74,0.84,0.92),glint);
    return vec4(tint,in.shape.z * core * taper);
}
