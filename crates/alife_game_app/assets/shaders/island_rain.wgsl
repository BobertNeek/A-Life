#import bevy_pbr::{
    forward_io::Vertex, mesh_functions,
    mesh_view_bindings::{globals,view},
    view_transformations::position_world_to_clip,
}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> bounds: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var heights: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var height_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(3) var<uniform> pavilion: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(4) var<uniform> bridge: vec4<f32>;

struct Drop {
    @builtin(position) position: vec4<f32>,
    // Local coordinates, opacity and bead separation (-1 for a falling streak).
    @location(0) shape: vec4<f32>,
}

// Height and exposure. The water material handles its own capillary waves.
fn obstruction(xz: vec2<f32>) -> vec2<f32> {
    let delta = abs(xz - pavilion.xy);
    let deck = abs(xz - bridge.xy);
    if all(delta < vec2(4.29,3.72)) {
        let hip = clamp(min((4.29 - delta.x) / 1.98,1.0 - delta.y / 3.72),0.0,1.0);
        return vec2(mix(pavilion.z,pavilion.w,hip) - 0.28*sin(3.14159*hip) + 0.15,0.0);
    }
    if deck.x < bridge.w && deck.y < 1.25 {
        return vec2(bridge.z - 0.68*pow(deck.x/bridge.w,2.0) + 0.15,0.0);
    }
    let uv = (xz - bounds.xy) / bounds.zw;
    let bed = textureSampleLevel(heights,height_sampler,uv,0.0);
    let height = dot(bed.rg * 255.0,vec2(256.0,1.0))/128.0 - 128.0;
    // Keep the sheltered hollow beneath the Mother Tree dry. This is the
    // TreeDen rectangle used by island_shelter_at on the authored island.
    if all(abs(xz - vec2(-200.0,165.0)) <= vec2(2.5,2.6)) {
        return vec2(height+4.6,0.0);
    }
    // Blue excludes steep or submerged ground. Alpha fades under the canopy.
    return vec2(max(0.0,height),smoothstep(0.55,0.94,bed.b) * bed.a);
}

fn seeds(i: f32) -> vec4<f32> {
    let a = fract(i * vec4(0.1031,0.1030,0.0973,0.1099));
    let p = a + dot(a, a.wzxy + 33.33);
    return fract((p.xxyz + p.yzzw) * p.zywx);
}

@vertex
fn vertex(in: Vertex) -> Drop {
    var out: Drop;
    out.position = vec4(0.0,0.0,-1.0,1.0);
    let model = mesh_functions::get_world_from_local(in.instance_index);
    if in.position.z > model[0].x {
        return out;
    }
    let focus = model[3].xyz;
    let radius = model[2].z * 1.16;
    let r = seeds(in.position.z * 8192.0);
    let t = globals.time;
    let speed = mix(7.4,11.2,r.w);
    let drift = vec2(0.245,0.087) + (r.zy - 0.5)*0.069;
    // Wrap an absolute falling column around the focus. A pan only replaces
    // drops at the faded perimeter. Nearby rain remains fixed to the world.
    let lower = focus.y - 7.0;
    let cycle = r.z - (t * speed + lower) / 23.0;
    let y = lower + 23.0 * fract(cycle);
    let source = r.xy + floor(cycle)*vec2(0.618034,0.414214);
    let local = (fract(source - (focus.xz + drift*y)/(2.0*radius) + 0.5) - 0.5)*2.0;
    let xz = focus.xz + local*radius;
    let center = vec3(xz.x,y,xz.y);
    let to_eye = view.world_position - center;
    let depth = dot(to_eye,view.world_from_view[2].xyz);
    let edge = max(abs(local.x),abs(local.y));
    if depth < 1.3 || edge > 0.99 {
        return out;
    }
    let ground = obstruction(xz);
    let fall = ground.x - y;
    let lifetime = 0.14 + 0.075*r.w;
    if fall > speed*lifetime*1.35 {
        return out;
    }
    let visible = (1.0-smoothstep(0.76,0.99,edge)) * smoothstep(1.3,4.6,depth)
        * (1.0-smoothstep(12.0,16.0,y-focus.y));
    let ortho = view.clip_from_view[3][3] == 1.0;
    let pixel = 2.0 * select(depth,1.0,ortho) / (view.viewport.w * abs(view.clip_from_view[1][1]));
    if fall >= 0.0 {
        if ground.y <= 0.0 || pixel >= 0.032 {
            return out;
        }
        // Rewind the wind drift to the hit. Intersect the slope between the
        // two samples so the impact stays fixed as the streak passes below it.
        // Reuse the spent streak's quad for two beads on short ballistic arcs.
        let hit = obstruction(xz - drift*fall);
        let travel = fall*fall / max(fall+ground.x-hit.x,0.0001);
        let age = travel/speed;
        if hit.y <= 0.0 || age >= lifetime {
            return out;
        }
        let contact = xz - drift*travel;
        let lift = 0.012 + 4.905*age*(lifetime-age);
        let origin = vec3(contact.x,y+travel+lift,contact.y);
        let angle = 6.283185*r.x;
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
        let fade = (1.0-smoothstep(0.36,1.0,age/lifetime)) * (1.0-smoothstep(0.012,0.032,pixel));
        out.shape = vec4(uv,visible*hit.y*fade*(0.24+0.22*r.w),gap);
        return out;
    }
    let upward = normalize(vec3(-drift.x,1.0,-drift.y));
    let eye = select(normalize(to_eye),view.world_from_view[2].xyz,ortho);
    let side = normalize(cross(upward,eye) + vec3(0.00001,0.0,0.0));
    // Anchor the shutter trail behind the leading tip all the way to contact.
    // Larger, faster drops catch more light. Keep near-lens trails bounded.
    let width = max(pixel * (1.0+0.22*r.w),0.002+0.0015*r.w);
    let half_length = min(0.011 * speed, pixel * (7.0 + 7.0*r.w));
    let offset = upward*half_length*(in.position.y+1.0) + side*width*in.position.x;
    out.position = position_world_to_clip(center+offset);
    let opacity = min(0.44,(0.0024+0.0022*r.w)/width)*(0.54+0.46*r.w);
    out.shape = vec4(in.position.xy,visible*opacity,-1.0);
    return out;
}

@fragment
fn fragment(in: Drop) -> @location(0) vec4<f32> {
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
