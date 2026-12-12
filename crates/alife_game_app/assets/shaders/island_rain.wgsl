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
    @location(0) shape: vec3<f32>,
}

// The thatch narrows from a rectangular skirt to a short ridge. Stop each
// trajectory a little early for the straw fringe and the longest shutter trail.
fn obstruction(xz: vec2<f32>) -> f32 {
    let delta = abs(xz - pavilion.xy);
    let deck = abs(xz - bridge.xy);
    if all(delta < vec2(4.29,3.72)) {
        let hip = clamp(min((4.29 - delta.x) / 1.98,1.0 - delta.y / 3.72),0.0,1.0);
        return mix(pavilion.z,pavilion.w,hip) - 0.28*sin(3.14159*hip);
    }
    if deck.x < bridge.w && deck.y < 1.25 {
        return bridge.z - 0.68*pow(deck.x/bridge.w,2.0);
    }
    let uv = (xz - bounds.xy) / bounds.zw;
    let height = textureSampleLevel(heights,height_sampler,uv,0.0).rg;
    return max(0.0,dot(height * 255.0,vec2(256.0,1.0))/128.0 - 128.0);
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
    if depth < 1.3 || edge > 0.99 || y < obstruction(xz) + 0.15 {
        return out;
    }
    let visible = (1.0-smoothstep(0.76,0.99,edge)) * smoothstep(1.3,4.6,depth)
        * (1.0-smoothstep(12.0,16.0,y-focus.y));
    let upward = normalize(vec3(-drift.x,1.0,-drift.y));
    let ortho = view.clip_from_view[3][3] == 1.0;
    let eye = select(normalize(to_eye),view.world_from_view[2].xyz,ortho);
    let side = normalize(cross(upward,eye) + vec3(0.00001,0.0,0.0));
    let pixel = 2.0 * select(depth,1.0,ortho) / (view.viewport.w * abs(view.clip_from_view[1][1]));
    let width = max(pixel * 1.09,0.003);
    let half_length = min(0.012 * speed, pixel * (10.0 + 4.0*r.x));
    let offset = upward*half_length*in.position.y + side*width*in.position.x;
    out.position = position_world_to_clip(center+offset);
    out.shape = vec3(in.position.xy,visible*min(0.42,0.0035/width)*(0.64+0.36*r.w));
    return out;
}

@fragment
fn fragment(in: Drop) -> @location(0) vec4<f32> {
    let along = 0.5 + 0.5 * in.shape.y;
    let taper = (1.0-smoothstep(0.01,1.0,along))*smoothstep(0.0,0.21,along);
    let core = 1.0-smoothstep(0.0,1.0,abs(in.shape.x));
    return vec4(0.58,0.72,0.86,in.shape.z * core * taper);
}
