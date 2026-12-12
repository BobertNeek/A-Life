#import bevy_pbr::{forward_io::Vertex, mesh_view_bindings::{globals, view, fog}}
#import alife::island_sky_light::{SkyLight, sky_gradient, sky_noise, sky_stars}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> light: SkyLight;

struct Dome {
    @builtin(position) position: vec4<f32>,
    @location(0) ray: vec3<f32>,
}

@vertex
fn vertex(in: Vertex) -> Dome {
    let xy = in.position.xy;
    let far_point = view.world_from_clip * vec4(xy, 0.002, 1.0);
    let near_point = view.world_from_clip * vec4(xy, 1.0, 1.0);
    var out: Dome;
    // A direction-only dome at the far plane avoids a large sphere, clipping
    // around the overhead view, or needing a mesh transform every frame.
    out.position = vec4(xy, 0.0000001, 1.0);
    out.ray = far_point.xyz / far_point.w - near_point.xyz / near_point.w;
    if view.clip_from_view[3][3] == 1.0 {
        out.ray = -view.world_from_view[2].xyz + view.world_from_view[0].xyz * xy.x * 0.60
            + view.world_from_view[1].xyz * xy.y * 0.42;
    }
    return out;
}

fn bank(p: vec2<f32>) -> f32 {
    let rotation = mat2x2<f32>(vec2(0.76,0.65),vec2(-0.65,0.76));
    let billow = rotation * p * 2.12 + vec2(10.2,4.7);
    let curl = rotation * billow * 2.17;
    return sky_noise(p) * 0.57 + sky_noise(billow) * 0.28 + sky_noise(curl) * 0.15;
}

@fragment
fn fragment(in: Dome) -> @location(0) vec4<f32> {
    let dir = normalize(in.ray);
    let daylight = light.weather.x;
    let twilight = light.weather.y;
    let rain = light.weather.z;
    let mist = light.weather.w;
    var color = sky_gradient(light, dir);
    let along = max(dot(dir, light.key_direction.xyz), 0.0);
    let glare = 1.0 / (1.0 + 180.0 * (1.0 - along));
    let disc = smoothstep(0.99989, 0.99996, along);
    var cover = 0.0;
    var silver = 0.0;
    if dir.y > 0.0 {
        let drift = globals.time * vec2(0.011, -0.006);
        let span = dir.xz * (4.35 / (0.37 + dir.y));
        let p = span + vec2(6.7, -3.2) + drift;
        let high = span * vec2(0.65, 3.6) - drift * 0.4;
        let ice = smoothstep(0.52, 0.82, sky_noise(high) * 0.68 + sky_noise(high * 2.7) * 0.32);
        color += vec3(0.28, 0.24, 0.19) * ice * daylight * (1.0 - rain) * smoothstep(0.02, 0.35, dir.y);

        // Intersect two levels of the same moving cloud field. The lower
        // level occludes the bright crown, especially when viewed overhead.
        let base = bank(p);
        let crown = bank(p + span * 0.052);
        let detail = sky_noise(p * 9.6) * 0.51 + sky_noise(p * 18.7) * 0.31
            + sky_noise(p * 37.4) * 0.18 - 0.5;
        let density = max(base, crown - 0.064) + detail * 0.19 + rain * 0.27;
        cover = smoothstep(0.515, 0.655, density) * smoothstep(0.0, 0.115, dir.y);
        let shade = bank(p + light.key_direction.xz * 0.47);
        let exposed = smoothstep(-0.09, 0.18, base - shade + detail * 0.15);
        let top = smoothstep(-0.07, 0.15, crown - base);
        let lit = 0.12 + 0.47 * exposed + 0.41 * top;
        let belly = mix(vec3(0.016, 0.022, 0.056), vec3(0.29, 0.41, 0.59), daylight);
        let white = mix(vec3(0.064, 0.096, 0.19), vec3(1.96, 1.91, 1.81), daylight);
        let clouds = mix(belly, white, lit) * mix(vec3(1.0), vec3(1.18, 0.65, 0.49), twilight);
        let storm = vec3(0.17, 0.22, 0.30) * (1.35 - base + 0.38 * top) * (0.13 + 0.87 * daylight);
        if daylight < 1.0 {
            color += sky_stars(light, dir);
        }
        color = mix(color, mix(clouds, storm, rain), cover);
        silver = 4.8 * cover * (1.0 - cover) * daylight * pow(along, 12.0);
    }
    let glow = glare * (0.21 + 0.82 * glare) + disc * mix(2.6, 9.0, daylight);
    color += light.key_color.rgb * (silver + glow * (1.0 - cover * 0.985))
        * (1.0 - rain) * (1.0 - mist * 0.76);
    let murk = (0.21 + 0.57*mist + 0.27*rain)
        * (1.0 - smoothstep(0.0,0.19 + mist*0.32,dir.y));
    return vec4(mix(color,fog.base_color.rgb,murk*fog.base_color.a),1.0);
}
