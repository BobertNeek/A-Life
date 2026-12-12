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

fn cloud(p: vec2<f32>) -> f32 {
    let rotation = mat2x2<f32>(vec2(0.76,0.65),vec2(-0.65,0.76));
    let billow = rotation * p * 2.12 + vec2(10.2,4.7);
    let curl = rotation * billow * 2.17;
    return sky_noise(p) * 0.53
        + sky_noise(billow) * 0.25
        + sky_noise(curl) * 0.13
        + sky_noise(rotation * curl * 2.32) * 0.09;
}

@fragment
fn fragment(in: Dome) -> @location(0) vec4<f32> {
    let dir = normalize(in.ray);
    let daylight = light.weather.x;
    let twilight = light.weather.y;
    let rain = light.weather.z;
    let mist = light.weather.w;
    var color = sky_gradient(light, dir);
    let drift = globals.time * vec2(0.011, -0.006);
    let domain = dir.xz / (0.16 + max(dir.y, 0.0)) * 3.15 + vec2(6.7, -3.2) + drift;
    // Shear the high layer relative to the slower cumulus deck. Both project
    // onto the sky dome and retain their position as the camera moves.
    let high = domain * vec2(0.61,2.17) - drift * 1.35;
    let ice = smoothstep(0.52,0.82,sky_noise(high) * 0.68 + sky_noise(high * 2.7) * 0.32);
    color = mix(color, vec3(0.78,0.82,0.92),ice * daylight * (1.0-rain) * 0.19 * smoothstep(0.02,0.35,dir.y));
    // Fine edges move with their parent cloud, avoiding a sliding screen grain.
    let edge = sky_noise(domain*17.8) * 0.57 + sky_noise(domain*34.1) * 0.43;
    let density = cloud(domain) + (edge-0.5)*0.096;
    let cover = smoothstep(mix(0.51, 0.32, rain), mix(0.68, 0.56, rain), density)
        * smoothstep(-0.025, 0.16, dir.y);
    let lit = smoothstep(-0.10, 0.13, density - cloud(domain + light.key_direction.xz * 0.33)
        + (density - 0.56) * 0.31 + 0.024 * light.key_direction.y);
    let cloud_shadow = mix(vec3(0.022, 0.028, 0.072), vec3(0.28, 0.36, 0.51), daylight);
    let cloud_rim = mix(vec3(0.064, 0.096, 0.19), vec3(1.34, 1.29, 1.13), daylight);
    let clouds = mix(cloud_shadow, cloud_rim, lit)
        * mix(vec3(1.0), vec3(1.14, 0.71, 0.68), twilight);
    let along = max(dot(dir, light.key_direction.xyz), 0.0);
    let disc = smoothstep(0.99973, 0.99987, along);
    let glow = pow(along, 45.0) * 0.17 + pow(along, 440.0) * 0.34;
    let silver = pow(along, 11.0) * 0.7 * (1.0 - rain) * daylight * (1.0 - cover) * cover;
    if daylight < 1.0 {
        color += sky_stars(light, dir) * (1.0 - cover);
    }
    color = mix(color, mix(clouds, vec3(0.17, 0.21, 0.29), rain * 0.77), cover * 0.9);
    color += light.key_color.rgb * (silver + glow + disc * mix(2.6, 5.0, daylight))
        * (1.0 - rain * 0.97) * (1.0 - cover * 0.94) * (1.0 - mist * 0.65);
    let murk = (0.21 + 0.57*mist + 0.27*rain)
        * (1.0 - smoothstep(0.0,0.19 + mist*0.32,dir.y));
    return vec4(mix(color,fog.base_color.rgb,murk*fog.base_color.a),1.0);
}
