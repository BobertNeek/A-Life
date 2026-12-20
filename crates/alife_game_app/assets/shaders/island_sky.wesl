import bevy_pbr::render::{forward_io::Vertex, mesh_view_bindings::{globals, view}};
@if(DISTANCE_FOG)
import bevy_pbr::render::mesh_view_bindings::fog;
import package::shaders::island_sky_light::{SkyLight, sky_gradient, sky_hash, sky_noise, sky_stars};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> light: SkyLight;

struct Dome {
    @builtin(position) position: vec4<f32>,
    @location(0) ray: vec3<f32>,
}

@vertex
fn vertex(raw: Vertex) -> Dome {
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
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

// The fine stars share their positions with water reflections. Fade them
// before they alias, leaving a sparser layer of brighter, resolved stars.
fn starlight(dir: vec3<f32>, pixel: f32) -> vec3<f32> {
    let footprint = pixel * 230.0 / (0.33 + dir.y);
    var stars = sky_stars(light, dir) * (0.38 * (1.0 - smoothstep(0.16, 0.42, footprint)));
    let scale = 156.0 / (1.0 + dir.y);
    let p = dir.xz * scale;
    let rank = sky_hash(floor(p) + vec2(71.0, -29.0));
    if rank > 0.983 {
        let tint = sky_hash(floor(p) + 8.0);
        let offset = vec2(tint, fract(tint * 31.7)) - 0.5;
        let r = length(fract(p) - 0.5 - offset * 0.48);
        // Spread subpixel light over the pixel footprint without gaining energy.
        let width = min(0.25, length(vec2(0.12, scale * pixel)));
        let flux = 0.0144 / (width * width) * (1.0 - smoothstep(0.0, width, r));
        let hue = mix(vec3(0.62, 0.76, 1.0), vec3(1.0, 0.81, 0.58), tint * tint);
        stars += hue * flux * smoothstep(0.983, 1.0, rank)
            * (1.0 - light.weather.x) * (1.0 - light.weather.z);
    }
    return stars * smoothstep(0.03, 0.29, dir.y) * (1.0 - 0.91 * light.weather.w)
        * (1.0 - 0.85 * light.weather.y);
}

// The key follows the moon after sunset. There is no lunar calendar in
// SkyLight, so keep a stable gibbous phase aligned with the ground shadows.
fn moon(sky: vec3<f32>, dir: vec3<f32>, pixel: f32, glare: f32) -> vec3<f32> {
    let night = (1.0 - smoothstep(0.0, 0.08, light.weather.x))
        * (1.0 - smoothstep(0.0, 0.55, light.weather.y));
    let visibility = night * (1.0 - light.weather.z) * (1.0 - 0.86 * light.weather.w);
    let key = light.key_direction.xyz;
    let delta = dir - key;
    let radius = 0.0065;
    let air = sky + vec3(0.012, 0.021, 0.046) * glare * glare * visibility;
    if visibility <= 0.0 || dot(delta, delta) > 4.0 * radius * radius {
        return air;
    }
    let right = normalize(cross(key, vec3(0.0, 1.0, 0.0)));
    let uv = vec2(dot(delta, right), dot(delta, cross(right, key))) / radius;
    let edge = clamp(0.62 * pixel / radius, 0.01, 0.75);
    let disc = 1.0 - smoothstep(1.0 - edge, 1.0 + edge, length(uv));
    let normal = vec3(uv, sqrt(max(0.0, 1.0 - dot(uv, uv))));
    let incidence = dot(normal, vec3(-0.72, 0.22, 0.658));
    let lit = smoothstep(-edge, edge, incidence);
    let maria = smoothstep(0.35, 0.78, sky_noise(uv * 2.8 + vec2(4.7, 8.3)));
    let stone = (0.57 + 0.36 * max(incidence, 0.0)) * (1.0 - 0.31 * maria);
    let face = mix(vec3(0.009, 0.015, 0.032), vec3(0.84, 0.91, 1.0) * stone, lit);
    return mix(air, face, disc * visibility);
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
    // Derivatives must precede the horizon branch. Both celestial layers
    // sit behind the clouds, including the moon's unlit limb.
    if daylight < 1.0 && rain < 1.0 {
        let pixel = max(length(dpdx(dir)), length(dpdy(dir)));
        if dir.y > 0.0 {
            color += starlight(dir, pixel);
            color = moon(color, dir, pixel, glare);
        }
    }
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
        // Light passes through the thin sunward edges. Dense banks keep
        // a cool underside even where their silhouette is fully opaque.
        let thickness = smoothstep(0.52, 0.84, density);
        let rim = (1.0 - thickness) * exposed * (0.17 + 0.16 * along * along);
        let underside = thickness * (1.0 - top) * (1.0 - exposed);
        let lit = min(1.0, 0.12 + 0.47 * exposed + 0.41 * top
            + daylight * (1.0 - mist) * (rim - 0.11 * underside));
        let belly = mix(vec3(0.016, 0.022, 0.056), vec3(0.29, 0.41, 0.59), daylight);
        let white = mix(vec3(0.064, 0.096, 0.19), vec3(1.96, 1.91, 1.81), daylight);
        let clouds = mix(belly, white, lit) * mix(vec3(1.0), vec3(1.18, 0.65, 0.49), twilight);
        let storm = vec3(0.17, 0.22, 0.30) * (1.35 - base + 0.38 * top) * (0.13 + 0.87 * daylight);
        color = mix(color, mix(clouds, storm, rain), cover);
        silver = 4.8 * cover * (1.0 - cover) * daylight * pow(along, 12.0);
    }
    let sun = smoothstep(0.08, 0.40, daylight);
    let glow = sun * (glare * (0.21 + 0.82 * glare) + disc * mix(2.6, 9.0, daylight));
    color += light.key_color.rgb * (silver + glow * (1.0 - cover * 0.985))
        * (1.0 - rain) * (1.0 - mist * 0.76);
    let murk = (0.21 + 0.57*mist + 0.27*rain)
        * (1.0 - smoothstep(0.0,0.19 + mist*0.32,dir.y));
    @if(DISTANCE_FOG)
    return vec4(mix(color,fog.base_color.rgb,murk*fog.base_color.a),1.0);
    @else
    return vec4(color,1.0);
}
