#import bevy_pbr::{
    forward_io::VertexOutput,
    mesh_view_bindings::{globals, view, lights},
    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
    shadows::fetch_directional_shadow,
}
#import alife::island_sky_light::{SkyLight, sky_gradient, sky_noise, sky_stars}

@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> light: SkyLight;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var<uniform> bounds: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(2) var<uniform> kind: u32;
@group(#{MATERIAL_BIND_GROUP}) @binding(3) var heights: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(4) var heights_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(5) var edge_envelope: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(6) var edge_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(7) var surface_detail: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(8) var detail_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(9) var<uniform> has_detail: u32;
@group(#{MATERIAL_BIND_GROUP}) @binding(10) var<uniform> quality: u32;

// Test the reflected ray against the same height field as the grass and
// shore. A soft horizon avoids stepping as the camera crosses a narrow bank.
fn bank_hit(at: vec3<f32>, ray: vec3<f32>, travel: f32) -> f32 {
    let p = at + ray * travel;
    let bank_uv = (p.xz - bounds.xy) / bounds.zw;
    let bed = textureSampleLevel(heights, heights_sampler, bank_uv, 0.0);
    let y = dot(bed.rg * 255.0, vec2(256.0, 1.0)) / 128.0 - 128.0;
    return smoothstep(-0.10 * travel, 0.06 * travel, y - p.y);
}

// Two trains of damped capillary waves, each local to the drop that made it.
// Positions stay in world space as the camera pans. The final crest fades
// before it reaches a cell boundary and before it is smaller than a pixel.
fn drop_slope(xz: vec2<f32>, time: f32, pixel: f32) -> vec2<f32> {
    let cell = floor(xz);
    let rnd = fract(vec3(cell.xyx) * vec3(0.1031,0.11369,0.13787));
    let h = rnd + dot(rnd,rnd.yzx + 19.19);
    let r = fract((h.xxy + h.yzz) * h.zyx);
    let delta = fract(xz) - (0.31 + 0.38*r.xy);
    let d = length(delta) * (1.0 + 0.039 * sin(dot(delta, vec2(14.0,-11.0)) + r.y*6.28));
    let age = fract(r.z + time*(0.78 + 0.6*r.y));
    let wave = d - (0.238+0.101*r.x) * sqrt(age);
    let crest = sin(94.0 * wave) * exp(-480.0 * wave * wave);
    let fade = (1.0 - smoothstep(0.16,0.87,age)) * (1.0 - smoothstep(0.22,0.30,d));
    return delta / max(0.008,d) * crest * fade * (1.0 - smoothstep(0.012,0.052,pixel));
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let at = in.world_position.xyz;
    let uv = (at.xz - bounds.xy) / bounds.zw;
    let packed = textureSample(heights, heights_sampler, uv).rg * 255.0;
    let floor_y = dot(packed, vec2(256.0, 1.0)) / 128.0 - 128.0;
    let on_island = all(uv > vec2(0.0)) && all(uv < vec2(1.0));
    let depth = select(12.0, max(0.03, at.y - floor_y), on_island);
    let distance = length(view.world_position - at);
    var eye = normalize(view.world_position - at);
    if view.clip_from_view[3][3] == 1.0 {
        eye = view.world_from_view[2].xyz;
    }
    let waterfall = kind == 2u;
    let ocean = kind == 0u;
    let river = smoothstep(48.0, 111.0, at.z) * (1.0 - smoothstep(255.0, 315.0, at.z));
    let current = mix(0.10, 0.59, river) * select(1.0, 0.40, ocean);
    let t = globals.time;
    let wet_pixel = max(length(dpdx(at.xz)),length(dpdy(at.xz)));
    let impact_gain = light.weather.z * light.key_direction.w;
    var impacts = vec2(0.0);
    // The walkable bridge spans the channel. Leave the reach below it calm.
    let deck = abs(at.xz - vec2(15.0,130.0));
    if !waterfall && impact_gain > 0.0 && distance < 46.0 && wet_pixel < 0.052
        && (deck.x > 11.0 || deck.y > 1.23) {
        impacts = drop_slope(at.xz,t,wet_pixel);
        if quality >= 2u {
            impacts += drop_slope(at.xz * 1.51 + vec2(1.7,0.4),t*1.16,wet_pixel*1.51);
        }
        impacts *= impact_gain * (1.0 - smoothstep(28.0,46.0,distance));
    }
#ifdef VERTEX_UVS_A
    if kind == 3u {
        let radial = 2.0 * length(in.uv - 0.5);
        let edge = 0.76 + 0.45 * (sky_noise(at.xz*3.9)-0.5) + 0.14 * (sky_noise(at.xz*11.0)-0.5);
        let mask = 1.0 - smoothstep(edge-0.11,edge,radial);
        let n = normalize(vec3(impacts.x*0.28,1.0,impacts.y*0.28));
        let mirror = sky_gradient(light, reflect(-eye,n));
        let shine = 0.17 + 0.71 * pow(1.0 - clamp(dot(eye,n),0.0,1.0),3.0);
        let color = mix(vec3(0.031,0.044,0.039),mirror,shine)+0.054 * length(impacts);
        return vec4(color,mask * min(0.92,0.39+shine+0.3*length(impacts)));
    }
#endif
    let xy = at.xz + select(vec2(0.0), vec2(at.y, -at.y) * 0.73, waterfall);
    let downstream = xy - vec2(0.17, 0.98) * current * t;
    let broken_front = sky_noise(xy * 0.81 + vec2(0.30, -0.17) * t) - 0.5;
    // Two independent moving ripple fields. The derivative and distance
    // attenuations prevent grazing-angle shimmer and ocean moire.
    let a = dot(downstream, vec2(4.9, 2.3)) - t * 0.9
        + broken_front * 3.1 + sin(dot(xy, vec2(-0.61, 0.45)) + t * 0.51);
    let b = dot(downstream, vec2(-3.2, 5.8)) - t * 1.3
        - broken_front * 2.6 + sin(dot(xy, vec2(0.4, 0.39)) - t * 0.72);
    let ripple_far = select(select(138.0, 195.0, quality >= 3u), select(55.0, 98.0, quality == 1u), quality <= 1u);
    let ripple_range = 1.0 - smoothstep(18.0, ripple_far, distance);
    var ripples = vec2(0.83, 0.55) * sin(a) * (1.0 - smoothstep(0.9, 3.1, fwidth(a)));
    if quality >= 1u {
        ripples += vec2(-0.49, 0.87) * sin(b) * (1.0 - smoothstep(0.9, 3.1, fwidth(b)));
    }
    ripples *= ripple_range * (0.034 + light.weather.z * 0.040);
    ripples += impacts * 0.16;
    if has_detail != 0u && quality >= 2u {
        let uv = downstream * 0.46;
        let veins = textureSample(surface_detail, detail_sampler, uv).rg * 2.0 - 1.0;
        ripples += veins * ripple_range * 0.046;
    }
    if quality >= 2u {
        let riffle = vec2(dot(downstream, vec2(8.3, 17.7)), dot(downstream, vec2(-9.6, 21.1)))
            + vec2(b, -a) * 0.44 + broken_front * 6.0 + vec2(0.9, -1.2) * t;
        let attenuation = 1.0 - smoothstep(vec2(0.52),vec2(2.8),fwidth(riffle));
        ripples += attenuation * sin(riffle) * ripple_range * (0.017 + 0.032 * river);
    }
    var coverage = 1.0;
#ifdef VERTEX_UVS_A
    if waterfall {
        let bounds_uv = textureSample(edge_envelope, edge_sampler, vec2(0.5, in.uv.y)) * 255.0;
        let lower = dot(bounds_uv.rg, vec2(256.0, 1.0)) / 65535.0;
        let upper = dot(bounds_uv.ba, vec2(256.0, 1.0)) / 65535.0;
        let clearance = min(in.uv.x - lower, upper - in.uv.x);
        coverage = smoothstep(0.001, 0.026, clearance);
    }
#endif
    var normal = vec3(0.0, 1.0, 0.0);
#ifdef VERTEX_NORMALS
    if waterfall {
        normal = normalize(in.world_normal) * select(-1.0, 1.0, in.world_normal.y > 0.0);
    }
#endif
    let cascade = select(0.0, smoothstep(0.025, 0.38, 1.0 - normal.y), waterfall);
    normal = normalize(normal + vec3(ripples.x, 0.0, ripples.y) * (1.0 - cascade * 0.72));
    let facing = clamp(dot(normal, eye), 0.0, 1.0);
    let reflected = reflect(-eye, normal);
    let fresnel = 0.037 + 0.90 * pow(1.0 - facing, mix(4.4, 3.1, river));
    let day = light.weather.x;
    let deep = mix(vec3(0.003, 0.014, 0.044), vec3(0.007, 0.072, 0.119), day);
    // Wavelength-dependent loss over the refracted path down to the bed.
    let path = depth * inverseSqrt(0.44 + 0.56 * facing * facing);
    let transmission = exp(-path * select(vec3(1.12,0.48,0.62), vec3(0.87,0.27,0.33),ocean));
    let sand = mix(vec3(0.019,0.054,0.066),vec3(0.39,0.47,0.32),day);
    let lagoon = mix(vec3(0.006,0.038,0.071),vec3(0.015,0.34,0.32),day);
    let bottom = mix(sand,lagoon, smoothstep(0.08,1.9,path));
    let caustic_uv = xy * 6.2 + ripples * 5.1 + broken_front * 2.0;
    let interference = sin(caustic_uv.x + sin(caustic_uv.y + t * 0.57))
        + sin(caustic_uv.y * 1.37 + sin(caustic_uv.x - t * 0.73));
    let caustic = (1.0 - smoothstep(0.0,0.21 + fwidth(interference),abs(interference)))
        * (1.0 - smoothstep(0.14,0.85,fwidth(interference))) * ripple_range * day * (1.0-light.weather.z);
    let water = mix(deep, bottom * (0.82 + 0.32 * broken_front + 0.33 * caustic), transmission);
    let halfway = normalize(eye + light.key_direction.xyz);
    let glints = pow(max(dot(normal, halfway), 0.0), mix(390.0, 105.0, light.weather.z))
        * (1.0 - light.weather.z * 0.88) * (0.67 + 3.8 * ripple_range);
    let advance = sin(depth * 11.0 - t * 1.7 + broken_front * 3.4);
    let wash = 1.0 - smoothstep(0.035, 0.62 + 0.18 * advance, depth);
    let bubbles = sky_noise(xy * 4.13 + ripples + vec2(0.27,-0.14)*t);
    let shore = wash * smoothstep(0.34, 0.72, bubbles + 0.32 * broken_front + 0.19 * advance);
    let plume = vec2(at.x * 1.41 + at.y * 0.88, at.z * 0.73 + at.y * 1.39 + t * 2.6);
    let flow_ribbons = vec2(plume.x * 2.8, plume.y * 0.41);
    let aeration = smoothstep(0.30, 0.70, sky_noise(flow_ribbons) * 0.67 + sky_noise(plume * 2.34) * 0.33);
    let foam = max(shore * mix(0.48, 0.23, river), cascade * (0.18 + aeration * 0.77)) * coverage;
    let whitewater = mix(vec3(0.16, 0.23, 0.39), vec3(0.69, 0.84, 0.79), day);
    let star_gain = select(0.0, select(0.38, 0.52, quality >= 3u), quality >= 2u);
    let star_reflection = sky_stars(light, reflected) * ripple_range * star_gain;
    let foam_scale = select(1.0, 0.65, quality == 0u);
    var bank = 0.0;
    var shadow = 1.0;
    if quality >= 2u && distance < 110.0 {
        let near = 1.0 - smoothstep(65.0,110.0,distance);
        if !ocean && !waterfall {
            bank = max(bank_hit(at, reflected, 4.0),
                max(bank_hit(at, reflected, 9.0), bank_hit(at, reflected, 19.0))) * near;
        }
        if lights.n_directional_lights > 0u {
            if (lights.directional_lights[0].flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                let view_z = (view.view_from_world * in.world_position).z;
                shadow = mix(1.0, fetch_directional_shadow(0u, in.world_position, normal, view_z), near);
            }
        }
    }
    let sky = sky_gradient(light, reflected) + star_reflection;
    let mirror = mix(sky, vec3(0.036,0.091,0.042) * (day + 0.14), bank);
    var color = mix(water, mirror, fresnel)
        + light.key_color.rgb * glints * shadow * (1.0 - bank) * select(1.0, 0.5, quality == 0u);
    color = mix(color, whitewater, foam * foam_scale);
    color += whitewater * (0.068 * length(impacts));
    color *= mix(vec3(0.34,0.46,0.56), vec3(1.0), shadow);
    let aerial = (1.0 - exp(-distance * (0.0014 + 0.003 * light.weather.w))) * 0.73;
    color = mix(color, light.horizon.rgb * 0.78, aerial);
    let clarity = mix(0.30, 0.96, 1.0 - exp(-depth * 0.94));
    let opacity = max(foam, mix(clarity, 0.97, fresnel));
    let margin = select(smoothstep(-0.05, 0.21, at.y - floor_y), 1.0, waterfall);
    return vec4(color, select(max(opacity, cascade * 0.93) * coverage * margin, 1.0, ocean));
}
