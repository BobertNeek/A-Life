#import bevy_pbr::{forward_io::VertexOutput, mesh_view_bindings::{globals, view}}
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
    if has_detail != 0u && quality >= 2u {
        let uv = downstream * 0.46;
        let veins = textureSample(surface_detail, detail_sampler, uv).rg * 2.0 - 1.0;
        ripples += veins * ripple_range * 0.046;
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
    let fresnel = 0.027 + 0.89 * pow(1.0 - facing, mix(4.4, 3.1, river));
    let day = light.weather.x;
    let deep = mix(vec3(0.003, 0.014, 0.044), vec3(0.007, 0.072, 0.119), day);
    // Wavelength-dependent loss over the refracted path down to the bed.
    let path = depth * inverseSqrt(0.44 + 0.56 * facing * facing);
    let transmission = exp(-path * select(vec3(1.12,0.48,0.62), vec3(0.87,0.27,0.33),ocean));
    let sand = mix(vec3(0.019,0.054,0.066),vec3(0.39,0.47,0.32),day);
    let lagoon = mix(vec3(0.006,0.038,0.071),vec3(0.015,0.34,0.32),day);
    let bottom = mix(sand,lagoon, smoothstep(0.08,1.9,path));
    let caustic_uv = xy * 2.9 + ripples * 3.9;
    let interference = sin(caustic_uv.x + sin(caustic_uv.y + t * 0.57))
        + sin(caustic_uv.y * 1.37 + sin(caustic_uv.x - t * 0.73));
    let caustic = (1.0 - smoothstep(0.0,0.21 + fwidth(interference),abs(interference)))
        * (1.0 - smoothstep(0.14,0.85,fwidth(interference))) * ripple_range * day * (1.0-light.weather.z);
    let water = mix(deep, bottom * (0.89 + 0.26 * broken_front + 0.44 * caustic), transmission);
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
    let foam = max(shore * mix(0.43, 0.68, river), cascade * (0.18 + aeration * 0.77)) * coverage;
    let whitewater = mix(vec3(0.16, 0.23, 0.39), vec3(0.69, 0.84, 0.79), day);
    let star_gain = select(0.0, select(0.38, 0.52, quality >= 3u), quality >= 2u);
    let star_reflection = sky_stars(light, reflected) * ripple_range * star_gain;
    let foam_scale = select(1.0, 0.65, quality == 0u);
    var color = mix(water, sky_gradient(light, reflected) + star_reflection, fresnel)
        + light.key_color.rgb * glints * select(1.0, 0.5, quality == 0u);
    color = mix(color, whitewater, foam * foam_scale);
    let aerial = (1.0 - exp(-distance * (0.0014 + 0.003 * light.weather.w))) * 0.73;
    color = mix(color, light.horizon.rgb * 0.78, aerial);
    let clarity = mix(0.30, 0.96, 1.0 - exp(-depth * 0.94));
    let opacity = max(foam, mix(clarity, 0.97, fresnel));
    return vec4(color, select(max(opacity, cascade * 0.93) * coverage, 1.0, ocean));
}
