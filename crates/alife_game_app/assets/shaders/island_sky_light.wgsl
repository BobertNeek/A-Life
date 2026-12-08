#define_import_path alife::island_sky_light

struct SkyLight {
    horizon: vec4<f32>,
    zenith: vec4<f32>,
    key_color: vec4<f32>,
    key_direction: vec4<f32>,
    weather: vec4<f32>,
}

fn sky_gradient(light: SkyLight, dir: vec3<f32>) -> vec3<f32> {
    let sunward = max(dot(dir, light.key_direction.xyz), 0.0);
    let height = pow(max(dir.y, 0.0), 0.55);
    let turn = pow(sunward, 6.0) * light.weather.y * (1.0 - height);
    let horizon = light.horizon.rgb + vec3(0.55, 0.19, 0.025) * turn;
    return mix(horizon, light.zenith.rgb, height) * mix(1.0, 0.70, light.weather.w);
}

fn sky_hash(p: vec2<f32>) -> f32 {
    let a = fract(vec3(p.xyx) * 0.1031);
    let b = a + dot(a, a.yzx + 33.33);
    return fract((b.x + b.y) * b.z);
}

fn sky_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(sky_hash(i), sky_hash(i + vec2(1.0, 0.0)), u.x),
        mix(sky_hash(i + vec2(0.0, 1.0)), sky_hash(i + vec2(1.0)), u.x),
        u.y,
    );
}

fn sky_stars(light: SkyLight, dir: vec3<f32>) -> vec3<f32> {
    let coords = dir.xz / (0.33 + max(dir.y, 0.0)) * 230.0;
    let seed = sky_hash(floor(coords));
    let star = (1.0 - smoothstep(0.04, 0.24, length(fract(coords) - 0.5)))
        * step(0.981, seed) * (0.45 + 0.55 * sky_hash(floor(coords) + 17.0));
    return vec3(0.61, 0.72, 1.0) * star * (1.0 - light.weather.x)
        * smoothstep(0.015, 0.20, dir.y) * (1.0 - light.weather.z);
}
