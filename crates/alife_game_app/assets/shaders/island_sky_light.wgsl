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
    // A short, bright band of marine air grades into deeper overhead blue.
    // Keep the same angular response in reflections and on the dome.
    let h = max(dir.y, 0.0);
    let height = 6.5 * h / (1.0 + 5.5 * h);
    let forward = sunward * sunward * sunward;
    let clear = (1.0 - light.weather.z) * (1.0 - 0.72 * light.weather.w);
    let turn = forward * forward * light.weather.y * clear;
    let horizon = light.horizon.rgb + vec3(0.81, 0.24, 0.035) * turn;
    let zenith = light.zenith.rgb * mix(1.0, 0.14 + 0.86 * light.weather.x, light.weather.z);
    let blue = mix(horizon, zenith, height);
    // Separate blue skylight from the warmer forward scatter in the
    // marine layer. Keep the strongest colour away from the sun.
    let diffuse = vec3(0.020, 0.064, 0.160) * (1.0 + 0.52 * forward);
    let marine = vec3(0.24, 0.205, 0.155) * forward * forward * (1.0 - 0.84 * height);
    return blue + light.weather.x * clear * (diffuse + marine);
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
