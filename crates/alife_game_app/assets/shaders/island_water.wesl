import bevy_pbr::render::{
    forward_io::VertexOutput,
    mesh_view_bindings::{globals, view, lights},
    mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT,
    shadows::fetch_directional_shadow,
};

@if(DISTANCE_FOG)
import bevy_pbr::render::{mesh_view_bindings::fog, pbr_functions::apply_fog};
import package::shaders::island_sky_light::{SkyLight, sky_gradient, sky_noise, sky_stars};

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> light: SkyLight;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var<uniform> bounds: vec4<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(2) var<uniform> kind: u32;
@group(constants::MATERIAL_BIND_GROUP) @binding(3) var heights: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(4) var heights_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(5) var edge_envelope: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(6) var edge_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(7) var surface_detail: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(8) var detail_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(9) var<uniform> has_detail: u32;
@group(constants::MATERIAL_BIND_GROUP) @binding(10) var<uniform> quality: u32;
@group(constants::MATERIAL_BIND_GROUP) @binding(11) var waves: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(12) var wave_sampler: sampler;

const CROSS_WIND: mat2x2<f32> = mat2x2<f32>(
    vec2(0.8,0.6), vec2(-0.6,0.8),
);

// Match island_sky on the downward camera ray. Below the horizon there
// are no clouds or stars, but the local sun glow and weather haze remain.
fn sea_horizon(dir: vec3<f32>) -> vec3<f32> {
    let along = max(dot(dir, light.key_direction.xyz), 0.0);
    let glare = 1.0 / (1.0 + 180.0 * (1.0 - along));
    let disc = smoothstep(0.99989, 0.99996, along);
    let sun = smoothstep(0.08, 0.40, light.weather.x);
    let glow = sun * (glare * (0.21 + 0.82 * glare) + disc * mix(2.6, 9.0, light.weather.x));
    let rain = light.weather.z;
    let mist = light.weather.w;
    let color = sky_gradient(light, dir) + light.key_color.rgb * glow
        * (1.0 - rain) * (1.0 - mist * 0.76);
    let murk = 0.21 + 0.57 * mist + 0.27 * rain;
    @if(DISTANCE_FOG)
    return mix(color, fog.base_color.rgb, murk * fog.base_color.a);
    @else
    return color;
}

// Each footprint returns premultiplied radiance and partial coverage.
// At long range the soft horizon represents a whole hillside.
fn bank_sample(at: vec3<f32>, ray: vec3<f32>, travel: f32) -> vec4<f32> {
    let uv = (at.xz + ray.xz*travel - bounds.xy) / bounds.zw;
    let bed = textureSampleLevel(heights,heights_sampler,uv,0.0);
    let terrain = dot(bed.rg,vec2(256.0,1.0)) * (255.0/128.0) - 128.0;
    let crown = (1.0-bed.a) * smoothstep(-0.75,0.56,terrain-at.y);
    // A downward ripple must not turn a submerged bed into a hill.
    let top = terrain + 7.8*crown - at.y;
    let height = top - max(ray.y,0.0)*travel;
    let spread = 0.12 + 0.037*travel;
    let hit = smoothstep(-spread,spread,height) * smoothstep(0.0,0.54,top);
    // B is the dry, shallow slope mask the meadow uses. Fade the baked
    // tree footprint before a single sample is wider than an entire crown.
    let stone = mix(vec3(0.091,0.103,0.123),vec3(0.29,0.265,0.225),
        smoothstep(22.0,118.0,terrain));
    let slope = mix(stone,vec3(0.129,0.194,0.115),bed.b);
    let grove = smoothstep(0.01,0.58,crown) * (1.0 - 0.76*smoothstep(21.0,70.0,travel));
    let land = mix(slope,vec3(0.026,0.079,0.034),grove);
    let ink = mix(land,vec3(0.25,0.35,0.49),0.74*smoothstep(5.0,162.0,travel));
    return vec4(ink,1.0) * select(0.0,hit,all(abs(uv - 0.5) <= vec2(0.5)));
}

fn over_bank(front: vec4<f32>, back: vec4<f32>) -> vec4<f32> {
    return front + (1.0 - front.a)*back;
}

fn reflected_bank(at: vec3<f32>, ray: vec3<f32>, day: f32, far: bool) -> vec4<f32> {
    // Fixed distances fold the haze and footprint weights into constants.
    // Keep neighbouring taps inside a willow's diameter near the bank.
    let near = over_bank(
        over_bank(bank_sample(at,ray,3.5),bank_sample(at,ray,7.5)),
        over_bank(bank_sample(at,ray,12.0),bank_sample(at,ray,18.0)));
    var result = near;
    if far && near.a < 0.99 && ray.y < 0.67 {
        let ridge = over_bank(
            over_bank(bank_sample(at,ray,28.0),bank_sample(at,ray,49.0)),
            over_bank(bank_sample(at,ray,89.0),bank_sample(at,ray,168.0)));
        result = over_bank(near,ridge);
    }
    return vec4(result.rgb * (day + 0.11),result.a);
}

// Match the sanctuary deck profile used by the walkable surface. A single
// correction to a flat ray intersection is enough for the shallow arch.
fn timber_hit(at: vec3<f32>, ray: vec3<f32>, center: vec2<f32>) -> f32 {
    let start = at.xz - center;
    if max(abs(start.x),abs(start.y)) > 28.0 || ray.y < 0.06 {
        return 0.0;
    }
    let left = textureSampleLevel(heights,heights_sampler,(center - vec2(11.0,0.0) - bounds.xy)/bounds.zw,0.0).rg;
    let right = textureSampleLevel(heights,heights_sampler,(center + vec2(11.0,0.0) - bounds.xy)/bounds.zw,0.0).rg;
    let decode = vec2(256.0,1.0) * (255.0 / 128.0);
    let west = dot(left,decode) - 128.0;
    let east = dot(right,decode) - 128.0;
    let travel = (0.5*(west+east) + 0.51 - at.y)/ray.y;
    let along = clamp((start.x + travel*ray.x + 11.0) / 22.0,0.0,1.0);
    let underside = mix(west,east,along) - 0.18 + 2.78*along*(1.0-along);
    let hit = abs(start + ray.xz * ((underside - at.y) / ray.y));
    let edge = smoothstep(vec2(10.7,1.06),vec2(11.1,1.34),hit);
    return (1.0 - edge.x)*(1.0 - edge.y)*smoothstep(0.0,0.4,underside - at.y);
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
    // The height sampler clamps at the last seabed texel. Continue from
    // that depth into open water instead of tracing the square map boundary
    // with a sudden change in transmission.
    let offshore = max(abs(uv - 0.5) - 0.5, vec2(0.0)) * bounds.zw;
    // River vertices carry exact depth over the triangulated bed. Bilinear
    // heights alone can leave a visible hard edge along a clipped bank.
@if(VERTEX_COLORS) {
    let has_bank_depth = kind == 1u && in.color.a < -0.5;
    let bed_depth = select(at.y - floor_y, max(0.0, -1.0 - in.color.a), has_bank_depth);
} @else {
    let has_bank_depth = false;
    let bed_depth = at.y - floor_y;
}
    let depth = mix(max(0.03,bed_depth), 26.0, smoothstep(0.0,44.0,length(offshore)));
    let depth_pixel = min(0.045, fwidth(bed_depth));
    var detail_distance: f32;
    var eye: vec3<f32>;
    if view.clip_from_view[3][3] == 1.0 {
        // Match viewing_eye at focus. The visible height spans two clip
        // units, independent of the camera backoff for terrain clearance.
        detail_distance = 2.0 / abs(view.clip_from_view[1][1]);
        eye = view.world_from_view[2].xyz;
    } else {
        detail_distance = length(view.world_position - at);
        eye = normalize(view.world_position - at);
    }
    let waterfall = kind == 2u;
    let ocean = kind == 0u;
    // The inland mesh has steep closing triangles that dive through the
    // opaque sea. Suppress their false reflection normals and blend out the
    // river over submerged ground before the ocean depth test cuts it off.
    // Keep the river over its own exposed banks and up in the hills.
    var river_alpha = 1.0;
    var slope_gain = 1.0;
    if kind == 1u {
        let submerged = smoothstep(0.0,0.84,-floor_y);
        river_alpha = smoothstep(0.46*submerged,0.22 + 1.22*submerged,at.y);
        slope_gain = smoothstep(0.72,1.6,at.y);
    }
    // The downhill direction is the horizontal part of the sheet normal.
    let face = cross(dpdx(at),dpdy(at));
    let incline = face.xz * sign(face.y) * slope_gain / max(0.0000001,length(face));
    let river = select(smoothstep(0.009,0.073,length(incline)),0.0,ocean);
    let t = globals.time;
    let wet_pixel = max(length(dpdx(at.xz)),length(dpdy(at.xz)));
    let impact_gain = light.weather.z * light.key_direction.w;
    var impacts = vec2(0.0);
    // The walkable bridge spans the channel. Leave the reach below it calm.
    let bridge = vec2(15.0,130.0);
    let deck = abs(at.xz - bridge);
    if !waterfall && impact_gain > 0.0 && detail_distance < 46.0 && wet_pixel < 0.052
        && (deck.x > 11.0 || deck.y > 1.23) {
        impacts = drop_slope(at.xz,t,wet_pixel);
        if quality >= 2u {
            impacts += drop_slope(at.xz * 1.51 + vec2(1.7,0.4),t*1.16,wet_pixel*1.51);
        }
        impacts *= impact_gain * (1.0 - smoothstep(28.0,46.0,detail_distance));
    }
@if(VERTEX_UVS_A) {
    if kind == 3u {
        let radial = 2.0 * length(in.uv - 0.5);
        let edge = 0.76 + 0.45 * (sky_noise(at.xz*3.9)-0.5) + 0.14 * (sky_noise(at.xz*11.0)-0.5);
        let mask = 1.0 - smoothstep(edge-0.11,edge,radial);
        let n = normalize(vec3(impacts.x*0.28,1.0,impacts.y*0.28));
        let mirror = sky_gradient(light, reflect(-eye,n));
        let shine = 0.17 + 0.71 * pow(1.0 - clamp(dot(eye,n),0.0,1.0),3.0);
        var color = mix(vec3(0.031,0.044,0.039),mirror,shine)+0.054 * length(impacts);
@if(DISTANCE_FOG) {
        color = apply_fog(fog,vec4(color,1.0),at,view.world_position, in.position.xy).rgb;
}
        return vec4(color,mask * min(0.92,0.39+shine+0.3*length(impacts)));
    }
}
    // Advection speeds are constant across each sheet. Vary amplitude
    // instead of multiplying time by a spatial gradient, which stretches
    // the pattern as a session ages. Down the falls, follow the drop.
    let xy = select(at.xz, vec2(at.x,at.z - 0.83 * at.y), waterfall);
    let drift = select(select(vec2(0.068,0.38), vec2(0.41,0.16),ocean),
        vec2(0.0,3.82), waterfall);
    let scale = select(0.105,0.055,ocean);
    let swell = textureSample(waves,wave_sampler,(xy - drift*t)*scale);
    let range = select(select(138.0,195.0,quality >= 3u),select(55.0,98.0,quality == 1u),quality <= 1u);
    let ripple_range = 1.0 - smoothstep(18.0,range,detail_distance);
    var slope = swell.rg*2.0 - 1.0;
    var cross_wave = vec4(0.5,0.5,0.21,0.5);
    if quality >= 1u {
        let other = CROSS_WIND * ((xy - drift*t*0.54) * (scale * 2.63));
        cross_wave = textureSample(waves,wave_sampler,other + vec2(0.04,-0.05)*t);
        slope += transpose(CROSS_WIND) * (cross_wave.rg*2.0 - 1.0) * 0.53;
    }
    if has_detail != 0u && quality >= 2u {
        let veins = textureSample(surface_detail,detail_sampler,(xy - drift*t) * 0.39).rg * 2.0 - 1.0;
        slope += 0.14 * veins * (1.0 - smoothstep(0.01,0.055,wet_pixel));
    }
    let wind = select(0.074 + 0.069 * river,0.135,ocean) + 0.075 * light.weather.z;
    let ripples = slope * wind * ripple_range + impacts * 0.16;
    let broken_front = swell.a - 0.5;
    var coverage = 1.0;
@if(VERTEX_UVS_A) {
    if waterfall {
        let bounds_uv = textureSample(edge_envelope, edge_sampler, vec2(0.5, in.uv.y)) * 255.0;
        let lower = dot(bounds_uv.rg, vec2(256.0, 1.0)) / 65535.0;
        let upper = dot(bounds_uv.ba, vec2(256.0, 1.0)) / 65535.0;
        let clearance = min(in.uv.x - lower, upper - in.uv.x);
        coverage = smoothstep(0.001, 0.026, clearance);
    }
}
    var normal = normalize(vec3(incline.x * 0.45, 1.0, incline.y * 0.45));
@if(VERTEX_NORMALS) {
    if waterfall {
        normal = normalize(in.world_normal) * select(-1.0, 1.0, in.world_normal.y > 0.0);
    }
}
    let cascade = select(0.0, smoothstep(0.025, 0.38, 1.0 - normal.y), waterfall);
    var churn = 0.0;
    if waterfall {
        // Impact line of each free jet in island/falls.rs. Disturb the
        // pool normal before evaluating the sky reflection and glints.
        let chute_end = select(vec2(-17.7,-107.8),
            select(vec2(-9.2,-143.85),vec2(-7.1,-181.55),at.z < -166.0),at.z < -128.0);
        let offset = at.xz - chute_end;
        let pool = offset / vec2(7.6,6.8);
        let plume = 1.0 - smoothstep(0.23,1.16,length(pool)+0.27*broken_front);
        if plume > 0.0 {
            let outward = offset - vec2(clamp(offset.x,-2.7,2.7),0.0);
            let radial = length(outward);
            let turbulence = sky_noise((offset - vec2(0.0,1.62*t))*1.84 + ripple_range*slope);
            let front = radial*5.42 - t*5.04 + 4.0*broken_front + 1.73*turbulence;
            let foam_uv = offset*0.71 - vec2(0.05,0.97)*t + slope*0.075;
            let cells = textureSampleLevel(waves,wave_sampler,foam_uv,
                max(0.0,log2(max(wet_pixel*182.0,0.01))));
            let wake = outward/max(0.32,radial)*cos(front)*0.19 + (cells.rg-0.5)*0.72;
            normal = normalize(normal + vec3(wake.x,0.0,wake.y)*plume*ripple_range*(1.0-cascade));
            // Foam collects along the expanding wave fronts and breaks
            // into narrow, lacy patches between the rocks downstream.
            let crest = sin(front);
            let froth = 0.43*turbulence + 0.34*cross_wave.a + 0.23*cells.a;
            let foam_line = 1.0 - smoothstep(0.03,0.18,abs(froth+0.12*crest-0.58));
            let boil = smoothstep(0.27,0.63,froth+0.24*cells.b+0.14*crest-0.084*radial);
            churn = plume * max(boil,foam_line*(0.21+0.54*cells.b+0.24*turbulence));
        }
    }
    normal = normalize(normal + vec3(ripples.x, 0.0, ripples.y) * (1.0 - cascade * 0.72));
    let facing = clamp(dot(normal, eye), 0.0, 1.0);
    let reflected = reflect(-eye, normal);
    let fresnel = 0.044 + 0.94 * pow(1.0 - facing, 3.38);
    let day = light.weather.x;
    let deep = mix(vec3(0.002,0.010,0.032),vec3(0.004,0.061,0.116),day);
    // Wavelength-dependent loss over the refracted path down to the bed.
    let path = depth * inverseSqrt(0.44 + 0.56 * facing * facing);
    let transmission = exp(-path * select(vec3(1.19,0.46,0.51),vec3(0.87,0.27,0.33),ocean));
    let sand = mix(vec3(0.018,0.039,0.053),vec3(0.48,0.43,0.23),day);
    let lagoon = mix(vec3(0.004,0.028,0.055),vec3(0.016,0.34,0.29),day);
    // Hold colour variation on the bottom still while the caustics sweep
    // across it. Short rays see individual flecks of gravel in the shallows.
    var bed_gain = 1.0;
    if quality >= 1u && depth < 2.6 && wet_pixel < 0.14 && !waterfall {
        let gravel_uv = at.xz * 0.48 + ripples * min(0.41,0.21 * depth);
        let gravel = textureSampleLevel(waves,wave_sampler,gravel_uv,
            max(0.0,log2(max(wet_pixel*123.0,0.01))));
        let exposed = (1.0 - smoothstep(0.48,2.6,depth)) * (1.0 - smoothstep(0.04,0.14,wet_pixel));
        bed_gain += ((gravel.a-0.5)*0.62 + (gravel.b-0.21)*0.43) * exposed;
    }
    let bottom = mix(sand,lagoon,smoothstep(0.05,1.65,path))*bed_gain;
    // Concentrated light follows the two refracting wave fields. The mip
    // chain converges to grey so the fine highlights vanish at grazing angles.
    let flux = swell.b * 0.67 + cross_wave.b * 0.33;
    let sun = day * (1.0 - light.weather.z) * (1.0 - light.weather.w*0.62);
    let caustic = (flux-0.21) * sun * ripple_range * 1.42 * smoothstep(0.04,0.44,path);
    let halfway = normalize(eye + light.key_direction.xyz);
    let spec = clamp(dot(normal, halfway), 0.0, 1.0);
    var glints = 0.0;
    if spec > 0.92 {
        glints = (0.24 * pow(spec, 142.0) + 4.5 * pow(spec, 830.0) * ripple_range)
            * (1.0 - light.weather.z * 0.93);
    }
    let bubbles = cross_wave.a * 0.52 + swell.b * 0.32 + 0.36 * swell.a;
    var foam = 0.0;
    if !ocean {
        let advance = sin(depth * 13.0 + t * 1.96 + broken_front * 2.4);
        let wash = 1.0 - smoothstep(0.04,0.48 + 0.14*advance,depth);
        // Two depth contours. Break the second into threads so the bank
        // reads at a glance without tracing a solid white border.
        let contact = depth - 0.049 - 0.019*advance - 0.033*(bubbles-0.5);
        let lace = 1.0 - smoothstep(0.006,0.036+depth_pixel,abs(contact));
        let echo = 1.0 - smoothstep(0.006,0.026+depth_pixel,abs(contact-0.105-0.025*advance));
        let patches = smoothstep(0.35,0.73,bubbles+0.17*advance);
        foam = max(0.33*wash*patches,ripple_range*(0.64*lace*(0.58+0.42*patches)+0.36*echo*patches));
    }
    if waterfall {
        // Uneven curtains parallel to the actual fall. Use world height
        // for the streaks so they keep flowing on the nearly vertical cuts.
        let chute = vec2(at.x*0.59,at.z*0.047-at.y*0.104-t*0.71);
        let ribbons = sky_noise(chute) * 0.45 + sky_noise(chute*vec2(3.81,2.49)) * 0.55;
        let aeration = smoothstep(0.21,0.84,ribbons+0.37*broken_front+0.19*(cross_wave.a-0.5));
        // The old shell is the darker turbulent water behind free jets.
        // Keep its white silhouette as the individual ribbons recede.
        let veil = mix(0.29,1.0,smoothstep(48.0,146.0,detail_distance));
        foam = max(max(foam,churn),cascade * (0.12+0.88*aeration) * veil);
    }
    let whitewater = mix(vec3(0.12,0.19,0.31),vec3(1.06,1.31,1.26),day);
    let star_gain = select(0.0, select(0.38, 0.52, quality >= 3u), quality >= 2u);
    var star_reflection = vec3(0.0);
    if day < 1.0 && star_gain > 0.0 && ripple_range > 0.0 {
        star_reflection = sky_stars(light, reflected) * ripple_range * star_gain;
    }
    let foam_scale = select(1.0, 0.65, quality == 0u);
    var bank = vec4(0.0);
    var timber = 0.0;
    var shadow = 1.0;
    if quality >= 1u && kind == 1u && facing < 0.81 && detail_distance < 180.0 {
        let fade = (1.0 - smoothstep(104.0,180.0,detail_distance)) *
            (1.0 - smoothstep(0.62,0.81,facing));
        bank = reflected_bank(at,reflected,day,quality >= 2u)
            * fade * (0.94 - 0.19*smoothstep(0.02,0.18,wet_pixel));
        timber = timber_hit(at,reflected,bridge) * fade;
    }
    if quality >= 1u && detail_distance < 110.0 {
        let near = 1.0 - smoothstep(65.0,110.0,detail_distance);
        if lights.n_directional_lights > 0u {
            if (lights.directional_lights[0].flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                let view_z = (view.view_from_world * in.world_position).z;
                shadow = mix(1.0, fetch_directional_shadow(0u, in.world_position, normal, view_z, in.position.xy), near);
            }
        }
    }
    var sky = sky_gradient(light,reflected) * (1.0 + 0.52*sun) + star_reflection;
    // One broad octave for the reflected cloud deck. At grazing angles
    // the fine octaves would sparkle instead of reading as diffuse light.
    if quality >= 2u && facing < 0.56 && sun > 0.0 {
        let cloud_uv = reflected.xz / (0.16 + max(reflected.y,0.0)) * 3.15
            + vec2(6.7,-3.2) + t*vec2(0.011,-0.006);
        let cloud = smoothstep(0.55,0.91,sky_noise(cloud_uv));
        sky += vec3(0.34,0.31,0.23) * cloud * sun * smoothstep(0.0,0.16,reflected.y)
            * (1.0 - smoothstep(0.28,0.56,facing));
    }
    let grove = sky * (1.0-bank.a) + bank.rgb;
    let mirror = mix(grove,vec3(0.045,0.024,0.011)*(day+0.14),timber);
    let water = mix(deep,bottom * (0.88 + 0.17 * broken_front + caustic*shadow),transmission);
    var color = mix(water, mirror, fresnel)
        + light.key_color.rgb * glints * shadow * (1.0 - max(bank.a,timber)) * select(1.0, 0.5, quality == 0u);
    if ocean && depth < 0.56 {
        // Match the film on the shingle. Expose the actual wet beach as
        // the wash pulls back. At grazing angles keep the sea closed.
        let phase = t*1.96 + dot(at.xz,vec2(0.57,-0.36));
        let ebb = 0.5 - 0.5*sin(phase);
        let reach = smoothstep(0.14,0.41,eye.y) * (1.0-smoothstep(38.0,74.0,detail_distance));
        let fine = select(0.0,1.0-smoothstep(0.019,0.076,wet_pixel),quality >= 1u);
        var froth = cross_wave;
        if fine > 0.0 {
            let uv_froth = CROSS_WIND * (at.xz*0.23 + ripples*0.074)
                + vec2(0.014,-0.021)*t + vec2(0.026,-0.044)*ebb;
            froth = textureSampleLevel(waves,wave_sampler,uv_froth,
                max(0.0,log2(max(wet_pixel*59.0,0.01))));
        }
        let fingers = 0.062*broken_front + 0.048*(cross_wave.a-0.5) + 0.036*(froth.a-0.5)*fine;
        let retreat = reach * max(0.0,0.013 + 0.098*ebb*ebb + fingers);
        let swash = max(0.0,bed_depth) - retreat;
        if swash < 0.0 {
            discard;
        }
        // A narrow, torn leading lip leaves fine webs of bubbles behind.
        // Filter the threads into patches before they shrink below a pixel.
        let patches = smoothstep(0.24,0.72,bubbles + 0.31*(froth.a-0.5)*fine);
        let rim = 1.0-smoothstep(0.003,0.017 + 0.017*patches + depth_pixel,swash);
        let threads = 1.0-smoothstep(0.009,0.064,abs(froth.a + 0.26*broken_front - 0.5));
        let cells = max(threads, smoothstep(0.24,0.76,froth.b));
        let lace = mix(0.22,cells,fine);
        let trail = 1.0-smoothstep(0.021,0.17 + 0.13*ebb,swash);
        let lip = rim * smoothstep(0.05,0.94,patches + 0.19*lace) * (1.0 - 0.38*ebb);
        foam = max(lip, trail * lace * (0.18 + 0.69*patches)) * ripple_range;
        let shore_sand = sand * bed_gain * (0.86 - 0.48*light.weather.z);
        color = mix(shore_sand,color,smoothstep(0.0,0.096,swash));
    }
    color = mix(color, whitewater, foam * foam_scale);
    color += whitewater * (0.068 * length(impacts));
    color *= mix(vec3(0.34,0.46,0.56), vec3(1.0), shadow);
    // Same camera density, altitude scaling and quality toggle as the banks.
@if(DISTANCE_FOG) {
    color = apply_fog(fog,vec4(color,1.0),at,view.world_position, in.position.xy).rgb;
}
    // Fade in reciprocal radius for a gradual transition on screen.
    // Finish inside all four sides of the 10 km sea, after distance fog.
    if ocean && view.clip_from_view[3][3] != 1.0 {
        let offset = at.xz - (bounds.xy + 0.5 * bounds.zw);
        let radius_sq = dot(offset, offset);
        // A high overview still looks down on the water at the frame corners.
        let start = clamp(view.world_position.y * 5.0, 1400.0, 3000.0);
        if radius_sq > start * start {
            let sea = smoothstep(1.0 / 4200.0, 1.0 / start, inverseSqrt(radius_sq));
            color = mix(sea_horizon(-eye), color, sea);
        }
    }
    let clarity = mix(0.31,0.97,1.0 - exp(-depth * 1.18));
    // At an inlet the opaque sea runs under the river. Finish fading out
    // the bed by sea level so a second, moving foam rim can't show through.
    // Preserve shallow bank contact and the separate river-to-sea fade.
    let seal_depth = clamp(at.y, 0.32, 0.74);
    let seal = select(0.0, smoothstep(0.21,seal_depth,depth), !ocean && !waterfall);
    let opacity = max(foam, mix(mix(clarity, 0.97, fresnel), 1.0, seal));
    let margin = select(smoothstep(select(-0.05, 0.0, has_bank_depth), 0.21, bed_depth), 1.0, waterfall);
    return vec4(color, select(max(opacity, cascade * 0.93) * coverage * margin * river_alpha, 1.0, ocean));
}
