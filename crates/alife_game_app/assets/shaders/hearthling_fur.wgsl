// Keep soft penumbrae on fur where a single shadow texel can cover a
// visible strip of an ear or cheek in a close portrait.
#define SHADOW_FILTER_METHOD_GAUSSIAN
#import bevy_pbr::{
    clustered_forward as clustering,
    forward_io::{VertexOutput, FragmentOutput},
    mesh_functions::get_tag,
    mesh_view_bindings::{view, lights, clusterable_objects},
    mesh_view_types::{DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT, POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    shadows::{fetch_directional_shadow, fetch_point_shadow},
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var flow_map: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var flow_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var ear_map: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(103) var ear_sampler: sampler;
@group(#{MATERIAL_BIND_GROUP}) @binding(104) var<uniform> coat: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(105) var<uniform> families: array<vec4<f32>, 32>;

fn square(x: f32) -> f32 {
    return x * x;
}

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-10));
}

// A tangent here is a product of two per-pixel differences. In a close
// portrait its length can fall below 3e-7. A world-space epsilon would
// shrink valid axes until adjacent triangles switch to the fallback groom.
fn strand_axis(axis: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let tangent = axis - n * dot(n, axis);
    return tangent * inverseSqrt(max(dot(tangent, tangent), 1e-24));
}

// The groom direction is in UV space. Reconstruct the skinned tangent frame,
// including mirrored UV islands, from derivatives of the posed surface.
fn strand_direction(p: vec3<f32>, uv: vec2<f32>, n: vec3<f32>, flow: vec2<f32>) -> vec3<f32> {
    let px = dpdx(p);
    let py = dpdy(p);
    let ux = dpdx(uv);
    let uy = dpdy(uv);
    let handedness = select(-1.0, 1.0, ux.x * uy.y - uy.x * ux.y >= 0.0);
    let t = handedness * (px * uy.y - py * ux.y);
    let b = handedness * (py * ux.x - px * uy.x);
    let g = strand_axis(t, n) * flow.x + strand_axis(b, n) * flow.y;
    let default_axis = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(n.y) > 0.98);
    return unit(select(default_axis - n * dot(n, default_axis), g, dot(g, g) > 0.001));
}

fn strand_lobe(t: vec3<f32>, h: vec3<f32>, exponent: f32) -> f32 {
    return pow(clamp(1.0 - square(dot(t, h)), 0.0, 1.0), exponent);
}

// Four overlapping waves with independent phases. Measure across the comb
// locally in each cell so that bends in the groom can't stretch the pattern
// across the whole UV island. The signal moves with the animated skin.
fn fibres(uv: vec2<f32>, across: vec2<f32>, frequency: f32) -> f32 {
    let p = uv * frequency;
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let c = floor(p);
    let seed = dot(c, vec2(0.1031, 0.11369));
    let h = fract(seed + vec4(0.0, 0.1031, 0.11369, 0.21679));
    let phases = fract(h * (h + 31.32) * (h + 7.13));
    let distance = dot(f, across) - vec4(0.0, across, across.x + across.y);
    let wave = sin((distance * (2.65 + h) + phases) * 6.283185);
    return mix(mix(wave.x, wave.y, w.x), mix(wave.z, wave.w, w.x), w.y);
}

fn groom_light(
    n: vec3<f32>, v: vec3<f32>, t: vec3<f32>, l: vec3<f32>, dye: vec3<f32>,
    radiance: vec3<f32>, rim: f32, wet: f32, thin: f32,
) -> vec3<f32> {
    let facing = dot(n, l);
    let behind = smoothstep(-0.18, 0.96, dot(-v, l));
    let h = unit(v + l);
    let primary = strand_lobe(unit(t + n * 0.14), h, mix(15.0, 38.0, wet));
    let secondary = strand_lobe(unit(t - n * 0.28), h, mix(6.0, 17.0, wet));
    let wrap = smoothstep(-0.21, 0.72, facing);
    let specular = (vec3(1.0, 0.87, 0.72) * primary * mix(0.024, 0.064, wet)
        + vec3(1.0, 0.42, 0.20) * secondary * mix(0.026, 0.009, wet)) * wrap;
    let velvet = mix(sqrt(max(dye,vec3(0.0))), vec3(0.97, 0.68, 0.39), 0.38)
        * rim * (0.36 * behind + 0.073 * wrap) * (1.0 - wet * 0.76);
    let ear = vec3(1.0, 0.27, 0.12) * thin * (0.31 * behind + 0.09 * rim)
        * smoothstep(0.0, 0.82, -facing);
    return (specular + velvet + ear) * radiance;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    let guard_hair = coat.y > 0.5;
    // The groom carries outward-facing normals even where a thin card folds
    // over. Flipping them on back faces leaves black shards in pale fur.
    var surface = pbr_input_from_standard_material(in, front || guard_hair);
    let card_alpha = surface.material.base_color.a;
    surface.material.base_color = alpha_discard(surface.material, surface.material.base_color);
    var zones = vec2(0.0);
#ifdef VERTEX_UVS_B
    zones = in.uv_b;
#endif
    // The two reduced meshes keep their eye islands in the same opaque
    // primitive as the face. Recover local iris coordinates on those
    // triangles only, so changing distance doesn't turn the eyes into fur.
    let embedded_eye = coat.x < 0.5 && !guard_hair && zones.y < -3.0;
    if coat.z > 0.5 || embedded_eye {
        // A broad strip of sky and a narrow catchlight reflect across the
        // convex cornea. Both fade with daylight and move with the gaze.
        let reflection = reflect(-surface.V, unit(surface.world_normal));
        let vr = (view.view_from_world * vec4(reflection, 0.0)).xyz;
        let sky = smoothstep(0.02, 0.87, reflection.y);
        var aperture = 1.0;
        var pupil = 0.0;
        var iris_light = vec3(0.0);
        var canopy = vec3(0.0);
        var window_light = smoothstep(0.96, 0.998, dot(vr, normalize(vec3(-0.39, 0.53, 0.75))));
#ifdef VERTEX_UVS_B
        // Coordinates are centred on each cornea, +Y toward the upper lid.
        // Carry a soft lid shadow over the sclera and let the lower iris
        // catch light. Subpixel radial fibres average out in wider shots.
        let iris = zones + vec2(0.0,select(0.0,5.0,embedded_eye));
        if embedded_eye {
            surface.material.perceptual_roughness = 0.25;
        }
        let radius = length(iris);
        let lid = 1.0 - 0.68*smoothstep(-0.12,0.64,iris.y+0.32*iris.x*iris.x);
        let aa = min(0.14, fwidth(radius) * 0.60);
        pupil = 1.0 - smoothstep(0.475-aa,0.505+aa,radius);
        let ring = (1.0-pupil) * (1.0-smoothstep(0.74,0.86+aa,radius));
        let angle = atan2(iris.y,iris.x+0.00001);
        // Use the same inherited pigment channels on the separate cornea
        // and on the eyes embedded in the two smaller meshes. Wetness is
        // in the low byte and must never change the colour of the iris.
        let pigment_tag = get_tag(in.instance_index);
        let shade = f32((pigment_tag >> 12u) & 15u) / 15.0;
        let streaks = f32((pigment_tag >> 24u) & 15u) / 15.0;
        let cool = 0.76*shade + 0.24*(1.0-streaks);
        let hazel = mix(vec3(0.56,0.145,0.041),vec3(0.89,0.45,0.104),smoothstep(0.0,0.38,cool));
        let jade = mix(hazel,vec3(0.145,0.53,0.34),smoothstep(0.33,0.63,cool));
        let outer = mix(jade,vec3(0.166,0.44,0.72),smoothstep(0.61,0.96,cool));

        // The warmer collarette has a ragged edge around the pupil.
        // Filter the two scales separately as the eye shrinks on screen.
        let pixel = fwidth(radius);
        let detail = 1.0-smoothstep(0.024,0.084,pixel);
        let spoke = sin(angle*19.0 + sin(7.0*angle) + 3.6*radius);
        let filament = sin(angle*67.0 - 6.0*radius + 1.7*spoke);
        let rays = 0.23*spoke*detail + 0.28*filament*(1.0-smoothstep(0.013,0.038,pixel));
        let collar = 1.0-smoothstep(0.53-aa,0.64+aa,radius-0.068*rays);
        let lower = smoothstep(-0.34,0.56,-iris.y);
        let depth = (0.15+0.85*lower) * (1.0-0.68*smoothstep(0.66,0.82,radius));
        let stroma = mix(outer,hazel,collar*0.64)*depth*(1.0+rays);
        // The source atlas has a baked copper iris beyond the procedural
        // border. Retain its shading but neutralise the old hue around the
        // rim, without bleaching the dark pupil or the outer sclera.
        let source = surface.material.base_color.rgb;
        let edge_luma = dot(source,vec3(0.2126,0.7152,0.0722));
        let limbus = (1.0-pupil) * (1.0-smoothstep(0.88,1.02,radius));
        let bed = mix(source, edge_luma * (vec3(0.25)+outer*0.49), limbus);
        let pigment = mix(bed,stroma,ring);
        // Indirect light enters the iris opposite the brightest part of the
        // cornea. Keep the inner pupil and the limbal ring free of gold.
        let crescent = smoothstep(-0.21,0.64,0.24*iris.x-iris.y);
        let inner_ring = 1.0 - smoothstep(0.55,0.76,radius);
        iris_light = stroma * ring * (0.012+0.22*crescent+0.042*inner_ring) * lid;
        let corner = smoothstep(0.83,1.07,radius);
        // The lids block the environment as well as the direct light.
        // Attenuate the grazing reflection at both corners of the eye.
        aperture = (1.0 - 0.62*corner) * (0.61 + 0.39*lid);
        surface.material.base_color = vec4(pigment*lid*(1.0-0.68*corner),1.0);
        // A soft oval reflection with a small trailing glint. Limit its
        // energy once the reflected patch becomes smaller than a pixel.
        let lens = iris + vr.xy * 0.24;
        let glint_offset = lens - vec2(-0.29,0.285);
        let spot = length(vec2(glint_offset.x-0.30*glint_offset.y,glint_offset.y*1.23));
        let width = max(fwidth(spot)*0.56,0.038);
        let edge = 1.0 - smoothstep(0.127-width,0.127+width,spot);
        let pin = 1.0 - smoothstep(0.01,0.057+min(width,0.14),length(lens-vec2(0.31,-0.24)));
        let resolved = min(1.0,0.15/width);
        window_light = (edge*1.08 + pin*0.16)*resolved*resolved + 0.28*window_light;
        let sky_band = lens.y + 0.53*lens.x*lens.x + 0.12*lens.x;
        let arc = 1.0 - smoothstep(0.025,0.35+aa,abs(sky_band-0.39));
        canopy = vec3(0.017,0.033,0.061)*arc*(1.0-corner)
            + vec3(0.17,0.124,0.08)*(1.0-smoothstep(0.07,0.235,spot))*resolved;
#endif
        let fill = clamp(lights.ambient_color.rgb * view.exposure * 12.0, vec3(0.05), vec3(1.0));
        let reflected = fill * (vec3(0.008,0.017,0.032)*sky + vec3(1.87,1.8,1.67)*window_light
            + canopy + iris_light);
        let eye = apply_pbr_lighting(surface);
        var result: FragmentOutput;
        // The sky reflected by a clear lens stays visible over a dark pupil.
        // Suppress the grey ambient floor there while preserving bright glints.
        let veil = min(eye.rgb, lights.ambient_color.rgb * view.exposure * 0.12);
        let color = eye.rgb - veil*(0.79*pupil) + reflected;
        result.color = main_pass_post_lighting_processing(surface, vec4(color*aperture,eye.a));
        return result;
    }
    // Hair cards already carry authored strand pigment. Leave the detailed
    // groom and extra light/shadow evaluations to the underlying smooth skin.
    var groom = vec3(0.5, 0.5, 1.0);
    if !guard_hair {
        groom = textureSample(flow_map, flow_sampler, in.uv).rgb;
    }
    let lock = !guard_hair && zones.y > 3.5;
    if lock {
        groom = vec3(0.5,1.0,1.0);
    }
    let coverage = smoothstep(0.065, 0.67, groom.b);
    let traits = get_tag(in.instance_index);
    let wet = f32(traits & 255u) / 255.0;
    let damp = wet * coverage;
    let n = unit(surface.world_normal);
    let v = surface.V;
    // Feather both the base of the cards and the transition from interior
    // fur to silhouette. Each groom tile runs from tip at V=0 to root at V=1.
    var opacity = surface.material.base_color.a;
    if guard_hair {
        let tile = fract(in.uv * 4.0);
        let end_fade = smoothstep(0.01,0.17,tile.y) * (1.0-smoothstep(0.76,0.98,tile.y));
        let edge = 1.0-smoothstep(0.23,0.49,abs(tile.x-0.5));
        let grazing = 1.0-smoothstep(0.085,0.48,abs(dot(n,v)));
        opacity = card_alpha * end_fade * edge * grazing * mix(0.83,0.58,wet);
#ifdef VERTEX_UVS_B
        if in.uv_b.y < -2.5 {
            // Unequal lengths and tapered ends keep the tail silhouette
            // soft when a few broad wisps overlap against bright sky.
            let taper = smoothstep(0.02,0.34,tile.y - 0.49*abs(tile.x-0.5));
            opacity = card_alpha * end_fade * edge * taper * mix(0.52,0.32,wet);
        } else if in.uv_b.y > 1.5 {
            // Raised locks are visible head-on. Taper them through the
            // hairline and keep the fine fibres individually translucent.
            let shaft = -in.uv_b.x - 2.0;
            let ends = smoothstep(0.0,0.18,shaft)*(1.0-smoothstep(0.76,1.0,shaft));
            opacity = card_alpha * ends * edge * mix(0.78,0.60,wet);
        } else if in.uv_b.x < -1.5 {
            opacity *= 0.42;
        }
#endif
        if opacity < 0.018 { discard; }
    }
    let rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0);
    let pigment = surface.material.base_color.rgb;
    var value = dot(pigment,vec3(0.2126,0.7152,0.0722));
#ifdef VERTEX_COLORS
    if guard_hair {
        // Card RGB is a grey strand atlas. The root pigment lives in the
        // vertex color and should survive mip filtering of the alpha mask.
        let root = dot(in.color.rgb,vec3(0.2126,0.7152,0.0722));
        value = mix(root * 0.89, value, 0.27);
    }
#endif
    let hero_coat = coat.x > 0.5 && !guard_hair;
    var thin = 0.0;
    // All three skins share this UV layout. Preserve the ear pigment
    // at distance, even when the lens no longer resolves individual hairs.
    if !guard_hair {
        thin = textureSample(ear_map, ear_sampler, in.uv).r;
    }
    // A warm, thin inner ear shows through even on cool-coloured coats.
    var dye_base = coat_pigment(traits, value, zones);
    dye_base = mix(dye_base,vec3(0.61,0.204,0.128)*(0.44+value*3.8),smoothstep(0.1,0.85,thin)*0.84);
    if zones.x > 0.0 {
        surface.N = unit(mix(surface.N,n,0.87));
    }
    if lock {
        let phase = clamp(-2.0-zones.x,0.0,1.0);
        let lightness = 0.56 + 0.47*smoothstep(0.05,0.76,phase);
        dye_base = coat_pigment(traits,0.128,zones) * lightness;
        if zones.y > 7.5 {
            dye_base = mix(dye_base,vec3(0.83,0.72,0.56),0.69);
        }
        surface.N = n;
    } else if zones.y > 1.5 {
        if zones.y > 13.5 {
            dye_base = mix(dye_base,vec3(0.95,0.80,0.62),0.84);
        }
        dye_base *= 0.77 + card_alpha*0.19 + 0.17*sin(207.0*in.uv.x);
    }
    let camera_offset = view.world_position - in.world_position.xyz;
    // Match mesh selection when a long lens magnifies a distant animal.
    let span = 2.0 / abs(view.clip_from_view[1].y);
    let distance_sq = select(dot(camera_offset, camera_offset), 1.0, surface.is_orthographic)
                    * span * span;
    let detail = select(0.0, 1.0 - smoothstep(81.0, 196.0, distance_sq), hero_coat);
    var comb = 0.0;
    var tuft = 0.0;
    var t = vec3(0.0);
    if hero_coat {
        // Locks use a constant colour swatch in UV0. Their second UV follows
        // the sweep, including the bend over the brow and the curled ends.
        // Reconstruct tangents only for materials with strand lighting.
        let direction = groom.rg * 2.0 - 1.0;
        let across = vec2(-direction.y, direction.x) * inverseSqrt(max(dot(direction,direction), 0.001));
        let strand_uv = select(in.uv,vec2(zones.y*0.14,-zones.x*0.09),lock);
        t = strand_direction(in.world_position.xyz, strand_uv, n, direction);
        let footprint = length(vec2(dot(dpdx(strand_uv),across), dot(dpdy(strand_uv),across)));
        comb = detail * coverage * (1.0 - smoothstep(0.00084,0.0024,footprint));
        if comb > 0.0 {
            let fine = 1.0 - smoothstep(0.00022,0.00068,footprint);
            let curl = fibres(strand_uv, across, 42.0);
            let flick = across + (0.26 * curl) * direction;
            let locks = fibres(strand_uv, flick, 104.0);
            let streak = fibres(strand_uv + across*(0.00044*locks),flick,202.0);
            var down = 0.0;
            if fine > 0.0 {
                down = fibres(strand_uv + across*(0.00032*streak),across - direction*0.13,355.0);
            }
            tuft = comb * (0.25*curl + 0.37*locks + 0.67*streak + fine*0.66*down);
            // Pack darker underfur between overlapping tufts and let the
            // longest hairs catch the sky. Avoid embossing the short muzzle.
            let loft = select(0.0,1.0,lock || zones.x > 0.0);
            dye_base *= max(0.39,1.0 + (0.26 + 0.115*loft)*tuft);
        }
        let curl_width = fwidth(zones.y);
        if lock {
            // The second UV wraps once around a curl. Integer frequencies
            // close across its seam. Leave broad groups of hairs visible
            // after the finer fibres become too small to resolve.
            let shaft = -zones.x - 2.0;
            let azimuth = zones.y * 6.283185;
            let drift = 0.115*sin(shaft*4.6 + 2.0*azimuth);
            let bands = vec3(8.0,23.0,53.0);
            let cycles = curl_width * bands;
            let weight = 1.0 - smoothstep(vec3(0.20),vec3(0.47),cycles);
            let phase = bands*(azimuth+drift) + vec3(1.9,-3.6,4.1)*shaft;
            let depths = sin(phase + vec3(0.4,1.2,0.8)*sin(azimuth*5.0-shaft*2.7));
            let grain = dot(depths*weight,vec3(0.126,0.21,0.27)) * detail;
            dye_base *= 1.0 + grain;
            tuft += grain * 1.45;
        }
    }
    if guard_hair {
        surface.N = unit(mix(n, surface.N, 0.27));
        dye_base *= mix(0.95,1.13,card_alpha);
    }
    surface.material.base_color = vec4(dye_base * (1.0 - 0.34 * damp), opacity);
    surface.material.perceptual_roughness = mix(surface.material.perceptual_roughness, 0.30, damp * 0.91);
    // Keep the underlying form, with less contrast from the baked ridges
    // when individual fibres can be resolved by the camera.
    surface.N = unit(mix(surface.N, n, max(damp * 0.43,comb * 0.53)));
    if hero_coat {
        surface.N = unit(surface.N + cross(n,t) * (tuft * 0.164));
    }
    let dye = surface.material.base_color.rgb;
    var lit = apply_pbr_lighting(surface);
    // Diffuse sky is cooler and brighter than the reflected light coming
    // up off the soil. Preserve the shape of the muzzle under a canopy.
    let sky_side = smoothstep(-0.49, 0.82, dot(surface.N, vec3(-0.49,0.85,0.20)));
    let hemisphere = mix(vec3(0.39,0.30,0.28), vec3(1.46,1.49,1.52), sky_side);
    let indirect = lights.ambient_color.rgb * view.exposure;
    // Light scattered through adjacent strands wraps under the forelock
    // and chin. Bound it by the incoming sky and preserve contact shadows.
    let bounce = min(lit.rgb, indirect * dye * 1.4);
    let scatter = mix(vec3(0.54,0.39,0.26),vec3(0.34,0.31,0.27),sky_side);
    let wrap = scatter * (1.0 - 0.81*damp);
    lit = vec4(lit.rgb + bounce * (hemisphere - 1.0 + wrap) * coverage, lit.a);
    // The broad sky lights the guard hairs even in open shade. A narrow
    // sheen travels across raised locks along the same tangent as the sun.
    var sheen = rim * (0.11 + 0.32*sky_side);
    if hero_coat && detail > 0.0 {
        let half_sky = unit(v + vec3(-0.49,0.85,0.20));
        let band = strand_lobe(unit(t + n*0.21),half_sky,12.0);
        sheen += band * sky_side * detail * (0.056+0.19*select(0.0,1.0,lock)) * (1.0+0.33*tuft);
    }
    var diffuse_rim = mix(dye, vec3(0.81,0.67,0.53), 0.34)
        * indirect * sheen * (1.0 - wet * 0.8);

    if lights.n_directional_lights > 0u {
        let key = lights.directional_lights[0];
        let back = max(dot(-v, key.direction_to_light), 0.0);
        diffuse_rim += mix(dye, vec3(0.75, 0.65, 0.48), 0.40) * key.color.rgb
            * (view.exposure * rim * back * 0.09 * (1.0 - 0.72 * wet) * (1.0 - detail));
    }
    if hero_coat {
        // Keep sampling and derivatives uniform across each primitive. Only
        // the costly extra per-light work fades out from 12 to 18 metres.
        diffuse_rim += detail * detailed_scatter(
            in, surface.frag_coord.xy, surface.is_orthographic, n, v, t, dye, rim, wet, thin, detail,
        );
    }

    // Compress only the additional scattering so close firelight remains warm.
    let peak = max(diffuse_rim.r, max(diffuse_rim.g, diffuse_rim.b));
    lit = vec4(lit.rgb + diffuse_rim * coverage / (1.0 + peak * 0.75), lit.a);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, lit);
    return out;
}

// The same tag and rest-space coordinates travel with the skin and cards at
// all distances. Keep the original albedo's fine fibres and ivory muzzle.
fn coat_pigment(traits: u32, value: f32, zones: vec2<f32>) -> vec3<f32> {
    let family = 2u * ((traits >> 8u) & 15u);
    let primary = families[family].rgb;
    let highlight = families[family + 1u].rgb;
    let shade = f32((traits >> 12u) & 15u) / 15.0;
    let markings = f32((traits >> 16u) & 15u) / 15.0;
    let bib_size = f32((traits >> 20u) & 15u) / 15.0;
    let tail = f32((traits >> 24u) & 15u) / 15.0;
    let male = f32((traits >> 28u) & 1u);
    let crest = f32(traits >> 29u) / 7.0;
    let cream = mix(vec3(1.0,0.89,0.74),highlight,0.16);
    let strand = clamp(value * 9.0,0.08,1.62);
    let guard = mix(primary,highlight,0.34*shade*shade);
    let pelt = guard * (0.48 + 0.64*shade);

    // Separate locks have x in [-3,-2], from the tip to the scalp. Some
    // siblings keep dark roots throughout, others have pale sunlit ends.
    if zones.x < -1.5 {
        let ends = smoothstep(0.0,1.0,-zones.x-2.0);
        let root = pelt * (0.21 + 0.25*crest - 0.08*male);
        let tip = mix(highlight,cream,0.53*crest*crest);
        let lift = (0.21+0.79*crest) * smoothstep(0.18,1.0,ends);
        let curl = mix(root,tip,lift) * (0.56 + 0.44*strand);
        // The original cap sits beneath the swept locks. Its side panels
        // share the root coordinate right down to the cheeks. Carry face
        // pigment across that seam, keeping the crest and beard darker.
        if zones.y < 1.5 {
            let temple = pelt * mix(0.84,1.18,smoothstep(0.12,1.45,strand));
            return mix(temple,curl,smoothstep(0.0,0.23,ends));
        }
        return curl;
    }

    let white = smoothstep(0.22,0.49,value);
    var dye = mix(pelt * strand,cream*value*1.24,white);
    let mask = 1.0-smoothstep(0.017,0.089,value);
    dye *= 1.0 - mask*(0.26 + 0.36*markings + 0.08*male);
    if zones.x > 0.0 {
        // One uninterrupted sweep from the rump to the tip. The tail gene
        // varies both the length of the fade and the amount of pale down.
        let end = mix(highlight,cream,0.56*tail*tail);
        let fade = smoothstep(0.35-0.21*tail,1.0,zones.x);
        // Follow the inherited colour gradient through the donor's light
        // tip. The old diffuse texture carries a sudden change of pigment.
        let base = pelt * (0.80+0.21*strand);
        return mix(base,end*(0.76+0.12*strand),fade*(0.58+0.42*tail));
    }

    let bib = smoothstep(0.78-0.49*bib_size,0.96-0.38*bib_size,zones.y);
    dye = mix(dye,cream*(0.44+0.29*strand),bib*0.87);
    // Fade the ivory into the socket before it reaches the moving lid.
    // The same rest-space mask follows the skin through a blink.
    let socket = smoothstep(0.34,0.91,-zones.y);
    let brow_ruff = smoothstep(0.12,0.68,-zones.x + 0.085*markings) * (1.0-0.64*socket);
    let cheek = mix(highlight,cream,0.36+0.64*brow_ruff);
    dye = mix(dye,cheek*(0.44+0.24*strand),brow_ruff*0.96);
    let eye_mask = socket * (1.0 - 0.78*brow_ruff);
    let ink = vec3(0.018,0.011,0.013) + primary*0.064;
    return mix(dye,ink*strand,eye_mask*(0.59+markings*0.24));
}

fn detailed_scatter(
    in: VertexOutput, frag_coord: vec2<f32>, orthographic: bool,
    n: vec3<f32>, v: vec3<f32>, t: vec3<f32>, dye: vec3<f32>,
    rim: f32, wet: f32, thin: f32, detail: f32,
) -> vec3<f32> {
    var scatter = vec3(0.0);
    if detail > 0.0 {
        let view_z = (view.view_from_world * in.world_position).z;
        for (var i = 0u; i < lights.n_directional_lights; i += 1u) {
            let light = lights.directional_lights[i];
            var shadow = 1.0;
            if (light.flags & DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                // Bias toward the incident side so a thin ear does not shadow itself.
                let receiver = in.world_position + vec4(light.direction_to_light * (0.012 + thin * 0.04), 0.0);
                shadow = fetch_directional_shadow(i, receiver, n, view_z);
            }
            scatter += groom_light(n, v, t, light.direction_to_light, dye,
                light.color.rgb * (view.exposure * shadow), rim, wet, thin);
        }
        let cluster = clustering::fragment_cluster_index(frag_coord, view_z, orthographic);
        let range = clustering::unpack_clusterable_object_index_ranges(cluster);
        let end = min(range.first_point_light_index_offset + 6u, range.first_spot_light_index_offset);
        for (var j = range.first_point_light_index_offset; j < end; j += 1u) {
            let id = clustering::get_clusterable_object_id(j);
            let light = clusterable_objects.data[id];
            let towards = light.position_radius.xyz - in.world_position.xyz;
            let d2 = max(dot(towards, towards), 0.12);
            let l = unit(towards);
            let cutoff = d2 * light.color_inverse_square_range.w;
            let attenuation = square(max(0.0, 1.0 - square(cutoff))) / d2;
            var shadow = 1.0;
            if (light.flags & POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                shadow = fetch_point_shadow(id, in.world_position + vec4(l * (0.012 + thin * 0.04), 0.0), n);
            }
            scatter += groom_light(n, v, t, l, dye,
                light.color_inverse_square_range.rgb * (view.exposure * attenuation * shadow),
                rim, wet, thin);
        }
    }
    return scatter;
}
