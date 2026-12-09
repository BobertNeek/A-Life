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

fn square(x: f32) -> f32 {
    return x * x;
}

fn unit(v: vec3<f32>) -> vec3<f32> {
    return v * inverseSqrt(max(dot(v, v), 1e-10));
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
    let g = unit(t - n * dot(n, t)) * flow.x + unit(b - n * dot(n, b)) * flow.y;
    let default_axis = select(vec3(0.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), abs(n.y) > 0.98);
    return unit(select(default_axis - n * dot(n, default_axis), g, dot(g, g) > 0.001));
}

fn strand_lobe(t: vec3<f32>, h: vec3<f32>, exponent: f32) -> f32 {
    return pow(clamp(1.0 - square(dot(t, h)), 0.0, 1.0), exponent);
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
    let velvet = mix(dye, vec3(0.81, 0.56, 0.36), 0.48)
        * rim * (0.26 * behind + 0.065 * wrap) * (1.0 - wet * 0.76);
    let ear = vec3(1.0, 0.27, 0.12) * thin * (0.31 * behind + 0.09 * rim)
        * smoothstep(0.0, 0.82, -facing);
    return (specular + velvet + ear) * radiance;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var surface = pbr_input_from_standard_material(in, front);
    surface.material.base_color = alpha_discard(surface.material, surface.material.base_color);
    let guard_hair = coat.y > 0.5;
    // Cutout cards already carry authored strand pigment. Leave the detailed
    // groom and extra light/shadow evaluations to the underlying smooth skin.
    var groom = vec3(0.5, 0.5, 1.0);
    if !guard_hair {
        groom = textureSample(flow_map, flow_sampler, in.uv).rgb;
    }
    let coverage = smoothstep(0.065, 0.67, groom.b);
    let wet = f32(get_tag(in.instance_index) & 255u) / 255.0;
    let damp = wet * coverage;
    let n = unit(surface.world_normal);
    let v = surface.V;
    let rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.0);
    surface.material.base_color = vec4(surface.material.base_color.rgb * (1.0 - 0.25 * damp), surface.material.base_color.a);
    surface.material.perceptual_roughness = mix(surface.material.perceptual_roughness, 0.30, damp * 0.91);
    surface.N = unit(mix(surface.N, n, damp * 0.43));
    let dye = surface.material.base_color.rgb;
    var lit = apply_pbr_lighting(surface);
    var diffuse_rim = mix(dye, vec3(0.7, 0.6, 0.48), 0.30)
        * lights.ambient_color.rgb * view.exposure * rim * 0.13 * (1.0 - wet * 0.8);

    let hero_coat = coat.x > 0.5 && !guard_hair;
    let camera_offset = view.world_position - in.world_position.xyz;
    let detail = select(0.0, 1.0 - smoothstep(144.0, 324.0, dot(camera_offset, camera_offset)), hero_coat);
    if lights.n_directional_lights > 0u {
        let key = lights.directional_lights[0];
        let back = max(dot(-v, key.direction_to_light), 0.0);
        diffuse_rim += mix(dye, vec3(0.75, 0.65, 0.48), 0.40) * key.color.rgb
            * (view.exposure * rim * back * 0.09 * (1.0 - 0.72 * wet) * (1.0 - detail));
    }
    if hero_coat {
        // Keep sampling and derivatives uniform across each primitive. Only
        // the costly extra per-light work fades out from 12 to 18 metres.
        let thin = textureSample(ear_map, ear_sampler, in.uv).r;
        let t = strand_direction(in.world_position.xyz, in.uv, surface.N, groom.rg * 2.0 - 1.0);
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
