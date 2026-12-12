#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
}
#ifdef VISIBILITY_RANGE_DITHER
#import bevy_pbr::pbr_functions::visibility_range_dither
#endif
#import alife::island_sky_light::sky_noise

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var<uniform> quartz: vec4<f32>;

// Two oblique cuts through the same mineral field keep the markings
// continuous across the sides, without seams in the low-poly stone.
fn grains(p: vec3<f32>) -> f32 {
    let bedding = sky_noise(p.xy + vec2(-0.32,0.73)*p.z);
    let grit = sky_noise(p.zy * 3.4 + vec2(1.91,-0.14)*p.x);
    return 0.58*bedding + 0.42*grit;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
#ifdef VISIBILITY_RANGE_DITHER
    visibility_range_dither(in.position, in.visibility_range_dither);
#endif
    var material = pbr_input_from_standard_material(in,front);
#ifdef VERTEX_COLORS
    let pos = in.world_position.xyz;
    let dx = dpdx(pos);
    let dy = dpdy(pos);
    let footprint = max(length(dx),length(dy));
    let visibility = 1.0-smoothstep(0.009,0.069,footprint);
    let grit = grains(pos*18.0);
    let n = material.N;
    // Convert the screen gradient of the mineral relief back to a tangent
    // perturbation. Fade it out before the individual grains alias.
    let u = cross(dy,n);
    let v = cross(n,dx);
    let det = dot(dx,u);
    let grad = (dpdx(grit)*u + dpdy(grit)*v) * sign(det) / max(abs(det),0.00000001);
    let seam = dot(pos,vec3(4.18,15.74,-5.22)) + sky_noise(pos.xz*4.39)*1.88 + grit*0.24;
    let blur = max(0.04,fwidth(seam));
    if in.color.a < 0.9 {
        let wet = in.color.a / 0.75;
        let vein = 1.0 - smoothstep(0.019,0.035+blur,abs(fract(seam)-0.5));
        let stone = material.material.base_color.rgb * (1.0 + (grit-0.5)*1.91*visibility);
        let fleck = smoothstep(0.70,0.94,grit);
        let inclusion = (vein * (1.0-smoothstep(0.08,0.43,blur)) + fleck) * visibility;
        let pigment = mix(stone,quartz.rgb,clamp(inclusion,0.0,1.0)*quartz.a*(1.0-0.45*wet));
        material.material.base_color = vec4(pigment,1.0);
        material.material.perceptual_roughness = mix(0.84,0.35,wet) + (grit-0.5)*0.14*visibility;
        material.N = normalize(n - 0.009 * visibility * grad);
    }
#endif
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(material,apply_pbr_lighting(material));
    return out;
}
