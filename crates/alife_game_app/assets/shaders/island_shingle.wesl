import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    mesh_view_bindings::globals,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

@if(VISIBILITY_RANGE_DITHER)
import bevy_pbr::render::pbr_functions::visibility_range_dither;
import package::shaders::island_sky_light::sky_noise;

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> quartz: vec4<f32>;

// Two oblique cuts through the same mineral field keep the markings
// continuous across the sides, without seams in the low-poly stone.
fn grains(p: vec3<f32>) -> f32 {
    let bedding = sky_noise(p.xy + vec2(-0.32,0.73)*p.z);
    let grit = sky_noise(p.zy * 3.4 + vec2(1.91,-0.14)*p.x);
    return 0.58*bedding + 0.42*grit;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
@if(VISIBILITY_RANGE_DITHER) {
    visibility_range_dither(in.position, in.visibility_range_dither);
}
    var material = pbr_input_from_standard_material(in,front);
@if(VERTEX_COLORS) {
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
    let bedding = sky_noise(pos.xz*4.39);
    let seam = dot(pos,vec3(4.18,15.74,-5.22)) + bedding*1.88 + grit*0.24;
    let blur = max(0.04,fwidth(seam));
    let rise = (in.color.a - 0.4) * 2.0;
    let edge = 0.016 + min(0.09, fwidth(rise));
    if in.color.a < 0.9 {
        // Only sea-level bars catch the incoming wash. The slower drying
        // band above it stays dark while the thin glossy film recedes.
        let ocean = 1.0 - smoothstep(0.05,0.5,pos.y - rise);
        let advance = sin(globals.time*1.96 + dot(pos.xz,vec2(0.57,-0.36)));
        let line = 0.027 + ocean*(0.048 + 0.038*advance);
        let height = rise + (bedding - 0.5)*0.042*visibility;
        let film = 1.0 - smoothstep(line-edge,line+edge,height);
        let damp = 1.0 - smoothstep(0.045,0.29 + 0.16*ocean,height);
        let vein = 1.0 - smoothstep(0.019,0.035+blur,abs(fract(seam)-0.5));
        let stone = material.material.base_color.rgb * (1.0 + (grit-0.5)*1.52*visibility);
        let fleck = smoothstep(0.70,0.94,grit);
        let inclusion = (vein * (1.0-smoothstep(0.08,0.43,blur)) + fleck) * visibility;
        let pigment = mix(stone,quartz.rgb,clamp(inclusion,0.0,1.0)*quartz.a);
        let wet = 0.31*damp + 0.17*film;
        material.material.base_color = vec4(pigment * (1.0-wet),1.0);
        let rough = 0.84 - 0.27*damp + (grit-0.5)*0.14*visibility;
        material.material.perceptual_roughness = mix(rough,0.31,film);
        material.N = normalize(n - mix(0.009,0.003,film) * visibility * grad);
    }
}
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(material,apply_pbr_lighting(material));
    return out;
}
