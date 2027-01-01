import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    mesh_functions,
    pbr_bindings,
    mesh_view_bindings::{globals, view},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    view_transformations::position_world_to_clip,
};
import package::shaders::island_sky_light::sky_noise;

struct WindUniform {
    bounds: vec4<f32>,
    focus: vec4<f32>,
    settings: vec4<f32>,
    sunlight: vec4<f32>,
    garden: vec4<f32>,
    edits: vec4<f32>,
    trail: vec4<f32>,
    season: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> wind: WindUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var height_field: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var height_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var pigment: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var pigment_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var garden_cover: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var garden_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var tracks: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var edit_mask: texture_2d<f32>;

// Both representations use the planted root, even for an overhanging crown.
// Finish before the 158 m scene cut so the two culling clocks can differ.
fn canopy_blend(base: vec2<f32>) -> f32 {
    let range = distance(base, wind.focus.xz);
    return smoothstep(wind.focus.w - 28.0, wind.focus.w - 8.0, range);
}

fn pavilion_verge(p: vec2<f32>) -> f32 {
    let yard = abs(p - vec2(95.0,185.0)) - vec2(3.8,3.1);
    return max(yard.x,yard.y);
}

@vertex
fn vertex(raw: Vertex) -> VertexOutput {
    let in = bevy_pbr::render::forward_io::decompress_vertex(raw, raw.instance_index);
    var out: VertexOutput;
    let model = mesh_functions::get_world_from_local(in.instance_index);
    var position = mesh_functions::mesh_position_local_to_world(model, vec4(in.position, 1.0));
    let distant = wind.settings.x < -0.5;
    var fill = 0.0;
    if !distant && wind.focus.w > 0.0 {
        fill = canopy_blend(model[3].xz);
@if(VERTEX_COLORS && VERTEX_UVS_A) {
        // All the vertices of this paired crown use the same planted root.
        // Once fully handed off, every fragment would fail the dither test.
        if fill >= 1.0 {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
}
    }
@if(VERTEX_UVS_B) {
    if distant {
        fill = canopy_blend(in.uv_b);
        if fill <= 0.0 {
            out.position = vec4(0.0, 0.0, -1.0, 1.0);
            return out;
        }
    }
}
    let instanced_grass = wind.settings.x > 1.5;
    let grass = wind.settings.x > 0.5;
    var anchor = clamp(abs(in.position.y) * 0.19 + 0.15, 0.10, 1.0);
    var height = 1.0;
    var soil = vec3(1.0);
    var openness = 1.0;
    var root = position.xz;
    var tier = 0.0;
    var organ = 0.0;
    var shade = 0.0;
    var blade_flare = 0.0;
    if instanced_grass {
@if(VERTEX_UVS_B) {
        // The entire plant samples one position, even when the petals extend
        // over a bank or the edge of a bed. UV1 is local to the rotated patch.
        root = mesh_functions::mesh_position_local_to_world(model,
            vec4(in.uv_b.x, 0.0, in.uv_b.y, 1.0)).xz;
@if(VERTEX_UVS_A) {
        tier = floor((in.uv.x + 2.0) * 0.25);
        organ = in.uv.y;
}
}
        let reach = max(0.01, wind.settings.w - 5.0);
        let range = distance(root, wind.focus.xz);
        let detail_end = min(reach, select(select(reach, 13.0, tier > 0.5), 7.0, tier > 1.5));
        let fade = 1.0 - smoothstep(0.61 * detail_end, detail_end, range);
        // Skip all texture reads when even the tallest tuft would be culled.
        let vigor = vec2(1.09, 0.33);
        if fade * (vigor.x + vigor.y) < 0.09 {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
        let uv = (root - wind.bounds.xy) / wind.bounds.zw;
        let bed = textureSampleLevel(height_field, height_sampler, uv, 0.0);
        let bed_y = dot(bed.rg * 255.0, vec2(256.0, 1.0)) / 128.0 - 128.0;
        // A seven-metre patch can straddle the view. Reject whole plants
        // before the pigment, garden and wind calculations. All vertices
        // share a root, including the stem and pollen. Allow for full sway.
        let centre = vec4(root.x,bed_y + 0.32,root.y,1.0);
        let planes = vec4(dot(centre,view.frustum[0]),dot(centre,view.frustum[1]),
                          dot(centre,view.frustum[2]),dot(centre,view.frustum[3]));
        // The shelter floor reaches just past the four post bases. Cull by
        // root so a flower cannot leave petals behind on the flagstones.
        let verge = pavilion_verge(root);
        if bed.b <= 0.65 || bed.a <= 0.06 || any(planes < vec4(-1.10)) || verge <= 0.0 {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
        soil = textureSampleLevel(pigment, pigment_sampler, uv, 0.0).rgb;
        let growth = smoothstep(-0.009, 0.048, soil.g - soil.r * 0.86);
        // Retain the wider clearing around the back of the firebox.
        let hearth = root - vec2(95.0,182.87);
        openness = bed.a * smoothstep(0.0,0.58,verge) * smoothstep(1.32,2.15,dot(hearth,hearth));
        if wind.garden.z > 0.0 {
            let cover_uv = (root - wind.garden.xy) * wind.garden.z;
            let cover = textureSampleLevel(garden_cover, garden_sampler, cover_uv, 0.0).r;
            openness = min(openness, 1.0 - smoothstep(0.04,0.58,cover));
        }
        if wind.edits.z > 0.0 {
            // Sample the shared root, never individual blades or flower parts.
            // Taper the verge before the opaque part of the mottled paving.
            let edit_uv = (root - wind.edits.xy) * wind.edits.z;
            let edit = textureSampleLevel(edit_mask, garden_sampler, edit_uv, 0.0).rg;
            openness *= (1.0 - smoothstep(0.12,0.39,edit.r)) * (1.0 - smoothstep(0.0,0.04,edit.g));
        }
        let tuft = sin(dot(root, vec2(1.68, 0.74))) * sin(dot(root, vec2(-0.54, 2.34)));
        let density = smoothstep(0.65, 0.98, bed.b) * growth * smoothstep(0.06, 0.64, openness);
        let contact_uv = (root - wind.trail.xy)*wind.trail.z;
        var pressure = vec4(0.0);
        if wind.trail.z > 0.0 && all(abs(contact_uv-0.5)<vec2(0.5)) {
            let track = textureSampleLevel(tracks,garden_sampler,contact_uv,0.0);
            pressure = vec4((track.rg*255.0-128.0)/127.0,track.ba);
        }
        height = density * fade * (vigor.x + vigor.y * tuft)
            * (1.0-0.84*pressure.z)*(1.0-0.6*pressure.w);
        if height < 0.09 {
            out.position = vec4(0.0,0.0,-1.0,1.0);
            return out;
        }
        shade = 0.5 + 0.5 * sin(dot(root, vec2(7.1,3.2)) + 3.0*tuft);
        // Shrink out of sight as a unit. A collapsed plant has no horizontal
        // footprint to shimmer while the patch leaves the pool.
        var span = smoothstep(0.09,0.50,height);
        var lift = in.position.y;
        if tier < 0.5 {
            // Compensate only when a pixel spans a substantial part of a
            // blade. Measure at the root so flowers stay joined during zoom.
            let eye = view.world_position - vec3(root.x, bed_y, root.y);
            let depth = select(dot(eye, view.world_from_view[2].xyz), 1.0, view.clip_from_view[3].w == 1.0);
            let pixel = 2.0 * depth / (view.main_pass_viewport.w * abs(view.clip_from_view[1].y));
            let coarse = smoothstep(0.008, 0.036, pixel);
            if organ >= 0.0 {
                blade_flare = 0.018 * coarse * span * (1.0 - organ*organ);
            } else {
                // Tier zero contains only blades and complete flower clusters.
                // Widen stem, petals and pollen about the same planted base.
                span *= 1.02 + 0.12*shade + 0.36*coarse;
@if(VERTEX_UVS_A) {
                if organ > -4.5 {
                    let tip = organ + 4.0;
                    lift += tip*tip*(0.014*shade - 0.006) + 0.003*in.uv.x*in.uv.x;
                }
}
            }
        }
        let horizontal = mix(root, position.xz, span) + pressure.xy*clamp(lift,0.0,0.36)*0.82;
        position = vec4(horizontal.x, bed_y - 0.026 + lift*height, horizontal.y, 1.0);
@if(VERTEX_COLORS) {
        anchor = in.color.a * height * mix(0.63,0.88,shade);
}
    } else if grass {
        anchor = 0.13 + 0.08 * sin(dot(position.xz, vec2(1.3, 0.6)));
    }
    let time = globals.time;
    let gust_front = 0.64+0.36*sin(time*0.83-dot(root,vec2(0.41,0.19)));
    let gust = sin(time * 1.17 - dot(root, vec2(0.105, 0.079))) * gust_front;
    let flutter = sin(time * 2.43 + dot(root, vec2(0.81, 0.42)));
    if grass {
        let sway = (gust * 0.75 + flutter * 0.25) * anchor * wind.settings.y * 0.32;
        let bow = anchor * wind.settings.y * (0.12*wind.season.w + 0.06*gust*gust);
        position += vec4(sway, -bow, sway * 0.54, 0.0);
    } else if wind.settings.z > 0.0 {
@if(VERTEX_COLORS) {
        if distant {
            // Bark has zero weight. Keep the silhouette stable at subpixel sizes.
            anchor = in.color.a * 0.42;
        }
}
        // A slow travelling front, a delayed crosswind and a small vertical
        // lift. Use spatial phases so neighbouring branches move together.
        let curl = sin(time * 1.68 + dot(root, vec2(-0.29, 0.37)) - position.y * 0.58);
        let front = gust * (0.77 + 0.18 * curl) + 0.17 * flutter;
        let bend = vec3(front, 0.16 * flutter + 0.09 * curl, 0.49 * front + 0.21 * curl);
        position += vec4(bend * (anchor * wind.settings.y * 0.32), 0.0);
    }
@if(VERTEX_NORMALS) {
    let normal = mesh_functions::mesh_normal_local_to_world(in.normal, in.instance_index);
    if instanced_grass {
        // The opposing edge normals open the blade without extra triangles.
        position += vec4(normal.x, 0.0, normal.z, 0.0) * blade_flare;
    }
    out.world_normal = normalize(select(normal, mix(normal, vec3(0.0, 1.0, 0.0), select(0.78,0.22,instanced_grass)), grass));
}
    out.world_position = position;
    out.position = position_world_to_clip(position.xyz);
@if(VERTEX_UVS_A) {
    out.uv = vec2(in.uv.x - 4.0*tier, in.uv.y);
}
@if(VERTEX_UVS_B) {
    out.uv_b = select(in.uv_b, vec2(fill, 0.0), distant);
@if(VERTEX_NORMALS) {
    if instanced_grass && organ < -5.5 {
        // The centre of the pollen dome has a vertical normal. Its ring
        // tilts at 45 degrees, giving a stable unit disk as the flower sways.
        out.uv_b = in.normal.xz * 1.414214;
    }
}
}
@if(VERTEX_TANGENTS) {
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(model, in.tangent, in.instance_index);
}
@if(VERTEX_COLORS) {
    out.color = vec4(in.color.rgb, select(1.0,in.color.a,distant));
    if !distant && wind.focus.w > 0.0 {
        // Gentle per-tree pigmentation stays fixed through all three glTF
        // levels. The authored leaves use the texture for their alpha mask.
        let hue = fract(dot(model[3].xz, vec2(0.137, 0.283)));
        let tint = mix(vec3(0.77,0.90,0.98), vec3(1.16,1.06,0.86), hue);
        out.color = vec4(in.color.rgb * tint, fill);
    }
    if instanced_grass {
        let top = in.color.rgb;
        var dye: vec3<f32>;
        if organ >= -0.5 {
            let dry = smoothstep(0.03,0.87,sin(dot(root,vec2(0.18,0.24)) + soil.r*8.0)
                * sin(dot(root,vec2(-0.33,0.13)) + soil.g*7.0));
            let tip = top * mix(vec3(0.52,0.88,0.57),vec3(1.47,0.89,0.39),dry);
            let t = sqrt(in.color.a);
            let backlit = smoothstep(0.61,1.0,t)*wind.sunlight.w*(1.0-wind.season.w);
            let tips = tip * (vec3(1.0)+vec3(0.23,0.125,0.019)*backlit);
            dye = mix(soil * vec3(0.24,0.32,0.22), tips, 0.17 + 0.83*t)
                * mix(0.20, 1.14, t) * mix(0.57,1.0,openness) * (0.76+0.36*shade);
        } else {
            // Petals, seed heads and low clover retain their own pigments.
            let low_leaf = organ > -2.5;
            let pigment_factor = select(vec3(0.85,0.68,0.74),vec3(0.29,0.35,0.19),low_leaf);
            dye = top * pigment_factor * mix(0.64,0.97,openness);
            if organ < -2.5 && organ > -4.5 {
                let violet = smoothstep(0.34,0.90,sin(dot(root,vec2(0.56,0.78))));
                let blue = smoothstep(0.31,0.45,top.b-top.r);
                let red = smoothstep(0.23,0.43,top.r-top.g);
                dye *= mix(vec3(1.0), vec3(1.0,0.52,0.52), red);
                dye *= mix(vec3(1.0),mix(vec3(0.53,0.65,1.0),vec3(1.52,0.23,0.96),violet),blue);
                dye *= mix(0.60,1.09,shade);
            }
        }
        out.color = vec4(dye,1.0);
    }
}
@if(VERTEX_OUTPUT_INSTANCE_INDEX) {
    out.instance_index = in.instance_index;
}
@if(VISIBILITY_RANGE_DITHER) {
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(in.instance_index, model[3]);
}
    return out;
}

// Clear only the spray between the lens and the subject. Taper toward
// the eye so adjacent plants can still frame a shot. Use the same screen
// sample for every layer of a dense bush, including the woody stems.
fn brush_clearance(point: vec3<f32>) -> f32 {
    let size = -wind.focus.w;
    let to_chest = wind.focus.xyz - view.world_position;
    let span = length(to_chest);
    let axis = to_chest / max(span, 0.001);
    let ray = point - view.world_position;
    let along = dot(ray, axis);
    let lateral = length(ray - axis * along);
    let radius = size * mix(0.27, 1.0, clamp(along / max(span, 0.001), 0.0, 1.0));
    let aperture = 1.0 - smoothstep(0.78 * radius, 1.16 * radius, lateral);
    let foreground = smoothstep(0.0, 0.13 * size, span - along);
    let close = 1.0 - smoothstep(5.0 * size, 7.0 * size, span);
    // Ease out before the free camera stops considering this creature.
    let forward = -view.world_from_view[2].xyz;
    let depth = dot(to_chest, forward);
    let offset = length(to_chest - depth * forward);
    let limit = 0.42 * size + 0.32 * depth / abs(view.clip_from_view[1].y);
    let centered = 1.0 - smoothstep(0.68 * limit, limit, offset);
    return aperture * foreground * close * centered;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let distant = wind.settings.x < -0.5;
    let leaves = !distant && wind.settings.x < 0.5 && wind.settings.z > 0.0;
    let paired = wind.focus.w > 0.0;
    if wind.focus.w < 0.0 && view.clip_from_view[3].w != 1.0 {
        let threshold = fract(52.982 * fract(dot(floor(in.position.xy), vec2(0.06711056,0.00583715))));
        if threshold < brush_clearance(in.world_position.xyz) {
            discard;
        }
    }
    var painted = in;
@if(VERTEX_COLORS) {
    if paired && !distant {
        painted.color.a = 1.0;
    }
}
    // Authored cover comes in a single mesh without plant roots. Clip it
    // at the paving after wind displacement. Keep leaves and trees intact.
    if wind.settings.x == 1.0 && pavilion_verge(in.world_position.xz) < 0.16 {
        discard;
    }
    var transmission = wind.settings.z;
    var cutoff = 0.40;
@if(VERTEX_UVS_A) {
@if(VERTEX_COLORS) {
    if paired {
        // At the coarsest mip a willow spray averages only 21% coverage.
        // Keep the central foliage and taper its perimeter as the leaf mask
        // becomes subpixel, instead of resolving a whole rectangular card.
        let footprint = max(length(dpdx(in.uv)), length(dpdy(in.uv)));
        let local = in.uv * 2.0 - 1.0;
        let edge = smoothstep(0.61,1.21,dot(local,local));
        let fine = smoothstep(0.09,0.56,footprint);
        cutoff = mix(0.40, 0.15 + 0.39*edge, fine);
        // The same screen sample belongs to exactly one crown. No time
        // component, so a stationary camera never crawls through the blend.
        let dither = fract(52.982 * fract(dot(floor(in.position.xy), vec2(0.06711056,0.00583715))));
        if !distant {
            // A camera flying through a crown can see a single leaf card
            // across the entire frame. Clear only the near part of the
            // card, preserving the canopy in overhead views and shadows.
            let eye = view.world_position - in.world_position.xyz;
            let depth = dot(eye, view.world_from_view[2].xyz);
            let intrusion = select(1.0 - smoothstep(2.5, 4.0, depth), 0.0,
                                   view.clip_from_view[3].w == 1.0);
            if dither < max(in.color.a, intrusion) {
                discard;
            }
        } else {
@if(VERTEX_UVS_B) {
            if dither >= in.uv_b.x {
                discard;
            }
}
        }
    }
}
    // Reject holes in the painted branch before fetching its normal, AO
    // and roughness. Use the same UV transform and mip bias as StandardMaterial.
@if(MAY_DISCARD) {
@if(!BINDLESS) {
    if leaves {
        let mat = pbr_bindings::material;
        let uv = (mat.uv_transform * vec3(in.uv, 1.0)).xy;
        let coverage = textureSampleBias(pbr_bindings::base_color_texture,
            pbr_bindings::base_color_sampler,uv,view.mip_bias).a;
        if coverage * mat.base_color.a < select(mat.alpha_cutoff, cutoff, paired) {
            discard;
        }
    }
}
}
}
    var surface = pbr_input_from_standard_material(painted, is_front || wind.settings.x > 0.5 || distant);
@if(VERTEX_UVS_A) {
@if(VERTEX_COLORS) {
    if paired {
        if !distant {
            surface.material.alpha_cutoff = cutoff;
        } else {
@if(VERTEX_UVS_B) {
            let crown = in.color.a > 0.5;
            if crown && surface.material.base_color.a < cutoff {
                discard;
            }
            let dye = select(in.color.rgb, surface.material.base_color.rgb, crown);
            surface.material.base_color = vec4(dye, 1.0);
            transmission = select(0.0, wind.settings.z, crown);
}
        }
    }
}
}
    // Bevy forces opaque materials to alpha one here. Resolve the distant
    // branch mask first so that its transparent margins remain open.
    surface.material.base_color = alpha_discard(surface.material.flags, surface.material.alpha_cutoff, surface.material.base_color);
@if(VERTEX_UVS_A) {
    if wind.settings.x > 1.5 {
        let width = fwidth(in.uv.x);
@if(VERTEX_UVS_B) {
        let disk_width = length(fwidth(in.uv_b));
}
        let organ = in.uv.y;
        if organ >= 0.0 {
            surface.material.perceptual_roughness = mix(0.82, 0.58, organ);
        } else if organ >= -2.1 {
            surface.material.perceptual_roughness = 0.59;
        } else if organ >= -4.1 {
            surface.material.perceptual_roughness = 0.71;
        }
        // Filter the midrib and translucent margins as the blade turns edge-on.
        let visible = 1.0 - smoothstep(0.39, 1.06, width);
        if visible > 0.0 {
            let axis = abs(in.uv.x);
            let spine = 1.0 - smoothstep(0.04, 0.14 + width, axis);
            let rim = smoothstep(0.65, 1.0, axis);
            var finish = vec3(1.0);
            if organ >= 0.0 {
                let striae = cos(23.0 * axis + 2.1 * organ) * (1.0 - smoothstep(0.03, 0.21, width));
                // A raised midrib separates the lit and shaded halves of the fold.
                finish = vec3(0.88 + 0.25 * spine + 0.18 * rim + 0.08 * striae + 0.11 * in.uv.x);
            } else if organ >= -2.1 {
                let lengthwise = organ + 2.0;
                // Pale chevron across the fold of each clover leaflet.
                let mottling = sky_noise(in.uv * vec2(6.5, 14.0));
                let band = abs(lengthwise - 0.67 + 0.26 * axis + 0.045 * (mottling - 0.5));
                let arch = 1.0 - smoothstep(0.024, 0.072 + width * 0.28, band);
                let vein = abs(fract((lengthwise + 0.36 * axis) * 5.0) - 0.5);
                let ribs = 1.0 - smoothstep(0.025, 0.10 + width, vein);
                finish = vec3(0.32 + 0.42 * lengthwise + 0.34 * spine + 0.24 * rim + 0.21 * ribs + 0.37 * mottling)
                    + vec3(1.38, 0.86, 1.02) * arch;
            } else if organ >= -4.1 {
                let y = organ + 4.0;
                let fleck = sky_noise(in.uv * vec2(9.2, 4.5));
                let veins = sin((14.0 + 7.0 * y) * axis + 0.95 * fleck - 2.7 * y) * (1.0 - smoothstep(0.04, 0.24, width));
                let throat = smoothstep(0.17, 0.68, y + 0.078 * fleck);
                let guide = (1.0 - throat) * (0.35 + 0.65 * spine);
                finish = vec3(0.42 + 0.19 * fleck + 0.21 * rim + 0.26 * spine + 0.14 * veins + 0.23 * y)
                    * mix(vec3(0.71, 0.34, 0.25), vec3(1.0), throat) + vec3(0.68, 0.40, 0.07) * guide;
            }
@if(VERTEX_UVS_B) {
            if organ < -5.5 {
                let seed = sky_noise(in.uv_b * 7.7);
                let ring = 1.0 - smoothstep(0.08, 0.27, abs(length(in.uv_b) - 0.68));
                let pollen = vec3(0.24, 0.065, 0.035) + vec3(0.88, 0.49, 0.23) * seed
                    + vec3(0.76, 0.72, 0.46) * ring;
                finish = mix(vec3(0.91, 0.63, 0.48), pollen, 1.0 - smoothstep(0.12, 0.55, disk_width));
            }
}
            surface.material.base_color = vec4(surface.material.base_color.rgb *
                mix(vec3(1.0), finish, visible), 1.0);
        }
    }
}
    let light = wind.sunlight.xyz;
    let through = max(0.0, -dot(surface.N, light));
    let ray = normalize(view.world_position - in.world_position.xyz);
    let behind = pow(max(0.0, dot(-ray, light)), 3.0);
    var scatter = (through * 0.54 + behind * 0.72) * transmission * wind.sunlight.w;
    if leaves {
        let dye = surface.material.base_color.rgb;
        let green = smoothstep(0.0, 0.038, dye.g - dye.r * 0.78);
        // Bent canopy normals supply skylight on the shaded side of cards.
        // Keep the texture normal for sun glints and the backlight response.
        let n = normalize(in.world_normal);
        let exposed = smoothstep(-0.3, 0.94, dot(n, light));
        let summer = mix(vec3(0.51,0.72,0.78), vec3(1.02,1.04,0.65), exposed);
        let warm = wind.season.y * (0.76 + 0.24*sin(dot(in.world_position.xz,vec2(0.26,0.41))));
        let autumn = vec3(dye.g*1.48,dye.g*0.57,dye.b*0.40);
        let pigment_color = mix(dye,autumn,green*warm) * mix(vec3(1.0), summer, green)
            * (vec3(1.0)+wind.season.x*vec3(0.09,0.13,0.02)-wind.season.z*vec3(0.07,0.21,0.04));
        surface.material.base_color = vec4(pigment_color, surface.material.base_color.a);
        let wax = smoothstep(0.010, 0.18, max(dye.r, dye.g));
        surface.material.perceptual_roughness = mix(surface.material.perceptual_roughness, 0.57, 0.42*wax);
        let beads = smoothstep(0.88,1.0,sin(in.world_position.y*83.0+in.world_position.x*59.0)
            *cos(in.world_position.z*72.0))*wind.season.w*green;
        surface.material.perceptual_roughness = mix(surface.material.perceptual_roughness,0.13,beads);
        let grazing = 1.0 - abs(dot(surface.N, ray));
        let veins = mix(0.57, 1.26, wax);
        scatter += wind.sunlight.w * veins * (0.047 + 0.092 * exposed
            + 0.31 * through + 0.39 * behind * grazing * grazing);
    }
    var color = apply_pbr_lighting(surface);
    color += vec4(surface.material.base_color.rgb * vec3(1.0, 0.88, 0.46) * scatter, 0.0);
    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(surface, color);
    return out;
}
