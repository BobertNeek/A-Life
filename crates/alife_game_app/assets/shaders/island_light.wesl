import bevy_render::view::View;

@group(0) @binding(0) var hdr: texture_2d<f32>;
@if(ISLAND_MSAA) {
@group(0) @binding(1) var surface: texture_depth_multisampled_2d;
} @else {
@group(0) @binding(1) var surface: texture_depth_2d;
}
@group(0) @binding(2) var<uniform> view: View;
struct IslandLight {
    tuning: vec4<f32>,
    water_uv: vec4<f32>,
    shafts: vec4<f32>,
    mist: vec4<f32>,
}
@group(0) @binding(3) var<uniform> light: IslandLight;
@group(0) @binding(4) var water_mask: texture_2d<f32>;
@group(0) @binding(5) var water_sampler: sampler;

fn world_at(pixel: vec2<f32>, z: f32) -> vec3<f32> {
    let viewport = view.main_pass_viewport;
    let uv = (pixel - viewport.xy) / viewport.zw;
    let ndc = uv * vec2(2.0,-2.0) + vec2(-1.0,1.0);
    let hit = view.world_from_clip * vec4(ndc,z,1.0);
    return hit.xyz / hit.w;
}

// Transparent inland water leaves the bed in opaque depth. Do not project
// its creases onto the foam. Retain real contact at the waterline.
fn submerged(at: vec3<f32>) -> f32 {
    let uv = (at.xz - light.water_uv.xy) * light.water_uv.zw;
    if at.y <= 0.0 || any(uv <= vec2(0.0)) || any(uv >= vec2(1.0)) {
        return 0.0;
    }
    let wet = textureSampleLevel(water_mask,water_sampler,uv,0.0);
    let level = dot(wet.rg,vec2(255.0,255.0/256.0)) / max(wet.b,0.0001);
    return 0.96 * smoothstep(0.75,1.0,wet.b) * smoothstep(0.06,0.28,level-at.y);
}

// Reconstruct view-space height towards the camera from reverse Z. This
// works for perspective and orthographic views, even with a negative near.
fn eye_height(z: f32) -> f32 {
    let m = view.view_from_clip;
    return (m[2].z*z + m[3].z) / max(m[2].w*z + m[3].w,0.0000001);
}

struct Patch {
    at: vec2<i32>,
    height: f32,
    metres: f32,
}

fn elevation(p: Patch, offset: vec2<i32>, radius_sq: f32, reach_sq: f32) -> f32 {
    let z = textureLoad(surface,p.at + offset,0);
    let rise = eye_height(z) - p.height;
    // Include the lateral footprint. At survey distances even two pixels
    // can span more than the entire contact radius.
    let distance_sq = radius_sq + rise*rise;
    let angle = rise * inverseSqrt(distance_sq);
    let falloff = 1.0 - smoothstep(0.25*reach_sq,reach_sq,distance_sq);
    return angle * falloff * step(0.0000001,z);
}

fn pair(p: Patch, offset: vec2<i32>, reach: f32) -> f32 {
    let delta = vec2<f32>(offset)*p.metres;
    let radius_sq = dot(delta,delta);
    let a = elevation(p,offset,radius_sq,reach*reach);
    let b = elevation(p,-offset,radius_sq,reach*reach);
    // Opposing slopes cancel on a plane. Only a concave crease remains.
    return clamp(a+b-0.062,0.0,1.0);
}

// Two staggered crosses keep the cost to eight depth reads. Use a fixed
// orientation so the pattern doesn't shimmer or trail a moving hand.
fn ring(p: Patch, pixels: f32, reach: f32, wide: bool) -> f32 {
    let d = i32(round(pixels * select(1.0,0.707107,wide)));
    let offset = vec2(d,select(0,d,wide));
    return 0.5*(pair(p,offset,reach) + pair(p,vec2(-offset.y,d),reach));
}

fn obscurance(p: Patch) -> f32 {
    let tuning = light.tuning;
    if tuning.x <= 0.0 && tuning.y <= 0.0 { return 0.0; }
    let nearby = 1.0 - smoothstep(0.026,0.103,p.metres);
    if nearby <= 0.0 { return 0.0; }
    var shade = 0.0;
    // The nearest pair rounds to at least two pixels. Outside the 15 cm
    // contact radius both falloffs are already zero, even on a level plane.
    if tuning.y > 0.0 && 2.0 * p.metres < 0.15 {
        let pixels = clamp(0.057/p.metres,1.6,5.0);
        shade += 0.35*ring(p,pixels,0.15,false)*tuning.y;
    }
    if tuning.x > 0.0 {
        let pixels = clamp(0.22/p.metres,3.0,16.0);
        shade += 0.46*ring(p,pixels,0.47,true)*tuning.x;
        if tuning.x > 0.7 && p.metres < 0.036 {
            shade += 0.18*ring(p,clamp(0.46/p.metres,5.0,24.0),0.91,false)*tuning.x;
        }
    }
    return min(0.38,shade*nearby);
}

// Thin cutout leaves and grass can alternate between sunlight and shadow
// even at 4x MSAA. Smooth isolated extremes along each axis while keeping a
// step between two flat surfaces intact. Work before tone mapping and UI.
fn resolve_axis(a: vec3<f32>, center: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let luma = vec3(0.2126,0.7152,0.0722);
    let da = dot(a - center,luma);
    let db = dot(b - center,luma);
    let amplitude = abs(da) + abs(db);
    let extremum = max(0.0,amplitude - abs(da-db)) / (amplitude + 0.008);
    // Limit how far a hot emissive neighbour can pull the average.
    let limit = 0.035 + 0.60 * dot(center,luma);
    let delta = 0.5 * (a+b) - center;
    return delta * ((0.09 + 0.32*extremum) * min(1.0,limit/(0.5*amplitude+0.0001)));
}

// Integrate sky visibility toward the sun using the opaque depth buffer.
// Occluders break up the shaft. No history buffer or full-resolution blur.
fn light_shafts(pixel: vec2<f32>, depth: f32) -> f32 {
    if light.shafts.w < 0.01 || view.clip_from_view[3].w == 1.0 || depth <= 0.0 { return 0.0; }
    let sun = view.clip_from_world * vec4(light.shafts.xyz,0.0);
    if sun.w < 0.32 { return 0.0; }
    let viewport = view.main_pass_viewport;
    let towards = (sun.xy/sun.w*vec2(0.5,-0.5)+0.5)*viewport.zw+viewport.xy-pixel;
    let gate = 1.0-smoothstep(0.18,0.86,length(towards)/viewport.w);
    if gate < 0.01 { return 0.0; }
    let step_uv = towards*0.048;
    var visible = 0.0;
    for (var i=1; i<=8; i+=1) {
        let at = pixel + step_uv*f32(i);
        if any(at<viewport.xy) || any(at>=viewport.xy+viewport.zw) {break;}
        let z = textureLoad(surface,vec2<i32>(at),0);
        visible += select(0.0,1.0-0.07*f32(i),z<=0.0000001);
    }
    let dist = abs(eye_height(depth));
    return visible * gate * smoothstep(1.2,16.0,dist) * light.shafts.w * 0.012;
}

@fragment
fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let tuning = light.tuning;
    let pixel = vec2<i32>(pos.xy);
    let scene = textureLoad(hdr,pixel,0);
    let z = textureLoad(surface,pixel,0);
    let viewport = view.main_pass_viewport;
    if any(pos.xy < viewport.xy) || any(pos.xy >= viewport.xy + viewport.zw) {
        return scene;
    }
    var occlusion = 0.0;
    var sun_on_land = 0.0;
    var recession = 0.0;
    if z > 0.0000001 {
        let height = eye_height(z);
        let ortho = view.clip_from_view[3].w == 1.0;
        let span = select(abs(height),1.0,ortho);
        let scale = 2.0 * span / max(1.0,viewport.w * abs(view.clip_from_view[1].y));
        occlusion = obscurance(Patch(pixel,height,max(scale,0.00001)));
        if occlusion > 0.0 && light.water_uv.z > 0.0 {
            occlusion *= 1.0 - submerged(world_at(pos.xy,z));
        }
        sun_on_land = tuning.z * (1.0 - tuning.w);
        // Orthographic camera setback is independent of the map scale.
        recession = select(smoothstep(24.0,175.0,-height),0.0,ortho);
        // The opaque ocean writes depth even where island_water has blended
        // completely into the sky. Match its reciprocal-radius fade so the
        // far edge of the sea cannot reappear in the land colour grade.
        if !ortho && height < -175.0 && sun_on_land > 0.0 {
            // Both island grids are centred on XZ zero. Only the sea plane
            // extends past 1400 m. Allow a pixel for MSAA sample zero.
            let at = world_at(pos.xy,z);
            let radius_sq = dot(at.xz,at.xz);
            let start = clamp(view.world_position.y * 5.0,1400.0,3000.0);
            if radius_sq > start * start && abs(at.y) <= scale {
                let sea = smoothstep(1.0 / 4200.0,1.0 / start,inverseSqrt(radius_sq));
                // Avoid a depth cut if the camera itself flies far offshore.
                sun_on_land *= mix(1.0,sea,smoothstep(175.0,350.0,-height));
            }
        }
    }

    // Shape scene-linear light before bloom and the player's tone mapper.
    // Keep the night floor readable and preserve the existing white point
    // on fire, sunlight and other bright sources.
    var color = max(scene.rgb,vec3(0.0));
    if z > 0.0000001 && all(pos.xy >= viewport.xy + 1.0)
        && all(pos.xy < viewport.xy + viewport.zw - 1.0) {
        let x = vec2<i32>(1,0);
        let y_axis = vec2<i32>(0,1);
        let dx = resolve_axis(textureLoad(hdr,pixel-x,0).rgb,color,textureLoad(hdr,pixel+x,0).rgb);
        let dy = resolve_axis(textureLoad(hdr,pixel-y_axis,0).rgb,color,textureLoad(hdr,pixel+y_axis,0).rgb);
        color = max(vec3(0.0),color + dx + dy);
    }
    let y = dot(color,vec3(0.2126,0.7152,0.0722));
    let sun = tuning.z;
    let rain = tuning.w;
    let daylight = smoothstep(0.029,0.32,y);
    let shoulder = 1.0 - smoothstep(0.68,2.3,y);
    // Recover reflected daylight under trees and eaves before contact shading.
    // Ease the warm key on distant ridges without applying distance fog twice.
    let shade_fill = (1.0-daylight)*(1.0-daylight) * mix(0.19,0.12,recession);
    let gain = mix(0.76,1.09,daylight) * sun + (1.0-sun) * (1.0+0.12*rain)
        + sun_on_land * (shade_fill - 0.10*recession*daylight);
    let balance = mix(vec3(0.97,1.0,1.028),vec3(1.035,1.0,0.979),daylight)
        * mix(vec3(1.0),vec3(0.946,0.994,1.085),sun_on_land*recession);
    let saturation = 1.0 - 0.19*recession + (0.082*sun+0.043*rain+0.056*sun_on_land*(1.0-recession))*shoulder;
    let graded = max(vec3(0.0),mix(vec3(y),color,saturation)) * mix(vec3(1.0),gain * balance,shoulder);
    let shade = min(0.83,occlusion * (1.0+0.24*sun_on_land)) * (0.67 + 0.33*smoothstep(0.018,0.12,y))
        * (1.0-smoothstep(0.54,1.93,y));

    // Cool skylight in open shade gives way to warm reflected light around
    // the hearth and lanterns. Follow the existing light on the receiver.
    // The shift has zero Rec.709 luminance and fades on saturated surfaces.
    let amber = smoothstep(0.04,0.56,(color.r - max(color.g,color.b))/(y + 0.018));
    let warmth = mix(-0.65 - 0.35*sun,1.0,amber);
    let neutral = min(graded.r,min(graded.g,graded.b));
    let tint = vec3(0.20,-0.0342142,-0.25) * neutral * warmth;
    let rays = vec3(1.0,0.79,0.48)*light_shafts(pos.xy,z);
    // Cool skylight in sheltered areas. Keep the warm local lights and the
    // darkest contact line intact, with a soft bounce above it.
    let sheltered = (1.0-amber)*(1.0-daylight)*sun_on_land*(1.0-recession);
    let bounce = sheltered*(1.0-shade)*min(0.09,y);
    var result = graded*(1.0-shade) + tint*shade + rays + vec3(0.046,0.079,0.19)*bounce;
    if light.mist.x > 0.0 && z > 0.0000001 && view.clip_from_view[3].w != 1.0 {
        let q = world_at(pos.xy,z);
        let dist = distance(q,view.world_position);
        let layer = (1.0-smoothstep(6.0,19.0,q.y))*smoothstep(4.0,26.0,dist)*(1.0-smoothstep(85.0,180.0,dist));
        let wind = light.mist.z;
        let drift = sin(q.x*0.18+wind+sin(q.z*0.12))*cos(q.z*0.21+wind*0.49);
        let haze = (0.07+0.21*light.mist.y)*light.mist.x*layer*smoothstep(-0.57,0.87,drift);
        result = mix(result,mix(vec3(0.062,0.083,0.14),vec3(0.61,0.72,0.76),light.mist.w),haze);
    }
    return vec4(result,scene.a);
}
