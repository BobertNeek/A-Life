#import bevy_render::view::View

@group(0) @binding(0) var hdr: texture_2d<f32>;
#ifdef ISLAND_MSAA
@group(0) @binding(1) var surface: texture_depth_multisampled_2d;
#else
@group(0) @binding(1) var surface: texture_depth_2d;
#endif
@group(0) @binding(2) var<uniform> view: View;
@group(0) @binding(3) var<uniform> tuning: vec4<f32>;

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
    let nearby = 1.0 - smoothstep(0.026,0.103,p.metres);
    if nearby <= 0.0 { return 0.0; }
    var shade = 0.0;
    if tuning.y > 0.0 {
        let pixels = clamp(0.057/p.metres,1.6,5.0);
        shade += 0.47*ring(p,pixels,0.15,false)*tuning.y;
    }
    if tuning.x > 0.0 {
        let pixels = clamp(0.22/p.metres,3.0,16.0);
        shade += 0.48*ring(p,pixels,0.47,true)*tuning.x;
    }
    return min(0.50,shade*nearby);
}

@fragment
fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(pos.xy);
    let scene = textureLoad(hdr,pixel,0);
    let z = textureLoad(surface,pixel,0);
    let viewport = view.main_pass_viewport;
    if any(pos.xy < viewport.xy) || any(pos.xy >= viewport.xy + viewport.zw) {
        return scene;
    }
    var occlusion = 0.0;
    if z > 0.0000001 {
        let height = eye_height(z);
        let span = select(abs(height),1.0,view.clip_from_view[3].w == 1.0);
        let scale = 2.0 * span / max(1.0,viewport.w * abs(view.clip_from_view[1].y));
        occlusion = obscurance(Patch(pixel,height,max(scale,0.00001)));
    }

    // Shape scene-linear light before bloom and the player's tone mapper.
    // Keep the night floor readable and preserve the existing white point
    // on fire, sunlight and other bright sources.
    let color = max(scene.rgb,vec3(0.0));
    let y = dot(color,vec3(0.2126,0.7152,0.0722));
    let sun = tuning.z;
    let rain = tuning.w;
    let daylight = smoothstep(0.029,0.32,y);
    let shoulder = 1.0 - smoothstep(0.68,2.3,y);
    let gain = mix(0.755,1.36,daylight) * sun + (1.0-sun) * (1.0+0.12*rain);
    let balance = mix(vec3(0.97,1.0,1.028),vec3(1.055,1.018,0.956),daylight);
    let saturation = 1.0 + (0.058*sun+0.043*rain)*shoulder;
    let graded = max(vec3(0.0),mix(vec3(y),color,saturation)) * mix(vec3(1.0),gain * balance,shoulder);
    let shade = occlusion * (0.67 + 0.33*smoothstep(0.018,0.12,y))
        * (1.0-smoothstep(0.54,1.93,y));

    // Cool skylight in open shade gives way to warm reflected light around
    // the hearth and lanterns. Follow the existing light on the receiver.
    // The shift has zero Rec.709 luminance and fades on saturated surfaces.
    let amber = smoothstep(0.04,0.56,(color.r - max(color.g,color.b))/(y + 0.018));
    let warmth = mix(-0.65 - 0.35*sun,1.0,amber);
    let neutral = min(graded.r,min(graded.g,graded.b));
    let tint = vec3(0.20,-0.0342142,-0.25) * neutral * warmth;
    return vec4(graded*(1.0-shade) + tint*shade,scene.a);
}
