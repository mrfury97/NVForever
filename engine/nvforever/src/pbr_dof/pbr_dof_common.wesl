// Shared constants, types, depth decoding, thin-lens CoC, HDR knee, physical aperture SDF,
// spherical aberration / onion-ring radial profile, diffraction spikes, gather offsets,
// temporal reprojection, and YCoCg helpers for AAA Modern PBR Depth of Field.

import nvf_assets::first_person_depth::{FIRST_PERSON_DEPTH_SHARE, unsqueeze};

const PBR_PI: f32 = 3.14159265359;
const PBR_TWO_PI: f32 = 6.28318530718;
const PBR_METERS_PER_UNIT: f32 = 1.0 / 70.0;
const PBR_SKY_UNITS: f32 = 500000.0;
const PBR_SKY_CUTOFF: f32 = 400000.0;

struct PbrDofUniforms {
    // Current unjittered clip -> previous unjittered clip (for reversed-Z reprojection).
    reproject: mat4x4<f32>,
    // xy = full (W, H), zw = inv full (1/W, 1/H)
    res: vec4<f32>,
    // xy = half (hW, hH), zw = inv half (1/hW, 1/hH)
    half_res: vec4<f32>,
    // xy = tile (tW, tH), zw = inv tile (1/tW, 1/tH)
    tile_res: vec4<f32>,
    // x = focalLength (m), y = effective f-stop N, z = effective sensorWidth (m), w = maxCoC (full-res px)
    lens: vec4<f32>,
    // x = smoothAlpha, y = minFocus (m), z = maxFocus (m), w = manualFocus (m, <=0 auto)
    focus: vec4<f32>,
    // x = nearZ (game units), y = unused (0), z = nearBlurScale, w = farBlurScale
    depth_cfg: vec4<f32>,
    // xy = frame jitter in UV, z = reserved, w = temporalWeight (0..0.95)
    jitter: vec4<f32>,
    // x = hipWeaponBlur, y = adsBlend, z = adsWeaponBlur, w = adsClearRadius
    weapon: vec4<f32>,
    // x = pipboyBlend, y = pipboyBlur, z = pipboyFocus (m), w = flags bitmask
    pipboy: vec4<f32>,
    // x = blades (0 or 5..9), y = bladeCurvature (0..1), z = apertureRotation (rad), w = anamorphicSqueeze (1..2)
    aperture: vec4<f32>,
    // x = catEye (0..1), y = pupilClipping (0..1), z = opticalVignetting (0..1), w = lensBreathing (0..1)
    optics: vec4<f32>,
    // x = sphericalAberration (-1..1), y = chromaticAberration (0..1), z = onionRing (0..1), w = bokehDistortion (-0.5..0.5)
    aberrations: vec4<f32>,
    // x = highlightBoost (0..2), y = scatterThreshold (0.4..4.0), z = scatterIntensity (0..3), w = diffraction (0..1)
    hdr: vec4<f32>,
    // x = preset (0=Perf, 1=High, 2=Cinematic), y = maxSprites, z = focusDeadband (diopters), w = frameIndex (0..63)
    quality: vec4<f32>,
    // x = distantStart (units), y = distantEnd (units), z = distantStrength, w = aspectRatio (W/H)
    distant: vec4<f32>,
    // x = debugView (0..12), y = dynamicScale (0.5..1.0), z = passMode (tile), w = unused
    mode: vec4<f32>,
}

struct PbrFocusData {
    focus_meters: f32,
    focus_diopter: f32,
    prev_focus_meters: f32,
    focus_velocity: f32,
    target_meters: f32,
    effective_focal: f32,
    magnification: f32,
    pad0: f32,
}

// 48 bytes exact (3 x vec4<f32>) for tight storage array alignment.
struct PbrBokehSprite {
    // xy = posHalf, z = cocFull, w = depthM
    pos_coc_depth: vec4<f32>,
    // xyz = energy, w = highlight
    energy_hi: vec4<f32>,
    // xy = screenUV, zw = pad
    screen_pad: vec4<f32>,
}

struct PbrIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

fn pbr_flags(u: PbrDofUniforms) -> u32 {
    return u32(u.pipboy.w + 0.5);
}

fn pbr_flag_first_person(u: PbrDofUniforms) -> bool {
    return (pbr_flags(u) & 1u) != 0u;
}

fn pbr_flag_distant_blur(u: PbrDofUniforms) -> bool {
    return (pbr_flags(u) & 2u) != 0u;
}

fn pbr_flag_reset_focus(u: PbrDofUniforms) -> bool {
    return (pbr_flags(u) & 4u) != 0u;
}

fn pbr_flag_reset_temporal(u: PbrDofUniforms) -> bool {
    return (pbr_flags(u) & 8u) != 0u;
}

fn pbr_flag_scatter_enabled(u: PbrDofUniforms) -> bool {
    return (pbr_flags(u) & 16u) != 0u;
}

fn pbr_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn pbr_uv_to_depth_px(u: PbrDofUniforms, uv: vec2<f32>, depth_dims: vec2<u32>) -> vec2<i32> {
    let duv = clamp(uv - u.jitter.xy, vec2<f32>(0.0), vec2<f32>(0.999999));
    let dims = vec2<i32>(depth_dims);
    let max_px = max(dims - vec2<i32>(1, 1), vec2<i32>(0, 0));
    return clamp(vec2<i32>(duv * vec2<f32>(dims)), vec2<i32>(0, 0), max_px);
}

// Decodes Bevy infinite reversed-Z + FIRST_PERSON_DEPTH into:
//   x = view depth in game units (world or viewmodel, PBR_SKY_UNITS on sky)
//   y = 1.0 if first-person squeezed depth else 0.0
//   z = viewmodel depth in game units (PBR_SKY_UNITS when not first-person)
fn pbr_decode_depth(raw: f32, near_units: f32) -> vec3<f32> {
    if raw <= 1.0e-7 {
        return vec3<f32>(PBR_SKY_UNITS, 0.0, PBR_SKY_UNITS);
    }
    if raw > 1.0 - FIRST_PERSON_DEPTH_SHARE {
        let vm_raw = unsqueeze(raw);
        let vm_u = clamp(near_units / max(vm_raw, 1.0e-6), near_units, PBR_SKY_UNITS);
        return vec3<f32>(vm_u, 1.0, vm_u);
    }
    let world_u = clamp(near_units / max(raw, 1.0e-6), near_units, PBR_SKY_UNITS);
    return vec3<f32>(world_u, 0.0, PBR_SKY_UNITS);
}

fn pbr_effective_focal(u: PbrDofUniforms, f_base: f32, focus_meters: f32) -> f32 {
    let s1 = max(focus_meters, f_base + 0.08);
    let m_base = f_base / max(s1 - f_base, 0.05);
    return f_base / (1.0 + u.optics.w * m_base);
}

// Exact thin-lens signed optical Circle of Confusion in full-resolution pixels:
//   < 0: foreground (near-field); > 0: background (far-field); 0: in-focus.
fn pbr_compute_signed_coc(
    u: PbrDofUniforms,
    uv: vec2<f32>,
    depth_units: f32,
    is_vm: bool,
    vm_units: f32,
    focus_meters: f32,
) -> f32 {
    let n = max(u.lens.y, 0.7);
    let max_coc = max(u.lens.w, 1.0);
    let pip_blend = clamp(u.pipboy.x, 0.0, 1.0);

    // 1. Pip-Boy open: 3D Pip-Boy & arm stay razor-sharp; world blurs behind at arm's length.
    if pip_blend > 0.001 && is_vm {
        return 0.0;
    }

    let eff_focus = mix(focus_meters, u.pipboy.z, pip_blend);
    let f = pbr_effective_focal(u, u.lens.x, eff_focus);
    let s1 = max(eff_focus, f + 0.05);
    let a = f / n;
    let m = f / max(s1 - f, 1.0e-4);
    let sensor_scale = u.res.x / max(u.lens.z, 0.001);

    // 2. First-person weapon & hands (non-Pip-Boy):
    if is_vm && pbr_flag_first_person(u) {
        let ads = clamp(u.weapon.y, 0.0, 1.0);
        let w_blur = mix(u.weapon.x, u.weapon.z, ads);
        if w_blur <= 0.001 {
            return 0.0;
        }

        let vm_meters = max(vm_units * PBR_METERS_PER_UNIT, 0.05);
        let coc_m = (a * m) * ((vm_meters - s1) / vm_meters);
        var coc_px = min(coc_m * sensor_scale, 0.0) * w_blur * max(u.depth_cfg.z, 0.01);

        if ads > 0.001 {
            let center_dist = length((uv - vec2<f32>(0.5)) * vec2<f32>(u.distant.w, 1.0));
            let clear_r = max(u.weapon.w, 0.02);
            let sight_guard = smoothstep(clear_r * 0.55, clear_r * 1.45, center_dist);
            coc_px *= mix(1.0, sight_guard, ads);
        }
        return clamp(coc_px, -max_coc, 0.0);
    }

    // 3. World pixel: exact thin-lens optical CoC.
    let pixel_meters = max(depth_units * PBR_METERS_PER_UNIT, 0.05);
    let coc_m = (a * m) * ((pixel_meters - s1) / pixel_meters);
    var coc_px = coc_m * sensor_scale;

    let far_mul = mix(u.depth_cfg.w, u.depth_cfg.w * u.pipboy.y, pip_blend);
    let near_mul = mix(u.depth_cfg.z, u.depth_cfg.z * u.pipboy.y, pip_blend);
    coc_px *= select(far_mul, near_mul, coc_px < 0.0);

    // Optional DistantBlur floor for far terrain/LOD (skips sky pixels and near-field CoC).
    if pbr_flag_distant_blur(u) && u.distant.z > 0.001 && depth_units > u.distant.x && depth_units < PBR_SKY_CUTOFF {
        let dist_t = clamp((depth_units - u.distant.x) / max(u.distant.y - u.distant.x, 1.0), 0.0, 1.0);
        let dist_coc = dist_t * dist_t * 3.5 * u.distant.z * (u.res.y / 1080.0);
        if dist_coc > 0.0 {
            coc_px = max(coc_px, dist_coc);
        }
    }

    return clamp(coc_px, -max_coc, max_coc);
}

fn pbr_hdr_knee_k(u: PbrDofUniforms) -> f32 {
    return clamp(u.hdr.x * 0.44, 0.0, 1.0);
}

fn pbr_expand_hdr(u: PbrDofUniforms, lin: vec3<f32>) -> vec3<f32> {
    let c = max(lin, vec3<f32>(0.0));
    let k = pbr_hdr_knee_k(u);
    if k <= 0.001 {
        return c;
    }
    let l = pbr_luma(c);
    let denom = max(1.0 - k * min(l, 0.98), 0.08);
    return c / denom;
}

fn pbr_compress_hdr(u: PbrDofUniforms, hdr_col: vec3<f32>) -> vec3<f32> {
    let c = max(hdr_col, vec3<f32>(0.0));
    let k = pbr_hdr_knee_k(u);
    if k <= 0.001 {
        return c;
    }
    let l = pbr_luma(c);
    return c / (1.0 + k * l);
}

fn pbr_karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + pbr_luma(max(c, vec3<f32>(0.0))));
}

fn pbr_ign(u: PbrDofUniforms, pixel_in: vec2<f32>) -> f32 {
    let pixel = pixel_in + (u.quality.w % 64.0) * 5.588238;
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn pbr_rotate_2d(p: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);
}

// Positive modulo helper matching GLSL mod(x, y) for non-negative y.
fn pbr_mod_pos(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

// Physical aperture diaphragm distance in normalized disc space (0 center, 1 boundary).
// Returns vec2(sdf_distance, pupil_visibility).
fn pbr_aperture_sdf(u: PbrDofUniforms, p_in: vec2<f32>, screen_uv: vec2<f32>) -> vec2<f32> {
    var p = p_in;
    let sq = max(u.aperture.w, 1.0);
    p.x *= sq;

    let from_center = (screen_uv - vec2<f32>(0.5)) * 2.0;
    let edge_r = length(from_center);
    let rad_axis = select(vec2<f32>(1.0, 0.0), from_center / max(edge_r, 1.0e-5), edge_r > 0.001);
    let dist_amt = u.aberrations.w;
    if abs(dist_amt) > 0.001 && edge_r > 0.02 {
        let proj = dot(p, rad_axis);
        let tang = p - rad_axis * proj;
        let e2 = clamp(edge_r * edge_r, 0.0, 1.0);
        let warp = 1.0 + dist_amt * 0.45 * e2;
        p = rad_axis * (proj * warp) + tang / max(warp, 0.5);
    }

    let wide_open = clamp((5.6 - u.lens.y) / 4.2, 0.0, 1.0);
    let cat_amt = u.optics.x * (0.45 + 0.55 * wide_open);
    if cat_amt > 0.001 && edge_r > 0.02 {
        let e2 = clamp(edge_r * edge_r, 0.0, 1.0);
        let radial_squeeze = 1.0 / max(1.0 - cat_amt * 0.40 * e2, 0.35);
        let proj = dot(p, rad_axis);
        p += rad_axis * (proj * (radial_squeeze - 1.0));
    }

    var pupil_vis = 1.0;
    let clip_amt = u.optics.y * (0.45 + 0.55 * wide_open);
    if clip_amt > 0.001 && edge_r > 0.04 {
        let shift = clip_amt * 0.58 * clamp(edge_r, 0.0, 1.0);
        let d_clip = length(p + rad_axis * shift);
        pupil_vis = 1.0 - smoothstep(0.90, 1.04, d_clip);
    }

    let pr = pbr_rotate_2d(p, u.aperture.z);
    let r = length(pr);
    if r <= 1.0e-5 {
        return vec2<f32>(0.0, pupil_vis);
    }
    let blades = u.aperture.x;
    if blades >= 4.5 {
        let sector = PBR_TWO_PI / blades;
        let half_sector = 0.5 * sector;
        let a = pbr_mod_pos(atan2(pr.y, pr.x) + PBR_TWO_PI, sector) - half_sector;
        let d_poly = r * cos(a) / max(cos(half_sector), 0.25);
        return vec2<f32>(mix(d_poly, r, clamp(u.aperture.y, 0.0, 1.0)), pupil_vis);
    }
    return vec2<f32>(r, pupil_vis);
}

fn pbr_aperture_area_factor(u: PbrDofUniforms) -> f32 {
    let blades = u.aperture.x;
    var unit_area = PBR_PI;
    if blades >= 4.5 {
        let poly_area = 0.5 * blades * sin(PBR_TWO_PI / blades);
        unit_area = mix(poly_area, PBR_PI, clamp(u.aperture.y, 0.0, 1.0));
    }
    return unit_area / max(u.aperture.w, 1.0);
}

fn pbr_bokeh_radial_profile(u: PbrDofUniforms, d: f32, signed_coc: f32, radius_px: f32) -> f32 {
    let sa = u.aberrations.x;
    let eff_sa = select(-sa * 0.45, sa, signed_coc >= 0.0);
    let d2 = d * d;
    var prof = 1.0;
    if eff_sa > 0.001 {
        prof = (1.0 - 0.65 * eff_sa) + 1.30 * eff_sa * d2;
    } else if eff_sa < -0.001 {
        let t = -eff_sa;
        prof = (1.0 + 0.85 * t) - 1.70 * t * d2;
    }
    prof = max(prof, 0.08);

    let onion_amt = u.aberrations.z * smoothstep(3.0, 9.0, radius_px);
    if onion_amt > 0.001 {
        let env = smoothstep(0.10, 0.30, d) * (1.0 - smoothstep(0.86, 1.0, d));
        prof *= 1.0 + onion_amt * 0.28 * sin(d * 25.13274) * env;
    }
    return max(prof, 0.04);
}

fn pbr_diffraction_spike(u: PbrDofUniforms, p: vec2<f32>, highlight_str: f32) -> f32 {
    let diff = u.hdr.w;
    if diff <= 0.001 || highlight_str <= 0.05 {
        return 0.0;
    }
    let pr = pbr_rotate_2d(p, u.aperture.z);
    let r = length(pr);
    if r < 0.15 || r > 2.6 {
        return 0.0;
    }
    let blades = u.aperture.x;
    let b_round = floor(blades + 0.5);
    let spikes = select(select(2.0 * blades, blades, pbr_mod_pos(b_round, 2.0) < 0.5), 6.0, blades < 4.5);
    let angle = atan2(pr.y, pr.x);
    let ray = abs(cos(angle * 0.5 * spikes));
    let sharp_ray = pow(ray, 20.0);
    let f_stop_scale = 0.45 + 0.55 * smoothstep(2.0, 8.0, u.lens.y);
    let falloff = exp(-max(r - 0.55, 0.0) * 1.45) * smoothstep(0.15, 0.55, r);
    return sharp_ray * falloff * diff * f_stop_scale * highlight_str * 0.95;
}

// Returns vec3(offset.x, offset.y, tap_weight) for concentric disc gather taps.
fn pbr_gather_aperture_offset(u: PbrDofUniforms, r: f32, theta: f32, uv: vec2<f32>) -> vec3<f32> {
    let rot_theta = theta + u.aperture.z;
    var rad = r;
    let blades = u.aperture.x;
    if blades >= 4.5 {
        let sector = PBR_TWO_PI / blades;
        let half_sector = 0.5 * sector;
        let a = pbr_mod_pos(theta, sector) - half_sector;
        let poly_scale = cos(half_sector) / max(cos(a), 0.25);
        rad *= mix(poly_scale, 1.0, clamp(u.aperture.y, 0.0, 1.0));
    }
    var dir = vec2<f32>(cos(rot_theta), sin(rot_theta)) * rad;
    dir.x /= max(u.aperture.w, 1.0);

    let from_center = (uv - vec2<f32>(0.5)) * 2.0;
    let edge_r = length(from_center);
    var tap_weight = 1.0;
    if edge_r > 0.03 {
        let rad_axis = from_center / max(edge_r, 1.0e-5);
        let wide_open = clamp((5.6 - u.lens.y) / 4.2, 0.0, 1.0);
        let e2 = clamp(edge_r * edge_r, 0.0, 1.0);

        let cat_amt = u.optics.x * (0.45 + 0.55 * wide_open);
        if cat_amt > 0.001 {
            let squeeze = 1.0 - cat_amt * 0.40 * e2;
            let proj = dot(dir, rad_axis);
            dir += rad_axis * (proj * (squeeze - 1.0));
        }

        let clip_amt = u.optics.y * (0.45 + 0.55 * wide_open);
        if clip_amt > 0.001 {
            let shift = clip_amt * 0.58 * clamp(edge_r, 0.0, 1.0);
            let d_clip = length(dir + rad_axis * shift);
            tap_weight *= 1.0 - smoothstep(0.88, 1.06, d_clip);
        }

        let dist_amt = u.aberrations.w;
        if abs(dist_amt) > 0.001 {
            let proj = dot(dir, rad_axis);
            let tang = dir - rad_axis * proj;
            let warp = 1.0 / max(1.0 + dist_amt * 0.45 * e2, 0.5);
            dir = rad_axis * (proj * warp) + tang / max(warp, 0.5);
        }
    }
    return vec3<f32>(dir, tap_weight);
}

// Reprojects a pixel using current unjittered clip -> previous unjittered clip (Bevy reversed-Z).
// Returns vec3(prev_uv.x, prev_uv.y, valid_flag).
fn pbr_reproject_uv(u: PbrDofUniforms, uv: vec2<f32>, raw_depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, raw_depth, 1.0);
    let prev_clip = u.reproject * ndc;
    if prev_clip.w <= 1.0e-5 {
        return vec3<f32>(uv, 0.0);
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    let valid = all(prev_uv >= vec2<f32>(0.001)) && all(prev_uv <= vec2<f32>(0.999));
    return vec3<f32>(prev_uv, select(0.0, 1.0, valid));
}

fn pbr_rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    let co = c.r - c.b;
    let t = c.b + co * 0.5;
    let cg = c.g - t;
    let y = t + cg * 0.5;
    return vec3<f32>(y, co, cg);
}

fn pbr_ycocg_to_rgb(ycc: vec3<f32>) -> vec3<f32> {
    let t = ycc.x - ycc.z * 0.5;
    let g = ycc.z + t;
    let b = t - ycc.y * 0.5;
    let r = b + ycc.y;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}
