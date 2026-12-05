// AAA PBR DOF Pass 6 (Graphics FS): Full-Res Physically Based Hybrid Composite & 12 Debug Modes.

import nvforever::pbr_dof::pbr_dof_common::{
    PBR_METERS_PER_UNIT, PbrDofUniforms, PbrFocusData, pbr_aperture_sdf,
    pbr_bokeh_radial_profile, pbr_compress_hdr, pbr_compute_signed_coc, pbr_decode_depth,
    pbr_diffraction_spike, pbr_expand_hdr, pbr_flag_first_person, pbr_flag_scatter_enabled,
    pbr_uv_to_depth_px,
};

struct FullscreenVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@group(0) @binding(0) var t_source: texture_2d<f32>;
@group(0) @binding(1) var t_far: texture_2d<f32>;
@group(0) @binding(2) var t_near: texture_2d<f32>;
@group(0) @binding(3) var t_scatter: texture_2d<f32>;
@group(0) @binding(4) var t_tile: texture_2d<f32>;
@group(0) @binding(5) var t_hist_meta: texture_2d<f32>;
@group(0) @binding(6) var t_hl_mask: texture_2d<f32>;
@if(MULTISAMPLED) @group(0) @binding(7) var t_depth: texture_depth_multisampled_2d;
@if(!MULTISAMPLED) @group(0) @binding(7) var t_depth: texture_depth_2d;
@group(0) @binding(8) var s_linear: sampler;
@group(0) @binding(9) var s_point: sampler;
@group(0) @binding(10) var<storage, read> focus_state: PbrFocusData;
@group(0) @binding(11) var<uniform> u: PbrDofUniforms;

fn sample_raw_depth(uv: vec2<f32>) -> f32 {
    let px = pbr_uv_to_depth_px(u, uv, textureDimensions(t_depth));
    return textureLoad(t_depth, px, 0);
}

fn turbo_heat(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.11, 0.14, 0.45);
    let c1 = vec3<f32>(0.10, 0.68, 0.72);
    let c2 = vec3<f32>(0.95, 0.85, 0.18);
    let c3 = vec3<f32>(0.85, 0.14, 0.08);
    if t < 0.333 {
        return mix(c0, c1, t * 3.0);
    }
    if t < 0.666 {
        return mix(c1, c2, (t - 0.333) * 3.0);
    }
    return mix(c2, c3, (t - 0.666) * 3.0);
}

fn safe_lin(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let bad = any(v != v) || any(abs(v) > vec3<f32>(65000.0));
    return select(max(v, vec3<f32>(0.0)), fallback, bad);
}

@fragment
fn fs_combine(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let src = textureSampleLevel(t_source, s_point, uv, 0.0);
    let focus_meters = max(focus_state.focus_meters, 0.15);

    let raw = sample_raw_depth(uv);
    let decoded = pbr_decode_depth(raw, u.depth_cfg.x);
    let d_units = decoded.x;
    let is_vm = decoded.y > 0.5;
    let vm_units = decoded.z;
    let coc = pbr_compute_signed_coc(u, uv, d_units, is_vm, vm_units, focus_meters);

    let sharp_lin = max(src.rgb, vec3<f32>(0.0));
    let sharp_hdr = pbr_expand_hdr(u, sharp_lin);

    let far_tap = textureSampleLevel(t_far, s_linear, uv, 0.0);
    let near_tap = textureSampleLevel(t_near, s_linear, uv, 0.0);
    let scatter_tap = select(
        vec4<f32>(0.0),
        textureSampleLevel(t_scatter, s_linear, uv, 0.0),
        pbr_flag_scatter_enabled(u),
    );

    var vm_protect = 1.0;
    if is_vm {
        if u.pipboy.x > 0.001 {
            vm_protect = 0.0;
        } else if pbr_flag_first_person(u) {
            vm_protect = smoothstep(0.15, 1.25, -coc);
        }
    }

    let far_blend = smoothstep(0.45, 2.0, max(coc, 0.0)) * vm_protect;
    let gather_only = mix(sharp_hdr, far_tap.rgb, far_blend);

    var scatter_mask = vm_protect;
    if coc <= 0.45 && near_tap.a < 0.15 {
        scatter_mask *= smoothstep(0.25, 1.8, max(abs(coc), near_tap.a * 4.0));
    }
    let hybrid_hdr = gather_only + scatter_tap.rgb * scatter_mask;

    let near_alpha = clamp(near_tap.a, 0.0, 1.0) * vm_protect;
    let result_hdr = mix(hybrid_hdr, near_tap.rgb, near_alpha);

    var result_lin = pbr_compress_hdr(u, result_hdr);

    let vig_amt = u.optics.z;
    if vig_amt > 0.001 {
        let centered = (uv - vec2<f32>(0.5)) * vec2<f32>(u.distant.w, 1.0);
        let r2 = dot(centered, centered);
        let wide_boost = 0.45 + 0.55 * clamp((5.6 - u.lens.y) / 4.2, 0.0, 1.0);
        let cos4 = 1.0 / pow(1.0 + r2 * 0.55, 2.0);
        let vig = mix(1.0, cos4, clamp(vig_amt * wide_boost, 0.0, 1.0));
        result_lin *= vig;
    }

    let out_lin = safe_lin(result_lin, sharp_lin);
    let dbg = u32(u.mode.x + 0.5);
    if dbg == 0u {
        return vec4<f32>(out_lin, src.a);
    }

    let max_coc = max(u.lens.w, 1.0);
    if dbg == 1u {
        let norm = coc / max_coc;
        var c = select(vec3<f32>(1.0, 0.35, 0.05) * clamp(norm, 0.0, 1.0), vec3<f32>(0.0, 0.85, 1.0) * clamp(-norm, 0.0, 1.0), norm < 0.0);
        if abs(coc) < 0.5 {
            c = vec3<f32>(0.1, 0.95, 0.25);
        }
        return vec4<f32>(mix(sharp_lin * 0.30, c * 0.45, 0.78), src.a);
    }
    if dbg == 2u {
        let n = clamp(-coc / max_coc, 0.0, 1.0);
        return vec4<f32>(mix(sharp_lin * 0.25, turbo_heat(n) * 0.5, 0.82), src.a);
    }
    if dbg == 3u {
        let f = clamp(coc / max_coc, 0.0, 1.0);
        return vec4<f32>(mix(sharp_lin * 0.25, turbo_heat(f) * 0.5, 0.82), src.a);
    }
    if dbg == 4u {
        let px_m = d_units * PBR_METERS_PER_UNIT;
        let eff_f = mix(focus_meters, u.pipboy.z, clamp(u.pipboy.x, 0.0, 1.0));
        let rel_err = abs(px_m - eff_f) / max(eff_f, 0.25);
        let plane_band = 1.0 - smoothstep(0.02, 0.14, rel_err);
        let zebra = 0.5 + 0.5 * sin((uv.x + uv.y) * 90.0);
        let col = mix(sharp_lin * 0.45, vec3<f32>(0.05, 0.9, 0.30) * (0.75 + 0.25 * zebra), plane_band * 0.88);
        return vec4<f32>(col, src.a);
    }
    if dbg == 5u {
        let px_m = d_units * PBR_METERS_PER_UNIT;
        let d_log = clamp(log2(1.0 + px_m) / log2(1.0 + 250.0), 0.0, 1.0);
        let col = select(vec3<f32>(d_log * d_log), vec3<f32>(0.05, 0.65, 0.9) * (1.0 - clamp(vm_units * PBR_METERS_PER_UNIT * 0.4, 0.0, 1.0)), is_vm);
        return vec4<f32>(col, src.a);
    }
    if dbg == 6u {
        let tile = textureSampleLevel(t_tile, s_point, uv, 0.0);
        let cls = tile.w;
        var tc = vec3<f32>(0.08, 0.20, 0.65);
        if cls >= 2.5 {
            tc = vec3<f32>(0.95, 0.18, 0.15);
        } else if cls >= 1.5 {
            tc = vec3<f32>(0.96, 0.78, 0.12);
        } else if cls >= 0.5 {
            tc = vec3<f32>(0.12, 0.78, 0.28);
        }
        let gp = fract(in.position.xy / 16.0);
        let grid = select(0.0, 0.18, gp.x < 0.06 || gp.y < 0.06);
        return vec4<f32>(mix(sharp_lin * 0.40, tc * 0.45, 0.62) + vec3<f32>(grid), src.a);
    }
    if dbg == 7u {
        let r_norm = clamp(abs(coc) / max_coc, 0.0, 1.0);
        return vec4<f32>(turbo_heat(r_norm) * 0.5, src.a);
    }
    if dbg == 8u {
        let p_c = (uv - vec2<f32>(0.5)) * vec2<f32>(u.distant.w, 1.0) * 4.4;
        let p_edge = (uv - vec2<f32>(0.80, 0.25)) * vec2<f32>(u.distant.w, 1.0) * 5.6;
        let bg = out_lin * 0.25;

        let ca = u.aberrations.y * 0.048;
        let ch = vec3<f32>(1.0 + ca, 1.0 - ca * 0.25, 1.0 - ca * 0.85);
        let c_r = pbr_aperture_sdf(u, p_c * ch.r, vec2<f32>(0.5));
        let c_g = pbr_aperture_sdf(u, p_c * ch.g, vec2<f32>(0.5));
        let c_b = pbr_aperture_sdf(u, p_c * ch.b, vec2<f32>(0.5));
        let disc_c = vec3<f32>(
            (1.0 - smoothstep(0.98, 1.02, c_r.x)) * c_r.y * pbr_bokeh_radial_profile(u, min(c_r.x, 1.0), 10.0, 24.0),
            (1.0 - smoothstep(0.98, 1.02, c_g.x)) * c_g.y * pbr_bokeh_radial_profile(u, min(c_g.x, 1.0), 10.0, 24.0),
            (1.0 - smoothstep(0.98, 1.02, c_b.x)) * c_b.y * pbr_bokeh_radial_profile(u, min(c_b.x, 1.0), 10.0, 24.0),
        ) + vec3<f32>(pbr_diffraction_spike(u, p_c, 1.0));

        let e_r = pbr_aperture_sdf(u, p_edge * ch.r, vec2<f32>(0.95, 0.08));
        let e_g = pbr_aperture_sdf(u, p_edge * ch.g, vec2<f32>(0.95, 0.08));
        let e_b = pbr_aperture_sdf(u, p_edge * ch.b, vec2<f32>(0.95, 0.08));
        let disc_e = vec3<f32>(
            (1.0 - smoothstep(0.98, 1.02, e_r.x)) * e_r.y * pbr_bokeh_radial_profile(u, min(e_r.x, 1.0), 10.0, 24.0),
            (1.0 - smoothstep(0.98, 1.02, e_g.x)) * e_g.y * pbr_bokeh_radial_profile(u, min(e_g.x, 1.0), 10.0, 24.0),
            (1.0 - smoothstep(0.98, 1.02, e_b.x)) * e_b.y * pbr_bokeh_radial_profile(u, min(e_b.x, 1.0), 10.0, 24.0),
        ) + vec3<f32>(pbr_diffraction_spike(u, p_edge, 1.0));

        return vec4<f32>(clamp(bg + (disc_c + disc_e) * 0.65, vec3<f32>(0.0), vec3<f32>(4.0)), src.a);
    }
    if dbg == 9u {
        let hist_meta = textureSampleLevel(t_hist_meta, s_linear, uv, 0.0);
        return vec4<f32>(mix(sharp_lin * 0.25, turbo_heat(hist_meta.z) * 0.5, 0.82), src.a);
    }
    if dbg == 10u {
        let hist_meta = textureSampleLevel(t_hist_meta, s_linear, uv, 0.0);
        return vec4<f32>(mix(sharp_lin * 0.35, vec3<f32>(0.9, 0.08, 0.05), clamp(hist_meta.w, 0.0, 1.0)), src.a);
    }
    if dbg == 11u {
        let hl = textureSampleLevel(t_hl_mask, s_linear, uv, 0.0).r;
        let sc_vis = pbr_compress_hdr(u, scatter_tap.rgb * 2.0);
        let col = sharp_lin * 0.18 + sc_vis + vec3<f32>(0.9, 0.80, 0.15) * hl * 0.85;
        return vec4<f32>(max(col, vec3<f32>(0.0)), src.a);
    }

    let gather_only_lin = safe_lin(pbr_compress_hdr(u, mix(gather_only, near_tap.rgb, near_alpha)), sharp_lin);
    let scatter_only_lin = max(pbr_compress_hdr(u, scatter_tap.rgb * 2.5), vec3<f32>(0.0));
    var split_col = out_lin;
    if uv.y < 0.5 {
        split_col = select(gather_only_lin, sharp_lin, uv.x < 0.5);
    } else if uv.x < 0.5 {
        split_col = scatter_only_lin;
    }
    if abs(uv.x - 0.5) < u.res.z * 1.5 || abs(uv.y - 0.5) < u.res.w * 1.5 {
        split_col = vec3<f32>(0.85);
    }
    return vec4<f32>(split_col, src.a);
}
