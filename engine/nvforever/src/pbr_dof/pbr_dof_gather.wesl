// AAA PBR DOF Pass 4 (Compute): Adaptive Tile-Classified Separated Near & Far Aperture Bokeh Gather.

import nvforever::pbr_dof::pbr_dof_common::{
    PBR_TWO_PI, PbrDofUniforms, pbr_bokeh_radial_profile, pbr_gather_aperture_offset, pbr_ign,
};

@group(0) @binding(0) var t_prefilter: texture_2d<f32>;
@group(0) @binding(1) var t_tile: texture_2d<f32>;
@group(0) @binding(2) var s_linear: sampler;
@group(0) @binding(3) var s_point: sampler;
@group(0) @binding(4) var i_far: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var i_near: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<uniform> u: PbrDofUniforms;

@compute @workgroup_size(8, 8, 1)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = vec2<i32>(gid.xy);
    let half_w = i32(u.half_res.x + 0.5);
    let half_h = i32(u.half_res.y + 0.5);
    if h.x >= half_w || h.y >= half_h {
        return;
    }

    let uv = (vec2<f32>(h) + 0.5) * u.half_res.zw;
    let center = textureLoad(t_prefilter, h, 0);
    let tile = textureSampleLevel(t_tile, s_linear, uv, 0.0);

    let tile_near_px = tile.x;
    let tile_far_px = tile.y;
    let tile_class = tile.w;

    if tile_class < 0.5 || max(tile_near_px, tile_far_px) < 0.35 {
        textureStore(i_far, h, vec4<f32>(center.rgb, max(center.a, 0.0)));
        textureStore(i_near, h, vec4<f32>(0.0));
        return;
    }

    let center_coc = center.a;
    let far_radius_half = max(center_coc, 0.0) * 0.5;
    let near_radius_half = tile_near_px * 0.5;
    let do_far = far_radius_half > 0.25;
    let do_near = (tile_class >= 2.5) && (near_radius_half > 0.25);

    if !do_far && !do_near {
        textureStore(i_far, h, vec4<f32>(center.rgb, max(center_coc, 0.0)));
        textureStore(i_near, h, vec4<f32>(0.0));
        return;
    }

    var base_rings = select(select(4, 3, u.quality.x < 1.5), 2, u.quality.x < 0.5);
    let max_local_r = max(far_radius_half, near_radius_half);
    if u.quality.x >= 1.5 && max_local_r > 7.5 && u.mode.y > 0.85 {
        base_rings = 5;
    }
    if max_local_r < 2.2 {
        base_rings = min(base_rings, 2);
    }
    if u.mode.y < 0.72 {
        base_rings = max(base_rings - 1, 2);
    }

    let ring_scale = 1.0 / f32(base_rings);
    let angle_jitter = pbr_ign(u, vec2<f32>(h)) * PBR_TWO_PI;
    let ca_amt = u.aberrations.y;
    let simple_perf = u.quality.x < 0.5;
    let inv_half = u.half_res.zw;

    var far_sum = vec3<f32>(0.0);
    var far_w = vec3<f32>(0.0);
    var near_sum = vec3<f32>(0.0);
    var near_w = vec3<f32>(0.0);
    var near_hits = 0.0;
    var total_taps = 0.0;

    {
        let c_prof_far = select(pbr_bokeh_radial_profile(u, 0.0, max(center_coc, 0.1), max(center_coc, 1.0)), 1.0, simple_perf);
        let c_prof_near = select(pbr_bokeh_radial_profile(u, 0.0, -max(-center_coc, 0.1), max(-center_coc, 1.0)), 1.0, simple_perf);
        if center_coc > 0.1 {
            let fw = clamp(center_coc * 0.5, 0.0, 1.0) * c_prof_far;
            far_sum += center.rgb * fw;
            far_w += vec3<f32>(fw);
        }
        if center_coc < -0.1 {
            let nw = clamp(-center_coc * 0.5, 0.0, 1.0) * c_prof_near;
            near_sum += center.rgb * nw;
            near_w += vec3<f32>(nw);
            near_hits += clamp(-center_coc * 0.35, 0.0, 1.0);
        }
        total_taps += 1.0;
    }

    for (var r = 1; r <= 5; r++) {
        if r > base_rings {
            break;
        }
        let count = 6 * r;
        let norm_r = f32(r) * ring_scale;
        let step_a = PBR_TWO_PI / f32(count);
        let ring_angle_off = angle_jitter + f32(r) * 0.5235988;

        var far_ch_w = vec3<f32>(1.0);
        var near_ch_w = vec3<f32>(1.0);
        if !simple_perf && ca_amt > 0.01 {
            let rim = smoothstep(0.55, 1.0, norm_r) * ca_amt * 0.32;
            far_ch_w = vec3<f32>(1.0 - rim * 0.45, 1.0 + rim * 0.35, 1.0 + rim * 0.10);
            near_ch_w = vec3<f32>(1.0 + rim * 0.40, 1.0 - rim * 0.30, 1.0 + rim * 0.15);
        }

        let prof_far = select(pbr_bokeh_radial_profile(u, norm_r, max(center_coc, 1.0), far_radius_half * 2.0), 1.0, simple_perf);
        let prof_near = select(pbr_bokeh_radial_profile(u, norm_r, -max(tile_near_px, 1.0), tile_near_px), 1.0, simple_perf);

        for (var i = 0; i < 30; i++) {
            if i >= count {
                break;
            }
            let theta = ring_angle_off + f32(i) * step_a;
            let ap = pbr_gather_aperture_offset(u, norm_r, theta, uv);
            let pupil_w = ap.z;
            if pupil_w <= 0.005 {
                continue;
            }
            total_taps += pupil_w;

            if do_far {
                let f_off_px = ap.xy * far_radius_half;
                let f_uv = clamp(uv + f_off_px * inv_half, vec2<f32>(0.0), vec2<f32>(1.0));
                let s = textureSampleLevel(t_prefilter, s_linear, f_uv, 0.0);
                if s.a > 0.15 {
                    let s_half = s.a * 0.5;
                    let dist_px = length(f_off_px);
                    let coc_cover = smoothstep(dist_px - 0.75, dist_px + 0.75, s_half + 0.35);
                    let depth_agree = select(clamp(s.a / max(center_coc, 0.5), 0.0, 1.0), 1.0, tile_class < 1.5);
                    let w = vec3<f32>(coc_cover * depth_agree * pupil_w * prof_far) * far_ch_w;
                    far_sum += s.rgb * w;
                    far_w += w;
                }
            }

            if do_near {
                let n_off_px = ap.xy * near_radius_half;
                let n_uv = clamp(uv + n_off_px * inv_half, vec2<f32>(0.0), vec2<f32>(1.0));
                let s = textureSampleLevel(t_prefilter, s_linear, n_uv, 0.0);
                if s.a < -0.15 {
                    let s_near_half = -s.a * 0.5;
                    let dist_px = length(n_off_px);
                    let cover = smoothstep(dist_px - 0.75, dist_px + 0.75, s_near_half + 0.5);
                    if cover > 0.001 {
                        let area_norm = 1.0 / (s_near_half * s_near_half + 1.0);
                        let w = vec3<f32>(cover * area_norm * pupil_w * prof_near) * near_ch_w;
                        near_sum += s.rgb * w;
                        near_w += w;
                        near_hits += cover * pupil_w * clamp(-s.a * 0.35, 0.0, 1.0);
                    }
                }
            }
        }
    }

    let out_far = vec3<f32>(
        select(center.r, far_sum.r / far_w.r, far_w.r > 1.0e-5),
        select(center.g, far_sum.g / far_w.g, far_w.g > 1.0e-5),
        select(center.b, far_sum.b / far_w.b, far_w.b > 1.0e-5),
    );

    let out_near = vec3<f32>(
        select(0.0, near_sum.r / near_w.r, near_w.r > 1.0e-5),
        select(0.0, near_sum.g / near_w.g, near_w.g > 1.0e-5),
        select(0.0, near_sum.b / near_w.b, near_w.b > 1.0e-5),
    );

    var near_alpha = select(0.0, clamp((near_hits / total_taps) * 2.25, 0.0, 1.0), near_w.g > 1.0e-5 && total_taps > 0.5);
    if center_coc < -1.5 {
        near_alpha = max(near_alpha, clamp((-center_coc - 1.0) * 0.35, 0.0, 1.0));
    }

    textureStore(i_far, h, vec4<f32>(out_far, max(center_coc, 0.0)));
    textureStore(i_near, h, vec4<f32>(out_near, near_alpha));
}
