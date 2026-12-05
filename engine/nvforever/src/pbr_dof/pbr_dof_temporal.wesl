// AAA PBR DOF Pass 5 (Compute): 3x3 Tent Flood-Fill + Reprojected YCoCg Temporal Stabilization.

import nvforever::pbr_dof::pbr_dof_common::{
    PBR_METERS_PER_UNIT, PbrDofUniforms, PbrFocusData, pbr_decode_depth, pbr_flag_reset_temporal,
    pbr_reproject_uv, pbr_rgb_to_ycocg, pbr_uv_to_depth_px, pbr_ycocg_to_rgb,
};

@group(0) @binding(0) var t_far_in: texture_2d<f32>;
@group(0) @binding(1) var t_near_in: texture_2d<f32>;
@group(0) @binding(2) var t_far_hist: texture_2d<f32>;
@group(0) @binding(3) var t_near_hist: texture_2d<f32>;
@group(0) @binding(4) var t_prev_meta: texture_2d<f32>;
@if(MULTISAMPLED) @group(0) @binding(5) var t_depth: texture_depth_multisampled_2d;
@if(!MULTISAMPLED) @group(0) @binding(5) var t_depth: texture_depth_2d;
@group(0) @binding(6) var s_linear: sampler;
@group(0) @binding(7) var<storage, read> focus_state: PbrFocusData;
@group(0) @binding(8) var i_far_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var i_near_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var i_hist_meta: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var<uniform> u: PbrDofUniforms;

fn sample_raw_depth(uv: vec2<f32>) -> f32 {
    let px = pbr_uv_to_depth_px(u, uv, textureDimensions(t_depth));
    return textureLoad(t_depth, px, 0);
}

fn is_bad_vec3(v: vec3<f32>) -> bool {
    return any(v != v) || any(abs(v) > vec3<f32>(65000.0));
}

@compute @workgroup_size(8, 8, 1)
fn temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = vec2<i32>(gid.xy);
    let half_w = i32(u.half_res.x + 0.5);
    let half_h = i32(u.half_res.y + 0.5);
    if h.x >= half_w || h.y >= half_h {
        return;
    }

    let uv = (vec2<f32>(h) + 0.5) * u.half_res.zw;
    let px = u.half_res.zw;

    let f_center = textureLoad(t_far_in, h, 0);
    let n_center = textureLoad(t_near_in, h, 0);

    var f_sum = vec3<f32>(0.0);
    var f_w = 0.0;
    var n_sum = vec3<f32>(0.0);
    var n_a = 0.0;
    var n_w = 0.0;

    var f_m1 = vec3<f32>(0.0);
    var f_m2 = vec3<f32>(0.0);
    var n_m1 = vec3<f32>(0.0);
    var n_m2 = vec3<f32>(0.0);
    var n_min_a = 1.0;
    var n_max_a = 0.0;

    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let tw = select(select(1.0, 2.0, x == 0 || y == 0), 4.0, x == 0 && y == 0);
            let suv = clamp(uv + vec2<f32>(f32(x), f32(y)) * px, vec2<f32>(0.0), vec2<f32>(1.0));

            let f = textureSampleLevel(t_far_in, s_linear, suv, 0.0);
            let coc_diff = abs(f.a - f_center.a);
            let fw = tw * exp(-coc_diff / max(f_center.a * 0.35 + 0.5, 0.5));
            f_sum += f.rgb * fw;
            f_w += fw;

            let f_ycc = pbr_rgb_to_ycocg(f.rgb);
            f_m1 += f_ycc;
            f_m2 += f_ycc * f_ycc;

            let n = textureSampleLevel(t_near_in, s_linear, suv, 0.0);
            n_sum += n.rgb * n.a * tw;
            n_a += n.a * tw;
            n_w += tw;

            let n_ycc = pbr_rgb_to_ycocg(n.rgb);
            n_m1 += n_ycc;
            n_m2 += n_ycc * n_ycc;
            n_min_a = min(n_min_a, n.a);
            n_max_a = max(n_max_a, n.a);
        }
    }

    var cur_far = select(f_center.rgb, f_sum / f_w, f_center.a > 0.35 && f_w > 1.0e-5);
    var cur_near_a = n_a / max(n_w, 1.0e-5);
    var cur_near = select(n_center.rgb, n_sum / n_a, n_a > 1.0e-4);

    let raw = sample_raw_depth(uv);
    let decoded = pbr_decode_depth(raw, u.depth_cfg.x);
    let d_units = decoded.x;
    let is_vm = decoded.y > 0.5;
    let cur_depth_m = d_units * PBR_METERS_PER_UNIT;
    let cur_signed_coc = select(f_center.a, -max(cur_near_a * 4.0, 0.5), cur_near_a > 0.05 && f_center.a < 0.25);

    let max_blend = clamp(u.jitter.w, 0.0, 0.95);
    var hist_weight = 0.0;
    var disocc = 0.0;

    if max_blend > 0.01 && !pbr_flag_reset_temporal(u) && !is_vm {
        let rep = pbr_reproject_uv(u, uv, raw);
        let prev_uv = rep.xy;
        if rep.z > 0.5 {
            let prev_meta = textureSampleLevel(t_prev_meta, s_linear, prev_uv, 0.0);
            let prev_depth_m = prev_meta.x;
            let prev_coc = prev_meta.y;

            let rel_depth_diff = abs(cur_depth_m - prev_depth_m) / max(min(cur_depth_m, prev_depth_m), 0.35);
            let depth_conf = 1.0 - smoothstep(0.06, 0.22, rel_depth_diff);

            let coc_diff = abs(cur_signed_coc - prev_coc) / max(max(abs(cur_signed_coc), abs(prev_coc)), 1.5);
            let coc_conf = 1.0 - smoothstep(0.18, 0.55, coc_diff);

            let focus_conf = exp(-focus_state.focus_velocity * 18.0);
            let screen_vel = length((prev_uv - uv) * u.half_res.xy);
            let vel_conf = 1.0 - smoothstep(4.0, 24.0, screen_vel) * 0.45;

            let conf = depth_conf * coc_conf * focus_conf * vel_conf;
            disocc = 1.0 - conf;
            hist_weight = max_blend * conf;

            if hist_weight > 0.01 {
                let gamma = mix(1.0, 1.45, clamp(u.quality.x * 0.5, 0.0, 1.0));

                let f_mean = f_m1 * (1.0 / 9.0);
                let f_std = sqrt(max(f_m2 * (1.0 / 9.0) - f_mean * f_mean, vec3<f32>(0.0)));
                let h_far = textureSampleLevel(t_far_hist, s_linear, prev_uv, 0.0);
                let h_far_clamped = pbr_ycocg_to_rgb(clamp(pbr_rgb_to_ycocg(h_far.rgb), f_mean - gamma * f_std, f_mean + gamma * f_std));
                cur_far = mix(cur_far, h_far_clamped, hist_weight);

                let n_mean = n_m1 * (1.0 / 9.0);
                let n_std = sqrt(max(n_m2 * (1.0 / 9.0) - n_mean * n_mean, vec3<f32>(0.0)));
                let h_near = textureSampleLevel(t_near_hist, s_linear, prev_uv, 0.0);
                let h_near_clamped = pbr_ycocg_to_rgb(clamp(pbr_rgb_to_ycocg(h_near.rgb), n_mean - gamma * n_std, n_mean + gamma * n_std));
                let h_near_a_clamped = clamp(h_near.a, n_min_a, n_max_a);
                cur_near = mix(cur_near, h_near_clamped, hist_weight);
                cur_near_a = mix(cur_near_a, h_near_a_clamped, hist_weight);
            }
        } else {
            disocc = 1.0;
        }
    } else if pbr_flag_reset_temporal(u) {
        disocc = 1.0;
    }

    if is_bad_vec3(cur_far) {
        cur_far = f_center.rgb;
    }
    if is_bad_vec3(cur_near) {
        cur_near = n_center.rgb;
    }

    textureStore(i_far_out, h, vec4<f32>(cur_far, f_center.a));
    textureStore(i_near_out, h, vec4<f32>(cur_near, clamp(cur_near_a, 0.0, 1.0)));
    textureStore(i_hist_meta, h, vec4<f32>(cur_depth_m, cur_signed_coc, hist_weight, disocc));
}
