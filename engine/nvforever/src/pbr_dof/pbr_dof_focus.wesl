// AAA PBR DOF Pass 0 (Compute): Smooth Diopter World Autofocus + Hysteresis + Indirect Reset.

import nvforever::pbr_dof::pbr_dof_common::{
    PBR_METERS_PER_UNIT, PbrDofUniforms, PbrFocusData, PbrIndirectArgs, pbr_decode_depth,
    pbr_effective_focal, pbr_flag_reset_focus, pbr_uv_to_depth_px,
};

@if(MULTISAMPLED) @group(0) @binding(0) var t_depth: texture_depth_multisampled_2d;
@if(!MULTISAMPLED) @group(0) @binding(0) var t_depth: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> focus_state: PbrFocusData;
@group(0) @binding(2) var<storage, read_write> indirect: PbrIndirectArgs;
@group(0) @binding(3) var<uniform> u: PbrDofUniforms;

var<workgroup> s_diopter: array<f32, 64>;
var<workgroup> s_weight: array<f32, 64>;

fn sample_raw_depth(uv: vec2<f32>) -> f32 {
    let px = pbr_uv_to_depth_px(u, uv, textureDimensions(t_depth));
    return textureLoad(t_depth, px, 0);
}

@compute @workgroup_size(8, 8, 1)
fn focus(@builtin(local_invocation_index) idx: u32) {
    if idx == 0u {
        indirect.vertex_count = 6u;
        atomicStore(&indirect.instance_count, 0u);
        indirect.first_vertex = 0u;
        indirect.first_instance = 0u;
    }

    let min_f = max(u.focus.y, 0.15);
    let max_f = max(u.focus.z, min_f + 1.0);

    // Manual focus override (> 0 m) or dialogue / VATS focus lock:
    if u.focus.w > 0.001 {
        if idx == 0u {
            let mf = clamp(u.focus.w, min_f, max_f);
            let reset = pbr_flag_reset_focus(u);
            let prev_m = select(mf, focus_state.focus_meters, focus_state.focus_meters > 0.05 && !reset);
            let f_eff = pbr_effective_focal(u, u.lens.x, mf);
            focus_state.prev_focus_meters = prev_m;
            focus_state.focus_meters = mf;
            focus_state.focus_diopter = 1.0 / mf;
            focus_state.focus_velocity = abs(1.0 / mf - 1.0 / max(prev_m, 0.1));
            focus_state.target_meters = mf;
            focus_state.effective_focal = f_eff;
            focus_state.magnification = f_eff / max(mf - f_eff, 0.05);
            focus_state.pad0 = 0.0;
        }
        return;
    }

    let ads = clamp(u.weapon.y, 0.0, 1.0);
    let radius = mix(0.038, 0.022, ads);
    let aspect_scale = vec2<f32>(u.res.y * u.res.z, 1.0);
    let center_uv = vec2<f32>(0.5);

    let r_norm = sqrt((f32(idx) + 0.5) / 64.0);
    let theta = f32(idx) * 2.39996323;
    let off = vec2<f32>(cos(theta), sin(theta)) * (r_norm * radius) * aspect_scale;
    let suv = clamp(center_uv + off, vec2<f32>(0.0), vec2<f32>(1.0));

    let raw = sample_raw_depth(suv);
    let decoded = pbr_decode_depth(raw, u.depth_cfg.x);
    let is_vm = decoded.y > 0.5;
    let m = clamp(decoded.x * PBR_METERS_PER_UNIT, min_f, max_f);
    let diopter = 1.0 / m;

    var w = exp(-r_norm * r_norm * 5.2);
    if idx == 0u {
        w *= 2.5;
    }
    if is_vm {
        w = 0.0;
    }

    s_diopter[idx] = diopter * w;
    s_weight[idx] = w;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
        if idx < stride {
            s_diopter[idx] += s_diopter[idx + stride];
            s_weight[idx] += s_weight[idx + stride];
        }
        workgroupBarrier();
    }

    if idx == 0u {
        let total_w = s_weight[0];
        let prev_diopter = focus_state.focus_diopter;
        let prev_meters = focus_state.focus_meters;

        let invalid_prev = pbr_flag_reset_focus(u) || prev_diopter <= 1.0e-5 || !(prev_diopter == prev_diopter);
        let fallback_diopter = select(prev_diopter, 1.0 / max_f, invalid_prev);
        let raw_target = select(fallback_diopter, s_diopter[0] / max(total_w, 1.0e-5), total_w > 1.0e-5);
        let target_diopter = clamp(raw_target, 1.0 / max_f, 1.0 / min_f);
        var smooth_diopter = target_diopter;
        if !invalid_prev {
            let diff = abs(target_diopter - prev_diopter);
            let deadband = max(u.quality.z, 0.0);
            let move_gain = smoothstep(deadband * 0.5, deadband * 2.0 + 0.002, diff);
            let alpha = clamp(u.focus.x, 0.0, 1.0) * move_gain;
            smooth_diopter = mix(prev_diopter, target_diopter, alpha);
        }

        let focus_meters = clamp(1.0 / max(smooth_diopter, 1.0e-5), min_f, max_f);
        let eff_focus = mix(focus_meters, u.pipboy.z, clamp(u.pipboy.x, 0.0, 1.0));
        let f_eff = pbr_effective_focal(u, u.lens.x, eff_focus);

        focus_state.prev_focus_meters = select(clamp(prev_meters, min_f, max_f), focus_meters, invalid_prev);
        focus_state.focus_meters = focus_meters;
        focus_state.focus_diopter = smooth_diopter;
        focus_state.focus_velocity = select(abs(smooth_diopter - prev_diopter), 0.0, invalid_prev);
        focus_state.target_meters = clamp(1.0 / target_diopter, min_f, max_f);
        focus_state.effective_focal = f_eff;
        focus_state.magnification = f_eff / max(eff_focus - f_eff, 0.05);
        focus_state.pad0 = 0.0;
    }
}
