// AAA PBR DOF Pass 1 (Compute): Half-Res Karis HDR Prefilter, Signed CoC & 2x2 Highlight Extraction.

import nvforever::pbr_dof::pbr_dof_common::{
    PBR_METERS_PER_UNIT, PbrBokehSprite, PbrDofUniforms, PbrFocusData, PbrIndirectArgs,
    pbr_compute_signed_coc, pbr_decode_depth, pbr_expand_hdr, pbr_flag_scatter_enabled,
    pbr_karis_weight, pbr_luma, pbr_uv_to_depth_px,
};

@group(0) @binding(0) var t_source: texture_2d<f32>;
@if(MULTISAMPLED) @group(0) @binding(1) var t_depth: texture_depth_multisampled_2d;
@if(!MULTISAMPLED) @group(0) @binding(1) var t_depth: texture_depth_2d;
@group(0) @binding(2) var s_linear: sampler;
@group(0) @binding(3) var s_point: sampler;
@group(0) @binding(4) var<storage, read> focus_state: PbrFocusData;
@group(0) @binding(5) var i_prefilter: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var i_coc_depth: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var i_hl_mask: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var<storage, read_write> indirect: PbrIndirectArgs;
@group(0) @binding(9) var<storage, read_write> sprites: array<PbrBokehSprite>;
@group(0) @binding(10) var<uniform> u: PbrDofUniforms;

var<workgroup> s_ext_hdr: array<vec4<f32>, 64>;
var<workgroup> s_meta: array<vec4<f32>, 64>;
var<workgroup> s_accepted: array<u32, 16>;

fn sample_raw_depth(uv: vec2<f32>) -> f32 {
    let px = pbr_uv_to_depth_px(u, uv, textureDimensions(t_depth));
    return textureLoad(t_depth, px, 0);
}

@compute @workgroup_size(8, 8, 1)
fn prefilter(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let h = vec2<i32>(gid.xy);
    let lx = lid_v.x;
    let ly = lid_v.y;
    let quad_idx = (ly >> 1u) * 4u + (lx >> 1u);
    let half_w = i32(u.half_res.x + 0.5);
    let half_h = i32(u.half_res.y + 0.5);
    let in_bounds = h.x < half_w && h.y < half_h;

    var out_hdr = vec3<f32>(0.0);
    var out_coc = 0.0;
    var max_near = 0.0;
    var max_far = 0.0;
    var min_depth = 1.0e6;
    var max_depth = 0.0;
    var peak_luma = 0.0;
    var extract_f = 0.0;
    var cand_ext = vec3<f32>(0.0);
    let center_uv = (vec2<f32>(h) + 0.5) * u.half_res.zw;

    if in_bounds {
        let focus_meters = max(focus_state.focus_meters, 0.15);
        let px = u.res.zw;
        let base_uv = (vec2<f32>(h) * 2.0 + 0.5) * px;

        let offs = array<vec2<f32>, 4>(
            vec2<f32>(0.0, 0.0),
            vec2<f32>(px.x, 0.0),
            vec2<f32>(0.0, px.y),
            vec2<f32>(px.x, px.y),
        );

        var c_hdr: array<vec3<f32>, 4>;
        var coc: array<f32, 4>;

        for (var i = 0; i < 4; i++) {
            let suv = clamp(base_uv + offs[i], vec2<f32>(0.0), vec2<f32>(1.0));
            // ViewTarget post_process_write provides linear RGB.
            let lin = max(textureSampleLevel(t_source, s_point, suv, 0.0).rgb, vec3<f32>(0.0));
            c_hdr[i] = pbr_expand_hdr(u, lin);

            let raw = sample_raw_depth(suv);
            let decoded = pbr_decode_depth(raw, u.depth_cfg.x);
            let d_units = decoded.x;
            let is_vm = decoded.y > 0.5;
            let vm_units = decoded.z;
            coc[i] = pbr_compute_signed_coc(u, suv, d_units, is_vm, vm_units, focus_meters);

            let d_m = d_units * PBR_METERS_PER_UNIT;
            max_near = max(max_near, max(-coc[i], 0.0));
            max_far = max(max_far, max(coc[i], 0.0));
            min_depth = min(min_depth, d_m);
            max_depth = max(max_depth, d_m);
            peak_luma = max(peak_luma, pbr_luma(c_hdr[i]));
        }

        var sum_rgb = vec3<f32>(0.0);
        var sum_w = 0.0;
        var sum_coc = 0.0;
        var field_sum = 0.0;

        for (var i = 0; i < 4; i++) {
            let kw = pbr_karis_weight(c_hdr[i]);
            var field_w = 1.0;
            if max_near > 0.5 {
                field_w = 0.25 + clamp(-coc[i] / max(max_near, 1.0), 0.0, 1.0);
            } else if max_far > 0.5 {
                field_w = 0.25 + clamp(coc[i] / max(max_far, 1.0), 0.0, 1.0);
            }
            let w = kw * field_w;
            sum_rgb += c_hdr[i] * w;
            sum_coc += coc[i] * field_w;
            sum_w += w;
            field_sum += field_w;
        }

        out_hdr = sum_rgb / max(sum_w, 1.0e-5);
        out_coc = sum_coc / max(field_sum, 1.0e-5);

        let abs_coc = abs(out_coc);
        let thresh = max(u.hdr.y, 0.25);
        if pbr_flag_scatter_enabled(u) && u.hdr.z > 0.01 && abs_coc >= 2.25 && peak_luma > thresh {
            let ring_scale = u.res.y / 1080.0;
            var neigh_luma = 0.0;
            for (var k = 0; k < 4; k++) {
                let a = f32(k) * 1.5707963 + 0.7853982;
                let d1 = vec2<f32>(cos(a), sin(a)) * (8.0 * ring_scale) * px;
                let d2 = vec2<f32>(cos(a + 0.7853982), sin(a + 0.7853982)) * (16.0 * ring_scale) * px;
                let n1_lin = max(textureSampleLevel(t_source, s_linear, clamp(center_uv + d1, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
                let n2_lin = max(textureSampleLevel(t_source, s_linear, clamp(center_uv + d2, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
                neigh_luma += pbr_luma(pbr_expand_hdr(u, n1_lin)) + pbr_luma(pbr_expand_hdr(u, n2_lin));
            }
            neigh_luma *= 0.125;

            let bright = clamp((peak_luma - thresh) / max(thresh * 0.75, 0.25), 0.0, 1.0);
            let stand_out = clamp((peak_luma - neigh_luma * 1.25) / max(0.32 * peak_luma, 0.06), 0.0, 1.0);
            let coc_gate = smoothstep(2.25, 4.5, abs_coc);
            let ef = bright * stand_out * coc_gate;
            if ef > 0.12 {
                extract_f = ef;
                cand_ext = out_hdr * clamp(ef * 0.85, 0.0, 1.0);
            }
        }
    }

    s_ext_hdr[lid] = vec4<f32>(cand_ext, extract_f);
    s_meta[lid] = vec4<f32>(peak_luma, out_coc, min_depth, select(0.0, 1.0, extract_f > 0.0));
    if lid < 16u {
        s_accepted[lid] = 0u;
    }
    workgroupBarrier();

    if (lx & 1u) == 0u && (ly & 1u) == 0u {
        let base = ly * 8u + lx;
        let ids = array<u32, 4>(base, base + 1u, base + 8u, base + 9u);
        let offs2 = array<vec2<f32>, 4>(
            vec2<f32>(0.0, 0.0),
            vec2<f32>(1.0, 0.0),
            vec2<f32>(0.0, 1.0),
            vec2<f32>(1.0, 1.0),
        );

        var sum_energy = vec3<f32>(0.0);
        var sum_pos = vec2<f32>(0.0);
        var sum_w = 0.0;
        var max_ef = 0.0;
        var best_luma = -1.0;
        var best_coc = 0.0;
        var best_depth = 1.0e6;

        for (var k = 0; k < 4; k++) {
            let eh = s_ext_hdr[ids[k]];
            let mt = s_meta[ids[k]];
            if mt.w > 0.5 {
                let w = max(pbr_luma(eh.rgb), 1.0e-4);
                sum_energy += eh.rgb;
                sum_pos += (vec2<f32>(h) + offs2[k] + 0.5) * w;
                sum_w += w;
                max_ef = max(max_ef, eh.a);
                best_depth = min(best_depth, mt.z);
                if mt.x > best_luma {
                    best_luma = mt.x;
                    best_coc = mt.y;
                }
            }
        }

        if sum_w > 1.0e-4 {
            let max_spr = u32(max(u.quality.y * u.mode.y, 64.0));
            if atomicLoad(&indirect.instance_count) < max_spr {
                let slot = atomicAdd(&indirect.instance_count, 1u);
                if slot < max_spr {
                    let centroid_half = sum_pos / sum_w;
                    var sp: PbrBokehSprite;
                    sp.pos_coc_depth = vec4<f32>(centroid_half, best_coc, best_depth);
                    sp.energy_hi = vec4<f32>(sum_energy * u.hdr.z, max_ef);
                    sp.screen_pad = vec4<f32>(centroid_half * u.half_res.zw, 0.0, 0.0);
                    sprites[slot] = sp;
                    s_accepted[quad_idx] = 1u;
                } else {
                    atomicMin(&indirect.instance_count, max_spr);
                }
            }
        }
    }
    workgroupBarrier();

    if !in_bounds {
        return;
    }

    var hl_vis = 0.0;
    if extract_f > 0.0 && s_accepted[quad_idx] != 0u {
        out_hdr = max(out_hdr - cand_ext, vec3<f32>(0.0));
        hl_vis = extract_f;
    }

    textureStore(i_prefilter, h, vec4<f32>(out_hdr, out_coc));
    textureStore(i_coc_depth, h, vec4<f32>(max_near, max_far, min_depth, max_depth));
    textureStore(i_hl_mask, h, vec4<f32>(hl_vis, 0.0, 0.0, 0.0));
}
