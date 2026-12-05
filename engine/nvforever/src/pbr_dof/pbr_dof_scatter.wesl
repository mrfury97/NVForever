// AAA PBR DOF Pass 3 (Graphics, GPU-Driven Indirect Additive Scatter):
// Expands each extracted HDR highlight sprite into a tight camera-facing quad and rasterizes the
// analytical curved/polygonal aperture diaphragm with cat's-eye clipping, LoCA, spherical aberration,
// onion rings, Fraunhofer diffraction spikes, and foreground occlusion protection.

import nvforever::pbr_dof::pbr_dof_common::{
    PbrBokehSprite, PbrDofUniforms, pbr_aperture_area_factor, pbr_aperture_sdf,
    pbr_bokeh_radial_profile, pbr_diffraction_spike,
};

@group(0) @binding(0) var<storage, read> sprites: array<PbrBokehSprite>;
@group(0) @binding(1) var<uniform> u: PbrDofUniforms;
@group(0) @binding(2) var t_coc_depth: texture_2d<f32>;

struct ScatterVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) energy: vec3<f32>,
    @location(2) @interpolate(flat) coc_full: f32,
    @location(3) @interpolate(flat) depth_m: f32,
    @location(4) @interpolate(flat) highlight: f32,
    @location(5) @interpolate(flat) screen_uv: vec2<f32>,
}

const K_QUAD: array<vec2<f32>, 6> = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
);

@vertex
fn vs_scatter(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> ScatterVarying {
    var out: ScatterVarying;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.local = vec2<f32>(0.0);
    out.energy = vec3<f32>(0.0);
    out.coc_full = 0.0;
    out.depth_m = 0.0;
    out.highlight = 0.0;
    out.screen_uv = vec2<f32>(0.0);

    let max_spr = u32(max(u.quality.y * u.mode.y, 64.0));
    if instance_index >= max_spr {
        return out;
    }

    let s = sprites[instance_index];
    let coc_full = s.pos_coc_depth.z;
    let energy = s.energy_hi.xyz;
    var r_half = abs(coc_full) * 0.5;
    if r_half < 0.75 || dot(energy, vec3<f32>(1.0)) <= 1.0e-5 {
        return out;
    }

    let max_quad_r = max(u.lens.w * 0.55, 8.0);
    r_half = min(r_half, max_quad_r);

    let diff_pad = select(0.0, 0.65, u.hdr.w > 0.05);
    let pad_scale = 1.15 + u.aberrations.y * 0.14 + abs(u.aberrations.w) * 0.25 + diff_pad;
    let corner = K_QUAD[vertex_index % 6u];
    let local = corner * pad_scale;

    let px_pos = s.pos_coc_depth.xy + local * r_half;
    let uv_pos = px_pos * u.half_res.zw;
    // wgpu clip space: +1 is top, -1 is bottom.
    let ndc = vec2<f32>(uv_pos.x * 2.0 - 1.0, 1.0 - uv_pos.y * 2.0);

    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.local = local;
    out.energy = energy;
    out.coc_full = coc_full;
    out.depth_m = s.pos_coc_depth.w;
    out.highlight = s.energy_hi.w;
    out.screen_uv = s.screen_pad.xy;
    return out;
}

@fragment
fn fs_scatter(in: ScatterVarying) -> @location(0) vec4<f32> {
    let r_half = max(abs(in.coc_full) * 0.5, 0.75);
    let aa = 1.0 / max(r_half, 1.25);

    let ca = u.aberrations.y * 0.048;
    let loca_dir = select(-1.0, 1.0, in.coc_full >= 0.0);
    let ch_scale = vec3<f32>(1.0 + loca_dir * ca, 1.0 - loca_dir * ca * 0.25, 1.0 - loca_dir * ca * 0.85);

    var cov = vec3<f32>(0.0);
    if ca > 0.002 {
        let r_sdf = pbr_aperture_sdf(u, in.local * ch_scale.r, in.screen_uv);
        let g_sdf = pbr_aperture_sdf(u, in.local * ch_scale.g, in.screen_uv);
        let b_sdf = pbr_aperture_sdf(u, in.local * ch_scale.b, in.screen_uv);

        let prof_r = pbr_bokeh_radial_profile(u, min(r_sdf.x, 1.0), in.coc_full, r_half * 2.0);
        let prof_g = pbr_bokeh_radial_profile(u, min(g_sdf.x, 1.0), in.coc_full, r_half * 2.0);
        let prof_b = pbr_bokeh_radial_profile(u, min(b_sdf.x, 1.0), in.coc_full, r_half * 2.0);

        cov.r = (1.0 - smoothstep(1.0 - aa, 1.0 + aa, r_sdf.x)) * r_sdf.y * prof_r;
        cov.g = (1.0 - smoothstep(1.0 - aa, 1.0 + aa, g_sdf.x)) * g_sdf.y * prof_g;
        cov.b = (1.0 - smoothstep(1.0 - aa, 1.0 + aa, b_sdf.x)) * b_sdf.y * prof_b;
    } else {
        let g_sdf = pbr_aperture_sdf(u, in.local, in.screen_uv);
        let prof = pbr_bokeh_radial_profile(u, min(g_sdf.x, 1.0), in.coc_full, r_half * 2.0);
        cov = vec3<f32>((1.0 - smoothstep(1.0 - aa, 1.0 + aa, g_sdf.x)) * g_sdf.y * prof);
    }

    let spike = pbr_diffraction_spike(u, in.local, in.highlight);
    let total_shape = cov + vec3<f32>(spike);
    if max(total_shape.r, max(total_shape.g, total_shape.b)) <= 1.0e-4 {
        discard;
    }

    var occ = 1.0;
    if in.coc_full > 0.0 {
        let max_hp = max(vec2<i32>(u.half_res.xy + 0.5) - vec2<i32>(1), vec2<i32>(0));
        let hp = clamp(vec2<i32>(in.position.xy), vec2<i32>(0), max_hp);
        let dst_cd = textureLoad(t_coc_depth, hp, 0);
        let dst_min_d = dst_cd.z;
        let dst_max_coc = max(dst_cd.x, dst_cd.y);
        if dst_min_d < in.depth_m * 0.88 {
            occ = smoothstep(0.4, 2.5, dst_max_coc);
            if occ <= 0.002 {
                discard;
            }
        }
    }

    let area_px = max(pbr_aperture_area_factor(u) * r_half * r_half, 1.0);
    let out_color = min((in.energy * total_shape) * (occ / area_px), vec3<f32>(64.0));
    return vec4<f32>(out_color, occ * clamp(max(cov.r, max(cov.g, cov.b)), 0.0, 1.0));
}
