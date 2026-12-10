//! Runtime-compiled WGSL compute shaders for Two-Level Radiance Caching GI-1.0:
//! 1. `prepare_wgsl(multisampled)` - Half-res depth downsample + edge-preserving world normal
//! 2. `probes_place_wgsl()` - 8x8 half-res tile placement + temporal probe reprojection
//! 3. `trace_wgsl(vertex_return)` - Warp-packed ray trace + SHaRC skip + temporal probe accum
//! 4. `hash_resolve_wgsl()` - Lock-free SHaRC fixed-point resolve + 120-frame LRU eviction
//! 5. `probe_filter_wgsl()` - 3x3 bilateral probe-to-probe spatial filter
//! 6. `resolve_wgsl()` - Seam-free C1 probe L0/L1 SH + bilinear temporal history + debug views
//! 7. `denoise_wgsl()` - Separable 5-tap edge-stopping bilateral filter (H+V x 2)
//! 8. `history_copy_wgsl()` - Exposure-normalized half-res HDR history copy for multi-bounce

/// Number of slots in the Level-2 world-space SHaRC hash table (`2^18`, ~16 MB total across accum+resolved).
pub const SHARC_CAPACITY: u32 = 262_144;

const COMMON_UNIFORMS: &str = r#"
struct GiSceneUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_rad: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    dims: vec4<f32>,
    counts: vec4<f32>,
    settings: vec4<f32>,
    render_params: vec4<f32>,
    sky_params: vec4<f32>,
};

struct GiInstanceGpu {
    albedo_roughness: vec4<f32>,
    emissive_metallic: vec4<f32>,
};

struct GiLightGpu {
    pos_range: vec4<f32>,
    color_type: vec4<f32>,
    dir_outer: vec4<f32>,
    spot_params: vec4<f32>,
};

struct ScreenProbe {
    pos_depth: vec4<f32>,
    normal_pixel: vec4<f32>,
    sh0: vec4<f32>,
    sh_x: vec4<f32>,
    sh_y: vec4<f32>,
    sh_z: vec4<f32>,
};

struct SharcAccum {
    key_lo: atomic<u32>,
    key_hi: atomic<u32>,
    r_fp: atomic<u32>,
    g_fp: atomic<u32>,
    b_fp: atomic<u32>,
    count: atomic<u32>,
    frame: atomic<u32>,
    _pad: u32,
};

struct SharcResolved {
    key_lo: u32,
    key_hi: u32,
    rad_r: f32,
    rad_g: f32,
    rad_b: f32,
    last_frame: u32,
    samples: u32,
    _pad: u32,
};

const SHARC_CAPACITY: u32 = 262144u;
const SHARC_MASK: u32 = 262143u;
const SHARC_SCALE: f32 = 1024.0;
const PI: f32 = 3.14159265359;

fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let l1 = abs(n_in.x) + abs(n_in.y) + abs(n_in.z);
    var n = select(vec3<f32>(0.0, 1.0, 0.0), n_in / max(l1, 1e-6), l1 > 1e-6);
    if n.z < 0.0 {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return n.xy;
}

fn oct_decode(f: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn reconstruct_world(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let w = inv_vp * ndc;
    return w.xyz / select(1.0, w.w, abs(w.w) > 1e-7);
}

fn sharc_normal_bin(n: vec3<f32>) -> u32 {
    let a = abs(n);
    if a.x >= a.y && a.x >= a.z {
        return select(1u, 0u, n.x >= 0.0);
    } else if a.y >= a.z {
        return select(3u, 2u, n.y >= 0.0);
    }
    return select(5u, 4u, n.z >= 0.0);
}

fn sharc_quantize_key(pos: vec3<f32>, n: vec3<f32>, cam_pos: vec3<f32>, cell0: f32) -> vec2<u32> {
    let dist = length(pos - cam_pos);
    let base = max(cell0, 8.0);
    let lod = clamp(u32(floor(max(0.0, log2(max(dist / (base * 24.0), 1.0))))), 0u, 7u);
    let voxel = base * exp2(f32(lod));
    let q = vec3<i32>(floor(pos / voxel));
    let ux = bitcast<u32>(q.x) & 0xFFFFFu;
    let uy = bitcast<u32>(q.y) & 0xFFFFFu;
    let uz = bitcast<u32>(q.z) & 0xFFFFFu;
    let nb = sharc_normal_bin(n) & 0x7u;
    // Key packed into 64 bits: bit 0 of key_lo forced to 1u so key_lo == 0u means empty slot.
    let h0 = ((ux * 73856093u) ^ (uy * 19349663u) ^ (uz * 83492791u) ^ (lod * 2654435761u) ^ (nb * 40503u)) | 1u;
    let h1 = (((ux & 0xFFFFu) << 16u) ^ (uy & 0xFFFFu) ^ ((uz & 0xFFFu) << 8u) ^ ((lod & 0x7u) << 3u) ^ nb) | 1u;
    return vec2<u32>(h0, h1);
}

fn sharc_hash(key: vec2<u32>) -> u32 {
    var h = key.x * 0x9E3779B9u ^ key.y * 0x85EBCA6Bu;
    h ^= h >> 16u;
    h *= 0x7FEB352Du;
    h ^= h >> 15u;
    return h & SHARC_MASK;
}

fn pcg_hash(v_in: u32) -> u32 {
    var state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_hash(*seed);
    return f32(*seed) / 4294967296.0;
}

fn gi_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}
"#;

pub fn prepare_wgsl(multisampled: bool) -> String {
    let depth_binding = if multisampled {
        "@group(0) @binding(1) var depth_tex: texture_depth_multisampled_2d;"
    } else {
        "@group(0) @binding(1) var depth_tex: texture_depth_2d;"
    };
    let load_expr = "textureLoad(depth_tex, clamp(c, vec2<i32>(0), full_max), 0)";
    format!(
        r#"{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
{depth_binding}
@group(0) @binding(2) var half_depth_out: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var half_normal_out: texture_storage_2d<rgba16float, write>;

fn load_full_depth(c: vec2<i32>, full_max: vec2<i32>) -> f32 {{
    return {load_expr};
}}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let half_dim = vec2<u32>(u32(max(u.dims.x, 1.0)), u32(max(u.dims.y, 1.0)));
    if gid.x >= half_dim.x || gid.y >= half_dim.y {{
        return;
    }}
    let full_dim = vec2<i32>(i32(max(u.dims.z, 1.0)), i32(max(u.dims.w, 1.0)));
    let full_max = max(full_dim - vec2<i32>(1), vec2<i32>(0));
    let full_c = clamp(vec2<i32>(gid.xy) * 2, vec2<i32>(0), full_max);
    let d0 = load_full_depth(full_c, full_max);
    textureStore(half_depth_out, vec2<i32>(gid.xy), vec4<f32>(d0, 0.0, 0.0, 0.0));

    if d0 <= 1e-6 {{
        textureStore(half_normal_out, vec2<i32>(gid.xy), vec4<f32>(2.0, 2.0, 0.0, 0.0));
        return;
    }}

    let inv_full = 1.0 / max(u.dims.zw, vec2<f32>(1.0));
    let uv0 = (vec2<f32>(full_c) + 0.5) * inv_full;
    let p0 = reconstruct_world(uv0, d0, u.inv_view_proj);

    let dl = load_full_depth(full_c + vec2<i32>(-2, 0), full_max);
    let dr = load_full_depth(full_c + vec2<i32>(2, 0), full_max);
    let du = load_full_depth(full_c + vec2<i32>(0, -2), full_max);
    let dd = load_full_depth(full_c + vec2<i32>(0, 2), full_max);

    var dx = vec3<f32>(1.0, 0.0, 0.0);
    if dl > 1e-6 && dr > 1e-6 {{
        let pl = reconstruct_world((vec2<f32>(full_c + vec2<i32>(-2, 0)) + 0.5) * inv_full, dl, u.inv_view_proj) - p0;
        let pr = p0 - reconstruct_world((vec2<f32>(full_c + vec2<i32>(2, 0)) + 0.5) * inv_full, dr, u.inv_view_proj);
        dx = select(-pl, -pr, dot(pr, pr) < dot(pl, pl));
    }} else if dr > 1e-6 {{
        dx = reconstruct_world((vec2<f32>(full_c + vec2<i32>(2, 0)) + 0.5) * inv_full, dr, u.inv_view_proj) - p0;
    }} else if dl > 1e-6 {{
        dx = p0 - reconstruct_world((vec2<f32>(full_c + vec2<i32>(-2, 0)) + 0.5) * inv_full, dl, u.inv_view_proj);
    }}

    var dy = vec3<f32>(0.0, 1.0, 0.0);
    if du > 1e-6 && dd > 1e-6 {{
        let pu = reconstruct_world((vec2<f32>(full_c + vec2<i32>(0, -2)) + 0.5) * inv_full, du, u.inv_view_proj) - p0;
        let pd = p0 - reconstruct_world((vec2<f32>(full_c + vec2<i32>(0, 2)) + 0.5) * inv_full, dd, u.inv_view_proj);
        dy = select(pu, pd, dot(pd, pd) < dot(pu, pu));
    }} else if du > 1e-6 {{
        dy = reconstruct_world((vec2<f32>(full_c + vec2<i32>(0, -2)) + 0.5) * inv_full, du, u.inv_view_proj) - p0;
    }} else if dd > 1e-6 {{
        dy = p0 - reconstruct_world((vec2<f32>(full_c + vec2<i32>(0, 2)) + 0.5) * inv_full, dd, u.inv_view_proj);
    }}

    var n = cross(dx, dy);
    if dot(n, n) < 1e-12 {{
        n = normalize(u.cam_pos.xyz - p0);
    }} else {{
        n = normalize(n);
        if dot(n, u.cam_pos.xyz - p0) < 0.0 {{
            n = -n;
        }}
    }}
    let oct = oct_encode(n);
    textureStore(half_normal_out, vec2<i32>(gid.xy), vec4<f32>(oct, p0.x, p0.y));
}}
"#
    )
}

pub fn probes_place_wgsl() -> String {
    format!(
        r#"{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
@group(0) @binding(1) var half_depth: texture_2d<f32>;
@group(0) @binding(2) var half_normal: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> probes_prev: array<ScreenProbe>;
@group(0) @binding(4) var<storage, read_write> probes_cur: array<ScreenProbe>;
@group(0) @binding(5) var motion_tex: texture_2d<f32>;

var<workgroup> wg_best_score: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {{
    if lidx == 0u {{
        atomicStore(&wg_best_score, 0xFFFFFFFFu);
    }}
    workgroupBarrier();

    let half_dim = vec2<u32>(u32(max(u.dims.x, 1.0)), u32(max(u.dims.y, 1.0)));
    let p_coord = wid.xy * 8u + lid.xy;
    var valid = p_coord.x < half_dim.x && p_coord.y < half_dim.y;
    var d = 0.0;
    if valid {{
        d = textureLoad(half_depth, vec2<i32>(p_coord), 0).x;
        valid = d > 1e-6;
    }}

    // Tight 2x2 center jitter inside each 8x8 tile for stable temporal coverage.
    let frame = u32(max(u.counts.z, 0.0));
    let jx = i32(pcg_hash(frame + wid.x * 17u) & 1u) + 3;
    let jy = i32(pcg_hash(frame * 7u + wid.y * 31u) & 1u) + 3;
    let dist_score = u32(abs(i32(lid.x) - jx) + abs(i32(lid.y) - jy));

    if valid {{
        let packed = (dist_score << 8u) | (lidx & 0xFFu);
        atomicMin(&wg_best_score, packed);
    }}
    workgroupBarrier();

    let best = atomicLoad(&wg_best_score);
    let cols = i32(max(u.counts.x, 1.0));
    let rows = i32(max(u.counts.y, 1.0));
    let probe_idx = wid.y * u32(cols) + wid.x;

    if best == 0xFFFFFFFFu {{
        if lidx == 0u {{
            probes_cur[probe_idx].pos_depth = vec4<f32>(0.0);
            probes_cur[probe_idx].normal_pixel = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            probes_cur[probe_idx].sh0 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            probes_cur[probe_idx].sh_x = vec4<f32>(0.0);
            probes_cur[probe_idx].sh_y = vec4<f32>(0.0);
            probes_cur[probe_idx].sh_z = vec4<f32>(0.0);
        }}
        return;
    }}

    if lidx == (best & 0xFFu) {{
        let oct = textureLoad(half_normal, vec2<i32>(p_coord), 0).xy;
        let n = oct_decode(oct);
        let uv = (vec2<f32>(p_coord) + 0.5) / max(u.dims.xy, vec2<f32>(1.0));
        let world_pos = reconstruct_world(uv, d, u.inv_view_proj);
        let cam_dist = length(world_pos - u.cam_pos.xyz);
        // Local offset inside tile fits in 0..119 (exact in f32, no >255 precision loss).
        let packed_local = f32((lid.x & 7u) | ((lid.y & 7u) << 4u));

        // Reproject into previous frame's 3x3 probe neighborhood to retain temporal SH radiance.
        var rep_sh0 = vec4<f32>(0.0);
        var rep_shx = vec3<f32>(0.0);
        var rep_shy = vec3<f32>(0.0);
        var rep_shz = vec3<f32>(0.0);
        var rep_hist = 0.0;
        var sum_w = 0.0;

        if u.cam_pos.w > 0.5 {{
            var p_uv = vec2<f32>(-1.0);
            var valid_prev = false;
            if u.sky_params.z > 0.5 {{
                let mv_dim = vec2<i32>(textureDimensions(motion_tex));
                let mv_c = clamp(vec2<i32>(uv * vec2<f32>(mv_dim)), vec2<i32>(0), max(mv_dim - vec2<i32>(1), vec2<i32>(0)));
                let mv = textureLoad(motion_tex, mv_c, 0).xy;
                if all(mv == mv) {{
                    p_uv = uv - mv;
                    valid_prev = p_uv.x > 0.002 && p_uv.x < 0.998 && p_uv.y > 0.002 && p_uv.y < 0.998;
                }}
            }} else {{
                let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
                if prev_clip.w > 1e-4 {{
                    let p_ndc = prev_clip.xyz / prev_clip.w;
                    p_uv = vec2<f32>(p_ndc.x * 0.5 + 0.5, 0.5 - p_ndc.y * 0.5);
                    valid_prev = p_uv.x > 0.002 && p_uv.x < 0.998 && p_uv.y > 0.002 && p_uv.y < 0.998 && p_ndc.z > 1e-5;
                }}
            }}
            if valid_prev {{
                let prev_px = p_uv * u.dims.xy;
                let pt = vec2<i32>(floor(prev_px / 8.0));
                let plane_sigma = max(cam_dist * 0.07, 22.0);
                let dist_sigma = max(cam_dist * 0.22, 88.0);
                for (var dy = -1; dy <= 1; dy = dy + 1) {{
                    for (var dx = -1; dx <= 1; dx = dx + 1) {{
                        let tx = clamp(pt.x + dx, 0, cols - 1);
                        let ty = clamp(pt.y + dy, 0, rows - 1);
                        let pr = probes_prev[u32(ty * cols + tx)];
                        if pr.pos_depth.w <= 1e-6 || pr.sh_x.a <= 0.0 {{
                            continue;
                        }}
                        let n_dot = dot(pr.normal_pixel.xyz, n);
                        if n_dot < 0.72 {{
                            continue;
                        }}
                        let delta_p = pr.pos_depth.xyz - world_pos;
                        let plane_d = abs(dot(delta_p, n));
                        let world_d = length(delta_p);
                        let w_norm = n_dot * n_dot * n_dot * n_dot;
                        let w = exp(-plane_d / plane_sigma) * exp(-world_d / dist_sigma) * w_norm;
                        if w > 1e-5 {{
                            rep_sh0 += pr.sh0 * w;
                            rep_shx += pr.sh_x.rgb * w;
                            rep_shy += pr.sh_y.rgb * w;
                            rep_shz += pr.sh_z.rgb * w;
                            rep_hist += pr.sh_x.a * w;
                            sum_w += w;
                        }}
                    }}
                }}
            }}
        }}

        var hist_frames = 0.0;
        if sum_w > 1e-5 {{
            let inv_w = 1.0 / sum_w;
            rep_sh0 *= inv_w;
            rep_shx *= inv_w;
            rep_shy *= inv_w;
            rep_shz *= inv_w;
            hist_frames = clamp(rep_hist * inv_w, 0.0, 16.0);
        }}

        let ray_count = u32(max(u.settings.x, 1.0));
        let should_trace = hist_frames < 2.0 || ray_count >= 32u || ((wid.x + wid.y + frame) & 1u) == 0u;

        probes_cur[probe_idx].pos_depth = vec4<f32>(world_pos, d);
        probes_cur[probe_idx].normal_pixel = vec4<f32>(n, packed_local);
        probes_cur[probe_idx].sh0 = rep_sh0;
        probes_cur[probe_idx].sh_x = vec4<f32>(rep_shx, hist_frames);
        probes_cur[probe_idx].sh_y = vec4<f32>(rep_shy, 1.0);
        probes_cur[probe_idx].sh_z = vec4<f32>(rep_shz, select(0.0, 1.0, should_trace));
    }}
}}
"#
    )
}

pub fn trace_wgsl(vertex_return: bool) -> String {
    let (enable_ext, as_decl, rq_decl, normal_logic) = if vertex_return {
        (
            "enable wgpu_ray_query;\nenable wgpu_ray_query_vertex_return;",
            "@group(0) @binding(1) var world_tlas: acceleration_structure<vertex_return>;",
            "var rq: ray_query<vertex_return>;\n    var sq: ray_query<vertex_return>;",
            r#"let verts = getCommittedHitVertexPositions(&rq);
        let p0 = hit.object_to_world * vec4<f32>(verts[0], 1.0);
        let p1 = hit.object_to_world * vec4<f32>(verts[1], 1.0);
        let p2 = hit.object_to_world * vec4<f32>(verts[2], 1.0);
        let tri_e = cross(p1 - p0, p2 - p0);
        if dot(tri_e, tri_e) > 1e-10 {
            hit_n = normalize(tri_e);
            if !hit.front_face {
                hit_n = -hit_n;
            }
            if dot(hit_n, ray_dir) > 0.0 {
                hit_n = -hit_n;
            }
        }"#,
        )
    } else {
        (
            "enable wgpu_ray_query;",
            "@group(0) @binding(1) var world_tlas: acceleration_structure;",
            "var rq: ray_query;\n    var sq: ray_query;",
            "",
        )
    };

    format!(
        r#"{enable_ext}
{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
{as_decl}
@group(0) @binding(2) var<storage, read> instances: array<GiInstanceGpu>;
@group(0) @binding(3) var<storage, read> lights: array<GiLightGpu>;
@group(0) @binding(4) var<storage, read_write> probes: array<ScreenProbe>;
@group(0) @binding(5) var<storage, read_write> sharc_accum: array<SharcAccum>;
@group(0) @binding(6) var<storage, read> sharc_resolved: array<SharcResolved>;
@group(0) @binding(7) var prev_hdr: texture_2d<f32>;
@group(0) @binding(8) var prev_depth: texture_2d<f32>;

struct GiSunVisibility {{
    cloud_uv: vec4<f32>,
    cloud: vec4<f32>,
    terrain_uv: vec4<f32>,
    terrain: vec4<f32>,
    mode: vec4<u32>,
}};
@group(0) @binding(9) var<uniform> sun_vis: GiSunVisibility;
@group(0) @binding(10) var sun_cloud_tex: texture_2d<f32>;
@group(0) @binding(11) var sun_terrain_tex: texture_2d<f32>;
@group(0) @binding(12) var sun_cloud_sampler: sampler;

var<workgroup> wg_r: array<vec4<f32>, 32>;
var<workgroup> wg_shx: array<vec3<f32>, 32>;
var<workgroup> wg_shy: array<vec3<f32>, 32>;
var<workgroup> wg_shz: array<vec3<f32>, 32>;

const ATMO_RE: f32 = 6360.0;
const ATMO_RA: f32 = 6460.0;
const ATMO_H0: f32 = 1.1;
const ATMO_HR: f32 = 8.0;
const ATMO_HM: f32 = 1.2;
const ATMO_SUN_IRRADIANCE: f32 = 8.2;
const BETA_R: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.100e-3);
const BETA_O: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);

const GI_TERRAIN_PENUMBRA: f32 = 0.01;
const GI_TERRAIN_SOFT_MIN: f32 = 0.25;
const GI_TERRAIN_SOFT_TEXELS: f32 = 0.5;
const GI_TERRAIN_TAN_MAX: f32 = 1.0;
const GI_TERRAIN_BIAS_RELIEF: f32 = 2.0;
const GI_TERRAIN_BIAS_MIN: f32 = 16.0;
const GI_TERRAIN_EDGE_TEXELS: f32 = 4.0;

fn gi_ray_sphere_exit(r: f32, mu: f32, rad: f32) -> f32 {{
    let disc = max(r * r * (mu * mu - 1.0) + rad * rad, 0.0);
    return max(-r * mu + sqrt(disc), 0.0);
}}

fn gi_physical_sun_transmittance(r: f32, mu_s: f32, beta_m_ext: f32) -> vec3<f32> {{
    var earth_vis = 1.0;
    if mu_s < 0.0 {{
        let min_r = r * sqrt(max(1.0 - mu_s * mu_s, 0.0));
        earth_vis = smoothstep(ATMO_RE - 6.0, ATMO_RE + 1.0, min_r);
        if earth_vis <= 1e-4 {{
            return vec3<f32>(0.0);
        }}
    }}
    let t_max = gi_ray_sphere_exit(r, mu_s, ATMO_RA);
    var od_r = 0.0;
    var od_m = 0.0;
    var od_o = 0.0;
    var prev_t = 0.0;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {{
        let f_u = f32(j + 1u) / 4.0;
        let cur_t = t_max * f_u * f_u;
        let dt = cur_t - prev_t;
        let mid_t = 0.5 * (prev_t + cur_t);
        prev_t = cur_t;
        let h = max(sqrt(max(r * r + mid_t * mid_t + 2.0 * r * mid_t * mu_s, 0.0)) - ATMO_RE, 0.0);
        od_r += exp(-h / ATMO_HR) * dt;
        od_m += exp(-h / ATMO_HM) * dt;
        od_o += max(0.0, 1.0 - abs(h - 25.0) / 15.0) * dt;
    }}
    let tau = BETA_R * od_r + vec3<f32>(beta_m_ext * od_m) + BETA_O * od_o;
    return exp(-tau) * earth_vis;
}}

fn gi_eval_physical_sky(dir: vec3<f32>, sun_dir_in: vec3<f32>, clearness: f32) -> vec3<f32> {{
    let d = normalize(dir);
    let s = normalize(sun_dir_in);
    let c_clamped = clamp(clearness, 0.0, 1.0);
    var d_sky = d;
    if d.y < 0.004 {{
        let h2 = d.x * d.x + d.z * d.z;
        let h_dir = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(d.x, 0.0, d.z) * inverseSqrt(max(h2, 1e-8)), h2 > 1e-8);
        d_sky = normalize(h_dir + vec3<f32>(0.0, 0.004, 0.0));
    }}
    let mu_v = max(d_sky.y, 0.004);
    let cos_t = clamp(dot(d_sky, s), -1.0, 1.0);

    let beta_m_s = mix(14.0e-3, 3.996e-3, c_clamped);
    let beta_m_e = beta_m_s * 1.11;
    let phase_r = (3.0 / (16.0 * PI)) * (1.0 + cos_t * cos_t);
    let g = 0.68 + 0.14 * c_clamped;
    let hg_d = max(1.0 + g * g - 2.0 * g * cos_t, 0.025);
    let phase_m = (3.0 / (8.0 * PI)) * ((1.0 - g * g) * (1.0 + cos_t * cos_t)) / ((2.0 + g * g) * hg_d * sqrt(hg_d));

    let r0 = ATMO_RE + ATMO_H0;
    let t_max = gi_ray_sphere_exit(r0, mu_v, ATMO_RA);
    var accum = vec3<f32>(0.0);
    var trans_v = vec3<f32>(1.0);
    var prev_t = 0.0;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {{
        let f_u = f32(i + 1u) / 4.0;
        let cur_t = t_max * f_u * f_u;
        let dt = cur_t - prev_t;
        let mid_t = 0.5 * (prev_t + cur_t);
        prev_t = cur_t;
        let p = vec3<f32>(d_sky.x * mid_t, r0 + d_sky.y * mid_t, d_sky.z * mid_t);
        let r = length(p);
        let h = max(r - ATMO_RE, 0.0);
        let rho_r = exp(-h / ATMO_HR);
        let rho_m = exp(-h / ATMO_HM);
        let rho_o = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
        let mu_s = clamp(dot(p, s) / max(r, 1.0), -1.0, 1.0);
        let t_sun = gi_physical_sun_transmittance(r, mu_s, beta_m_e);
        let ext = BETA_R * rho_r + vec3<f32>(beta_m_e * rho_m) + BETA_O * rho_o;
        let step_t = exp(-ext * dt);
        let ms_sun = smoothstep(-0.10, 0.20, mu_s);
        let scat = BETA_R * (rho_r * phase_r) + vec3<f32>(beta_m_s * rho_m * phase_m);
        let ms = (BETA_R * rho_r + vec3<f32>(beta_m_s * rho_m)) * (0.022 / (4.0 * PI) * ms_sun);
        let s_tot = t_sun * scat + ms;
        let integ = (s_tot - s_tot * step_t) / max(ext, vec3<f32>(1e-6));
        accum += trans_v * integ;
        trans_v *= step_t;
    }}

    let night_factor = 1.0 - mu_v;
    let night = vec3<f32>(0.0007, 0.0016, 0.0040) * (0.6 + 0.5 * night_factor * night_factor);
    var sky_col = accum * ATMO_SUN_IRRADIANCE + night;
    if d.y < 0.0 {{
        let ground_tint = smoothstep(0.0, 0.15, -d.y);
        sky_col = mix(sky_col, sky_col * vec3<f32>(0.30, 0.24, 0.17), ground_tint);
    }}
    return sky_col;
}}

fn gi_eval_sky_radiance(ray_dir: vec3<f32>) -> vec3<f32> {{
    if u.sky_zenith.w > 0.5 {{
        return vec3<f32>(0.0);
    }}
    let weather_sky = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, pow(clamp(ray_dir.y, 0.0, 1.0), 0.6));
    let clearness = u.sky_params.x;
    if clearness > 0.05 && u.sky_params.y > 1e-5 {{
        let phys = gi_eval_physical_sky(ray_dir, u.sun_dir.xyz, clearness) * u.sky_params.y;
        let cap = max(gi_luma(u.sky_horizon.rgb + u.sky_zenith.rgb) * 3.0, 1.5);
        let phys_clamped = phys / max(1.0, gi_luma(phys) / cap);
        let phys_w = smoothstep(0.10, 0.85, clearness);
        return mix(weather_sky, phys_clamped, phys_w);
    }}
    return weather_sky;
}}

fn gi_cloud_visibility(p: vec3<f32>, l: vec3<f32>) -> f32 {{
    if (sun_vis.mode.x & 1u) == 0u {{
        return 1.0;
    }}
    let height = sun_vis.cloud.x;
    let up = l.y;
    if up <= sun_vis.cloud.z || p.y >= height {{
        return 1.0;
    }}
    let hit_xz = p.xz + l.xz * ((height - p.y) / up);
    let c_uv = hit_xz * sun_vis.cloud_uv.xy + sun_vis.cloud_uv.zw;
    let tr = textureSampleLevel(sun_cloud_tex, sun_cloud_sampler, c_uv, 0.0).r;
    let k = clamp(1.0 - sun_vis.cloud.y * (1.0 - tr), 0.0, 1.0);
    return mix(1.0, k, smoothstep(sun_vis.cloud.z, sun_vis.cloud.w, up));
}}

fn gi_terrain_lit(s: vec4<f32>, y: f32, extra: f32, texel: f32) -> f32 {{
    let band = max(s.g * GI_TERRAIN_PENUMBRA, GI_TERRAIN_SOFT_MIN * texel) + extra;
    let t = clamp((y - s.r) / band + 1.0, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}}

fn gi_terrain_visibility(p: vec3<f32>, l: vec3<f32>) -> f32 {{
    if (sun_vis.mode.x & 2u) == 0u {{
        return 1.0;
    }}
    let texel = sun_vis.terrain.z;
    let side = sun_vis.terrain.w;
    if side < 1.0 {{
        return 1.0;
    }}
    let x = (p.xz * sun_vis.terrain_uv.xy + sun_vis.terrain_uv.zw) * side;
    let inside = min(min(x.x, side - x.x), min(x.y, side - x.y));
    let e = clamp(inside / GI_TERRAIN_EDGE_TEXELS, 0.0, 1.0);
    let edge = e * e * (3.0 - 2.0 * e);
    if edge <= 0.0 {{
        return 1.0;
    }}
    let c = x - vec2<f32>(0.5, 0.5);
    let base = floor(c);
    let f = c - base;
    let last = vec2<i32>(i32(side) - 1, i32(side) - 1);
    let i0 = clamp(vec2<i32>(base), vec2<i32>(0, 0), last);
    let i1 = clamp(vec2<i32>(base) + vec2<i32>(1, 1), vec2<i32>(0, 0), last);
    let t00 = textureLoad(sun_terrain_tex, i0, 0);
    let t10 = textureLoad(sun_terrain_tex, vec2<i32>(i1.x, i0.y), 0);
    let t01 = textureLoad(sun_terrain_tex, vec2<i32>(i0.x, i1.y), 0);
    let t11 = textureLoad(sun_terrain_tex, i1, 0);
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;
    let relief = w00 * t00.b + w10 * t10.b + w01 * t01.b + w11 * t11.b;
    let y = p.y + GI_TERRAIN_BIAS_MIN + GI_TERRAIN_BIAS_RELIEF * relief;
    let tan_e = clamp(l.y / max(length(l.xz), 1.0e-4), 0.0, GI_TERRAIN_TAN_MAX);
    let extra = GI_TERRAIN_SOFT_TEXELS * texel * tan_e;
    let lit = w00 * gi_terrain_lit(t00, y, extra, texel)
        + w10 * gi_terrain_lit(t10, y, extra, texel)
        + w01 * gi_terrain_lit(t01, y, extra, texel)
        + w11 * gi_terrain_lit(t11, y, extra, texel);
    return mix(1.0, lit, edge);
}}

fn cosine_hemisphere(u1: f32, u2: f32, n: vec3<f32>) -> vec3<f32> {{
    let phi = 2.0 * PI * u1;
    let r = sqrt(clamp(u2, 0.0, 1.0));
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - r * r));
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}}

fn sharc_lookup_with_samples(pos: vec3<f32>, n: vec3<f32>, cur_frame: u32) -> vec4<f32> {{
    let key = sharc_quantize_key(pos, n, u.cam_pos.xyz, u.settings.z);
    let base = sharc_hash(key);
    for (var i = 0u; i < 4u; i = i + 1u) {{
        let slot = (base + i) & SHARC_MASK;
        let entry = sharc_resolved[slot];
        if entry.key_lo == key.x && entry.key_hi == key.y && (cur_frame - entry.last_frame) <= 120u {{
            return vec4<f32>(entry.rad_r, entry.rad_g, entry.rad_b, f32(entry.samples));
        }}
    }}
    return vec4<f32>(0.0);
}}

fn sharc_insert(pos: vec3<f32>, n: vec3<f32>, rad: vec3<f32>, cur_frame: u32) {{
    let key = sharc_quantize_key(pos, n, u.cam_pos.xyz, u.settings.z);
    let base = sharc_hash(key);
    let q_rad = vec3<u32>(clamp(rad * SHARC_SCALE, vec3<f32>(0.0), vec3<f32>(65535.0)));
    for (var i = 0u; i < 4u; i = i + 1u) {{
        let slot = (base + i) & SHARC_MASK;
        let cur = atomicLoad(&sharc_accum[slot].key_lo);
        let kh = atomicLoad(&sharc_accum[slot].key_hi);
        if cur == key.x && kh == key.y {{
            atomicAdd(&sharc_accum[slot].r_fp, q_rad.x);
            atomicAdd(&sharc_accum[slot].g_fp, q_rad.y);
            atomicAdd(&sharc_accum[slot].b_fp, q_rad.z);
            atomicAdd(&sharc_accum[slot].count, 1u);
            atomicStore(&sharc_accum[slot].frame, cur_frame);
            return;
        }}
        if cur == 0u {{
            let ex = atomicCompareExchangeWeak(&sharc_accum[slot].key_lo, 0u, key.x);
            if ex.exchanged {{
                atomicStore(&sharc_accum[slot].key_hi, key.y);
                atomicAdd(&sharc_accum[slot].r_fp, q_rad.x);
                atomicAdd(&sharc_accum[slot].g_fp, q_rad.y);
                atomicAdd(&sharc_accum[slot].b_fp, q_rad.z);
                atomicAdd(&sharc_accum[slot].count, 1u);
                atomicStore(&sharc_accum[slot].frame, cur_frame);
                return;
            }}
        }}
    }}
}}

fn eval_local_lights(hit_pos: vec3<f32>, hit_n: vec3<f32>, light_count: u32) -> vec3<f32> {{
    var sum = vec3<f32>(0.0);
    let max_l = min(light_count, 32u);
    for (var i = 0u; i < max_l; i = i + 1u) {{
        let l = lights[i];
        let to_l = l.pos_range.xyz - hit_pos;
        let d2 = dot(to_l, to_l);
        let r2 = l.pos_range.w * l.pos_range.w;
        if d2 >= r2 || d2 < 1e-4 {{
            continue;
        }}
        let dist = sqrt(d2);
        let l_dir = to_l / dist;
        let ndl = max(dot(hit_n, l_dir), 0.0);
        if ndl <= 0.0 {{
            continue;
        }}
        var spot_atten = 1.0;
        if l.color_type.w > 0.5 {{
            let cos_a = dot(-l_dir, l.dir_outer.xyz);
            spot_atten = clamp((cos_a - l.dir_outer.w) / max(l.spot_params.x - l.dir_outer.w, 1e-4), 0.0, 1.0);
        }}
        let win = max(0.0, 1.0 - (d2 / r2) * (d2 / r2));
        let atten = (win * win) / max(d2, 400.0);
        sum += l.color_type.xyz * (atten * spot_atten * ndl);
    }}
    return sum;
}}

@compute @workgroup_size(32, 1, 1)
fn cs_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {{
    // Declare all ray queries at function scope, outside any loop or conditional block.
    {rq_decl}

    let ray_count = clamp(u32(max(u.settings.x, 1.0)), 1u, 32u);
    let probes_per_wg = max(32u / ray_count, 1u);
    let local_probe = lidx / ray_count;
    let ray_idx = lidx % ray_count;

    // Same-parity packing: workgroups alternate even/odd probe columns so a full
    // 32-thread warp stays busy (e.g. 4 probes x 8 rays = 32 active lanes) and can skip
    // checkerboard inactive probes cleanly without losing occupancy.
    let parity = wid.x & 1u;
    let group_in_parity = wid.x >> 1u;
    let col = (group_in_parity * probes_per_wg + local_probe) * 2u + parity;
    let row = wid.y;
    let cols = u32(max(u.counts.x, 1.0));
    let rows = u32(max(u.counts.y, 1.0));
    let in_bounds = col < cols && row < rows && local_probe < probes_per_wg;
    let probe_idx = select(0u, row * cols + col, in_bounds);
    let probe = probes[probe_idx];
    let cur_frame = u32(max(u.counts.z, 0.0));
    let is_active = in_bounds && probe.pos_depth.w > 1e-6 && probe.sh_z.a > 0.5;

    var rad = vec3<f32>(0.0);
    var sky_vis = 0.0;
    var ray_dir = probe.normal_pixel.xyz;

    if is_active {{
        let origin_p = probe.pos_depth.xyz;
        let n = normalize(probe.normal_pixel.xyz);
        let cam_dist = length(origin_p - u.cam_pos.xyz);
        let bias = clamp(cam_dist * 0.0025, 1.5, 24.0);
        let ray_origin = origin_p + n * bias;

        // Stratified Fibonacci-like jitter per ray slot + temporal frame permutation.
        var seed = pcg_hash(probe_idx * 97u + ray_idx * 193u + cur_frame * 1237u);
        let u1 = (f32(ray_idx) + rand01(&seed)) / f32(ray_count);
        let u2 = rand01(&seed);
        ray_dir = cosine_hemisphere(u1, u2, n);

        let is_interior = u.sky_zenith.w > 0.5;
        let max_t = select(24000.0, 3000.0, is_interior);

        rayQueryInitialize(&rq, world_tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.5, max_t, ray_origin, ray_dir));
        while rayQueryProceed(&rq) {{}}
        let hit = rayQueryGetCommittedIntersection(&rq);

        if hit.kind == RAY_QUERY_INTERSECTION_NONE {{
            sky_vis = 1.0;
            // Directional sky radiance feeds probe SH & ambient color tint, scaled by sky_occlusion.
            rad = gi_eval_sky_radiance(ray_dir) * (0.35 * clamp(u.render_params.y, 0.0, 1.0));
        }} else {{
            if is_interior {{
                sky_vis = mix(0.35, 1.0, smoothstep(30.0, 320.0, hit.t));
            }} else {{
                sky_vis = 0.0;
            }}

            let hit_pos = ray_origin + ray_dir * hit.t;
            var hit_n = -ray_dir;
            {normal_logic}

            let inst_count = arrayLength(&instances);
            let inst_idx = min(hit.instance_custom_data, max(inst_count, 1u) - 1u);
            let inst = instances[inst_idx];
            let albedo = inst.albedo_roughness.xyz;
            let emissive = inst.emissive_metallic.xyz * u.settings.w;

            // Check if the hit lies cleanly in last frame's HDR screen buffer for multi-bounce + textured fidelity.
            var screen_hit_valid = false;
            var screen_rad = vec3<f32>(0.0);
            if u.cam_pos.w > 0.5 {{
                let prev_clip = u.prev_view_proj * vec4<f32>(hit_pos, 1.0);
                if prev_clip.w > 1e-4 {{
                    let ndc = prev_clip.xyz / prev_clip.w;
                    let p_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                    if p_uv.x > 0.01 && p_uv.x < 0.99 && p_uv.y > 0.01 && p_uv.y < 0.99 && ndc.z > 1e-5 {{
                        let pd_dim = vec2<i32>(textureDimensions(prev_depth));
                        let pc = clamp(vec2<i32>(p_uv * vec2<f32>(pd_dim)), vec2<i32>(0), max(pd_dim - vec2<i32>(1), vec2<i32>(0)));
                        let pz = textureLoad(prev_depth, pc, 0).x;
                        if pz > 1e-6 && abs(ndc.z - pz) < max(0.025 * pz, 0.0008) {{
                            screen_rad = clamp(textureLoad(prev_hdr, pc, 0).xyz, vec3<f32>(0.0), vec3<f32>(16.0));
                            screen_hit_valid = true;
                        }}
                    }}
                }}
            }}

            if screen_hit_valid {{
                rad = screen_rad;
                if ((cur_frame + probe_idx + ray_idx) & 1u) == 0u {{
                    sharc_insert(hit_pos, hit_n, rad, cur_frame);
                }}
            }} else {{
                let sharc_hit = sharc_lookup_with_samples(hit_pos, hit_n, cur_frame);
                let refresh_cache = ((cur_frame + probe_idx + ray_idx) & 3u) == 0u;
                if sharc_hit.a >= 4.0 && !refresh_cache {{
                    // Converged SHaRC cell: reuse cached world-space radiance and skip sun shadow ray.
                    rad = sharc_hit.rgb;
                }} else {{
                    // Analytical sun (with hardware shadow ray + cloud/terrain vis) + local lights + SHaRC bounce.
                    var direct_sun = vec3<f32>(0.0);
                    let sun_dir = u.sun_dir.xyz;
                    if u.sun_dir.w > 0.5 && dot(hit_n, sun_dir) > 0.0 {{
                        let sbias = clamp(hit.t * 0.004, 2.0, 24.0);
                        let shadow_max_t = select(24000.0, 4000.0, is_interior);
                        rayQueryInitialize(&sq, world_tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.5, shadow_max_t, hit_pos + hit_n * sbias, sun_dir));
                        while rayQueryProceed(&sq) {{}}
                        let shit = rayQueryGetCommittedIntersection(&sq);
                        if shit.kind == RAY_QUERY_INTERSECTION_NONE {{
                            var sun_vis_f = 1.0;
                            if !is_interior && u.sky_params.w > 0.5 {{
                                sun_vis_f = gi_cloud_visibility(hit_pos, sun_dir) * gi_terrain_visibility(hit_pos, sun_dir);
                            }}
                            direct_sun = u.sun_rad.xyz * (max(dot(hit_n, sun_dir), 0.0) * sun_vis_f);
                        }}
                    }}

                    let l_cnt = u32(max(u.counts.w, 0.0));
                    let local_rad = select(vec3<f32>(0.0), eval_local_lights(hit_pos, hit_n, l_cnt) * u.sky_horizon.w, l_cnt > 0u);
                    let sky_seed = gi_eval_sky_radiance(hit_n) * 0.35;
                    let incoming_bounce = max(sharc_hit.rgb * 0.72, sky_seed);
                    rad = emissive + albedo * (direct_sun + local_rad + incoming_bounce);
                    sharc_insert(hit_pos, hit_n, rad, cur_frame);
                }}
            }}
        }}
    }}

    if is_active {{
        wg_r[lidx] = vec4<f32>(rad, sky_vis);
        wg_shx[lidx] = rad * ray_dir.x;
        wg_shy[lidx] = rad * ray_dir.y;
        wg_shz[lidx] = rad * ray_dir.z;
    }} else {{
        wg_r[lidx] = vec4<f32>(0.0);
        wg_shx[lidx] = vec3<f32>(0.0);
        wg_shy[lidx] = vec3<f32>(0.0);
        wg_shz[lidx] = vec3<f32>(0.0);
    }}
    workgroupBarrier();

    if ray_idx == 0u && is_active {{
        let base = local_probe * ray_count;
        var sum = vec4<f32>(0.0);
        var sx = vec3<f32>(0.0);
        var sy = vec3<f32>(0.0);
        var sz = vec3<f32>(0.0);
        for (var i = 0u; i < ray_count; i = i + 1u) {{
            let slot = base + i;
            sum += wg_r[slot];
            sx += wg_shx[slot];
            sy += wg_shy[slot];
            sz += wg_shz[slot];
        }}
        let inv_n = 1.0 / f32(ray_count);
        let mean = sum * inv_n;
        let mean_x = sx * inv_n;
        let mean_y = sy * inv_n;
        let mean_z = sz * inv_n;

        // Blend fresh ray estimate with reprojected probe history (accumulates smoothly across frames).
        let hist = probe.sh_x.a;
        let max_alpha = clamp(u.settings.y, 0.5, 0.95);
        let w_new = select(max(1.0 / (hist + 1.0), 1.0 - max_alpha), 1.0, hist < 0.5);
        let new_hist = min(hist + 1.0, 16.0);

        probes[probe_idx].sh0 = mix(probe.sh0, mean, w_new);
        probes[probe_idx].sh_x = vec4<f32>(mix(probe.sh_x.rgb, mean_x, w_new), new_hist);
        probes[probe_idx].sh_y = vec4<f32>(mix(probe.sh_y.rgb, mean_y, w_new), 1.0);
        probes[probe_idx].sh_z = vec4<f32>(mix(probe.sh_z.rgb, mean_z, w_new), 1.0);
    }}
}}
"#
    )
}

pub fn hash_resolve_wgsl() -> String {
    format!(
        r#"{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
@group(0) @binding(1) var<storage, read_write> sharc_accum: array<SharcAccum>;
@group(0) @binding(2) var<storage, read_write> sharc_resolved: array<SharcResolved>;

@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let slot = gid.x;
    if slot >= SHARC_CAPACITY {{
        return;
    }}
    let cur_frame = u32(max(u.counts.z, 0.0));
    let key_lo = atomicLoad(&sharc_accum[slot].key_lo);
    let key_hi = atomicLoad(&sharc_accum[slot].key_hi);
    let cnt = atomicLoad(&sharc_accum[slot].count);
    let existing = sharc_resolved[slot];

    if key_lo != 0u && key_hi != 0u && cnt > 0u {{
        let inv = 1.0 / (f32(cnt) * SHARC_SCALE);
        let fresh = vec3<f32>(
            f32(atomicLoad(&sharc_accum[slot].r_fp)) * inv,
            f32(atomicLoad(&sharc_accum[slot].g_fp)) * inv,
            f32(atomicLoad(&sharc_accum[slot].b_fp)) * inv,
        );

        let same_cell = existing.key_lo == key_lo && existing.key_hi == key_hi && (cur_frame - existing.last_frame) <= 120u;
        let alpha = clamp(u.settings.y, 0.5, 0.96);
        var blended = fresh;
        var total_samples = cnt;
        if same_cell && existing.samples > 0u {{
            let prev = vec3<f32>(existing.rad_r, existing.rad_g, existing.rad_b);
            blended = mix(fresh, prev, alpha);
            total_samples = min(existing.samples + cnt, 256u);
        }}

        sharc_resolved[slot] = SharcResolved(
            key_lo,
            key_hi,
            blended.x,
            blended.y,
            blended.z,
            cur_frame,
            total_samples,
            0u,
        );
    }} else if existing.key_lo != 0u && (cur_frame - existing.last_frame) > 120u {{
        // Evict stale entry untouched for > 120 frames.
        sharc_resolved[slot] = SharcResolved(0u, 0u, 0.0, 0.0, 0.0, 0u, 0u, 0u);
    }}

    // Reset accumulation bucket only if touched this frame (avoids ~6M empty atomic stores).
    if key_lo != 0u || key_hi != 0u || cnt > 0u {{
        atomicStore(&sharc_accum[slot].key_lo, 0u);
        atomicStore(&sharc_accum[slot].key_hi, 0u);
        atomicStore(&sharc_accum[slot].r_fp, 0u);
        atomicStore(&sharc_accum[slot].g_fp, 0u);
        atomicStore(&sharc_accum[slot].b_fp, 0u);
        atomicStore(&sharc_accum[slot].count, 0u);
    }}
}}
"#
    )
}

pub fn probe_filter_wgsl() -> String {
    format!(
        r#"{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
@group(0) @binding(1) var<storage, read> probes_in: array<ScreenProbe>;
@group(0) @binding(2) var<storage, read_write> probes_out: array<ScreenProbe>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let cols = i32(max(u.counts.x, 1.0));
    let rows = i32(max(u.counts.y, 1.0));
    if gid.x >= u32(cols) || gid.y >= u32(rows) {{
        return;
    }}
    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let idx = u32(cy * cols + cx);
    let c = probes_in[idx];
    if c.pos_depth.w <= 1e-6 {{
        probes_out[idx] = c;
        return;
    }}

    let cam_dist = length(c.pos_depth.xyz - u.cam_pos.xyz);
    let plane_sigma = max(cam_dist * 0.06, 20.0);
    let dist_sigma = max(cam_dist * 0.25, 100.0);
    let nbr_scale = select(1.0, 0.55, c.sh_x.a >= 8.0);

    var sum_sh0 = vec4<f32>(0.0);
    var sum_shx = vec3<f32>(0.0);
    var sum_shy = vec3<f32>(0.0);
    var sum_shz = vec3<f32>(0.0);
    var sum_w = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {{
        for (var dx = -1; dx <= 1; dx = dx + 1) {{
            let nx = cx + dx;
            let ny = cy + dy;
            if nx < 0 || nx >= cols || ny < 0 || ny >= rows {{
                continue;
            }}
            let nb = probes_in[u32(ny * cols + nx)];
            if nb.pos_depth.w <= 1e-6 {{
                continue;
            }}

            let is_center = dx == 0 && dy == 0;
            let manhattan = abs(dx) + abs(dy);
            let k_spatial = select(select(0.40, 0.65, manhattan == 1) * nbr_scale, 1.0, is_center);

            let diff = nb.pos_depth.xyz - c.pos_depth.xyz;
            let plane_dist = max(
                abs(dot(diff, c.normal_pixel.xyz)),
                abs(dot(-diff, nb.normal_pixel.xyz)),
            );
            let w_plane = exp(-plane_dist / plane_sigma);
            let w_dist = exp(-length(diff) / dist_sigma);
            let n_dot = max(dot(nb.normal_pixel.xyz, c.normal_pixel.xyz), 0.0);
            let w_norm = n_dot * n_dot * n_dot * n_dot;
            let conf = select(clamp(nb.sh_x.a / 4.0, 0.35, 1.0), 1.0, is_center);

            let w = k_spatial * w_plane * w_dist * w_norm * conf;
            if w > 1e-6 {{
                sum_sh0 += nb.sh0 * w;
                sum_shx += nb.sh_x.rgb * w;
                sum_shy += nb.sh_y.rgb * w;
                sum_shz += nb.sh_z.rgb * w;
                sum_w += w;
            }}
        }}
    }}

    var out_probe = c;
    if sum_w > 1e-6 {{
        let inv_w = 1.0 / sum_w;
        out_probe.sh0 = sum_sh0 * inv_w;
        out_probe.sh_x = vec4<f32>(sum_shx * inv_w, c.sh_x.a);
        out_probe.sh_y = vec4<f32>(sum_shy * inv_w, c.sh_y.a);
        out_probe.sh_z = vec4<f32>(sum_shz * inv_w, c.sh_z.a);
    }}
    probes_out[idx] = out_probe;
}}
"#
    )
}

pub fn resolve_wgsl() -> String {
    format!(
        r#"{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
@group(0) @binding(1) var half_depth: texture_2d<f32>;
@group(0) @binding(2) var half_normal: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> probes: array<ScreenProbe>;
@group(0) @binding(4) var<storage, read> sharc_resolved: array<SharcResolved>;
@group(0) @binding(5) var prev_gi: texture_2d<f32>;
@group(0) @binding(6) var prev_depth: texture_2d<f32>;
@group(0) @binding(7) var out_gi: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var motion_tex: texture_2d<f32>;
@group(0) @binding(9) var out_dir_depth: texture_storage_2d<rgba16float, write>;

fn sharc_lookup_resolve(pos: vec3<f32>, n: vec3<f32>, cur_frame: u32) -> vec4<f32> {{
    let key = sharc_quantize_key(pos, n, u.cam_pos.xyz, u.settings.z);
    let base = sharc_hash(key);
    for (var i = 0u; i < 4u; i = i + 1u) {{
        let slot = (base + i) & SHARC_MASK;
        let entry = sharc_resolved[slot];
        if entry.key_lo == key.x && entry.key_hi == key.y && (cur_frame - entry.last_frame) <= 120u {{
            return vec4<f32>(entry.rad_r, entry.rad_g, entry.rad_b, 1.0);
        }}
    }}
    return vec4<f32>(0.0);
}}

fn probe_cell_color(id: u32) -> vec3<f32> {{
    let h = pcg_hash(id);
    return vec3<f32>(
        f32((h >> 0u) & 255u),
        f32((h >> 8u) & 255u),
        f32((h >> 16u) & 255u),
    ) / 255.0;
}}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let half_dim = vec2<u32>(u32(max(u.dims.x, 1.0)), u32(max(u.dims.y, 1.0)));
    if gid.x >= half_dim.x || gid.y >= half_dim.y {{
        return;
    }}
    let coord = vec2<i32>(gid.xy);
    let d = textureLoad(half_depth, coord, 0).x;
    if d <= 1e-6 {{
        textureStore(out_gi, coord, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_dir_depth, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }}

    let oct = textureLoad(half_normal, coord, 0).xy;
    let n = oct_decode(oct);
    let uv = (vec2<f32>(coord) + 0.5) / max(u.dims.xy, vec2<f32>(1.0));
    let world_pos = reconstruct_world(uv, d, u.inv_view_proj);
    let cam_dist = length(world_pos - u.cam_pos.xyz);
    let plane_sigma = max(cam_dist * 0.10, 24.0);
    let fb_plane_sigma = max(cam_dist * 0.30, 72.0);
    let cur_frame = u32(max(u.counts.z, 0.0));

    let cols = i32(max(u.counts.x, 1.0));
    let rows = i32(max(u.counts.y, 1.0));
    let p_pos = (vec2<f32>(coord) + 0.5) / 8.0;
    let center_tile = vec2<i32>(floor(p_pos));

    var sum_rad = vec3<f32>(0.0);
    var sum_shx = vec3<f32>(0.0);
    var sum_shy = vec3<f32>(0.0);
    var sum_shz = vec3<f32>(0.0);
    var sum_sky = 0.0;
    var sum_w = 0.0;
    var min_nbr = vec3<f32>(1e9);
    var max_nbr = vec3<f32>(0.0);
    var fallback_rad = vec3<f32>(0.0);
    var fallback_shx = vec3<f32>(0.0);
    var fallback_shy = vec3<f32>(0.0);
    var fallback_shz = vec3<f32>(0.0);
    var fallback_sky = 1.0;
    var best_fb_w = 0.0;

    for (var dy = -1; dy <= 1; dy = dy + 1) {{
        for (var dx = -1; dx <= 1; dx = dx + 1) {{
            let tx = clamp(center_tile.x + dx, 0, cols - 1);
            let ty = clamp(center_tile.y + dy, 0, rows - 1);
            let p_idx = u32(ty * cols + tx);
            let pr = probes[p_idx];
            if pr.pos_depth.w <= 1e-6 {{
                continue;
            }}
            let delta = (vec2<f32>(center_tile + vec2<i32>(dx, dy)) + vec2<f32>(0.5)) - p_pos;
            // C1 continuous window reaching exact 0 at |delta| == 1.5 so tile borders stay seamless.
            let wx = smoothstep(1.5, 0.0, abs(delta.x));
            let wy = smoothstep(1.5, 0.0, abs(delta.y));
            let spatial_w = wx * wy;
            if spatial_w <= 1e-5 {{
                continue;
            }}

            let plane_dist = abs(dot(pr.pos_depth.xyz - world_pos, n));
            let w_plane = exp(-plane_dist / plane_sigma);
            let n_dot = max(dot(pr.normal_pixel.xyz, n), 0.0);
            let w_norm = n_dot * n_dot * n_dot;
            let w = spatial_w * w_plane * w_norm;

            // Directional SH reconstruction (L0 + damped L1 toward fragment normal).
            let sh_rad = max(
                pr.sh0.rgb + 0.35 * (pr.sh_x.rgb * n.x + pr.sh_y.rgb * n.y + pr.sh_z.rgb * n.z),
                vec3<f32>(0.0),
            );
            sum_rad += sh_rad * w;
            sum_shx += pr.sh_x.rgb * w;
            sum_shy += pr.sh_y.rgb * w;
            sum_shz += pr.sh_z.rgb * w;
            sum_sky += pr.sh0.a * w;
            sum_w += w;
            min_nbr = min(min_nbr, sh_rad);
            max_nbr = max(max_nbr, sh_rad);

            let fb_w = spatial_w * exp(-plane_dist / fb_plane_sigma) * max(n_dot, 0.15);
            if fb_w > best_fb_w {{
                best_fb_w = fb_w;
                fallback_rad = sh_rad;
                fallback_shx = pr.sh_x.rgb;
                fallback_shy = pr.sh_y.rgb;
                fallback_shz = pr.sh_z.rgb;
                fallback_sky = pr.sh0.a;
            }}
        }}
    }}

    var cur_rad = vec3<f32>(0.0);
    var cur_shx = vec3<f32>(0.0);
    var cur_shy = vec3<f32>(0.0);
    var cur_shz = vec3<f32>(0.0);
    var cur_sky = 1.0;
    if sum_w > 1e-5 {{
        let inv_sum_w = 1.0 / sum_w;
        cur_rad = sum_rad * inv_sum_w;
        cur_shx = sum_shx * inv_sum_w;
        cur_shy = sum_shy * inv_sum_w;
        cur_shz = sum_shz * inv_sum_w;
        cur_sky = sum_sky * inv_sum_w;
    }} else if best_fb_w > 0.0 {{
        cur_rad = fallback_rad;
        cur_shx = fallback_shx;
        cur_shy = fallback_shy;
        cur_shz = fallback_shz;
        cur_sky = fallback_sky;
    }} else {{
        let sc = sharc_lookup_resolve(world_pos, n, cur_frame);
        cur_rad = sc.rgb * 0.4;
        cur_sky = 1.0;
        min_nbr = cur_rad;
        max_nbr = cur_rad;
    }}
    if min_nbr.x > 1e8 {{
        min_nbr = cur_rad;
        max_nbr = cur_rad;
    }}

    // Depth-aware bilinear temporal reprojection + 3x3 probe neighborhood AABB clamp.
    var out_rad = cur_rad;
    var out_sky = clamp(cur_sky, 0.0, 1.0);
    if u.cam_pos.w > 0.5 {{
        var p_uv = vec2<f32>(-1.0);
        var p_depth = 0.0;
        var valid_prev = false;
        var depth_tol = 0.0015;

        let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
        var has_clip = false;
        var clip_uv = vec2<f32>(-1.0);
        var clip_z = 0.0;
        if prev_clip.w > 1e-4 {{
            let p_ndc = prev_clip.xyz / prev_clip.w;
            clip_uv = vec2<f32>(p_ndc.x * 0.5 + 0.5, 0.5 - p_ndc.y * 0.5);
            clip_z = p_ndc.z;
            has_clip = clip_z > 1e-5;
        }}

        if u.sky_params.z > 0.5 {{
            let mv_dim = vec2<i32>(textureDimensions(motion_tex));
            let mv_c = clamp(vec2<i32>(uv * vec2<f32>(mv_dim)), vec2<i32>(0), max(mv_dim - vec2<i32>(1), vec2<i32>(0)));
            let mv = textureLoad(motion_tex, mv_c, 0).xy;
            if all(mv == mv) {{
                p_uv = uv - mv;
                let static_match = has_clip && length(p_uv - clip_uv) < 0.008;
                p_depth = select(d, clip_z, static_match);
                depth_tol = select(max(0.08 * p_depth, 0.003), max(0.04 * p_depth, 0.0015), static_match);
                valid_prev = p_uv.x > 0.005 && p_uv.x < 0.995 && p_uv.y > 0.005 && p_uv.y < 0.995 && p_depth > 1e-5;
            }}
        }} else if has_clip {{
            p_uv = clip_uv;
            p_depth = clip_z;
            depth_tol = max(0.04 * p_depth, 0.0015);
            valid_prev = p_uv.x > 0.005 && p_uv.x < 0.995 && p_uv.y > 0.005 && p_uv.y < 0.995;
        }}

        if valid_prev {{
            let max_c = max(vec2<i32>(half_dim) - vec2<i32>(1), vec2<i32>(0));
            let prev_px = p_uv * u.dims.xy - vec2<f32>(0.5);
            let base_c = vec2<i32>(floor(prev_px));
            let frac = clamp(prev_px - vec2<f32>(base_c), vec2<f32>(0.0), vec2<f32>(1.0));

            var h_sum = vec4<f32>(0.0);
            var h_w = 0.0;
            for (var oy = 0; oy <= 1; oy = oy + 1) {{
                for (var ox = 0; ox <= 1; ox = ox + 1) {{
                    let tc = clamp(base_c + vec2<i32>(ox, oy), vec2<i32>(0), max_c);
                    let pz = textureLoad(prev_depth, tc, 0).x;
                    if pz > 1e-6 && abs(p_depth - pz) < depth_tol {{
                        let bw = select(1.0 - frac.x, frac.x, ox == 1) * select(1.0 - frac.y, frac.y, oy == 1);
                        h_sum += textureLoad(prev_gi, tc, 0) * bw;
                        h_w += bw;
                    }}
                }}
            }}

            if h_w > 0.15 {{
                let hist = h_sum / h_w;
                let hist_rad = clamp(hist.rgb, min_nbr * 0.5, max(max_nbr * 1.5, cur_rad * 1.5 + vec3<f32>(0.03)));
                let alpha = clamp(u.settings.y, 0.5, 0.95);
                out_rad = mix(cur_rad, hist_rad, alpha);
                out_sky = mix(out_sky, clamp(hist.a, 0.0, 1.0), alpha * 0.85);
            }}
        }}
    }}

    let dbg = u32(u.render_params.z + 0.5);
    if dbg == 3u {{
        // Visualize Level-2 SHaRC world-space spatial hash cells (tone-mapped false color + radiance).
        let key = sharc_quantize_key(world_pos, n, u.cam_pos.xyz, u.settings.z);
        let tint = probe_cell_color(key.x ^ key.y);
        let sc = sharc_lookup_resolve(world_pos, n, cur_frame);
        let rad_tm = sc.rgb * 1.5;
        let mapped = rad_tm / (vec3<f32>(1.0) + rad_tm);
        out_rad = mix(tint * 0.25, tint * (0.35 + mapped * 1.4), select(0.25, 1.0, sc.a > 0.5));
    }} else if dbg == 4u {{
        // Visualize 8x8 screen probes: bright cross on each tile's placed probe + normalized probe L0.
        let tile = vec2<i32>(coord) / 8;
        let t_idx = u32(clamp(tile.y, 0, rows - 1) * cols + clamp(tile.x, 0, cols - 1));
        let pr = probes[t_idx];
        let rad_tm = pr.sh0.rgb * 2.0;
        let mapped = rad_tm / (vec3<f32>(1.0) + rad_tm);
        let lp = u32(max(pr.normal_pixel.w, 0.0) + 0.5);
        let px = tile * 8 + vec2<i32>(i32(lp & 7u), i32((lp >> 4u) & 7u));
        let dist_px = abs(coord.x - px.x) + abs(coord.y - px.y);
        let dot_col = select(mapped, vec3<f32>(0.25, 0.95, 0.85), pr.pos_depth.w > 1e-6 && dist_px <= 1);
        out_rad = dot_col;
    }}

    let l1_dir = vec3<f32>(gi_luma(cur_shx), gi_luma(cur_shy), gi_luma(cur_shz));
    let l1_len = length(l1_dir);
    let dir_strength = clamp(l1_len / max(gi_luma(out_rad), 1e-4), 0.0, 0.85);
    let dom_dir = select(vec3<f32>(0.0), (l1_dir / max(l1_len, 1e-5)) * dir_strength, l1_len > 1e-5);

    textureStore(out_gi, coord, vec4<f32>(max(out_rad, vec3<f32>(0.0)), clamp(out_sky, 0.0, 1.0)));
    textureStore(out_dir_depth, coord, vec4<f32>(dom_dir, d));
}}
"#
    )
}

pub fn denoise_wgsl() -> String {
    format!(
        r#"{COMMON_UNIFORMS}

struct GiDenoiseParams {{
    dir_step: vec4<i32>,
}};

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
@group(0) @binding(1) var<uniform> p: GiDenoiseParams;
@group(0) @binding(2) var half_depth: texture_2d<f32>;
@group(0) @binding(3) var half_normal: texture_2d<f32>;
@group(0) @binding(4) var in_gi: texture_2d<f32>;
@group(0) @binding(5) var out_gi: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let half_dim = vec2<u32>(u32(max(u.dims.x, 1.0)), u32(max(u.dims.y, 1.0)));
    if gid.x >= half_dim.x || gid.y >= half_dim.y {{
        return;
    }}
    let coord = vec2<i32>(gid.xy);
    let max_c = max(vec2<i32>(half_dim) - vec2<i32>(1), vec2<i32>(0));
    let d0 = textureLoad(half_depth, coord, 0).x;
    let gi0 = textureLoad(in_gi, coord, 0);
    if d0 <= 1e-6 {{
        textureStore(out_gi, coord, gi0);
        return;
    }}

    let inv_half = 1.0 / max(u.dims.xy, vec2<f32>(1.0));
    let n0 = oct_decode(textureLoad(half_normal, coord, 0).xy);
    let p0 = reconstruct_world((vec2<f32>(coord) + 0.5) * inv_half, d0, u.inv_view_proj);
    let cam_dist = length(p0 - u.cam_pos.xyz);
    let plane_sigma = max(cam_dist * 0.035, 8.0);
    let lum0 = dot(gi0.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));

    let k_weights = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    let step_vec = p.dir_step.xy * max(p.dir_step.z, 1);

    var sum_rad = gi0.rgb * k_weights[2];
    var sum_w_rad = k_weights[2];
    var sum_sky = gi0.a * k_weights[2];
    var sum_w_sky = k_weights[2];

    for (var i = 0; i < 5; i = i + 1) {{
        let k = i - 2;
        if k == 0 {{
            continue;
        }}
        let tc = clamp(coord + step_vec * k, vec2<i32>(0), max_c);
        let dk = textureLoad(half_depth, tc, 0).x;
        if dk <= 1e-6 {{
            continue;
        }}
        let nk = oct_decode(textureLoad(half_normal, tc, 0).xy);
        let pk = reconstruct_world((vec2<f32>(tc) + 0.5) * inv_half, dk, u.inv_view_proj);
        let gik = textureLoad(in_gi, tc, 0);

        let w_plane = exp(-abs(dot(pk - p0, n0)) / plane_sigma);
        let n_dot = max(dot(nk, n0), 0.0);
        let w_norm = n_dot * n_dot * n_dot * n_dot * n_dot * n_dot * n_dot * n_dot;
        let kw = k_weights[i];
        let w_geom = kw * w_plane * w_norm;

        let lumk = dot(gik.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let lum_sigma = max(max(lum0, lumk) * 0.85, 0.15);
        let w_lum = exp(-abs(lumk - lum0) / lum_sigma);

        let w_rad = w_geom * w_lum;
        sum_rad += gik.rgb * w_rad;
        sum_w_rad += w_rad;
        sum_sky += gik.a * w_geom;
        sum_w_sky += w_geom;
    }}

    let final_rad = sum_rad / max(sum_w_rad, 1e-6);
    let final_sky = sum_sky / max(sum_w_sky, 1e-6);
    textureStore(out_gi, coord, vec4<f32>(max(final_rad, vec3<f32>(0.0)), clamp(final_sky, 0.0, 1.0)));
}}
"#
    )
}

pub fn history_copy_wgsl() -> String {
    format!(
        r#"{COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> u: GiSceneUniform;
@group(0) @binding(1) var scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var prev_hdr_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let half_dim = vec2<u32>(u32(max(u.dims.x, 1.0)), u32(max(u.dims.y, 1.0)));
    if gid.x >= half_dim.x || gid.y >= half_dim.y {{
        return;
    }}
    let coord = vec2<i32>(gid.xy);
    let src_dim = vec2<i32>(textureDimensions(scene_hdr));
    let src_max = max(src_dim - vec2<i32>(1), vec2<i32>(0));
    let uv = (vec2<f32>(coord) + 0.5) / max(u.dims.xy, vec2<f32>(1.0));
    let src_c = clamp(vec2<i32>(uv * vec2<f32>(src_dim)), vec2<i32>(0), src_max);
    let exposed = textureLoad(scene_hdr, src_c, 0).rgb;
    let clamped = clamp(exposed, vec3<f32>(0.0), vec3<f32>(16.0));

    textureStore(prev_hdr_out, coord, vec4<f32>(clamped, 1.0));
}}
"#
    )
}
