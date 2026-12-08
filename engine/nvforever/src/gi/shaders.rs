//! Runtime-compiled WGSL compute shaders for Two-Level Radiance Caching GI-1.0:
//! 1. `prepare_wgsl(multisampled)` - Half-res depth downsample + edge-preserving world normal
//! 2. `PROBES_PLACE_WGSL` - 8x8 half-res tile screen-probe placement
//! 3. `trace_wgsl(vertex_return)` - Cosine-weighted probe ray trace + HW sun shadow + SHaRC accum
//! 4. `HASH_RESOLVE_WGSL` - Lock-free SHaRC fixed-point resolve + 120-frame LRU eviction
//! 5. `RESOLVE_WGSL` - Screen-probe L0/L1 SH + bilateral filter + temporal history + debug views
//! 6. `HISTORY_COPY_WGSL` - Exposure-normalized half-res HDR history copy for multi-bounce

/// Number of slots in the Level-2 world-space SHaRC hash table (`2^20`, ~64 MB total across accum+resolved).
pub const SHARC_CAPACITY: u32 = 1_048_576;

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

const SHARC_CAPACITY: u32 = 1048576u;
const SHARC_MASK: u32 = 1048575u;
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
@group(0) @binding(3) var<storage, read_write> probes: array<ScreenProbe>;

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

    // Slight frame-jittered target center within the 8x8 tile for temporal coverage.
    let frame = u32(max(u.counts.z, 0.0));
    let jx = i32((pcg_hash(frame + wid.x * 17u) & 3u)) + 2;
    let jy = i32((pcg_hash(frame * 7u + wid.y * 31u) & 3u)) + 2;
    let dist_score = u32(abs(i32(lid.x) - jx) + abs(i32(lid.y) - jy));

    if valid {{
        let packed = (dist_score << 8u) | (lidx & 0xFFu);
        atomicMin(&wg_best_score, packed);
    }}
    workgroupBarrier();

    let best = atomicLoad(&wg_best_score);
    let cols = u32(max(u.counts.x, 1.0));
    let probe_idx = wid.y * cols + wid.x;

    if best == 0xFFFFFFFFu {{
        if lidx == 0u {{
            probes[probe_idx].pos_depth = vec4<f32>(0.0);
            probes[probe_idx].normal_pixel = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            probes[probe_idx].sh0 = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            probes[probe_idx].sh_x = vec4<f32>(0.0);
            probes[probe_idx].sh_y = vec4<f32>(0.0);
            probes[probe_idx].sh_z = vec4<f32>(0.0);
        }}
        return;
    }}

    if lidx == (best & 0xFFu) {{
        let oct = textureLoad(half_normal, vec2<i32>(p_coord), 0).xy;
        let n = oct_decode(oct);
        let uv = (vec2<f32>(p_coord) + 0.5) / max(u.dims.xy, vec2<f32>(1.0));
        let world_pos = reconstruct_world(uv, d, u.inv_view_proj);
        let packed_px = f32((p_coord.x & 0xFFFFu) | ((p_coord.y & 0xFFFFu) << 16u));

        probes[probe_idx].pos_depth = vec4<f32>(world_pos, d);
        probes[probe_idx].normal_pixel = vec4<f32>(n, packed_px);
        probes[probe_idx].sh0 = vec4<f32>(0.0);
        probes[probe_idx].sh_x = vec4<f32>(0.0);
        probes[probe_idx].sh_y = vec4<f32>(0.0);
        probes[probe_idx].sh_z = vec4<f32>(0.0);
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

var<workgroup> wg_r: array<vec4<f32>, 32>;
var<workgroup> wg_shx: array<vec3<f32>, 32>;
var<workgroup> wg_shy: array<vec3<f32>, 32>;
var<workgroup> wg_shz: array<vec3<f32>, 32>;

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

fn sharc_lookup(pos: vec3<f32>, n: vec3<f32>, cur_frame: u32) -> vec3<f32> {{
    let key = sharc_quantize_key(pos, n, u.cam_pos.xyz, u.settings.z);
    let base = sharc_hash(key);
    for (var i = 0u; i < 4u; i = i + 1u) {{
        let slot = (base + i) & SHARC_MASK;
        let entry = sharc_resolved[slot];
        if entry.key_lo == key.x && entry.key_hi == key.y && (cur_frame - entry.last_frame) <= 120u {{
            return vec3<f32>(entry.rad_r, entry.rad_g, entry.rad_b);
        }}
    }}
    return vec3<f32>(0.0);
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

    let probe_idx = wid.x;
    let probe = probes[probe_idx];
    let ray_count = clamp(u32(max(u.settings.x, 1.0)), 1u, 32u);
    let cur_frame = u32(max(u.counts.z, 0.0));
    let is_active = probe.pos_depth.w > 1e-6 && lidx < ray_count;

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
        var seed = pcg_hash(probe_idx * 97u + lidx * 193u + cur_frame * 1237u);
        let u1 = (f32(lidx) + rand01(&seed)) / f32(ray_count);
        let u2 = rand01(&seed);
        ray_dir = cosine_hemisphere(u1, u2, n);

        let is_interior = u.sky_zenith.w > 0.5;
        let max_t = select(8000.0, 2400.0, is_interior);

        rayQueryInitialize(&rq, world_tlas, RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.5, max_t, ray_origin, ray_dir));
        while rayQueryProceed(&rq) {{}}
        let hit = rayQueryGetCommittedIntersection(&rq);

        if hit.kind == RAY_QUERY_INTERSECTION_NONE {{
            sky_vis = 1.0;
            // Bounce radiance stays 0 on sky miss (sky IBL / ambient handles sky directly).
            rad = vec3<f32>(0.0);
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
                            screen_rad = clamp(textureLoad(prev_hdr, pc, 0).xyz, vec3<f32>(0.0), vec3<f32>(32.0));
                            screen_hit_valid = true;
                        }}
                    }}
                }}
            }}

            if screen_hit_valid {{
                rad = screen_rad;
            }} else {{
                // Analytical sun (with hardware shadow ray) + nearest local lights + Level-2 SHaRC multi-bounce.
                var direct_sun = vec3<f32>(0.0);
                let sun_dir = u.sun_dir.xyz;
                if u.sun_dir.w > 0.5 && dot(hit_n, sun_dir) > 0.0 {{
                    let sbias = clamp(hit.t * 0.004, 2.0, 24.0);
                    rayQueryInitialize(&sq, world_tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, 0xFFu, 0.5, 16000.0, hit_pos + hit_n * sbias, sun_dir));
                    while rayQueryProceed(&sq) {{}}
                    let shit = rayQueryGetCommittedIntersection(&sq);
                    if shit.kind == RAY_QUERY_INTERSECTION_NONE {{
                        direct_sun = u.sun_rad.xyz * max(dot(hit_n, sun_dir), 0.0);
                    }}
                }}

                let local_rad = eval_local_lights(hit_pos, hit_n, u32(max(u.counts.w, 0.0)));
                let sharc_cached = sharc_lookup(hit_pos, hit_n, cur_frame);
                let sky_seed = mix(u.sky_horizon.xyz, u.sky_zenith.xyz, clamp(hit_n.y * 0.5 + 0.5, 0.0, 1.0)) * 0.35;
                let incoming_bounce = max(sharc_cached * 0.72, sky_seed);
                rad = emissive + albedo * (direct_sun + local_rad + incoming_bounce);
            }}

            sharc_insert(hit_pos, hit_n, rad, cur_frame);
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

    if lidx == 0u {{
        var sum = vec4<f32>(0.0);
        var sx = vec3<f32>(0.0);
        var sy = vec3<f32>(0.0);
        var sz = vec3<f32>(0.0);
        for (var i = 0u; i < ray_count; i = i + 1u) {{
            sum += wg_r[i];
            sx += wg_shx[i];
            sy += wg_shy[i];
            sz += wg_shz[i];
        }}
        let inv_n = 1.0 / f32(ray_count);
        let mean = sum * inv_n;
        probes[probe_idx].sh0 = mean;
        probes[probe_idx].sh_x = vec4<f32>(sx * inv_n, 1.0);
        probes[probe_idx].sh_y = vec4<f32>(sy * inv_n, 1.0);
        probes[probe_idx].sh_z = vec4<f32>(sz * inv_n, 1.0);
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

    // Reset accumulation bucket for next frame.
    atomicStore(&sharc_accum[slot].key_lo, 0u);
    atomicStore(&sharc_accum[slot].key_hi, 0u);
    atomicStore(&sharc_accum[slot].r_fp, 0u);
    atomicStore(&sharc_accum[slot].g_fp, 0u);
    atomicStore(&sharc_accum[slot].b_fp, 0u);
    atomicStore(&sharc_accum[slot].count, 0u);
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
        return;
    }}

    let oct = textureLoad(half_normal, coord, 0).xy;
    let n = oct_decode(oct);
    let uv = (vec2<f32>(coord) + 0.5) / max(u.dims.xy, vec2<f32>(1.0));
    let world_pos = reconstruct_world(uv, d, u.inv_view_proj);
    let cam_dist = length(world_pos - u.cam_pos.xyz);
    let plane_sigma = max(cam_dist * 0.14, 32.0);
    let cur_frame = u32(max(u.counts.z, 0.0));

    let cols = i32(max(u.counts.x, 1.0));
    let rows = i32(max(u.counts.y, 1.0));
    let p_pos = vec2<f32>(coord) / 8.0;
    let center_tile = vec2<i32>(floor(p_pos));

    var sum_rad = vec3<f32>(0.0);
    var sum_sky = 0.0;
    var sum_w = 0.0;
    var min_nbr = vec3<f32>(1e9);
    var max_nbr = vec3<f32>(0.0);
    var fallback_rad = vec3<f32>(0.0);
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
            let gauss_w = exp(-0.55 * dot(delta, delta));

            let plane_dist = abs(dot(pr.pos_depth.xyz - world_pos, n));
            let w_plane = exp(-plane_dist / plane_sigma);
            let n_dot = max(dot(pr.normal_pixel.xyz, n), 0.0);
            let w_norm = n_dot * n_dot;
            let w = gauss_w * w_plane * w_norm;

            // Directional SH reconstruction (L0 + damped L1 toward fragment normal).
            let sh_rad = max(
                pr.sh0.rgb + 0.35 * (pr.sh_x.rgb * n.x + pr.sh_y.rgb * n.y + pr.sh_z.rgb * n.z),
                vec3<f32>(0.0),
            );
            sum_rad += sh_rad * w;
            sum_sky += pr.sh0.a * w;
            sum_w += w;
            min_nbr = min(min_nbr, sh_rad);
            max_nbr = max(max_nbr, sh_rad);

            let fb_w = gauss_w * max(n_dot, 0.1);
            if fb_w > best_fb_w {{
                best_fb_w = fb_w;
                fallback_rad = sh_rad;
                fallback_sky = pr.sh0.a;
            }}
        }}
    }}

    var cur_rad = vec3<f32>(0.0);
    var cur_sky = 1.0;
    if sum_w > 1e-5 {{
        cur_rad = sum_rad / sum_w;
        cur_sky = sum_sky / sum_w;
    }} else if best_fb_w > 0.0 {{
        cur_rad = fallback_rad;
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

    // Temporal reprojection + 3x3 probe neighborhood AABB clamp.
    var out_rad = cur_rad;
    var out_sky = clamp(cur_sky, 0.0, 1.0);
    if u.cam_pos.w > 0.5 {{
        let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
        if prev_clip.w > 1e-4 {{
            let p_ndc = prev_clip.xyz / prev_clip.w;
            let p_uv = vec2<f32>(p_ndc.x * 0.5 + 0.5, 0.5 - p_ndc.y * 0.5);
            if p_uv.x > 0.005 && p_uv.x < 0.995 && p_uv.y > 0.005 && p_uv.y < 0.995 && p_ndc.z > 1e-5 {{
                let pc = clamp(vec2<i32>(p_uv * vec2<f32>(half_dim)), vec2<i32>(0), vec2<i32>(half_dim) - vec2<i32>(1));
                let pz = textureLoad(prev_depth, pc, 0).x;
                if pz > 1e-6 && abs(p_ndc.z - pz) < max(0.02 * pz, 0.0006) {{
                    let hist = textureLoad(prev_gi, pc, 0);
                    let hist_rad = clamp(hist.rgb, min_nbr * 0.65, max(max_nbr * 1.35, vec3<f32>(0.02)));
                    let alpha = clamp(u.settings.y, 0.5, 0.95);
                    out_rad = mix(cur_rad, hist_rad, alpha);
                    out_sky = mix(out_sky, clamp(hist.a, 0.0, 1.0), alpha * 0.85);
                }}
            }}
        }}
    }}

    let dbg = u32(u.render_params.z + 0.5);
    if dbg == 3u {{
        // Visualize Level-2 SHaRC world-space spatial hash cells (tone-mapped false color + radiance).
        let key = sharc_quantize_key(world_pos, n, u.cam_pos.xyz, u.settings.z);
        let tint = probe_cell_color(key.x ^ key.y);
        let sc = sharc_lookup_resolve(world_pos, n, cur_frame);
        let rad_tm = (sc.rgb * max(u.sky_horizon.w, 1e-4) * 1.5);
        let mapped = rad_tm / (vec3<f32>(1.0) + rad_tm);
        out_rad = mix(tint * 0.25, tint * (0.35 + mapped * 1.4), select(0.25, 1.0, sc.a > 0.5));
    }} else if dbg == 4u {{
        // Visualize 8x8 screen probes: bright cross on each tile's placed probe + normalized probe L0.
        let tile = vec2<i32>(coord) / 8;
        let t_idx = u32(clamp(tile.y, 0, rows - 1) * cols + clamp(tile.x, 0, cols - 1));
        let pr = probes[t_idx];
        let rad_tm = pr.sh0.rgb * max(u.sky_horizon.w, 1e-4) * 2.0;
        let mapped = rad_tm / (vec3<f32>(1.0) + rad_tm);
        let px_packed = u32(max(pr.normal_pixel.w, 0.0));
        let px = vec2<i32>(i32(px_packed & 0xFFFFu), i32((px_packed >> 16u) & 0xFFFFu));
        let dist_px = abs(coord.x - px.x) + abs(coord.y - px.y);
        let dot_col = select(mapped, vec3<f32>(0.25, 0.95, 0.85), pr.pos_depth.w > 1e-6 && dist_px <= 1);
        out_rad = dot_col;
    }}

    textureStore(out_gi, coord, vec4<f32>(max(out_rad, vec3<f32>(0.0)), clamp(out_sky, 0.0, 1.0)));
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
    let exposure = max(u.sky_horizon.w, 1e-6);
    let pre_exp = clamp(exposed / exposure, vec3<f32>(0.0), vec3<f32>(64.0));

    textureStore(prev_hdr_out, coord, vec4<f32>(pre_exp, 1.0));
}}
"#
    )
}
