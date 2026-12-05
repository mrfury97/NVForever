// AAA PBR DOF Pass 2 (Compute): Tile Classification Reduction + Separable Near/Far Dilation.

import nvforever::pbr_dof::pbr_dof_common::PbrDofUniforms;

@group(0) @binding(0) var t_in: texture_2d<f32>;
@group(0) @binding(1) var i_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u: PbrDofUniforms;

var<workgroup> s_max_near: array<f32, 64>;
var<workgroup> s_max_far: array<f32, 64>;
var<workgroup> s_min_depth: array<f32, 64>;
var<workgroup> s_max_depth: array<f32, 64>;

@compute @workgroup_size(8, 8, 1)
fn tile_reduce(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let tile = vec2<i32>(wid.xy);
    let half_size = vec2<i32>(u.half_res.xy + 0.5);
    let p = tile * 8 + vec2<i32>(lid_v.xy);
    let pc_clamped = clamp(p, vec2<i32>(0), max(half_size - vec2<i32>(1), vec2<i32>(0)));

    let cd = textureLoad(t_in, pc_clamped, 0);
    s_max_near[lid] = cd.x;
    s_max_far[lid] = cd.y;
    s_min_depth[lid] = cd.z;
    s_max_depth[lid] = cd.w;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
        if lid < stride {
            s_max_near[lid] = max(s_max_near[lid], s_max_near[lid + stride]);
            s_max_far[lid] = max(s_max_far[lid], s_max_far[lid + stride]);
            s_min_depth[lid] = min(s_min_depth[lid], s_min_depth[lid + stride]);
            s_max_depth[lid] = max(s_max_depth[lid], s_max_depth[lid + stride]);
        }
        workgroupBarrier();
    }

    let tile_w = i32(u.tile_res.x + 0.5);
    let tile_h = i32(u.tile_res.y + 0.5);
    if lid == 0u && tile.x < tile_w && tile.y < tile_h {
        let t_near = s_max_near[0];
        let t_far = s_max_far[0];
        let t_min_d = s_min_depth[0];
        let t_max_d = s_max_depth[0];

        var tile_class = 0.0;
        if t_near >= 0.35 {
            tile_class = 3.0;
        } else if t_far >= 0.35 {
            let rel_spread = (t_max_d - t_min_d) / max(t_min_d, 0.5);
            tile_class = select(1.0, 2.0, rel_spread > 0.18);
        }
        textureStore(i_out, tile, vec4<f32>(t_near, t_far, t_min_d, tile_class));
    }
}

fn dilate_step(tile: vec2<i32>, step_dir: vec2<i32>) {
    let tile_w = i32(u.tile_res.x + 0.5);
    let tile_h = i32(u.tile_res.y + 0.5);
    if tile.x >= tile_w || tile.y >= tile_h {
        return;
    }

    let max_tile = vec2<i32>(max(tile_w - 1, 0), max(tile_h - 1, 0));
    let rad = select(2, 3, u.lens.w > 26.0);
    let center = textureLoad(t_in, tile, 0);

    var max_near = center.x;
    var max_far = center.y;
    var min_d = center.z;
    var cls = center.w;

    for (var i = -3; i <= 3; i++) {
        if i < -rad || i > rad || i == 0 {
            continue;
        }
        let q = clamp(tile + step_dir * i, vec2<i32>(0), max_tile);
        let s = textureLoad(t_in, q, 0);
        let dist_full_px = f32(abs(i) - 1) * 16.0;
        if s.x > dist_full_px {
            max_near = max(max_near, s.x);
            min_d = min(min_d, s.z);
        }
        if abs(i) <= 1 {
            max_far = max(max_far, s.y);
        }
    }

    if max_near >= 0.35 {
        cls = 3.0;
    } else if max_far >= 0.35 && cls < 1.0 {
        cls = 2.0;
    }

    textureStore(i_out, tile, vec4<f32>(max_near, max_far, min_d, cls));
}

@compute @workgroup_size(8, 8, 1)
fn tile_dilate_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    dilate_step(vec2<i32>(gid.xy), vec2<i32>(1, 0));
}

@compute @workgroup_size(8, 8, 1)
fn tile_dilate_v(@builtin(global_invocation_id) gid: vec3<u32>) {
    dilate_step(vec2<i32>(gid.xy), vec2<i32>(0, 1));
}
