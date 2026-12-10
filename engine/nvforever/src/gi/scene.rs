//! Persistent hardware ray-tracing scene layer (BLAS + TLAS + light/material extraction)
//! for Two-Level Radiance Caching GI-1.0 (`crate::gi`).
//!
//! Zero-copy BLAS builds point directly at Bevy's `MeshAllocator` vertex/index slab
//! buffers (`BufferUsages::BLAS_INPUT`), rebuilt automatically whenever
//! `meshes_displaced_by_slab_growth()` reports a relocated mesh, and never compacted
//! (avoids the `wgpu-core` 30.0.1 lock-order hazard).

use std::sync::atomic::{AtomicBool, Ordering};

use bevy::asset::{AssetId, Assets};
use bevy::camera::primitives::Aabb;
use bevy::camera::visibility::{RenderLayers, ViewVisibility};
use bevy::pbr::{MeshMaterial3d, NvfGiBindings, StandardMaterial};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::mesh::allocator::MeshAllocator;
use bevy::render::mesh::{RenderMesh, RenderMeshBufferInfo};
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{Buffer, BufferDescriptor, BufferUsages, ShaderType, Tlas};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::sync_world::RenderEntity;
use bevy::render::Extract;
use nvf_assets::nif_material::NifMaterial;

use crate::fly::FlyCam;
use crate::sky::{light_unit, CloudLayer, SkyDome, SkyState, Sun};
use crate::terrain::TerrainMaterial;

use super::GiTuning;

/// Maximum instances packed into the single world TLAS per frame.
pub const MAX_TLAS_INSTANCES: usize = 16_384;
/// Maximum dynamic local point/spot lights extracted into the trace uniform/storage list.
pub const MAX_GI_LIGHTS: usize = 128;
/// World-space cutoff radius around the main camera for near TLAS instance collection (game units).
pub const MAX_INSTANCE_RANGE: f32 = 10_000.0;
/// Extended reach for large far-field LOD buildings/mountains/cliffs so low sun & skyline shadows work outdoors.
pub const MAX_FAR_LOD_RANGE: f32 = 35_000.0;
/// Minimum world-space bounding radius (game units) required for an instance beyond `MAX_INSTANCE_RANGE`.
const FAR_LOD_MIN_RADIUS: f32 = 400.0;
/// Maximum distant LOD instances admitted into the TLAS per extraction scan.
const MAX_FAR_LOD_INSTANCES: usize = 256;
/// Cap on new BLAS builds per frame to prevent streaming hitches.
const MAX_BLAS_BUILDS_PER_FRAME: usize = 64;

static VALIDATION_ERROR_TRIPPED: AtomicBool = AtomicBool::new(false);

pub fn hardware_validation_tripped() -> bool {
    VALIDATION_ERROR_TRIPPED.load(Ordering::Relaxed)
}

/// Convert a Bevy `GlobalTransform` into a `wgpu::TlasInstance` row-major 3x4 matrix.
#[inline]
pub fn affine_to_row_major_3x4(t: &GlobalTransform) -> [f32; 12] {
    let a = t.affine();
    let x = a.matrix3.x_axis;
    let y = a.matrix3.y_axis;
    let z = a.matrix3.z_axis;
    let p = a.translation;
    [
        x.x, y.x, z.x, p.x,
        x.y, y.y, z.y, p.y,
        x.z, y.z, z.z, p.z,
    ]
}

/// GPU per-instance surface data indexed by `RayIntersection::instance_custom_data`.
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
pub struct GiInstanceGpu {
    /// rgb: linear diffuse albedo, w: roughness
    pub albedo_roughness: Vec4,
    /// rgb: linear pre-exposure emissive radiance, w: metallic
    pub emissive_metallic: Vec4,
}

/// GPU local light entry for multi-bounce / first-hit shading inside trace rays.
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
pub struct GiLightGpu {
    /// xyz: world position, w: range
    pub pos_range: Vec4,
    /// rgb: pre-exposure linear color * lumens / (4*PI*PI), w: light_type (0=point, 1=spot)
    pub color_type: Vec4,
    /// xyz: spot forward direction (unit), w: cos(outer_angle)
    pub dir_outer: Vec4,
    /// x: cos(inner_angle), yzw: unused
    pub spot_params: Vec4,
}

/// Header + camera + sky/sun state uploaded once per frame for GI passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
pub struct GiSceneUniform {
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
    pub prev_view_proj: Mat4,
    /// xyz: camera world pos, w: prev_view_proj_valid (>0.5)
    pub cam_pos: Vec4,
    /// xyz: direction toward sun (unit), w: sun shadow valid (>0.5)
    pub sun_dir: Vec4,
    /// rgb: pre-exposure linear sun radiance scale (illuminance * color / PI), w: physical_pbr (>0.5)
    pub sun_rad: Vec4,
    /// rgb: sky zenith pre-exposure linear radiance, w: is_interior (>0.5)
    pub sky_zenith: Vec4,
    /// rgb: sky horizon/ambient pre-exposure linear radiance, w: exposure
    pub sky_horizon: Vec4,
    /// x: gi_width, y: gi_height, z: full_width, w: full_height
    pub dims: Vec4,
    /// x: probe_cols, y: probe_rows, z: frame_index (u32 bits as f32), w: light_count (as f32)
    pub counts: Vec4,
    /// x: rays_per_probe, y: temporal_blend, z: hash_cell_size, w: emissive_boost
    pub settings: Vec4,
    /// x: bounce_strength, y: sky_occlusion, z: debug_view, w: vertex_return_supported (>0.5)
    pub render_params: Vec4,
    /// x: physical_sky_clearness, y: sky_dir_scale, z: has_motion_vectors (>0.5), w: sun_vis_active (>0.5)
    pub sky_params: Vec4,
}

#[derive(Clone, Debug)]
pub struct ExtractedInstance {
    pub mesh_id: AssetId<Mesh>,
    pub transform: [f32; 12],
    pub dist_sq: f32,
    pub gpu: GiInstanceGpu,
}

#[derive(Resource, Default)]
pub struct GiExtractedScene {
    pub enabled: bool,
    pub instances_updated: bool,
    pub quality: u32,
    pub bounce_strength: f32,
    pub sky_occlusion: f32,
    pub emissive_boost: f32,
    pub temporal_blend: f32,
    pub hash_cell_size: f32,
    pub debug_view: u32,
    pub physical_pbr: bool,
    pub is_interior: bool,
    pub cam_pos: Vec3,
    pub sun_dir: Vec3,
    pub sun_rad: Vec3,
    pub sun_enabled: bool,
    pub sky_zenith: Vec3,
    pub sky_horizon: Vec3,
    pub sky_clearness: f32,
    pub sky_dir_scale: f32,
    pub instances: Vec<ExtractedInstance>,
    pub lights: Vec<GiLightGpu>,
}

fn color_to_linear_rgb(c: Color) -> Vec3 {
    let l = c.to_linear();
    Vec3::new(l.red.max(0.0), l.green.max(0.0), l.blue.max(0.0))
}

fn material_albedo(
    base: Color,
    tex: Option<&Handle<Image>>,
    textures: Option<&nvf_assets::TextureCache>,
) -> Vec3 {
    let mut rgb = color_to_linear_rgb(base);
    if let (Some(h), Some(cache)) = (tex, textures) {
        if let Some(mean) = cache.mean_rgb(h.id()) {
            rgb *= Vec3::from_array(mean);
        }
    }
    rgb.clamp(Vec3::splat(0.03), Vec3::splat(0.95))
}

type GiMeshQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static Mesh3d,
        &'static GlobalTransform,
        &'static ViewVisibility,
        Option<&'static Aabb>,
        Option<&'static RenderLayers>,
        Option<&'static MeshMaterial3d<NifMaterial>>,
        Option<&'static MeshMaterial3d<StandardMaterial>>,
        Option<&'static MeshMaterial3d<TerrainMaterial>>,
    ),
    (Without<SkyDome>, Without<CloudLayer>),
>;

type GiExtractWorld<'w> = (
    Option<Res<'w, GiTuning>>,
    Option<Res<'w, SkyState>>,
    Option<Res<'w, GlobalAmbientLight>>,
    Option<Res<'w, Assets<NifMaterial>>>,
    Option<Res<'w, Assets<StandardMaterial>>>,
    Option<Res<'w, Assets<TerrainMaterial>>>,
    Option<Res<'w, nvf_assets::TextureCache>>,
);

/// Extract ray-tracable world meshes, materials, sky/sun, and local lights for GI.
/// Also manages `NvfGiBindings` & `GiActiveView` on the main `FlyCam` render entity in
/// `ExtractSchedule` so `check_views_need_specialization` and `prepare_mesh_view_bind_groups`
/// stay in sync.
#[allow(clippy::too_many_arguments)]
pub fn extract_gi_scene(
    mut commands: Commands,
    world_res: Extract<GiExtractWorld<'static>>,
    cams: Extract<Query<(RenderEntity, &GlobalTransform), With<FlyCam>>>,
    suns: Extract<Query<(&DirectionalLight, &GlobalTransform), With<Sun>>>,
    points: Extract<Query<(&PointLight, &GlobalTransform, &ViewVisibility)>>,
    spots: Extract<Query<(&SpotLight, &GlobalTransform, &ViewVisibility)>>,
    meshes: Extract<GiMeshQuery<'static, 'static>>,
    scene_gpu: Option<Res<GiSceneGpu>>,
    fallback: Option<Res<super::GiFallbackBinding>>,
    bound: Query<Entity, With<NvfGiBindings>>,
    mut prev_instances: Local<Vec<ExtractedInstance>>,
    mut prev_lights: Local<Vec<GiLightGpu>>,
    mut extract_frame: Local<u64>,
    mut last_extract_cam: Local<Vec3>,
    mut was_enabled: Local<bool>,
) {
    let (tuning, sky, ambient, nif_mats, std_mats, terrain_mats, tex_cache) = &*world_res;
    let mut out = GiExtractedScene::default();
    let ray_query_ok = scene_gpu.as_ref().is_some_and(|g| g.ray_query_supported);
    let Some(tuning) = tuning.as_deref().filter(|t| super::is_active(Some(t))) else {
        *was_enabled = false;
        for e in &bound {
            commands.entity(e).remove::<(NvfGiBindings, super::GiActiveView)>();
        }
        commands.insert_resource(out);
        return;
    };
    if !ray_query_ok || hardware_validation_tripped() {
        *was_enabled = false;
        for e in &bound {
            commands.entity(e).remove::<(NvfGiBindings, super::GiActiveView)>();
        }
        commands.insert_resource(out);
        return;
    }

    let Ok((cam_render_entity, cam_gt)) = cams.single() else {
        *was_enabled = false;
        for e in &bound {
            commands.entity(e).remove::<(NvfGiBindings, super::GiActiveView)>();
        }
        commands.insert_resource(out);
        return;
    };

    commands.entity(cam_render_entity).insert(super::GiActiveView);
    if bound.get(cam_render_entity).is_err() {
        if let Some(fb) = fallback.as_deref() {
            commands.entity(cam_render_entity).insert(NvfGiBindings {
                uniform: fb.uniform.clone(),
                texture: fb.texture.clone(),
                dir_depth_texture: fb.dir_depth_texture.clone(),
            });
        }
    }

    let cam_pos = cam_gt.translation();
    let physical = nvf_assets::authored::physical_pbr();

    out.enabled = true;
    out.quality = tuning.quality;
    out.bounce_strength = tuning.bounce_strength;
    out.sky_occlusion = tuning.sky_occlusion;
    out.emissive_boost = tuning.emissive_boost;
    out.temporal_blend = tuning.temporal_blend;
    out.hash_cell_size = tuning.hash_cell_size;
    out.debug_view = tuning.debug_view;
    out.physical_pbr = physical;
    out.cam_pos = cam_pos;

    // Sky & Sun pre-exposure irradiance estimation.
    let is_interior = sky.as_ref().is_some_and(|s| s.interior.is_some());
    out.is_interior = is_interior;
    if let Ok((sun, sun_gt)) = suns.single() {
        let dir = sun_gt.back().as_vec3().normalize_or(Vec3::Y);
        out.sun_dir = dir;
        if sun.illuminance > 1e-4 && !is_interior {
            let lin = color_to_linear_rgb(sun.color);
            // Convert lux to outgoing radiance scaling (illuminance / PI).
            out.sun_rad = lin * (sun.illuminance / std::f32::consts::PI);
            out.sun_enabled = true;
        }
    } else {
        out.sun_dir = Vec3::Y;
    }

    if let Some(amb) = ambient.as_deref() {
        let amb_rgb = color_to_linear_rgb(amb.color) * (amb.brightness / light_unit().max(1.0) * 0.35);
        out.sky_horizon = amb_rgb;
        out.sky_zenith = amb_rgb;
    }
    if let Some(s) = sky.as_deref() {
        if s.interior.is_none() {
            out.sky_clearness = s.physical_sky_clearness();
            if physical {
                let d = s.physical_cloud_light();
                out.sky_zenith = Vec3::from_array(d.upper).max(Vec3::ZERO);
                out.sky_horizon = Vec3::from_array(d.horizon).max(Vec3::ZERO);
            } else {
                let amb_lum = s.display_lights.ambient_brightness / (std::f32::consts::PI * light_unit().max(1.0));
                let amb_col = color_to_linear_rgb(s.display_lights.ambient_color);
                out.sky_horizon = amb_col * amb_lum.max(0.0);
                out.sky_zenith = out.sky_horizon * 1.15;
            }
            if out.sky_clearness > 0.05 {
                let sample_dirs = [
                    Vec3::Y,
                    Vec3::new(0.866, 0.5, 0.0),
                    Vec3::new(-0.866, 0.5, 0.0),
                    Vec3::new(0.0, 0.5, 0.866),
                    Vec3::new(0.0, 0.5, -0.866),
                ];
                let luma_v = |v: Vec3| v.dot(Vec3::new(0.2126, 0.7152, 0.0722));
                let phys_luma = sample_dirs
                    .iter()
                    .map(|&d| luma_v(crate::sky::eval_physical_sky(d, out.sun_dir, out.sky_clearness)))
                    .sum::<f32>()
                    / sample_dirs.len() as f32;
                let target_luma = (luma_v(out.sky_zenith) * 0.4 + luma_v(out.sky_horizon) * 0.6).max(0.0);
                if phys_luma > 1e-4 {
                    out.sky_dir_scale = (target_luma / phys_luma).clamp(0.0, 2.5);
                }
            }
        }
    }

    // Collect nearest world-layer meshes within MAX_INSTANCE_RANGE (+ large far-field LODs out to MAX_FAR_LOD_RANGE),
    // throttled to every 4 frames, >128 unit camera move, startup, or while BLASes are still catching up.
    let need_mesh_scan = !*was_enabled
        || (*extract_frame).is_multiple_of(4)
        || cam_pos.distance_squared(*last_extract_cam) > 128.0 * 128.0
        || scene_gpu.as_ref().is_some_and(|g| g.has_pending_blases || g.tlas.is_none());

    let max_dist_sq = MAX_INSTANCE_RANGE * MAX_INSTANCE_RANGE;
    let max_far_dist_sq = MAX_FAR_LOD_RANGE * MAX_FAR_LOD_RANGE;
    if need_mesh_scan {
        let layer0 = RenderLayers::layer(0);
        prev_instances.clear();
        let mut far_instances: Vec<ExtractedInstance> = Vec::new();
        let nif_assets = nif_mats.as_deref();
        let std_assets = std_mats.as_deref();
        let ter_assets = terrain_mats.as_deref();
        let textures = tex_cache.as_deref();

        for (mesh3d, gt, vis, aabb, layers, nif_h, std_h, ter_h) in &meshes {
            if let Some(l) = layers {
                if !l.intersects(&layer0) {
                    continue;
                }
            }
            let world_center = aabb.map_or_else(|| gt.translation(), |b| gt.transform_point(Vec3::from(b.center)));
            let dist_sq = world_center.distance_squared(cam_pos);
            let limit_sq = if is_interior { max_dist_sq } else { max_far_dist_sq };
            if dist_sq > limit_sq || !dist_sq.is_finite() {
                continue;
            }
            let world_radius = aabb.map(|b| {
                let af = gt.affine();
                let max_scale = af
                    .matrix3
                    .x_axis
                    .length_squared()
                    .max(af.matrix3.y_axis.length_squared())
                    .max(af.matrix3.z_axis.length_squared())
                    .sqrt()
                    .max(1e-4);
                Vec3::from(b.half_extents).length() * max_scale
            });
            let is_far = dist_sq > max_dist_sq;
            if is_far {
                if !world_radius.is_some_and(|r| r >= FAR_LOD_MIN_RADIUS) {
                    continue;
                }
            } else {
                if !vis.get() && dist_sq > 3000.0 * 3000.0 {
                    continue;
                }
                if let Some(radius) = world_radius {
                    if (radius < 18.0 && dist_sq > 1600.0 * 1600.0)
                        || (radius < 48.0 && dist_sq > 4000.0 * 4000.0)
                    {
                        continue;
                    }
                }
            }

            let (albedo, emissive, roughness, metallic) = if let Some(m) = nif_h.and_then(|h| nif_assets.and_then(|a| a.get(&h.0))) {
                let ew = m.base.emissive_exposure_weight.clamp(0.0, 1.0);
                let e_scale = 1.0 - ew + ew / light_unit().max(1.0);
                (
                    material_albedo(m.base.base_color, m.base.base_color_texture.as_ref(), textures),
                    color_to_linear_rgb(Color::LinearRgba(m.base.emissive)) * e_scale,
                    m.base.perceptual_roughness.clamp(0.05, 1.0),
                    m.base.metallic.clamp(0.0, 1.0),
                )
            } else if let Some(m) = std_h.and_then(|h| std_assets.and_then(|a| a.get(&h.0))) {
                let ew = m.emissive_exposure_weight.clamp(0.0, 1.0);
                let e_scale = 1.0 - ew + ew / light_unit().max(1.0);
                (
                    material_albedo(m.base_color, m.base_color_texture.as_ref(), textures),
                    color_to_linear_rgb(Color::LinearRgba(m.emissive)) * e_scale,
                    m.perceptual_roughness.clamp(0.05, 1.0),
                    m.metallic.clamp(0.0, 1.0),
                )
            } else if let Some(m) = ter_h.and_then(|h| ter_assets.and_then(|a| a.get(&h.0))) {
                let base = color_to_linear_rgb(m.base.base_color);
                // Terrain quad base materials often hold white base_color while textures supply earth tone;
                // tint un-textured terrain downward toward neutral Mojave soil reflectance.
                let tinted = if base.x > 0.92 && base.y > 0.92 && base.z > 0.92 {
                    Vec3::new(0.30, 0.23, 0.16)
                } else {
                    base
                };
                (tinted, Vec3::ZERO, m.base.perceptual_roughness.clamp(0.2, 1.0), 0.0)
            } else {
                (Vec3::splat(0.45), Vec3::ZERO, 0.75, 0.0)
            };

            let inst = ExtractedInstance {
                mesh_id: mesh3d.0.id(),
                transform: affine_to_row_major_3x4(gt),
                dist_sq,
                gpu: GiInstanceGpu {
                    albedo_roughness: albedo.clamp(Vec3::ZERO, Vec3::splat(1.0)).extend(roughness),
                    emissive_metallic: emissive.max(Vec3::ZERO).extend(metallic),
                },
            };
            if is_far {
                far_instances.push(inst);
            } else {
                prev_instances.push(inst);
            }
        }

        if far_instances.len() > MAX_FAR_LOD_INSTANCES {
            far_instances.select_nth_unstable_by(MAX_FAR_LOD_INSTANCES, |a, b| a.dist_sq.total_cmp(&b.dist_sq));
            far_instances.truncate(MAX_FAR_LOD_INSTANCES);
        }
        let near_cap = MAX_TLAS_INSTANCES.saturating_sub(far_instances.len());
        if prev_instances.len() > near_cap {
            prev_instances.select_nth_unstable_by(near_cap, |a, b| a.dist_sq.total_cmp(&b.dist_sq));
            prev_instances.truncate(near_cap);
        }
        prev_instances.extend(far_instances);
        std::mem::swap(&mut out.instances, &mut prev_instances);
        out.instances_updated = true;
        *last_extract_cam = cam_pos;
    }

    *extract_frame = extract_frame.wrapping_add(1);
    *was_enabled = true;

    // Collect up to MAX_GI_LIGHTS nearest active PointLight + SpotLight sources.
    prev_lights.clear();
    let mut ranked_lights: Vec<(f32, GiLightGpu)> = Vec::new();
    let inv_4pi2 = 1.0 / (4.0 * std::f32::consts::PI * std::f32::consts::PI);

    for (pl, gt, vis) in &points {
        if !vis.get() || pl.intensity <= 0.0 || pl.range <= 1.0 {
            continue;
        }
        let d2 = gt.translation().distance_squared(cam_pos);
        if d2 > max_dist_sq {
            continue;
        }
        let rad = color_to_linear_rgb(pl.color) * (pl.intensity * inv_4pi2);
        ranked_lights.push((
            d2,
            GiLightGpu {
                pos_range: gt.translation().extend(pl.range),
                color_type: rad.extend(0.0),
                dir_outer: Vec4::ZERO,
                spot_params: Vec4::ZERO,
            },
        ));
    }

    for (sl, gt, vis) in &spots {
        if !vis.get() || sl.intensity <= 0.0 || sl.range <= 1.0 {
            continue;
        }
        let d2 = gt.translation().distance_squared(cam_pos);
        if d2 > max_dist_sq {
            continue;
        }
        let rad = color_to_linear_rgb(sl.color) * (sl.intensity * inv_4pi2);
        let fwd = gt.forward().as_vec3().normalize_or(Vec3::NEG_Z);
        ranked_lights.push((
            d2,
            GiLightGpu {
                pos_range: gt.translation().extend(sl.range),
                color_type: rad.extend(1.0),
                dir_outer: fwd.extend(sl.outer_angle.cos()),
                spot_params: Vec4::new(sl.inner_angle.cos(), 0.0, 0.0, 0.0),
            },
        ));
    }

    ranked_lights.sort_by(|a, b| a.0.total_cmp(&b.0));
    ranked_lights.truncate(MAX_GI_LIGHTS);
    for (_, l) in ranked_lights {
        prev_lights.push(l);
    }
    std::mem::swap(&mut out.lights, &mut prev_lights);

    commands.insert_resource(out);
}

#[derive(Clone)]
struct CachedBlas {
    blas: wgpu::Blas,
    vertex_count: u32,
    vertex_start: u32,
    index_start: u32,
    index_count: u32,
    last_seen_frame: u64,
}

#[derive(Resource)]
pub struct GiSceneGpu {
    blases: HashMap<AssetId<Mesh>, CachedBlas>,
    pub tlas: Option<Tlas>,
    pub tlas_instance_count: u32,
    pub instance_buffer: Option<Buffer>,
    pub light_buffer: Option<Buffer>,
    pub fallback_instance_buffer: Buffer,
    pub fallback_light_buffer: Buffer,
    pub vertex_return_supported: bool,
    pub ray_query_supported: bool,
    pub has_pending_blases: bool,
    pub frame: u64,
}

impl GiSceneGpu {
    pub fn new(device: &RenderDevice) -> Self {
        let features = device.features();
        let ray_query_supported = features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let vertex_return_supported = ray_query_supported
            && features.contains(wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN);
        let fallback_instance_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("gi_fallback_instances"),
            size: std::mem::size_of::<GiInstanceGpu>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fallback_light_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("gi_fallback_lights"),
            size: std::mem::size_of::<GiLightGpu>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            blases: HashMap::default(),
            tlas: None,
            tlas_instance_count: 0,
            instance_buffer: None,
            light_buffer: None,
            fallback_instance_buffer,
            fallback_light_buffer,
            vertex_return_supported,
            ray_query_supported,
            has_pending_blases: false,
            frame: 0,
        }
    }

    pub fn blas_count(&self) -> usize {
        self.blases.len()
    }

    fn release_dynamic(&mut self) {
        self.blases.clear();
        self.tlas = None;
        self.tlas_instance_count = 0;
        self.instance_buffer = None;
        self.light_buffer = None;
        self.has_pending_blases = false;
    }
}

/// Validates a `RenderMesh` + its `MeshAllocator` slices for zero-copy `wgpu::Blas` construction.
fn blas_geometry_valid(render_mesh: &RenderMesh, vertex_start: u32, index_start: Option<u32>) -> Option<(u32, Option<wgpu::IndexFormat>, u32)> {
    if render_mesh.primitive_topology() != bevy::mesh::PrimitiveTopology::TriangleList {
        return None;
    }
    let layout = render_mesh.layout.0.layout();
    if layout.array_stride < 12 || !layout.array_stride.is_multiple_of(4) {
        return None;
    }
    let pos_idx = render_mesh
        .layout
        .0
        .attribute_ids()
        .iter()
        .position(|id| *id == Mesh::ATTRIBUTE_POSITION.id)?;
    let pos_attr = layout.attributes.get(pos_idx)?;
    if pos_attr.offset != 0 || pos_attr.format != wgpu::VertexFormat::Float32x3 {
        return None;
    }
    let vcount = render_mesh.vertex_count;
    if vcount < 3 {
        return None;
    }
    match &render_mesh.buffer_info {
        RenderMeshBufferInfo::Indexed { count, index_format } => {
            let start = index_start?;
            if *count < 3 || !count.is_multiple_of(3) {
                return None;
            }
            if *index_format == wgpu::IndexFormat::Uint16 && !start.is_multiple_of(2) {
                return None;
            }
            let _ = vertex_start;
            Some((*count, Some(*index_format), start))
        }
        RenderMeshBufferInfo::NonIndexed => {
            if !vcount.is_multiple_of(3) {
                return None;
            }
            Some((vcount, None, 0))
        }
    }
}

/// Maintain per-mesh zero-copy BLASes, rebuild the single world TLAS, and upload instance/light metadata.
#[allow(clippy::too_many_arguments)]
pub fn prepare_gi_scene(
    extracted: Res<GiExtractedScene>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mesh_allocator: Option<Res<MeshAllocator>>,
    render_meshes: Option<Res<RenderAssets<RenderMesh>>>,
    mut gpu: ResMut<GiSceneGpu>,
) {
    gpu.frame = gpu.frame.wrapping_add(1);
    if !extracted.enabled || !gpu.ray_query_supported || hardware_validation_tripped() {
        if gpu.blas_count() > 0 || gpu.tlas.is_some() {
            gpu.release_dynamic();
        }
        return;
    }

    let (Some(mesh_allocator), Some(render_meshes)) = (mesh_allocator, render_meshes) else {
        return;
    };

    // Upload local light storage buffer every frame so moving lamps stay responsive even on TLAS-reuse frames.
    let lights_slice: &[GiLightGpu] = if extracted.lights.is_empty() {
        &[GiLightGpu::default()]
    } else {
        &extracted.lights
    };
    let light_bytes = bytemuck_light_bytes(lights_slice);
    ensure_storage_buffer(&render_device, &mut gpu.light_buffer, "gi_lights", light_bytes.len() as u64);
    if let Some(buf) = &gpu.light_buffer {
        render_queue.write_buffer(buf, 0, light_bytes);
    }

    // Invalidate any BLAS relocated when its MeshAllocator slab grew.
    let mut displaced_any = false;
    for displaced in mesh_allocator.meshes_displaced_by_slab_growth() {
        if gpu.blases.remove(&displaced).is_some() {
            displaced_any = true;
        }
    }
    if displaced_any && !extracted.instances_updated {
        gpu.has_pending_blases = true;
    }

    if !extracted.instances_updated && gpu.tlas.is_some() {
        return;
    }

    // Periodically prune stale BLAS entries no longer loaded in RenderAssets<RenderMesh>.
    if gpu.frame.is_multiple_of(120) {
        gpu.blases.retain(|id, _| render_meshes.get(*id).is_some());
    }

    let wgpu_device = render_device.wgpu_device();
    let frame = gpu.frame;
    let vertex_return = gpu.vertex_return_supported;

    // Collect distinct meshes needed this frame that do not yet have an up-to-date BLAS.
    let mut pending_ids: Vec<AssetId<Mesh>> = Vec::new();
    let mut has_remaining_pending = false;
    for inst in &extracted.instances {
        let id = inst.mesh_id;
        let Some(rm) = render_meshes.get(id) else { continue };
        let Some(vslice) = mesh_allocator.mesh_vertex_slice(&id) else { continue };
        let islice = mesh_allocator.mesh_index_slice(&id);
        let idx_start = islice.as_ref().map(|s| s.range.start).unwrap_or(0);
        let idx_count = islice.as_ref().map(|s| s.range.len() as u32).unwrap_or(0);

        let up_to_date = gpu.blases.get(&id).is_some_and(|c| {
            c.vertex_count == rm.vertex_count
                && c.vertex_start == vslice.range.start
                && c.index_start == idx_start
                && c.index_count == idx_count
        });
        if up_to_date {
            if let Some(c) = gpu.blases.get_mut(&id) {
                c.last_seen_frame = frame;
            }
        } else if blas_geometry_valid(rm, vslice.range.start, islice.as_ref().map(|s| s.range.start)).is_some()
            && !pending_ids.contains(&id)
        {
            if pending_ids.len() < MAX_BLAS_BUILDS_PER_FRAME {
                pending_ids.push(id);
            } else {
                has_remaining_pending = true;
            }
        }
    }
    gpu.has_pending_blases = has_remaining_pending;

    // Build missing BLASes inside a validation error scope (no compaction, avoids wgpu-core 30 lock hazard).
    let scope = wgpu_device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut built_ids: Vec<AssetId<Mesh>> = Vec::new();
    let mut built_descs: Vec<(
        wgpu::BlasTriangleGeometrySizeDescriptor,
        u32,
        u64,
        Option<u32>,
    )> = Vec::new();

    for id in pending_ids {
        let Some(rm) = render_meshes.get(id) else { continue };
        let Some(vslice) = mesh_allocator.mesh_vertex_slice(&id) else { continue };
        let islice = mesh_allocator.mesh_index_slice(&id);
        let Some((geom_count, index_format, index_start)) =
            blas_geometry_valid(rm, vslice.range.start, islice.as_ref().map(|s| s.range.start))
        else {
            continue;
        };

        let size_desc = wgpu::BlasTriangleGeometrySizeDescriptor {
            vertex_format: wgpu::VertexFormat::Float32x3,
            vertex_count: rm.vertex_count,
            index_format,
            index_count: index_format.map(|_| geom_count),
            flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
        };
        let mut flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
        if vertex_return {
            flags |= wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN;
        }
        let blas = wgpu_device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some("gi_mesh_blas"),
                flags,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size_desc.clone()],
            },
        );
        let stride = rm.layout.0.layout().array_stride;
        let cached = CachedBlas {
            blas,
            vertex_count: rm.vertex_count,
            vertex_start: vslice.range.start,
            index_start,
            index_count: islice.as_ref().map(|s| s.range.len() as u32).unwrap_or(0),
            last_seen_frame: frame,
        };
        gpu.blases.insert(id, cached);
        built_ids.push(id);
        built_descs.push((size_desc, vslice.range.start, stride, index_format.map(|_| index_start)));
    }

    // Ensure fixed-capacity TLAS exists.
    if gpu.tlas.is_none() {
        let mut tlas_flags = wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD;
        if vertex_return {
            tlas_flags |= wgpu::AccelerationStructureFlags::ALLOW_RAY_HIT_VERTEX_RETURN;
        }
        let tlas = wgpu_device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("gi_world_tlas"),
            max_instances: MAX_TLAS_INSTANCES as u32,
            flags: tlas_flags,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        gpu.tlas = Some(tlas);
    }

    // Populate TLAS instance slots + parallel GiInstanceGpu payload.
    let mut instance_payload: Vec<GiInstanceGpu> = Vec::with_capacity(extracted.instances.len().max(1));
    let mut tlas_instances: Vec<wgpu::TlasInstance> = Vec::with_capacity(extracted.instances.len());
    for inst in &extracted.instances {
        let Some(cached) = gpu.blases.get(&inst.mesh_id) else { continue };
        let custom_idx = instance_payload.len() as u32;
        tlas_instances.push(wgpu::TlasInstance::new(&cached.blas, inst.transform, custom_idx, 0xFF));
        instance_payload.push(inst.gpu);
    }
    let active_instances = tlas_instances.len().min(MAX_TLAS_INSTANCES);
    if instance_payload.is_empty() {
        instance_payload.push(GiInstanceGpu::default());
    }
    gpu.tlas_instance_count = active_instances as u32;

    if let Some(tlas) = gpu.tlas.as_mut() {
        let cap = tlas.get().len();
        for (i, inst) in tlas_instances.into_iter().take(cap).enumerate() {
            tlas[i] = Some(inst);
        }
        if active_instances < cap {
            tlas[active_instances..cap].fill(None);
        }
    }

    // Upload GiInstanceGpu storage buffer before TLAS dispatch.
    let inst_bytes = bytemuck_instance_bytes(&instance_payload);
    ensure_storage_buffer(&render_device, &mut gpu.instance_buffer, "gi_instances", inst_bytes.len() as u64);
    if let Some(buf) = &gpu.instance_buffer {
        render_queue.write_buffer(buf, 0, inst_bytes);
    }

    // Encode BLAS builds (for newly created BLASes this frame) and the TLAS rebuild.
    if !built_ids.is_empty() || gpu.tlas.is_some() {
        let mut encoder = wgpu_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gi_as_build"),
        });

        let mut blas_entries: Vec<wgpu::BlasBuildEntry<'_>> = Vec::with_capacity(built_ids.len());
        for (id, (size_desc, vstart, stride, istart)) in built_ids.iter().zip(built_descs.iter()) {
            let Some(cached) = gpu.blases.get(id) else { continue };
            let Some(vslice) = mesh_allocator.mesh_vertex_slice(id) else { continue };
            let islice = mesh_allocator.mesh_index_slice(id);
            let idx_buf: Option<&wgpu::Buffer> = if istart.is_some() {
                match islice.as_ref() {
                    Some(s) => Some(s.buffer),
                    None => continue,
                }
            } else {
                None
            };
            blas_entries.push(wgpu::BlasBuildEntry {
                blas: &cached.blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: size_desc,
                    vertex_buffer: vslice.buffer,
                    first_vertex: *vstart,
                    vertex_stride: *stride,
                    index_buffer: idx_buf,
                    first_index: *istart,
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            });
        }

        let tlas_slice: &[wgpu::Tlas] = gpu.tlas.as_slice();
        encoder.build_acceleration_structures(blas_entries.iter(), tlas_slice.iter());
        render_queue.submit(std::iter::once(encoder.finish()));
    }

    drop(scope);
}

fn ensure_storage_buffer(device: &RenderDevice, slot: &mut Option<Buffer>, label: &'static str, needed_bytes: u64) {
    let needed = needed_bytes.max(64).next_power_of_two();
    if slot.as_ref().is_some_and(|b| b.size() >= needed) {
        return;
    }
    *slot = Some(device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: needed,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }));
}

fn bytemuck_instance_bytes(items: &[GiInstanceGpu]) -> &[u8] {
    // SAFETY: GiInstanceGpu is #[repr(C)] of plain Vec4 fields with no padding.
    unsafe {
        std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
    }
}

fn bytemuck_light_bytes(items: &[GiLightGpu]) -> &[u8] {
    // SAFETY: GiLightGpu is #[repr(C)] of plain Vec4 fields with no padding.
    unsafe {
        std::slice::from_raw_parts(items.as_ptr().cast::<u8>(), std::mem::size_of_val(items))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_to_row_major_3x4_matches_translation_and_axes() {
        let mut t = Transform::from_xyz(10.0, 20.0, 30.0);
        t.rotate_y(std::f32::consts::FRAC_PI_2);
        let gt = GlobalTransform::from(t);
        let m = affine_to_row_major_3x4(&gt);
        assert!((m[3] - 10.0).abs() < 1e-4);
        assert!((m[7] - 20.0).abs() < 1e-4);
        assert!((m[11] - 30.0).abs() < 1e-4);
        // Column 0 (x-axis rotated +90deg around Y) -> (0, 0, -1), column 2 (z-axis) -> (1, 0, 0)
        assert!(m[0].abs() < 1e-4 && (m[2] - 1.0).abs() < 1e-4);
        assert!((m[8] + 1.0).abs() < 1e-4 && m[10].abs() < 1e-4);
    }

    #[test]
    fn gpu_struct_sizes_are_16_byte_aligned() {
        assert_eq!(std::mem::size_of::<GiInstanceGpu>(), 32);
        assert_eq!(std::mem::size_of::<GiLightGpu>(), 64);
        assert_eq!(std::mem::size_of::<GiSceneUniform>() % 16, 0);
    }
}
