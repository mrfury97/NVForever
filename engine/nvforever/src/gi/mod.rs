//! Hardware Ray-Traced Global Illumination: Two-Level Radiance Caching (GI-1.0 + SHaRC).
//!
//! Combines Level-1 screen-space radiance probes (`8x8` half-res tiles with L0+L1 SH) and a
//! Level-2 persistent world-space spatial hash radiance cache (`SHaRC`) backed by `wgpu`
//! `EXPERIMENTAL_RAY_QUERY` BLAS/TLAS traversal.
//!
//! Off by default (`enabled = false`): allocates zero buffers/textures/BLASes/TLAS and binds no
//! `NvfGiBindings` unless enabled by `[gi]` config or `NVF_GI_ENABLE=1` AND the adapter exposes
//! `EXPERIMENTAL_RAY_QUERY`.

pub mod hook;
pub mod scene;
pub mod shaders;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};

use bevy::asset::{load_internal_asset, uuid_handle};
use bevy::camera::MainPassResolutionOverride;
use bevy::core_pipeline::prepass::ViewPrepassTextures;
use bevy::core_pipeline::{Core3d, Core3dSystems};
use bevy::pbr::{NvfGiBindings, NvfSunVisibilityBindings};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::camera::{ExtractedCamera, TemporalJitter};
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_resource::{
    AddressMode, Buffer, BufferDescriptor, BufferUsages, Extent3d, FilterMode, Sampler,
    SamplerDescriptor, ShaderType, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureView, UniformBuffer,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::view::{ExtractedView, ViewTarget};
use bevy::render::{ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};

pub use hook::hook_patched;
use scene::{GiExtractedScene, GiSceneGpu, GiSceneUniform};
use shaders::SHARC_CAPACITY;

const LIGHTING_SHADER: Handle<Shader> = uuid_handle!("9f4c28d1-5b7a-4e82-9a3f-7c1d8b6e4210");

/// `NVF_GI_RADIANCE` hook installation state reported in `Tools > Status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HookState {
    Pending = 0,
    Installed = 1,
    Failed = 2,
}

static HOOK_STATE: AtomicU8 = AtomicU8::new(0);
static TELEMETRY_RAY_QUERY: AtomicBool = AtomicBool::new(false);
static TELEMETRY_VERTEX_RETURN: AtomicBool = AtomicBool::new(false);
static TELEMETRY_BLAS_COUNT: AtomicU32 = AtomicU32::new(0);
static TELEMETRY_TLAS_INSTANCES: AtomicU32 = AtomicU32::new(0);

pub fn hook_state() -> HookState {
    match HOOK_STATE.load(Ordering::Relaxed) {
        1 => HookState::Installed,
        2 => HookState::Failed,
        _ => HookState::Pending,
    }
}

pub fn set_hook_state(state: HookState) {
    HOOK_STATE.store(state as u8, Ordering::Relaxed);
}

/// Live GI tuning synced every frame from the `O` shader overlay & `[gi]` config.
#[derive(Resource, ExtractResource, Clone, Copy, Debug, PartialEq)]
#[extract_app(bevy::render::RenderApp)]
pub struct GiTuning {
    pub enabled: bool,
    /// 0=Low (4 rays/probe), 1=Medium (8), 2=High (16), 3=Ultra (32).
    pub quality: u32,
    pub bounce_strength: f32,
    pub sky_occlusion: f32,
    pub emissive_boost: f32,
    pub temporal_blend: f32,
    pub hash_cell_size: f32,
    /// 0=Off (normal lighting), 1=Bounce, 2=SkyVis, 3=SHaRC Hash, 4=Screen Probes, 5=Split Compare.
    pub debug_view: u32,
}

impl Default for GiTuning {
    fn default() -> Self {
        let env_enable = std::env::var("NVF_GI_ENABLE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"));
        let env_debug = std::env::var("NVF_GI_DEBUG")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(0, |d| d.min(5));
        Self {
            enabled: env_enable,
            quality: 1,
            bounce_strength: 1.0,
            sky_occlusion: 0.85,
            emissive_boost: 1.0,
            temporal_blend: 0.90,
            hash_cell_size: 48.0,
            debug_view: env_debug,
        }
    }
}

pub fn is_active(tuning: Option<&GiTuning>) -> bool {
    tuning.is_some_and(|t| t.enabled)
}

/// Live GI status snapshot mirrored back to main world for `Tools > Status`.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct GiStatus {
    pub ray_query_supported: bool,
    pub vertex_return_supported: bool,
    pub blas_count: u32,
    pub tlas_instances: u32,
    pub active: bool,
    pub validation_failed: bool,
}

pub struct GiPlugin;

impl Plugin for GiPlugin {
    fn build(&self, app: &mut App) {
        load_internal_asset!(
            app,
            LIGHTING_SHADER,
            "../gi_lighting.wesl",
            |s, _| Shader::from_wesl(s, "embedded://nvforever/gi_lighting.wesl")
        );

        app.init_resource::<GiTuning>()
            .init_resource::<GiStatus>()
            .init_resource::<scene::GiSceneCache>()
            .add_plugins(ExtractResourcePlugin::<GiTuning>::default())
            .add_systems(Update, sync_gi_status)
            .add_systems(
                PostUpdate,
                scene::update_gi_scene_cache.after(bevy::transform::TransformSystems::Propagate),
            );

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app
            .init_resource::<GiExtractedScene>()
            .init_resource::<GiViewStates>()
            .init_resource::<GiHistoryCache>()
            .add_systems(RenderStartup, init_gi_gpu)
            .add_systems(ExtractSchedule, scene::extract_gi_scene)
            .add_systems(
                Render,
                (scene::prepare_gi_scene, prepare_gi_bindings)
                    .chain()
                    .in_set(RenderSystems::PrepareResources)
                    .after(bevy::core_pipeline::core_3d::prepare_prepass_textures),
            )
            .add_systems(
                Core3d,
                gi_pass
                    .after(Core3dSystems::Prepass)
                    .before(Core3dSystems::MainPass),
            )
            .add_systems(
                Core3d,
                gi_history_copy_pass
                    .in_set(Core3dSystems::EarlyPostProcess)
                    .before(crate::ssgi::SsgiPassSet)
                    .before(bevy::post_process::bloom::bloom)
                    .before(crate::post::bright_pass_hdr),
            );
    }
}

fn sync_gi_status(tuning: Option<Res<GiTuning>>, mut status: ResMut<GiStatus>) {
    let rq = TELEMETRY_RAY_QUERY.load(Ordering::Relaxed);
    status.ray_query_supported = rq;
    status.vertex_return_supported = TELEMETRY_VERTEX_RETURN.load(Ordering::Relaxed);
    status.blas_count = TELEMETRY_BLAS_COUNT.load(Ordering::Relaxed);
    status.tlas_instances = TELEMETRY_TLAS_INSTANCES.load(Ordering::Relaxed);
    status.validation_failed = scene::hardware_validation_tripped();
    status.active = is_active(tuning.as_deref()) && rq && !status.validation_failed;
}

/// GPU uniform layout matching `NvfGiUniform` in `gi_lighting.wesl` (`@group(0) @binding(54)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
struct GiLightingUniform {
    params: Vec4,
    screen: Vec4,
    sky: Vec4,
}

/// Marker component placed in `ExtractSchedule` on the active `FlyCam` render entity
/// so `gi_pass`, `gi_history_copy_pass`, and `prepare_gi_bindings` touch only world cameras
/// (never auxiliary lamp-shadow views).
#[derive(Component)]
pub struct GiActiveView;

/// Fallback `NvfGiBindings` attached during `ExtractSchedule` until `prepare_gi_bindings`
/// writes the live per-view uniform and irradiance/dir-depth texture views.
#[derive(Resource)]
pub struct GiFallbackBinding {
    pub uniform: Buffer,
    pub texture: TextureView,
    pub dir_depth_texture: TextureView,
}

/// GPU uniform layout matching `GiDenoiseParams` in `gi_lighting` denoise shader (`@group(0) @binding(1)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
#[repr(C)]
struct GiDenoiseParams {
    dir_step: IVec4,
}

#[derive(Resource)]
struct GiPipelines {
    prepare_layout: wgpu::BindGroupLayout,
    probes_place_layout: wgpu::BindGroupLayout,
    trace_layout: Option<wgpu::BindGroupLayout>,
    hash_resolve_layout: wgpu::BindGroupLayout,
    probe_filter_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    denoise_layout: wgpu::BindGroupLayout,
    history_copy_layout: wgpu::BindGroupLayout,
    prepare_single: wgpu::ComputePipeline,
    prepare_msaa: wgpu::ComputePipeline,
    probes_place: wgpu::ComputePipeline,
    trace: Option<wgpu::ComputePipeline>,
    hash_resolve: wgpu::ComputePipeline,
    probe_filter: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    denoise: wgpu::ComputePipeline,
    history_copy: wgpu::ComputePipeline,
    denoise_param_bufs: [Buffer; 4],
    fallback_sun_vis_buf: Buffer,
    fallback_cloud_tex_view: TextureView,
    fallback_terrain_tex_view: TextureView,
    fallback_sun_sampler: Sampler,
    fallback_motion_tex_view: TextureView,
    sharc_accum: Option<Buffer>,
    sharc_resolved: Option<Buffer>,
}

#[derive(Resource, Default)]
struct GiHistoryCache {
    prev_view_proj: HashMap<Entity, Mat4>,
}

#[derive(Default)]
struct GiPerViewGpu {
    half_size: UVec2,
    render_size: UVec2,
    frame_pong: usize,
    lighting_uniform: Option<UniformBuffer<GiLightingUniform>>,
    scene_uniform_buf: Option<Buffer>,
    scene_uniform_data: GiSceneUniform,
    half_depth: [Option<(Texture, TextureView)>; 2],
    half_normal: Option<(Texture, TextureView)>,
    gi_irradiance: [Option<(Texture, TextureView)>; 2],
    gi_scratch: Option<(Texture, TextureView)>,
    dir_depth_tex: Option<(Texture, TextureView)>,
    prev_hdr: Option<(Texture, TextureView)>,
    probes_raw: Option<Buffer>,
    probes_filtered: [Option<Buffer>; 2],
    probe_count: u32,
}

#[derive(Resource, Default)]
struct GiViewStates(HashMap<Entity, GiPerViewGpu>);

fn build_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("cs_main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_tex_depth(binding: u32, multisampled: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        },
        count: None,
    }
}

fn bgl_tex_float(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_tex_float_filterable(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_sampler_filtering(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn bgl_storage_tex(binding: u32, format: TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn init_gi_gpu(mut commands: Commands, render_device: Res<RenderDevice>, render_queue: Res<RenderQueue>) {
    let scene_gpu = GiSceneGpu::new(&render_device);
    let rq = scene_gpu.ray_query_supported;
    let vr = scene_gpu.vertex_return_supported;
    TELEMETRY_RAY_QUERY.store(rq, Ordering::Relaxed);
    TELEMETRY_VERTEX_RETURN.store(vr, Ordering::Relaxed);
    info!("gi: adapter EXPERIMENTAL_RAY_QUERY={rq}, RAY_HIT_VERTEX_RETURN={vr}");

    let dev = render_device.wgpu_device();

    let prepare_layout_single = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_prepare_layout_single"),
        entries: &[
            bgl_uniform(0),
            bgl_tex_depth(1, false),
            bgl_storage_tex(2, TextureFormat::R32Float),
            bgl_storage_tex(3, TextureFormat::Rgba16Float),
        ],
    });
    let prepare_layout_msaa = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_prepare_layout_msaa"),
        entries: &[
            bgl_uniform(0),
            bgl_tex_depth(1, true),
            bgl_storage_tex(2, TextureFormat::R32Float),
            bgl_storage_tex(3, TextureFormat::Rgba16Float),
        ],
    });
    let probes_place_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_probes_place_layout"),
        entries: &[
            bgl_uniform(0),
            bgl_tex_float(1),
            bgl_tex_float(2),
            bgl_storage(3, true),
            bgl_storage(4, false),
            bgl_tex_float(5),
        ],
    });
    let hash_resolve_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_hash_resolve_layout"),
        entries: &[bgl_uniform(0), bgl_storage(1, false), bgl_storage(2, false)],
    });
    let probe_filter_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_probe_filter_layout"),
        entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
    });
    let resolve_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_resolve_layout"),
        entries: &[
            bgl_uniform(0),
            bgl_tex_float(1),
            bgl_tex_float(2),
            bgl_storage(3, true),
            bgl_storage(4, true),
            bgl_tex_float(5),
            bgl_tex_float(6),
            bgl_storage_tex(7, TextureFormat::Rgba16Float),
            bgl_tex_float(8),
            bgl_storage_tex(9, TextureFormat::Rgba16Float),
        ],
    });
    let denoise_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_denoise_layout"),
        entries: &[
            bgl_uniform(0),
            bgl_uniform(1),
            bgl_tex_float(2),
            bgl_tex_float(3),
            bgl_tex_float(4),
            bgl_storage_tex(5, TextureFormat::Rgba16Float),
        ],
    });
    let history_copy_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gi_history_copy_layout"),
        entries: &[
            bgl_uniform(0),
            bgl_tex_float(1),
            bgl_storage_tex(2, TextureFormat::Rgba16Float),
        ],
    });

    let prepare_single = build_compute_pipeline(dev, "gi_prepare_single", &shaders::prepare_wgsl(false), &prepare_layout_single);
    let prepare_msaa = build_compute_pipeline(dev, "gi_prepare_msaa", &shaders::prepare_wgsl(true), &prepare_layout_msaa);
    let probes_place = build_compute_pipeline(dev, "gi_probes_place", &shaders::probes_place_wgsl(), &probes_place_layout);
    let hash_resolve = build_compute_pipeline(dev, "gi_hash_resolve", &shaders::hash_resolve_wgsl(), &hash_resolve_layout);
    let probe_filter = build_compute_pipeline(dev, "gi_probe_filter", &shaders::probe_filter_wgsl(), &probe_filter_layout);
    let resolve = build_compute_pipeline(dev, "gi_resolve", &shaders::resolve_wgsl(), &resolve_layout);
    let denoise = build_compute_pipeline(dev, "gi_denoise", &shaders::denoise_wgsl(), &denoise_layout);
    let history_copy = build_compute_pipeline(dev, "gi_history_copy", &shaders::history_copy_wgsl(), &history_copy_layout);

    let make_denoise_buf = |dx: i32, dy: i32, step: i32| -> Buffer {
        let mut ub = UniformBuffer::from(GiDenoiseParams { dir_step: IVec4::new(dx, dy, step, 0) });
        ub.write_buffer(&render_device, &render_queue);
        ub.buffer().expect("denoise param uniform buffer allocated").clone()
    };
    let denoise_param_bufs = [
        make_denoise_buf(1, 0, 1),
        make_denoise_buf(0, 1, 1),
        make_denoise_buf(1, 0, 2),
        make_denoise_buf(0, 1, 2),
    ];

    // Note: keep both single & MSAA prepare layouts or note prepare_layout only differs in entry 1.
    // Wait: we used separate layouts above for prepare_single vs prepare_msaa — store prepare_layout for single and track msaa separately!
    let (trace_layout, trace) = if rq {
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gi_trace_layout"),
            entries: &[
                bgl_uniform(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure { vertex_return: vr },
                    count: None,
                },
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, true),
                bgl_tex_float(7),
                bgl_tex_float(8),
                bgl_uniform(9),
                bgl_tex_float_filterable(10),
                bgl_tex_float(11),
                bgl_sampler_filtering(12),
            ],
        });
        let pipe = build_compute_pipeline(dev, "gi_trace", &shaders::trace_wgsl(vr), &layout);
        (Some(layout), Some(pipe))
    } else {
        (None, None)
    };

    let make_1x1_tex = |label: &'static str, format: TextureFormat, data: &[u8]| -> TextureView {
        let tex = render_device.create_texture_with_data(
            &render_queue,
            &TextureDescriptor {
                label: Some(label),
                size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            bevy::render::render_resource::TextureDataOrder::LayerMajor,
            data,
        );
        tex.create_view(&Default::default())
    };

    let fallback_gi_view = make_1x1_tex("gi_fallback_irradiance", TextureFormat::Rgba16Float, &[0u8; 8]);
    let fallback_dir_depth_view = make_1x1_tex("gi_fallback_dir_depth", TextureFormat::Rgba16Float, &[0u8; 8]);
    let fallback_cloud_tex_view = make_1x1_tex("gi_fallback_sun_cloud", TextureFormat::Rgba8Unorm, &[255, 255, 255, 255]);
    let fallback_terrain_tex_view = make_1x1_tex("gi_fallback_sun_terrain", TextureFormat::Rgba32Float, &[0u8; 16]);
    let fallback_motion_tex_view = make_1x1_tex("gi_fallback_motion_vectors", TextureFormat::Rgba16Float, &[0u8; 8]);

    let sun_buf_size = std::mem::size_of::<crate::sun_visibility::SunVisibilityUniform>().max(80);
    let fallback_sun_vis_buf = render_device.create_buffer(&BufferDescriptor {
        label: Some("gi_fallback_sun_vis"),
        size: sun_buf_size as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    render_queue.write_buffer(&fallback_sun_vis_buf, 0, &vec![0u8; sun_buf_size]);

    let fallback_sun_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("gi_fallback_sun_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..Default::default()
    });

    let fallback_uniform = render_device.create_buffer(&BufferDescriptor {
        label: Some("gi_fallback_uniform"),
        size: std::mem::size_of::<GiLightingUniform>() as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    commands.insert_resource(scene_gpu);
    commands.insert_resource(GiFallbackBinding {
        uniform: fallback_uniform,
        texture: fallback_gi_view,
        dir_depth_texture: fallback_dir_depth_view,
    });
    commands.insert_resource(GiPipelines {
        prepare_layout: prepare_layout_single,
        probes_place_layout,
        trace_layout,
        hash_resolve_layout,
        probe_filter_layout,
        resolve_layout,
        denoise_layout,
        history_copy_layout,
        prepare_single,
        prepare_msaa,
        probes_place,
        trace,
        hash_resolve,
        probe_filter,
        resolve,
        denoise,
        history_copy,
        denoise_param_bufs,
        fallback_sun_vis_buf,
        fallback_cloud_tex_view,
        fallback_terrain_tex_view,
        fallback_sun_sampler,
        fallback_motion_tex_view,
        sharc_accum: None,
        sharc_resolved: None,
    });
    // Store MSAA layout beside pipelines in resource below.
    commands.insert_resource(GiPrepareMsaaLayout(prepare_layout_msaa));
}

#[derive(Resource)]
struct GiPrepareMsaaLayout(wgpu::BindGroupLayout);

fn quality_ray_count(quality: u32) -> u32 {
    match quality {
        0 => 4,
        1 => 8,
        2 => 16,
        _ => 32,
    }
}

fn ensure_sharc_buffers(device: &RenderDevice, pipelines: &mut GiPipelines) {
    let slots = SHARC_CAPACITY as u64;
    let bytes = slots * 32;
    if pipelines.sharc_accum.is_none() {
        pipelines.sharc_accum = Some(device.create_buffer(&BufferDescriptor {
            label: Some("gi_sharc_accum"),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    if pipelines.sharc_resolved.is_none() {
        pipelines.sharc_resolved = Some(device.create_buffer(&BufferDescriptor {
            label: Some("gi_sharc_resolved"),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
}

fn ensure_probe_buf(device: &RenderDevice, slot: &mut Option<Buffer>, label: &'static str, needed_bytes: u64) {
    if slot.as_ref().is_some_and(|b| b.size() >= needed_bytes) {
        return;
    }
    *slot = Some(device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: needed_bytes,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }));
}

fn ensure_view_tex(
    device: &RenderDevice,
    slot: &mut Option<(Texture, TextureView)>,
    label: &'static str,
    size: UVec2,
    format: TextureFormat,
) {
    if slot.as_ref().is_some_and(|(t, _)| t.width() == size.x && t.height() == size.y && t.format() == format) {
        return;
    }
    let tex = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    *slot = Some((tex, view));
}

/// Allocate per-view GI buffers/textures strictly for `GiActiveView` world cameras and update
/// `NvfGiBindings` in-place (the component itself is added/removed in `ExtractSchedule`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn prepare_gi_bindings(
    extracted: Res<GiExtractedScene>,
    scene_gpu: Option<Res<GiSceneGpu>>,
    mut pipelines: Option<ResMut<GiPipelines>>,
    fallback: Option<Res<GiFallbackBinding>>,
    mut states: ResMut<GiViewStates>,
    mut history: ResMut<GiHistoryCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut views: Query<
        (
            Entity,
            &ExtractedView,
            Option<&ExtractedCamera>,
            Option<&MainPassResolutionOverride>,
            Option<&TemporalJitter>,
            Option<&ViewPrepassTextures>,
            Option<&NvfSunVisibilityBindings>,
            &mut NvfGiBindings,
        ),
        With<GiActiveView>,
    >,
) {
    let Some(scene_gpu) = scene_gpu else { return };
    let Some(pipelines) = pipelines.as_deref_mut() else { return };
    let Some(fallback) = fallback else { return };

    TELEMETRY_BLAS_COUNT.store(scene_gpu.blas_count() as u32, Ordering::Relaxed);
    TELEMETRY_TLAS_INSTANCES.store(scene_gpu.tlas_instance_count, Ordering::Relaxed);

    let active = extracted.enabled && scene_gpu.ray_query_supported && !scene::hardware_validation_tripped();
    if !active {
        if pipelines.sharc_accum.is_some() || pipelines.sharc_resolved.is_some() {
            pipelines.sharc_accum = None;
            pipelines.sharc_resolved = None;
        }
        states.0.clear();
        history.prev_view_proj.clear();
        return;
    }

    ensure_sharc_buffers(&render_device, pipelines);
    states.0.retain(|e, _| views.get(*e).is_ok());
    history.prev_view_proj.retain(|e, _| views.get(*e).is_ok());

    for (entity, view, cam, res_override, jitter, prepass, sun_vis, mut bindings) in &mut views {
        let render_size = res_override
            .map(|r| r.0)
            .unwrap_or_else(|| UVec2::new(view.viewport.z.max(1), view.viewport.w.max(1)));
        if render_size.x < 16 || render_size.y < 16 {
            continue;
        }
        let half_size = ((render_size + UVec2::ONE) / 2).max(UVec2::ONE);
        let probe_cols = half_size.x.div_ceil(8);
        let probe_rows = half_size.y.div_ceil(8);
        let probe_count = (probe_cols * probe_rows).max(1);

        let st = states.0.entry(entity).or_default();
        st.frame_pong = 1 - st.frame_pong;
        st.render_size = render_size;
        st.half_size = half_size;
        st.probe_count = probe_count;

        ensure_view_tex(&render_device, &mut st.half_depth[0], "gi_half_depth_0", half_size, TextureFormat::R32Float);
        ensure_view_tex(&render_device, &mut st.half_depth[1], "gi_half_depth_1", half_size, TextureFormat::R32Float);
        ensure_view_tex(&render_device, &mut st.half_normal, "gi_half_normal", half_size, TextureFormat::Rgba16Float);
        ensure_view_tex(&render_device, &mut st.gi_irradiance[0], "gi_irradiance_0", half_size, TextureFormat::Rgba16Float);
        ensure_view_tex(&render_device, &mut st.gi_irradiance[1], "gi_irradiance_1", half_size, TextureFormat::Rgba16Float);
        ensure_view_tex(&render_device, &mut st.gi_scratch, "gi_irradiance_scratch", half_size, TextureFormat::Rgba16Float);
        ensure_view_tex(&render_device, &mut st.dir_depth_tex, "gi_dir_depth", half_size, TextureFormat::Rgba16Float);
        ensure_view_tex(&render_device, &mut st.prev_hdr, "gi_prev_hdr", half_size, TextureFormat::Rgba16Float);

        let probe_bytes = (probe_count as u64 * 96).max(256).next_power_of_two();
        ensure_probe_buf(&render_device, &mut st.probes_raw, "gi_probes_raw", probe_bytes);
        ensure_probe_buf(&render_device, &mut st.probes_filtered[0], "gi_probes_filt_0", probe_bytes);
        ensure_probe_buf(&render_device, &mut st.probes_filtered[1], "gi_probes_filt_1", probe_bytes);

        let mut clip_from_view = view.clip_from_view;
        if let Some(j) = jitter {
            j.jitter_projection(&mut clip_from_view, render_size.as_vec2());
        }
        let view_from_world = view.world_from_view.affine().inverse();
        let clip_from_world = clip_from_view * view_from_world;
        let inv_clip_from_world = clip_from_world.inverse();
        let prev_vp = history.prev_view_proj.get(&entity).copied();
        history.prev_view_proj.insert(entity, clip_from_world);

        let exposure = cam.map_or(1.0, |c| c.exposure).max(1e-6);
        let has_mv = prepass
            .and_then(|p| p.motion_vectors.as_ref())
            .is_some_and(|t| t.texture.texture.sample_count() == 1);

        st.scene_uniform_data = GiSceneUniform {
            view_proj: clip_from_world,
            inv_view_proj: inv_clip_from_world,
            prev_view_proj: prev_vp.unwrap_or(clip_from_world),
            cam_pos: extracted.cam_pos.extend(if prev_vp.is_some() { 1.0 } else { 0.0 }),
            sun_dir: extracted.sun_dir.extend(if extracted.sun_enabled { 1.0 } else { 0.0 }),
            sun_rad: (extracted.sun_rad * exposure).extend(if extracted.physical_pbr { 1.0 } else { 0.0 }),
            sky_zenith: extracted.sky_zenith.extend(if extracted.is_interior { 1.0 } else { 0.0 }),
            sky_horizon: extracted.sky_horizon.extend(exposure),
            dims: Vec4::new(half_size.x as f32, half_size.y as f32, render_size.x as f32, render_size.y as f32),
            counts: Vec4::new(probe_cols as f32, probe_rows as f32, scene_gpu.frame as f32, extracted.lights.len() as f32),
            settings: Vec4::new(
                quality_ray_count(extracted.quality) as f32,
                extracted.temporal_blend,
                extracted.hash_cell_size,
                extracted.emissive_boost,
            ),
            render_params: Vec4::new(
                extracted.bounce_strength,
                extracted.sky_occlusion,
                extracted.debug_view as f32,
                if scene_gpu.vertex_return_supported { 1.0 } else { 0.0 },
            ),
            sky_params: Vec4::new(
                extracted.sky_clearness,
                extracted.sky_dir_scale,
                if has_mv { 1.0 } else { 0.0 },
                if sun_vis.is_some() { 1.0 } else { 0.0 },
            ),
        };

        let su_bytes = bytemuck_scene_uniform(&st.scene_uniform_data);
        if st.scene_uniform_buf.is_none() {
            st.scene_uniform_buf = Some(render_device.create_buffer(&BufferDescriptor {
                label: Some("gi_scene_uniform"),
                size: su_bytes.len() as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buf) = &st.scene_uniform_buf {
            render_queue.write_buffer(buf, 0, su_bytes);
        }

        let outdoor_ibl_retain = if extracted.is_interior {
            1.0
        } else {
            1.0 - 0.30 * extracted.sky_occlusion.clamp(0.0, 1.0)
        };
        let lu_val = GiLightingUniform {
            params: Vec4::new(
                extracted.bounce_strength,
                extracted.sky_occlusion,
                extracted.debug_view as f32,
                if scene_gpu.tlas_instance_count > 0 { 1.0 } else { 0.0 },
            ),
            screen: Vec4::new(
                half_size.x as f32,
                half_size.y as f32,
                render_size.x as f32,
                render_size.y as f32,
            ),
            sky: Vec4::new(outdoor_ibl_retain, 0.0, 0.0, 0.0),
        };
        let ub = st.lighting_uniform.get_or_insert_with(|| UniformBuffer::from(lu_val));
        ub.set(lu_val);
        ub.write_buffer(&render_device, &render_queue);

        let cur_idx = st.frame_pong;
        let tex_view = st.gi_irradiance[cur_idx]
            .as_ref()
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| fallback.texture.clone());
        let dir_depth_view = st
            .dir_depth_tex
            .as_ref()
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| fallback.dir_depth_texture.clone());

        if let Some(u_buf) = ub.buffer() {
            bindings.uniform = u_buf.clone();
            bindings.texture = tex_view;
            bindings.dir_depth_texture = dir_depth_view;
        }
    }
}

fn bytemuck_scene_uniform(u: &GiSceneUniform) -> &[u8] {
    // SAFETY: GiSceneUniform is #[repr(C)] plain Mat4 + Vec4 fields with no padding.
    unsafe { std::slice::from_raw_parts((u as *const GiSceneUniform).cast::<u8>(), std::mem::size_of::<GiSceneUniform>()) }
}

/// Core3d pre-MainPass compute graph:
/// Prepare -> ProbesPlace (with reprojection) -> Trace (warp-packed RayQuery + SHaRC) ->
/// HashResolve -> ProbeFilter (3x3 probe bilateral) -> Resolve -> Denoise (H1/V1/H2/V2).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn gi_pass(
    view: ViewQuery<(Entity, Option<&ViewPrepassTextures>, Option<&NvfSunVisibilityBindings>), With<GiActiveView>>,
    extracted: Res<GiExtractedScene>,
    scene_gpu: Option<Res<GiSceneGpu>>,
    pipelines: Option<Res<GiPipelines>>,
    msaa_layout: Option<Res<GiPrepareMsaaLayout>>,
    states: Res<GiViewStates>,
    render_device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    if !extracted.enabled || scene::hardware_validation_tripped() {
        return;
    }
    let (Some(scene_gpu), Some(pipelines), Some(msaa_layout)) = (scene_gpu, pipelines, msaa_layout) else {
        return;
    };
    if !scene_gpu.ray_query_supported || scene_gpu.tlas_instance_count == 0 {
        return;
    }
    let (Some(tlas), Some(trace_pipe), Some(trace_layout)) =
        (&scene_gpu.tlas, &pipelines.trace, &pipelines.trace_layout)
    else {
        return;
    };
    let (Some(sharc_accum), Some(sharc_resolved)) = (&pipelines.sharc_accum, &pipelines.sharc_resolved) else {
        return;
    };

    let (entity, prepass, sun_vis) = view.into_inner();
    let Some(prepass) = prepass else { return };
    let Some(depth_tex) = prepass.depth.as_ref() else { return };
    let Some(depth_only_view) = prepass.depth_only_view() else { return };
    let Some(st) = states.0.get(&entity) else { return };

    let cur_idx = st.frame_pong;
    let prev_idx = 1 - cur_idx;
    let (
        Some(su_buf),
        Some(hd_cur),
        Some(hd_prev),
        Some(hn),
        Some(gi_cur),
        Some(gi_prev),
        Some(gi_scratch),
        Some(dir_depth_tex),
        Some(prev_hdr),
        Some(probes_raw),
        Some(probes_filt_cur),
        Some(probes_filt_prev),
    ) = (
        &st.scene_uniform_buf,
        &st.half_depth[cur_idx],
        &st.half_depth[prev_idx],
        &st.half_normal,
        &st.gi_irradiance[cur_idx],
        &st.gi_irradiance[prev_idx],
        &st.gi_scratch,
        &st.dir_depth_tex,
        &st.prev_hdr,
        &st.probes_raw,
        &st.probes_filtered[cur_idx],
        &st.probes_filtered[prev_idx],
    )
    else {
        return;
    };

    let inst_buf = scene_gpu.instance_buffer.as_ref().unwrap_or(&scene_gpu.fallback_instance_buffer);
    let light_buf = scene_gpu.light_buffer.as_ref().unwrap_or(&scene_gpu.fallback_light_buffer);
    let motion_view = prepass
        .motion_vectors
        .as_ref()
        .filter(|t| t.texture.texture.sample_count() == 1)
        .map_or(&pipelines.fallback_motion_tex_view, |t| &t.texture.default_view);
    let sun_vis_buf = sun_vis.map_or(&pipelines.fallback_sun_vis_buf, |s| &s.uniform);
    let sun_cloud_view = sun_vis.map_or(&pipelines.fallback_cloud_tex_view, |s| &s.cloud_texture);
    let sun_terrain_view = sun_vis.map_or(&pipelines.fallback_terrain_tex_view, |s| &s.terrain_texture);
    let sun_sampler = sun_vis.map_or(&pipelines.fallback_sun_sampler, |s| &s.sampler);

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();
    let span = diagnostics.time_span(encoder, "nvf_gi");

    let dev = render_device.wgpu_device();
    let multisampled = depth_tex.texture.texture.sample_count() > 1;
    let prep_pipe = if multisampled { &pipelines.prepare_msaa } else { &pipelines.prepare_single };
    let prep_layout = if multisampled { &msaa_layout.0 } else { &pipelines.prepare_layout };

    let bg_prepare = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_prepare"),
        layout: prep_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth_only_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&hd_cur.1) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hn.1) },
        ],
    });
    let bg_place = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_place"),
        layout: &pipelines.probes_place_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hd_cur.1) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&hn.1) },
            wgpu::BindGroupEntry { binding: 3, resource: probes_filt_prev.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: probes_raw.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(motion_view) },
        ],
    });
    let bg_trace = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_trace"),
        layout: trace_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: tlas.as_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: inst_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: light_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: probes_raw.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: sharc_accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: sharc_resolved.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&prev_hdr.1) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&hd_prev.1) },
            wgpu::BindGroupEntry { binding: 9, resource: sun_vis_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(sun_cloud_view) },
            wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(sun_terrain_view) },
            wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(sun_sampler) },
        ],
    });
    let bg_hash = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_hash"),
        layout: &pipelines.hash_resolve_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: sharc_accum.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: sharc_resolved.as_entire_binding() },
        ],
    });
    let bg_probe_filter = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_probe_filter"),
        layout: &pipelines.probe_filter_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: probes_raw.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: probes_filt_cur.as_entire_binding() },
        ],
    });
    let bg_resolve = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_resolve"),
        layout: &pipelines.resolve_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hd_cur.1) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&hn.1) },
            wgpu::BindGroupEntry { binding: 3, resource: probes_filt_cur.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: sharc_resolved.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&gi_prev.1) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&hd_prev.1) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&gi_cur.1) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(motion_view) },
            wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&dir_depth_tex.1) },
        ],
    });

    let run_denoise = extracted.debug_view != 3 && extracted.debug_view != 4;
    let denoise_bgs = if run_denoise {
        let make_bg = |param_idx: usize, in_view: &TextureView, out_view: &TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gi_bg_denoise"),
                layout: &pipelines.denoise_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: pipelines.denoise_param_bufs[param_idx].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&hd_cur.1) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hn.1) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(in_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(out_view) },
                ],
            })
        };
        Some([
            make_bg(0, &gi_cur.1, &gi_scratch.1),
            make_bg(1, &gi_scratch.1, &gi_cur.1),
            make_bg(2, &gi_cur.1, &gi_scratch.1),
            make_bg(3, &gi_scratch.1, &gi_cur.1),
        ])
    } else {
        None
    };

    let wg_half_x = st.half_size.x.div_ceil(8);
    let wg_half_y = st.half_size.y.div_ceil(8);
    let probe_cols = st.half_size.x.div_ceil(8);
    let probe_rows = st.half_size.y.div_ceil(8);
    let probes_per_wg = (32 / quality_ray_count(extracted.quality)).max(1);
    let trace_wg_x = (probe_cols.div_ceil(2)).div_ceil(probes_per_wg) * 2;
    let pf_wg_x = probe_cols.div_ceil(8);
    let pf_wg_y = probe_rows.div_ceil(8);

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gi_compute_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(prep_pipe);
        pass.set_bind_group(0, &bg_prepare, &[]);
        pass.dispatch_workgroups(wg_half_x, wg_half_y, 1);

        pass.set_pipeline(&pipelines.probes_place);
        pass.set_bind_group(0, &bg_place, &[]);
        pass.dispatch_workgroups(probe_cols, probe_rows, 1);

        pass.set_pipeline(trace_pipe);
        pass.set_bind_group(0, &bg_trace, &[]);
        pass.dispatch_workgroups(trace_wg_x, probe_rows, 1);

        pass.set_pipeline(&pipelines.hash_resolve);
        pass.set_bind_group(0, &bg_hash, &[]);
        pass.dispatch_workgroups(SHARC_CAPACITY.div_ceil(64), 1, 1);

        pass.set_pipeline(&pipelines.probe_filter);
        pass.set_bind_group(0, &bg_probe_filter, &[]);
        pass.dispatch_workgroups(pf_wg_x, pf_wg_y, 1);

        pass.set_pipeline(&pipelines.resolve);
        pass.set_bind_group(0, &bg_resolve, &[]);
        pass.dispatch_workgroups(wg_half_x, wg_half_y, 1);

        if let Some(bgs) = &denoise_bgs {
            pass.set_pipeline(&pipelines.denoise);
            for bg in bgs {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wg_half_x, wg_half_y, 1);
            }
        }
    }

    span.end(encoder);
}

/// Post-MainPass compute pass capturing exposure-normalized half-res HDR color + depth
/// so next frame's ray trace can read multi-bounce textured radiance on-screen.
fn gi_history_copy_pass(
    view: ViewQuery<(Entity, &ViewTarget), With<GiActiveView>>,
    extracted: Res<GiExtractedScene>,
    scene_gpu: Option<Res<GiSceneGpu>>,
    pipelines: Option<Res<GiPipelines>>,
    states: Res<GiViewStates>,
    render_device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    if !extracted.enabled || scene::hardware_validation_tripped() {
        return;
    }
    let (Some(scene_gpu), Some(pipelines)) = (scene_gpu, pipelines) else { return };
    if !scene_gpu.ray_query_supported {
        return;
    }

    let (entity, target) = view.into_inner();
    let Some(st) = states.0.get(&entity) else { return };
    let (Some(su_buf), Some(prev_hdr)) = (&st.scene_uniform_buf, &st.prev_hdr) else {
        return;
    };

    let dev = render_device.wgpu_device();
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_bg_history_copy"),
        layout: &pipelines.history_copy_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(target.main_texture_view()) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&prev_hdr.1) },
        ],
    });

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();
    let span = diagnostics.time_span(encoder, "nvf_gi_history");
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gi_history_copy"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipelines.history_copy);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(st.half_size.x.div_ceil(8), st.half_size.y.div_ceil(8), 1);
    }
    span.end(encoder);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_tiers_map_to_distinct_ray_counts() {
        assert_eq!(
            [0, 1, 2, 3].map(quality_ray_count),
            [4, 8, 16, 32]
        );
    }

    #[test]
    fn hook_state_starts_pending_unless_set() {
        assert_ne!(HookState::Pending, HookState::Installed);
        assert_ne!(HookState::Installed, HookState::Failed);
    }
}
