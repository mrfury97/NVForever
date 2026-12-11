//! Grass: plants generated on the landscape textures that name grass types (LTEX GNAM →
//! GRAS), not placed by references. Where they stand is `fnv_world::grass::place`; this
//! module draws them: per cell quadrant and grass type, every plant's copy of the type's
//! model merged into one mesh, drawn with [`GrassMaterial`] (grass.wesl), which sways the
//! plants in the wind and lowers them into the ground beyond the grass distance.
//! Facts, sources and confidence tags: docs/spec-notes/grass.md.
//!
//! Grass fires (`nvf_play::grass_fire`, docs/design/grass-fire.md): the patches each
//! cell's plants stand on are the fires' fuel ([`GrassCtx::spawn`]), and every grass
//! material reads the fires' burn map ([`GrassBurn`]), which blackens and then sinks the
//! plants of the patches that burn (grass.wesl, "Burning").

use crate::fade::CellFade;
use crate::world::{bevy_to_game, WorldData};
use bevy::asset::{embedded_asset, RenderAssetUsages};
use bevy::camera::primitives::Aabb;
use bevy::ecs::system::SystemParam;
use bevy::light::{NotShadowCaster, NvfDirectionalShadowOnly};
use bevy::math::Affine3A;
use bevy::mesh::{MeshVertexBufferLayoutRef, PrimitiveTopology};
use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline, NvfDrawVertexCount};
use bevy::prelude::*;
use bevy::render::batching::NoAutomaticBatching;
use bevy::render::render_resource::{AsBindGroup, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError};
use bevy::render::storage::ShaderBuffer;
use bevy::shader::ShaderRef;
use bevy::tasks::{futures::check_ready, Task};
use fnv_nif::scene::{mesh_data, scene_objects, Decoded, SceneObject};
use fnv_nif::NifFile;
use fnv_world::grass::{load_grass, place_on, texture_grasses, Grass, GrassSettings, Plant};
use fnv_world::land::{load_land, Land, LandParts};
use fnv_world::land_surface::Surface;
use fnv_world::CELL_SIZE;
use nvf_play::grass_fire::GrassFires;
use nvf_assets::model::ModelCtx;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub type GrassMaterial = ExtendedMaterial<StandardMaterial, GrassSway>;

const SHADER: &str = "embedded://nvforever/grass.wesl";

/// How far a vertex with sway weight 1 moves at no wind and at full wind (game units):
/// the game's `[Grass] fGrassWindMagnitudeMin` and `fGrassWindMagnitudeMax` [documented:
/// `Fallout_default.ini`; hypothesis: what they scale, grass.md §5].
const WIND_MAGNITUDE: (f32, f32) = (5.0, 125.0);

/// The `GrassParams` uniform of grass.wesl.
#[derive(Clone, Copy, Debug, Default, ShaderType, Reflect)]
pub struct GrassParams {
    /// xyz: wind direction (Bevy world space, horizontal, unit); w: how far a vertex with
    /// sway weight 1 moves (game units).
    pub wind: Vec4,
    /// x: wave angular speed (rad/s); y: distance at which the grass starts to go; z:
    /// distance over which it goes (game units); w: the shape's tuft height before the plant's
    /// scale (game units), for the canopy's root shading (grass.wesl `NVF_CANOPY`).
    pub motion: Vec4,
    /// x: factor on the ambient light; y: factor on every other light (the sun);
    /// z: tuft horizontal radius before plant scale (game units); w: >0.5 uses canopy normals.
    pub light: Vec4,
    /// Parameters before the most recent change; used only on that rendered frame.
    pub previous_wind: Vec4,
    pub previous_motion: Vec4,
    /// x: rendered frame of the change (FrameCount increments in Last);
    /// y: shape index count per plant.
    pub change_frame: UVec4,
}

/// Pipeline specialization key for [`GrassSway`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GrassSwayKey {
    pub translucency: bool,
}

impl From<&GrassSway> for GrassSwayKey {
    fn from(s: &GrassSway) -> Self {
        Self { translucency: s.translucency }
    }
}

/// The extension part of [`GrassMaterial`]: GPU-instanced vertex pulling from prototype
/// shape buffers + per-chunk plant storage buffer, used for main pass, prepass and shadows.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
#[bind_group_data(GrassSwayKey)]
pub struct GrassSway {
    /// Whether grass backlit scrub translucency / foliage SSS is enabled for this chunk.
    pub translucency: bool,
    #[uniform(100)]
    pub params: GrassParams,
    /// The grass fires' burn map ([`GrassBurn`]), read by the vertex and fragment shaders.
    #[texture(101)]
    pub burn: Handle<Image>,
    /// Shared per-shape prototype vertices (`GrassProtoVertex`, 3 × vec4 each).
    #[storage(102, read_only)]
    pub shape_verts: Handle<ShaderBuffer>,
    /// Shared per-shape triangle indices (`u32`).
    #[storage(103, read_only)]
    pub shape_indices: Handle<ShaderBuffer>,
    /// Per-chunk plant instances (`GrassPlant`, 3 × vec4 = 48 bytes per plant).
    #[storage(104, read_only)]
    pub plants: Handle<ShaderBuffer>,
}

impl Default for GrassSway {
    fn default() -> Self {
        Self {
            translucency: true,
            params: GrassParams::default(),
            burn: Handle::default(),
            shape_verts: Handle::default(),
            shape_indices: Handle::default(),
            plants: Handle::default(),
        }
    }
}

/// The grass fires' burn map as a texture: one texel per patch, wrapping
/// (`nvf_play::grass_fire`, module notes), copied from the fires when it changes
/// (`crate::grass_fire_fx`). All zero (nothing burnt) without fires.
#[derive(Resource)]
pub struct GrassBurn(pub Handle<Image>);

impl FromWorld for GrassBurn {
    fn from_world(world: &mut World) -> Self {
        use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
        let n = nvf_play::grass_fire::MAP as u32;
        let image = Image::new_fill(Extent3d { width: n, height: n, depth_or_array_layers: 1 }, TextureDimension::D2, &[0], TextureFormat::R8Unorm, RenderAssetUsages::default());
        GrassBurn(world.resource_mut::<Assets<Image>>().add(image))
    }
}

/// Whether grass takes the ambient occlusion in the lighting (ssao_lighting.rs) where
/// bevy_pbr's rule gives it the def (it writes depth, in the prepass with its coverage). On by
/// default; the switch to leave the swaying blades out if their shimmer in shade outweighs
/// the darker roots in pictures [engineering choice, #2897 stage two plan §4].
const GRASS_READS_AMBIENT_OCCLUSION: bool = true;

impl MaterialExtension for GrassSway {
    fn vertex_shader() -> ShaderRef {
        SHADER.into()
    }
    fn prepass_vertex_shader() -> ShaderRef {
        SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        SHADER.into()
    }
    fn specialize(
        _: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // Geometry is pulled from storage buffers (@binding(102..104)) by @builtin(vertex_index).
        // Keep one zero-stride, empty-attribute slot so Bevy's pipeline_specializer (which keys
        // on `buffers[0]`) succeeds while wgpu imposes no per-vertex buffer bounds on slot 0.
        descriptor.vertex.buffers = vec![bevy::mesh::VertexBufferLayout {
            array_stride: 0,
            step_mode: bevy::render::render_resource::VertexStepMode::Vertex,
            attributes: Vec::new(),
        }];
        // Grass fades in and out with its cell (fade.rs).
        nvf_assets::fade_prepass(descriptor, key.mesh_key);
        nvf_assets::enable_foliage_canopy(descriptor);
        if key.bind_group_data.translucency
            && nvf_assets::authored::physical_pbr()
            && nvf_assets::authored::sss_enabled()
            && !descriptor.vertex.shader_defs.contains(&"PREPASS_PIPELINE".into())
        {
            if let Some(fragment) = descriptor.fragment.as_mut() {
                if !fragment.shader_defs.contains(&"NVF_FOLIAGE_SSS".into()) {
                    fragment.shader_defs.push("NVF_FOLIAGE_SSS".into());
                }
            }
        }
        if !GRASS_READS_AMBIENT_OCCLUSION {
            nvf_assets::ambient_occlusion_opt_out(descriptor);
        }
        // A multisampled view with a depth-only prepass: the prepass writes the share of
        // the pixel's samples each blade covers, and the main pass tests depth for
        // equality (nvf_assets `grass_edges`).
        if nvf_assets::grass_edges(descriptor, key.mesh_key) {
            return Ok(());
        }
        // Main pass of any other multisampled view: the fragment's alpha is the share of
        // the pixel's samples it covers.
        let prepass = descriptor.vertex.shader_defs.contains(&"PREPASS_PIPELINE".into());
        if !prepass && descriptor.multisample.count > 1 {
            if let Some(fragment) = descriptor.fragment.as_mut() {
                fragment.shader_defs.push("GRASS_COVERAGE".into());
                descriptor.multisample.alpha_to_coverage_enabled = true;
            }
        }
        // Without multisampling both passes test the alpha at the cutoff: the main pass
        // tests depth for equality with the prepass (left alone with alpha to coverage).
        nvf_assets::depth_equal(descriptor, key.mesh_key);
        Ok(())
    }
}

/// Grass settings from the command line.
#[derive(Resource, Clone, Copy, Debug)]
pub struct GrassConfig {
    /// Grass grows and is drawn (`--no-grass`; the settings page switches it while the
    /// game runs: off hides what has grown and grows none on the cells loaded from then
    /// on, on shows it again and grows what those cells are owed, [`GrassOwed`]).
    pub enabled: bool,
    /// Grass is fully drawn up to this distance from the camera (the game's
    /// `fGrassStartFadeDistance`) and gone `fade_range` further (`fGrassFadeRange`).
    pub fade_start: f32,
    pub fade_range: f32,
    /// Factors on the ambient light and on the sun's light for grass (grass.md §5).
    pub light: (f32, f32),
    pub generate: GrassSettings,
}

/// One shape of a grass model, kept as shared GPU prototype storage buffers: every chunk
/// instances it with 48 bytes per plant instead of duplicating the mesh's vertices.
struct GrassShape {
    verts_buf: Handle<ShaderBuffer>,
    indices_buf: Handle<ShaderBuffer>,
    index_count: u32,
    local_lo: Vec3,
    local_hi: Vec3,
    base_material: StandardMaterial,
    params: GrassParams,
}

struct GrassModel {
    shapes: Vec<GrassShape>,
}

/// Grass types, the textures that grow them and their models, loaded on first use.
#[derive(Resource, Default)]
pub struct GrassCache {
    types: Vec<Grass>,
    by_form: HashMap<u32, Option<usize>>,
    /// LTEX FormID → indices into `types`.
    texture_types: HashMap<u32, Vec<usize>>,
    /// Per index into `types`; `None` remembers a failure.
    models: HashMap<usize, Option<Arc<GrassModel>>>,
    /// Shared 1-vertex placeholder mesh carrying the vertex attribute layout for pipeline specialization.
    dummy_mesh: Option<Handle<Mesh>>,
    /// Latest wind & fade parameters pushed by [`wind`], applied immediately to newly spawned chunks.
    current_wind: Vec4,
    current_fade: Vec2,
    wind_initialized: bool,
    /// Plants in the loaded cells, and those of them near enough to be drawn.
    pub plants: usize,
    pub plants_in_range: usize,
    /// Plants generated since the start, and the time spent placing them and building
    /// their meshes (part of the cells' loading time).
    pub plants_generated: usize,
    pub build_ms: f64,
}

impl GrassCache {
    /// Grass models made (the stress census).
    pub fn models(&self) -> usize {
        self.models.values().flatten().count()
    }

    pub fn describe(&self) -> String {
        format!("grass {} plants ({} in range, {} types)", self.plants, self.plants_in_range, self.models.values().flatten().count())
    }
}

/// A grass mesh: the plants of one type in one quadrant of a cell. Where it casts shadows
/// (Physical lighting, [`GrassCtx::take_in`]) it casts them for the sun and the moon only:
/// never for a lamp or the flashlight, with the lamp grid on or off (bevy_light
/// `NvfDirectionalShadowOnly`, engine/vendor/README.md "directional shadow only"), nor for
/// the first-person arms' shade light (player_body.rs `near_shade_casters`) [design, #6075].
#[derive(Component)]
#[require(NvfDirectionalShadowOnly)]
pub struct GrassChunk {
    /// Centre (game space, world) and radius of its bounds.
    centre: Vec3,
    radius: f32,
    plants: u32,
}

#[cfg(test)]
impl GrassChunk {
    pub(crate) fn test_stub() -> Self {
        Self { centre: Vec3::ZERO, radius: 1.0, plants: 1 }
    }
}

/// On a cell whose grass was not grown because grass was switched off: what growing it
/// takes, once grass is switched on ([`grow_owed`]).
#[derive(Component, Clone, Copy, Debug)]
pub struct GrassOwed {
    land: u32,
    grid: (i32, i32),
    water: Option<f32>,
}

/// Remembers a loaded exterior cell's landscape identity so live grass density/spacing
/// changes ([`GrassTuning`]) can despawn and regrow loaded cells without reloading the world.
#[derive(Component, Clone, Copy, Debug)]
pub struct GrassSource {
    land: u32,
    grid: (i32, i32),
    water: Option<f32>,
}

/// Debounce delay (seconds) before regrowing loaded cells after a live density/spacing edit.
const REGROW_DEBOUNCE_SECS: f32 = 0.20;

#[derive(SystemParam)]
pub struct GrassCtx<'w> {
    config: Res<'w, GrassConfig>,
    cache: ResMut<'w, GrassCache>,
    materials: ResMut<'w, Assets<GrassMaterial>>,
    burn: Res<'w, GrassBurn>,
    fires: Option<ResMut<'w, GrassFires>>,
    tuning: Option<Res<'w, GrassTuning>>,
}

/// Live overlay tuning for grass generation, wind, fade distance & Physical PBR grass features (`grass.rs`).
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct GrassTuning {
    pub density_scale: f32,
    pub min_size: f32,
    pub wind_scale: f32,
    pub fade_start_scale: f32,
    pub fade_range_scale: f32,
    /// Cast sun/moon shadows into Cascade 0 under Physical lighting (`#6075`).
    pub cast_shadows: bool,
    /// Enable backlit grass/scrub translucency & foliage SSS under Physical lighting (`#6075`).
    pub scrub_translucency: bool,
}

impl Default for GrassTuning {
    fn default() -> Self {
        let gen_def = GrassSettings::default();
        Self {
            density_scale: gen_def.density_scale,
            min_size: gen_def.min_size,
            wind_scale: 1.0,
            fade_start_scale: 1.0,
            fade_range_scale: 1.0,
            cast_shadows: true,
            scrub_translucency: true,
        }
    }
}

/// Live-sync `GrassTuning.cast_shadows` and `GrassTuning.scrub_translucency` onto existing chunks
/// and materials without regrowing grass.
fn sync_grass_pbr_toggles(
    tuning: Option<Res<GrassTuning>>,
    mut commands: Commands,
    chunks: Query<(Entity, Option<&NotShadowCaster>), With<GrassChunk>>,
    mut materials: ResMut<Assets<GrassMaterial>>,
    mut last: Local<Option<(bool, bool)>>,
) {
    let Some(tuning) = tuning else { return };
    let want_shadows = nvf_assets::authored::physical_pbr() && tuning.cast_shadows;
    let want_trans = tuning.scrub_translucency;
    let state = (want_shadows, want_trans);
    if *last == Some(state) {
        return;
    }
    *last = Some(state);
    for (entity, has_no_shadow) in &chunks {
        if want_shadows && has_no_shadow.is_some() {
            commands.entity(entity).remove::<NotShadowCaster>();
        } else if !want_shadows && has_no_shadow.is_none() {
            commands.entity(entity).insert(NotShadowCaster);
        }
    }
    let trans_flag = u32::from(want_trans);
    for (_, mat) in materials.iter_mut() {
        if mat.extension.translucency != want_trans || mat.extension.params.change_frame.z != trans_flag {
            mat.extension.translucency = want_trans;
            mat.extension.params.change_frame.z = trans_flag;
        }
    }
}

pub struct GrassPlugin(pub GrassConfig);

impl Plugin for GrassPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "grass.wesl");
        app.add_plugins(MaterialPlugin::<GrassMaterial>::default())
            .insert_resource(self.0)
            .init_resource::<GrassTuning>()
            .init_resource::<GrassCache>()
            .init_resource::<GrassBurn>()
            .add_systems(Update, (wind.after(crate::sky::update_sky), cull.after(crate::world::stream), sync_grass_pbr_toggles.after(grow_owed)))
            // Sync live density/spacing before growing owed cells and applying cell fades.
            .add_systems(
                Update,
                (sync_generation_tuning, grow_owed)
                    .chain()
                    .after(crate::world::stream)
                    .before(crate::fade::fade_cells)
                    .before(cull),
            );
    }
}

/// Waves per minute (GRAS wave period [documented: Construction Set wiki; hypothesis:
/// real minutes, grass.md §5]) as an angular speed in rad/s.
fn wave_speed(wave_period: f32) -> f32 {
    std::f32::consts::TAU * wave_period.max(0.0) / 60.0
}

/// How far a vertex with sway weight 1 moves for a wind strength of 0-1.
fn wind_magnitude(strength: f32) -> f32 {
    WIND_MAGNITUDE.0 + (WIND_MAGNITUDE.1 - WIND_MAGNITUDE.0) * strength.clamp(0.0, 1.0)
}

/// Give every grass material the weather's wind, as the trees get it (tree.rs `wind`),
/// and the distances it goes at (the settings page's grass distance,
/// `draw_distance.rs`): materials are only touched when these or the set of materials
/// change.
#[allow(clippy::too_many_arguments)]
fn wind(
    sky: Res<crate::sky::SkyState>,
    config: Res<GrassConfig>,
    tuning: Option<Res<GrassTuning>>,
    mut cache: ResMut<GrassCache>,
    frame: Res<bevy::diagnostic::FrameCount>,
    chunk_mats: Query<&MeshMaterial3d<GrassMaterial>, With<GrassChunk>>,
    mut materials: ResMut<Assets<GrassMaterial>>,
    mut last: Local<(Vec4, Vec2)>,
) {
    let dir = crate::tree::wind_vector(&sky);
    let gt = tuning.as_deref().copied().unwrap_or_default();
    let wind = dir.truncate().extend(wind_magnitude(dir.w) * gt.wind_scale);
    let fade = Vec2::new(
        config.fade_start * gt.fade_start_scale,
        (config.fade_range * gt.fade_range_scale).max(1.0),
    );
    cache.current_wind = wind;
    cache.current_fade = fade;
    let first = !cache.wind_initialized;
    cache.wind_initialized = true;
    if !first && *last == (wind, fade) {
        return;
    }
    *last = (wind, fade);
    for mat_h in &chunk_mats {
        // Read first: taking the asset mutably marks it changed.
        if materials.get(&mat_h.0).is_some_and(|m| m.extension.params.wind != wind || m.extension.params.motion.yz() != fade) {
            if let Some(mut m) = materials.get_mut(&mat_h.0) {
                m.extension.params.previous_wind = m.extension.params.wind;
                m.extension.params.previous_motion = m.extension.params.motion;
                m.extension.params.change_frame.x = frame.0.wrapping_add(1);
                m.extension.params.wind = wind;
                m.extension.params.motion.y = fade.x;
                m.extension.params.motion.z = fade.y;
            }
        }
    }
}

/// Applies live density/spacing changes from [`GrassTuning`] to [`GrassConfig`] and, after
/// a short drag debounce, despawns existing grass chunks and queues loaded cells to regrow.
#[allow(clippy::too_many_arguments)]
fn sync_generation_tuning(
    mut commands: Commands,
    time: Res<Time>,
    tuning: Option<Res<GrassTuning>>,
    mut config: ResMut<GrassConfig>,
    mut cache: ResMut<GrassCache>,
    chunks: Query<Entity, With<GrassChunk>>,
    sources: Query<(Entity, &GrassSource)>,
    mut last_applied: Local<Option<(f32, f32)>>,
    mut pending: Local<Option<((f32, f32), f32)>>,
) {
    let Some(t) = tuning else { return };
    let want = (
        if t.density_scale.is_finite() { t.density_scale.clamp(0.0, 2.0) } else { 1.0 },
        if t.min_size.is_finite() { t.min_size.clamp(25.0, 160.0) } else { 80.0 },
    );
    let same = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4;

    if let Some(prev) = *last_applied {
        if same(want, prev) {
            *pending = None;
            return;
        }
        let dt = time.delta_secs().max(0.0);
        match &mut *pending {
            Some((target, rem)) if same(*target, want) => {
                *rem -= dt;
                if *rem > 0.0 {
                    return;
                }
            }
            _ => {
                *pending = Some((want, REGROW_DEBOUNCE_SECS));
                return;
            }
        }
        *pending = None;
    } else {
        let cur = (config.generate.density_scale, config.generate.min_size);
        if same(want, cur) {
            *last_applied = Some(want);
            return;
        }
    }

    *last_applied = Some(want);
    config.generate.density_scale = want.0;
    config.generate.min_size = want.1;

    for e in &chunks {
        commands.entity(e).despawn();
    }
    cache.plants = 0;
    cache.plants_in_range = 0;
    for (cell, &src) in &sources {
        commands.entity(cell).insert(GrassOwed {
            land: src.land,
            grid: src.grid,
            water: src.water,
        });
    }
}

/// Grass was switched on (or density/spacing changed) with cells loaded that need grass:
/// grow what they are owed, nearest cell to the camera first, one cell a frame.
#[allow(clippy::too_many_arguments)]
fn grow_owed(
    mut commands: Commands,
    world: Res<WorldData>,
    mut streamer: ResMut<crate::world::Streamer>,
    camera: Query<&GlobalTransform, crate::fly::WorldCamera>,
    owed: Query<(Entity, &GrassOwed)>,
    mut grass: GrassCtx,
    mut models: ModelCtx,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
) {
    if !grass.config.enabled {
        return;
    }
    let next = if let Ok(cam) = camera.single() {
        let eye = bevy_to_game(cam.translation());
        owed.iter().min_by(|(_, a), (_, b)| {
            let d2 = |o: &GrassOwed| {
                let cx = (o.grid.0 as f32 + 0.5) * CELL_SIZE - eye.x;
                let cy = (o.grid.1 as f32 + 0.5) * CELL_SIZE - eye.y;
                cx * cx + cy * cy
            };
            d2(a).total_cmp(&d2(b))
        })
    } else {
        owed.iter().next()
    };
    let Some((cell, &o)) = next else { return };
    commands.entity(cell).remove::<GrassOwed>();
    let Some(land) = load_land(world.lo, world.schema, o.land, LandParts::ALL) else { return };
    // The surface the cell's ground is drawn on (smoothed or stored, #2149).
    let Some(surface) = world.land_surface(o.grid) else { return };
    grass.spawn(&mut commands, cell, &world, o.land, &land, &surface, o.grid, o.water, &mut models, &mut buffers);
    if streamer.fade_secs > 0.0 {
        // The new meshes need a fade range like the cell's other meshes (fade.rs).
        streamer.fades.entry(o.grid).and_modify(CellFade::again).or_insert(CellFade::new(1.0, false));
    }
}

/// Hide the grass meshes that lie wholly beyond the grass distance (the shader has
/// lowered all their plants into the ground), or all of them while grass is switched
/// off, and count the plants.
fn cull(
    config: Res<GrassConfig>,
    tuning: Option<Res<GrassTuning>>,
    mut cache: ResMut<GrassCache>,
    camera: Query<&GlobalTransform, crate::fly::WorldCamera>,
    mut chunks: Query<(&GrassChunk, &mut Visibility)>,
) {
    let Ok(cam) = camera.single() else { return };
    let eye = bevy_to_game(cam.translation());
    let gt = tuning.as_deref().copied().unwrap_or_default();
    let reach = config.fade_start * gt.fade_start_scale + (config.fade_range * gt.fade_range_scale).max(1.0);
    let (mut plants, mut near) = (0, 0);
    for (c, mut v) in &mut chunks {
        let show = config.enabled && eye.distance(c.centre) - c.radius <= reach;
        plants += c.plants as usize;
        near += if show { c.plants as usize } else { 0 };
        v.set_if_neq(if show { Visibility::Inherited } else { Visibility::Hidden });
    }
    if (cache.plants, cache.plants_in_range) != (plants, near) {
        (cache.plants, cache.plants_in_range) = (plants, near);
    }
}

impl GrassCtx<'_> {
    /// Index of a grass type in the cache (loading its record on first use).
    fn kind(&mut self, world: &WorldData, grass: u32) -> Option<usize> {
        if let Some(k) = self.cache.by_form.get(&grass) {
            return *k;
        }
        let k = load_grass(world.lo, world.schema, grass).map(|g| {
            self.cache.types.push(g);
            self.cache.types.len() - 1
        });
        if k.is_none() {
            warn!("grass {grass:08X}: no GRAS record");
        }
        self.cache.by_form.insert(grass, k);
        k
    }

    fn dummy_mesh(&mut self, meshes: &mut Assets<Mesh>) -> Handle<Mesh> {
        if let Some(h) = &self.cache.dummy_mesh {
            return h.clone();
        }
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0f32, 0.0, 0.0]]);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0f32, 0.0, 1.0]]);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0f32, 0.0]]);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, vec![[0.0f32, 0.0]]);
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![[1.0f32, 1.0, 1.0, 1.0]]);
        let h = meshes.add(mesh);
        self.cache.dummy_mesh = Some(h.clone());
        h
    }

    fn model(&mut self, kind: usize, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) -> Option<Arc<GrassModel>> {
        if let Some(m) = self.cache.models.get(&kind) {
            return m.clone();
        }
        let g = &self.cache.types[kind];
        let params = GrassParams {
            wind: if self.cache.wind_initialized { self.cache.current_wind } else { Vec4::ZERO },
            motion: Vec4::new(
                wave_speed(g.wave_period),
                if self.cache.wind_initialized { self.cache.current_fade.x } else { self.config.fade_start },
                if self.cache.wind_initialized { self.cache.current_fade.y } else { self.config.fade_range.max(1.0) },
                0.0,
            ),
            light: Vec4::new(self.config.light.0, self.config.light.1, 0.0, 0.0),
            ..default()
        };
        let name = g.edid.clone().unwrap_or_else(|| format!("{:08X}", g.form_id));
        let made = match g.model.as_deref().map(model_path) {
            None => Err("no model".to_string()),
            // A panic reading a broken file counts as an error: that grass is not drawn.
            Some(path) => nvf_assets::guard::guarded(|| load_model(&path, models, buffers, params)).map_err(|e| format!("{path}: {e}")),
        };
        let made = match made {
            Ok(m) => Some(Arc::new(m)),
            Err(e) => {
                warn!("grass {name}: {e}");
                None
            }
        };
        self.cache.models.insert(kind, made.clone());
        made
    }

    /// Generate and draw the grass of one cell's landscape (`land`, the LAND record
    /// `land_id`, drawn on `surface`) under `cell` (an entity at the cell's south-west
    /// corner, game space). With grass switched off the cell is owed it ([`GrassOwed`]).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(&mut self, commands: &mut Commands, cell: Entity, world: &WorldData, land_id: u32, land: &Land, surface: &Surface, grid: (i32, i32), water: Option<f32>, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) {
        commands.entity(cell).insert(GrassSource { land: land_id, grid, water });
        if !self.config.enabled {
            commands.entity(cell).insert(GrassOwed { land: land_id, grid, water });
            return;
        }
        let t0 = std::time::Instant::now();
        self.grow(commands, cell, world, land, surface, grid, water, models, buffers);
        self.cache.build_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }

    #[allow(clippy::too_many_arguments)]
    fn grow(&mut self, commands: &mut Commands, cell: Entity, world: &WorldData, land: &Land, surface: &Surface, grid: (i32, i32), water: Option<f32>, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) {
        let Some(seed) = self.seed(world, land, models, buffers) else { return };
        let grown = seed.grow(land, surface, grid, water);
        self.take_in(commands, cell, grid, grown, models, buffers);
    }

    /// What growing a cell's grass reads besides its landscape: the types its textures
    /// grow (their records read on first use) and those types' models (made on first use).
    /// Both need this thread, and both are kept, so later cells find them. `None`: none of
    /// the landscape's textures grows grass.
    fn seed(&mut self, world: &WorldData, land: &Land, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) -> Option<GrassSeed> {
        let max_types = self.config.generate.max_types_per_texture;
        let mut texture_types: HashMap<u32, Vec<usize>> = HashMap::new();
        for t in land.layers.iter().filter_map(|l| l.texture) {
            if !self.cache.texture_types.contains_key(&t) {
                // The first types named, in stored order [hypothesis, grass.md §3].
                let kinds: Vec<usize> = texture_grasses(world.lo, world.schema, t).into_iter().filter_map(|g| self.kind(world, g)).take(max_types).collect();
                self.cache.texture_types.insert(t, kinds);
            }
            texture_types.insert(t, self.cache.texture_types[&t].clone());
        }
        let kinds: HashSet<usize> = texture_types.values().flatten().copied().collect();
        if kinds.is_empty() {
            return None;
        }
        let grass_models: HashMap<usize, Arc<GrassModel>> = kinds.into_iter().filter_map(|k| Some((k, self.model(k, models, buffers)?))).collect();
        Some(GrassSeed { types: self.cache.types.clone(), texture_types, models: grass_models, settings: self.config.generate, patches: self.fires.is_some() })
    }

    /// Put a cell's grown grass under `cell`: its instanced chunks, the grass fires' fuel, the counts.
    fn take_in(&mut self, commands: &mut Commands, cell: Entity, grid: (i32, i32), grown: Grown, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) {
        self.cache.plants_generated += grown.plants;
        if let Some(fires) = self.fires.as_deref_mut().filter(|_| !grown.patches.is_empty()) {
            fires.fires.add_fuel(grid, grown.patches);
        }
        if grown.chunks.is_empty() {
            return;
        }
        let physical = nvf_assets::authored::physical_pbr();
        let cast_shadows = physical && self.tuning.as_deref().map_or(true, |t| t.cast_shadows);
        let translucency = self.tuning.as_deref().map_or(true, |t| t.scrub_translucency);
        let dummy = self.dummy_mesh(&mut models.meshes);
        let wind_init = self.cache.wind_initialized;
        let cur_wind = self.cache.current_wind;
        let cur_fade = self.cache.current_fade;
        let fade_default = Vec2::new(self.config.fade_start, self.config.fade_range.max(1.0));
        for gc in grown.chunks {
            let draw_verts = gc.chunk.plants.saturating_mul(gc.index_count);
            if draw_verts == 0 || gc.plants_data.is_empty() {
                continue;
            }
            let mut params = gc.params;
            if wind_init {
                params.wind = cur_wind;
                params.motion.y = cur_fade.x;
                params.motion.z = cur_fade.y;
            } else {
                params.motion.y = fade_default.x;
                params.motion.z = fade_default.y;
            }
            params.light.w = if physical { 1.0 } else { 0.0 };
            params.change_frame.y = gc.index_count;
            params.change_frame.z = u32::from(translucency);
            let plants_buf = buffers.add(ShaderBuffer::new(gc.plants_data, RenderAssetUsages::RENDER_WORLD));
            let material = self.materials.add(GrassMaterial {
                base: gc.base_material,
                extension: GrassSway {
                    translucency,
                    params,
                    burn: self.burn.0.clone(),
                    shape_verts: gc.verts_buf,
                    shape_indices: gc.indices_buf,
                    plants: plants_buf,
                },
            });
            let aabb = Aabb::from_min_max(gc.lo, gc.hi);
            commands.entity(cell).with_children(|parent| {
                let mut child = parent.spawn((
                    Mesh3d(dummy.clone()),
                    MeshMaterial3d(material),
                    Transform::IDENTITY,
                    aabb,
                    NoAutomaticBatching,
                    NvfDrawVertexCount(draw_verts),
                    gc.chunk,
                ));
                if !cast_shadows {
                    // Display-value mode: plants take the sun's shadows but cast none [chosen].
                    // Under Physical lighting grass casts for the sun and the moon only, and only
                    // into the first cascade (sky.rs `sun_casters_over_slice` strips GrassChunk
                    // from cascades 1+); not for the first-person arms' shade light
                    // (player_body.rs `near_shade_casters`), the lamps or the flashlight
                    // [design, #6075].
                    child.insert(NotShadowCaster);
                }
            });
        }
    }

    /// [design] As [`GrassCtx::spawn`], with the placing and instance packing on a read thread
    /// (docs/design/streaming-hitches.md §3.5): what needs this thread is done here (the
    /// types and their models, [`GrassCtx::seed`]), the plants are placed and packed on the
    /// read pool, and [`GrassCtx::finish`] puts them under the cell when [`GrassGrowth::ready`]
    /// has them. `None`: nothing will grow (grass switched off, the cell owed it as in `spawn`;
    /// or no texture of the landscape grows any).
    #[allow(clippy::too_many_arguments)]
    pub fn begin(&mut self, commands: &mut Commands, cell: Entity, world: &WorldData, land_id: u32, land: Land, surface: Surface, grid: (i32, i32), water: Option<f32>, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) -> Option<GrassGrowth> {
        commands.entity(cell).insert(GrassSource { land: land_id, grid, water });
        if !self.config.enabled {
            commands.entity(cell).insert(GrassOwed { land: land_id, grid, water });
            return None;
        }
        let t0 = std::time::Instant::now();
        let seed = self.seed(world, &land, models, buffers);
        self.cache.build_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let seed = seed?;
        let task = nvf_assets::read_pool::read_pool().spawn(async move { seed.grow(&land, &surface, grid, water) });
        Some(GrassGrowth { task, grid })
    }

    /// The grass [`GrassCtx::begin`] started, grown: under its cell.
    pub fn finish(&mut self, commands: &mut Commands, cell: Entity, grid: (i32, i32), grown: Grown, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>) {
        let t0 = std::time::Instant::now();
        self.take_in(commands, cell, grid, grown, models, buffers);
        self.cache.build_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
}

/// What a cell's grass grows from, besides its landscape ([`GrassCtx::seed`]): owned, so
/// the growing can run on a read thread.
struct GrassSeed {
    types: Vec<Grass>,
    /// LTEX FormID → indices into `types`, for the landscape's own textures.
    texture_types: HashMap<u32, Vec<usize>>,
    models: HashMap<usize, Arc<GrassModel>>,
    settings: GrassSettings,
    /// The grass fires want the patches the plants stand on.
    patches: bool,
}

/// One instanced grass chunk produced on a read thread, ready for GPU buffer upload.
struct GrownChunk {
    /// Packed `GrassPlant` array (`3 × [f32; 4]` = 48 bytes per plant).
    plants_data: Vec<[f32; 4]>,
    index_count: u32,
    lo: Vec3,
    hi: Vec3,
    base_material: StandardMaterial,
    params: GrassParams,
    verts_buf: Handle<ShaderBuffer>,
    indices_buf: Handle<ShaderBuffer>,
    chunk: GrassChunk,
}

/// A cell's grass, grown: the plants placed and packed as GPU instances, by quadrant and type.
pub struct Grown {
    plants: usize,
    /// The grass fires' fuel: the patches the plants stand on, at the lowest plant's ground.
    patches: HashMap<nvf_play::grass_fire::Key, f32>,
    chunks: Vec<GrownChunk>,
}

/// A cell's grass being grown on a read thread ([`GrassCtx::begin`]).
pub struct GrassGrowth {
    task: Task<Grown>,
    pub grid: (i32, i32),
}

impl std::fmt::Debug for GrassGrowth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GrassGrowth({}, {})", self.grid.0, self.grid.1)
    }
}

impl GrassGrowth {
    /// The grown grass, once the read thread is done with it.
    pub fn ready(&mut self) -> Option<Grown> {
        check_ready(&mut self.task)
    }
}

impl GrassSeed {
    /// Place the plants on `land` (drawn on `surface`, grid square `grid`) and merge their
    /// meshes. Reads nothing but its arguments.
    fn grow(&self, land: &Land, surface: &Surface, grid: (i32, i32), water: Option<f32>) -> Grown {
        let plants = place_on(land, surface, grid, water, &self.types, &self.texture_types, &self.settings);
        let mut grown = Grown { plants: plants.len(), patches: HashMap::new(), chunks: Vec::new() };
        if plants.is_empty() {
            return grown;
        }
        let origin = Vec3::new(grid.0 as f32 * CELL_SIZE, grid.1 as f32 * CELL_SIZE, 0.0);
        if self.patches {
            for p in &plants {
                let at = origin + Vec3::from_array(p.position);
                let z = grown.patches.entry(nvf_play::grass_fire::key(at.x, at.y)).or_insert(at.z);
                *z = z.min(at.z);
            }
        }
        // By quadrant and type: smaller meshes to cull and to leave out beyond the distance.
        let mut groups: HashMap<(usize, usize), Vec<&Plant>> = HashMap::new();
        for p in &plants {
            let q = usize::from(p.position[0] >= CELL_SIZE / 2.0) + 2 * usize::from(p.position[1] >= CELL_SIZE / 2.0);
            groups.entry((q, p.kind)).or_default().push(p);
        }
        for ((_, kind), group) in groups {
            let Some(model) = self.models.get(&kind) else { continue };
            let fit_to_slope = self.types[kind].fit_to_slope;
            for shape in &model.shapes {
                let (plants_data, lo, hi) = pack_plant_instances(shape.local_lo, shape.local_hi, &group, fit_to_slope);
                let chunk = GrassChunk { centre: origin + (lo + hi) / 2.0, radius: (hi - lo).length() / 2.0, plants: group.len() as u32 };
                grown.chunks.push(GrownChunk {
                    plants_data,
                    index_count: shape.index_count,
                    lo,
                    hi,
                    base_material: shape.base_material.clone(),
                    params: shape.params,
                    verts_buf: shape.verts_buf.clone(),
                    indices_buf: shape.indices_buf.clone(),
                    chunk,
                });
            }
        }
        grown
    }
}

/// Model space → cell space for one plant: scaled, turned about the vertical, leaned onto
/// the slope, moved to its place.
fn plant_transform(p: &Plant, fit_to_slope: bool) -> Affine3A {
    let lean = if fit_to_slope { Quat::from_rotation_arc(Vec3::Z, Vec3::from_array(p.normal).normalize_or(Vec3::Z)) } else { Quat::IDENTITY };
    Affine3A::from_scale_rotation_translation(
        Vec3::new(p.scale[0], p.scale[0], p.scale[1]),
        lean * Quat::from_rotation_z(p.yaw),
        Vec3::from_array(p.position),
    )
}

/// A stored colour value (display space) as a linear one. The game multiplies texture,
/// vertex colour and light in display space [hypothesis, as for the landscape's vertex
/// colours, terrain.rs]; this renderer multiplies in linear space.
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// The brightness factor of a plant's shade. The factor is a display-space one
/// [hypothesis, as for the trees' dimming, tree.rs]; vertex colours multiply in linear
/// space, where the same darkening is the factor to the power 2.2.
fn shade_colour(shade: f32) -> f32 {
    shade.clamp(0.0, 1.0).powf(2.2)
}

/// One mesh holding a copy of `shape` for every plant (cell space), and its bounds.
///
/// Attributes: every vertex carries the landscape's normal under the plant, so the plant
/// is lit like the ground it stands on, whichever way its faces point. The models' own
/// normals are not used: most point sideways or down, which under the sun would leave
/// the plants nearly unlit, and the game's grass is evenly lit [observed; hypothesis,
/// grass.md §5]. UV_1 is (sway weight, height above the plant's foot), which grass.wesl
/// uses for the wind and the fade. The colour's alpha (the colour itself is opaque) holds
/// the way from the vertex to its plant's foot ([`pack_foot`]): the whole plant reads the
/// grass fires' burn map at its foot, so it chars and sinks as one (grass.wesl,
/// "Burning").
/// Under Physical lighting (canopy shading, part 3b of #3828's split): a tuft's normal, from
/// the ground's at its dense root out to radial at the blade tips, so tufts catch the low
/// sun's rim across their cards in place of one flat ground normal [design, tuned by eye on
/// #3828's branch].
#[cfg(test)]
fn grass_canopy_normal(w: Vec3, foot: Vec3, ground: Vec3, max_h: f32, max_r: f32) -> Vec3 {
    let ground = ground.normalize_or(Vec3::Z);
    let offset = w - foot;
    let height = offset.dot(ground).max(0.0);
    let horiz = offset - ground * offset.dot(ground);
    let tip = (height / max_h.max(1.0)).clamp(0.0, 1.0);
    let rad = (horiz.length() / max_r.max(1.0)).clamp(0.0, 1.0);
    let horiz_scale = 0.55 + 0.65 * tip.max(rad * 0.7);
    let up_scale = (0.85 - 0.30 * tip).max(0.40) * max_r.max(6.0);
    (horiz * horiz_scale + ground * up_scale).normalize_or(ground)
}

/// Pack `plants` into `GrassPlant` GPU instance records (`3 × [f32; 4]` = 48 bytes per plant)
/// and compute the tight cell-local `(lo, hi)` AABB from the shape's model-space bounds.
fn pack_plant_instances(local_lo: Vec3, local_hi: Vec3, plants: &[&Plant], fit_to_slope: bool) -> (Vec<[f32; 4]>, Vec3, Vec3) {
    let corners = [
        Vec3::new(local_lo.x, local_lo.y, local_lo.z),
        Vec3::new(local_hi.x, local_lo.y, local_lo.z),
        Vec3::new(local_lo.x, local_hi.y, local_lo.z),
        Vec3::new(local_hi.x, local_hi.y, local_lo.z),
        Vec3::new(local_lo.x, local_lo.y, local_hi.z),
        Vec3::new(local_hi.x, local_lo.y, local_hi.z),
        Vec3::new(local_lo.x, local_hi.y, local_hi.z),
        Vec3::new(local_hi.x, local_hi.y, local_hi.z),
    ];
    let mut out = Vec::with_capacity(plants.len() * 3);
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let fit = if fit_to_slope { 1.0 } else { 0.0 };
    for p in plants {
        let t = plant_transform(p, fit_to_slope);
        for c in corners {
            let w = t.transform_point3(c);
            lo = lo.min(w);
            hi = hi.max(w);
        }
        let shade = shade_colour(p.shade);
        out.push([p.position[0], p.position[1], p.position[2], p.scale[0]]);
        out.push([p.normal[0], p.normal[1], p.normal[2], p.scale[1]]);
        out.push([p.yaw, shade, fit, 0.0]);
    }
    (out, lo, hi)
}

/// The way from a vertex to its plant's foot (game x, y, units), rounded to whole units and
/// kept within ±1023, as one number: (x + 1024) × 2048 + (y + 1024), below 2²² so a 32-bit
/// float holds it exactly (grass.wesl `foot_of` unpacks it).
#[cfg(test)]
fn pack_foot(dx: f32, dy: f32) -> f32 {
    let q = |v: f32| (v.round().clamp(-1023.0, 1023.0) + 1024.0) as u32;
    (q(dx) * 2048 + q(dy)) as f32
}

/// Archive path of a GRAS model: `meshes\...`, lower case.
fn model_path(model: &str) -> String {
    let m = model.trim().replace('/', "\\").to_ascii_lowercase();
    let m = m.trim_start_matches('\\');
    if m.starts_with("meshes\\") {
        m.to_string()
    } else {
        format!("meshes\\{m}")
    }
}

fn affine(t: &fnv_nif::scene::Transform) -> Affine3A {
    let m = Mat3::from_cols_array(&t.rotation).transpose(); // stored row-major
    Affine3A::from_mat3_translation(m * t.scale, Vec3::from_array(t.translation))
}

/// The shapes of a grass model with their textures. Grass models are plain triangle
/// shapes whose texture is named by a TallGrassShaderProperty and which are cut out by a
/// NiAlphaProperty alpha test [observed: grass.md §2]; the general model loader
/// (`nvf_assets::model`) reads neither that property's texture nor the vertex alpha.
fn load_model(path: &str, models: &mut ModelCtx, buffers: &mut Assets<ShaderBuffer>, params: GrassParams) -> Result<GrassModel, String> {
    let bytes = models.data.read(path).ok_or("not in any archive")?;
    let schema = models.data.schema.clone();
    let file = NifFile::parse(&bytes, Some(&schema)).map_err(|e| e.to_string())?;
    let dec = Decoded::new(&file, &bytes, &schema);
    let objects = scene_objects(&file, &dec);
    let by_block: HashMap<usize, &SceneObject> = objects.iter().map(|o| (o.block, o)).collect();
    let mut shapes = Vec::new();
    for o in objects.iter().filter(|o| !o.is_node) {
        // The shape and its ancestors, nearest first.
        let mut chain: Vec<&SceneObject> = vec![o];
        while let Some(&p) = chain.last().and_then(|c| c.parent).and_then(|p| by_block.get(&p)) {
            if chain.len() > 64 {
                break;
            }
            chain.push(p);
        }
        let block = |b: usize| dec.blocks[b].as_ref().ok();
        if chain.iter().any(|c| block(c.block).and_then(|s| s.int("flags")).unwrap_or(0) & 1 != 0) {
            continue; // hidden
        }
        let to_model = chain.iter().fold(Affine3A::IDENTITY, |t, c| affine(&c.transform) * t);
        let Some(data) = block(o.block).and_then(|s| s.block_ref("data")).and_then(|r| dec.get(r)) else { continue };
        let md = mesh_data(data);
        let n = md.positions.len();
        if n == 0 || md.triangles.is_empty() {
            continue;
        }
        // Properties: the nearest object that names one wins.
        let (mut texture, mut cutoff) = (None, None);
        for c in &chain {
            for &r in block(c.block).and_then(|s| s.refs("properties")).unwrap_or_default() {
                let Some(s) = dec.get(r) else { continue };
                match file.blocks[r as usize].type_name.as_str() {
                    "NiAlphaProperty" if cutoff.is_none() => {
                        let (flags, threshold) = (s.int("flags").unwrap_or(0), s.int("threshold").unwrap_or(128));
                        // Bit 9: alpha test; bits 10-12 = 4: "greater than" (nif.xml AlphaFlags).
                        let strict = (flags >> 10) & 7 == 4;
                        cutoff = (flags & 0x200 != 0).then_some((threshold as f32 + if strict { 0.5 } else { 0.0 }) / 255.0);
                    }
                    _ if texture.is_none() && dec.is_a(r as usize, "BSShaderProperty") => {
                        texture = s.text("file_name").map(str::to_string).filter(|t| !t.trim().is_empty());
                    }
                    _ => {}
                }
            }
        }
        // Grass textures are sampled clamped at their edges, not repeated.
        //
        // The grass models share one atlas (`GrassWastelandComp01.dds`, 1024 × 1024, four
        // plants), and several reach a little past it: the blade tips of `GrassWasteland02`,
        // `03` and `04` have V −0.013, −0.1 and −0.008, `GrassWasteland07` reaches U 1.23
        // [observed: `fnvtool nif decode`]. Repeated, those tips sample the far edge of the
        // atlas: its bottom rows are the dense feet of the plants below (mean alpha 66–70 of
        // 255, about 300 of 1,024 texels above alpha 100), while its top row and its left and right
        // columns are empty (alpha 0) [observed: the texture decoded from `Fallout - Textures2.bsa`].
        // So every such tip carried a small opaque triangle of blade feet, floating above the
        // plant (owner's playtest, 2026-10-12, `grasspixels`). The game shows none, which
        // clamping explains [hypothesis: the game's grass sampler clamps; the shader property
        // stores no clamp mode].
        let image = texture.as_deref().and_then(|t| models.textures.get_clamped(t, true, &models.data, &mut models.images, models.formats.as_deref()));
        if image.is_none() {
            warn!("{path}: grass texture {texture:?} not loaded");
        }
        let clean = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 };
        let colors = if md.colors.len() == n {
            md.colors.iter().map(|c| [srgb_to_linear(clean(c[0])), srgb_to_linear(clean(c[1])), srgb_to_linear(clean(c[2])), clean(c[3])]).collect()
        } else {
            vec![[1.0, 1.0, 1.0, 0.0]; n]
        };

        let uvs = md.uv_sets.first().filter(|u| u.len() == n).cloned().unwrap_or_else(|| vec![[0.0, 0.0]; n]);
        let positions: Vec<Vec3> = md.positions.iter().map(|p| to_model.transform_point3(Vec3::from_array(*p))).collect();
        let indices: Vec<u32> = md.triangles.iter().filter(|t| t.iter().all(|&i| (i as usize) < n)).flatten().copied().collect();
        if indices.is_empty() {
            continue;
        }
        let max_height = positions.iter().fold(0.0f32, |m, p| m.max(p.z)).max(6.0);
        let max_r = positions.iter().fold(0.0f32, |m, p| m.max(Vec2::new(p.x, p.y).length())).max(4.0);
        let (local_lo, local_hi) = positions.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), &p| (lo.min(p), hi.max(p)));
        let mut proto_verts: Vec<[f32; 4]> = Vec::with_capacity(n * 3);
        for i in 0..n {
            let p = positions[i];
            let c = colors[i];
            let uv = uvs[i];
            proto_verts.push([p.x, p.y, p.z, c[3]]);
            proto_verts.push([uv[0], uv[1], 0.0, 0.0]);
            proto_verts.push([c[0], c[1], c[2], 1.0]);
        }
        let index_count = indices.len() as u32;
        let verts_buf = buffers.add(ShaderBuffer::new(proto_verts, RenderAssetUsages::RENDER_WORLD));
        let indices_buf = buffers.add(ShaderBuffer::new(indices, RenderAssetUsages::RENDER_WORLD));
        let mut shape_params = params;
        shape_params.motion.w = max_height;
        shape_params.light.z = max_r;
        shape_params.change_frame.y = index_count;
        let base_material = StandardMaterial {
            base_color: if image.is_some() { Color::WHITE } else { Color::srgb(0.55, 0.5, 0.3) },
            base_color_texture: image,
            alpha_mode: AlphaMode::Mask(cutoff.unwrap_or(0.5)),
            // Both faces drawn and lit alike: the normal is the ground's, not the face's.
            cull_mode: None,
            double_sided: false,
            perceptual_roughness: 1.0,
            reflectance: 0.0,
            ..default()
        };
        shapes.push(GrassShape {
            verts_buf,
            indices_buf,
            index_count,
            local_lo,
            local_hi,
            base_material,
            params: shape_params,
        });
    }
    if shapes.is_empty() {
        return Err("no shapes".into());
    }
    Ok(GrassModel { shapes })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plant(position: [f32; 3], normal: [f32; 3]) -> Plant {
        Plant { kind: 0, position, normal, yaw: 0.0, scale: [1.0, 2.0], shade: 1.0 }
    }

    #[test]
    fn the_way_to_the_foot_packs_exactly() {
        let unpack = |v: f32| ((v / 2048.0).floor() - 1024.0, v - (v / 2048.0).floor() * 2048.0 - 1024.0);
        assert_eq!(unpack(pack_foot(-37.4, 112.6)), (-37.0, 113.0));
        assert_eq!(unpack(pack_foot(0.0, 0.0)), (0.0, 0.0));
        assert_eq!(unpack(pack_foot(5000.0, -5000.0)), (1023.0, -1023.0));
    }

    #[test]
    fn model_paths() {
        assert_eq!(model_path("Landscape\\Grass\\GrassWasteland05.NIF"), "meshes\\landscape\\grass\\grasswasteland05.nif");
        assert_eq!(model_path("meshes/landscape/grass/a.nif"), "meshes\\landscape\\grass\\a.nif");
    }

    #[test]
    fn wave_and_wind() {
        // 60 waves a minute: one a second.
        assert!((wave_speed(60.0) - std::f32::consts::TAU).abs() < 1e-5);
        assert_eq!(wave_speed(-3.0), 0.0);
        assert_eq!(wind_magnitude(0.0), 5.0);
        assert_eq!(wind_magnitude(1.0), 125.0);
        assert_eq!(wind_magnitude(7.0), 125.0);
    }

    #[test]
    fn plants_stand_on_their_spot_and_lean_with_the_slope() {
        // Level ground: the model's up stays up, scaled by the height scale.
        let t = plant_transform(&plant([10.0, 20.0, 30.0], [0.0, 0.0, 1.0]), true);
        assert!((t.transform_point3(Vec3::new(0.0, 0.0, 5.0)) - Vec3::new(10.0, 20.0, 40.0)).length() < 1e-4);
        // A slope facing east: the model's up follows the ground's normal.
        let n = Vec3::new(1.0, 0.0, 1.0).normalize();
        let t = plant_transform(&plant([0.0; 3], n.to_array()), true);
        assert!((t.transform_vector3(Vec3::Z).normalize() - n).length() < 1e-4);
        let t = plant_transform(&plant([0.0; 3], n.to_array()), false);
        assert!((t.transform_vector3(Vec3::Z).normalize() - Vec3::Z).length() < 1e-4);
    }

    #[test]
    fn pack_plant_instances_packs_48_bytes_per_plant_and_bounds() {
        let (a, b) = (plant([0.0, 0.0, 100.0], [0.0, 0.0, 1.0]), plant([500.0, 0.0, 50.0], [0.0, 0.0, 1.0]));
        let b = Plant { yaw: std::f32::consts::FRAC_PI_2, ..b };
        let (data, lo, hi) = pack_plant_instances(Vec3::ZERO, Vec3::new(1.0, 0.0, 10.0), &[&a, &b], true);
        assert_eq!(data.len(), 6);
        assert_eq!(data[0], [0.0, 0.0, 100.0, 1.0]);
        assert_eq!(data[1], [0.0, 0.0, 1.0, 2.0]);
        assert_eq!(data[2], [0.0, 1.0, 1.0, 0.0]);
        assert!((lo - Vec3::new(0.0, 0.0, 50.0)).length() < 1e-4 && (hi - Vec3::new(500.0, 1.0, 120.0)).length() < 1e-4, "{lo} {hi}");
    }

    #[test]
    fn grass_canopy_normals_stand_at_the_root_and_tilt_out_at_the_tips() {
        let foot = Vec3::ZERO;
        let ground = Vec3::Z;
        let base_n = grass_canopy_normal(Vec3::new(2.0, 0.0, 0.0), foot, ground, 20.0, 10.0);
        let tip_n = grass_canopy_normal(Vec3::new(10.0, 0.0, 20.0), foot, ground, 20.0, 10.0);
        assert!(base_n.z > 0.9, "base stays nearly upright: {base_n:?}");
        assert!(tip_n.x > base_n.x && tip_n.x > 0.7, "outer tips tilt strongly outward: {tip_n:?}");
        let slope = Vec3::new(0.4, 0.0, 1.0).normalize();
        let slope_foot_n = grass_canopy_normal(foot, foot, slope, 20.0, 10.0);
        assert!((slope_foot_n - slope).length() < 1e-5, "foot normal follows slope: {slope_foot_n:?} vs {slope:?}");
    }

    #[test]
    fn live_tuning_change_debounces_then_queues_regrow() {
        let mut app = App::new();
        app.insert_resource(Time::<()>::default());
        app.insert_resource(GrassConfig {
            enabled: true,
            fade_start: 7000.0,
            fade_range: 1000.0,
            light: (1.0, 1.0),
            generate: GrassSettings::default(),
        });
        app.init_resource::<GrassTuning>();
        app.init_resource::<GrassCache>();
        app.add_systems(Update, sync_generation_tuning);

        let cell = app.world_mut().spawn(GrassSource { land: 42, grid: (1, 2), water: None }).id();
        let chunk = app
            .world_mut()
            .spawn(GrassChunk { centre: Vec3::ZERO, radius: 10.0, plants: 50 })
            .id();

        // First tick in sync: no regrow, chunk stays.
        app.update();
        assert!(app.world().get_entity(chunk).is_ok());
        assert!(app.world().get::<GrassOwed>(cell).is_none());

        // Edit density and min_size: debounce starts, nothing despawned yet.
        {
            let mut t = app.world_mut().resource_mut::<GrassTuning>();
            t.density_scale = 1.75;
            t.min_size = 45.0;
        }
        app.update();
        assert!(app.world().get_entity(chunk).is_ok());
        assert!(app.world().get::<GrassOwed>(cell).is_none());

        // Advance past debounce: config updates, old chunk despawns, cell marked GrassOwed.
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(std::time::Duration::from_millis(250));
        app.update();
        let cfg = app.world().resource::<GrassConfig>();
        assert!((cfg.generate.density_scale - 1.75).abs() < 1e-4);
        assert!((cfg.generate.min_size - 45.0).abs() < 1e-4);
        assert!(app.world().get_entity(chunk).is_err());
        let owed = app.world().get::<GrassOwed>(cell).expect("cell queued for regrow");
        assert_eq!(owed.land, 42);
        assert_eq!(owed.grid, (1, 2));
    }
}
