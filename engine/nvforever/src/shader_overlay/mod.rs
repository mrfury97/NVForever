//! Vegas-Shaders-style floating in-game shader overlay (`O` key).
//!
//! Keeps the 3D world running live while freeing the cursor and capturing gameplay input
//! via [`nvf_play::bindings::OverlayCapture`]. Persists custom tuning in `<EngineHome>\ShaderSettings.toml`
//! without touching `NVForever.ini`.

pub mod config;
pub mod skin;
mod ui;

use crate::bend_shadows::BendTuning;
use crate::fly::FlyCam;
use crate::fog::FogTuning;
use crate::graphics::Graphics;
use crate::medium_air_demand::AirStrengthSetting;
use crate::sky::SkyTuning;
use crate::tone_presets::{TonePresets, HIGHLIGHTS_GAIN_DROP};
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::input::ButtonState;
use bevy::prelude::*;
use bevy::render::view::ColorGrading;
use config::ShaderConfig;
use nvf_play::bindings::{KeyboardCapture, OverlayCapture};
use nvf_play::console::Console;
use nvf_play::main_menu::MainMenu;
use nvf_play::menu::ActiveMenu;
use nvf_play::pause::Paused;
use std::collections::HashMap;
use ui::ToggleKey;

pub(super) const FONT_BYTES: &[u8] = include_bytes!("ProggyClean.ttf");

#[derive(Resource, Default, Clone)]
pub struct ShaderOverlayFont(pub Option<Handle<Font>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FolderId {
    Atmosphere,
    Lighting,
    Post,
    Tools,
}

impl FolderId {
    pub const ALL: [Self; 4] = [Self::Atmosphere, Self::Lighting, Self::Post, Self::Tools];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Atmosphere => "Atmosphere",
            Self::Lighting => "Lighting",
            Self::Post => "Post",
            Self::Tools => "Tools",
        }
    }

    pub fn pages(self) -> &'static [PageId] {
        match self {
            Self::Atmosphere => &[PageId::Sky, PageId::Clouds, PageId::Fog],
            Self::Lighting => &[PageId::Shadows, PageId::Indirect, PageId::VolumetricLight],
            Self::Post => &[PageId::Tonemapping, PageId::GlowBloom, PageId::WaterMisc],
            Self::Tools => &[PageId::Status],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageId {
    Sky,
    Clouds,
    Fog,
    Shadows,
    Indirect,
    VolumetricLight,
    Tonemapping,
    GlowBloom,
    WaterMisc,
    Status,
}

impl PageId {
    pub fn label(self) -> &'static str {
        match self {
            Self::Sky => "Sky",
            Self::Clouds => "Volumetric Clouds",
            Self::Fog => "Fog & Haze",
            Self::Shadows => "Shadows & SSS",
            Self::Indirect => "Indirect & AO",
            Self::VolumetricLight => "Volumetric Light",
            Self::Tonemapping => "Tonemapping",
            Self::GlowBloom => "Glow & Bloom",
            Self::WaterMisc => "Water & Misc",
            Self::Status => "Status / Overview",
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Self::Sky => "Controls outdoor sky brightness, night star detail, and physical PBR lighting mode.",
            Self::Clouds => "Controls procedural volumetric clouds, quality level, and terrain/world cloud shadows.",
            Self::Fog => "Tunes outdoor fog density/power scaling, aerial perspective, desert haze, and heat shimmer.",
            Self::Shadows => "Configures Bend wave-parallel screen-space contact shadows, terrain shadows, and skin SSS.",
            Self::Indirect => "Controls ambient occlusion, SSGI bounce lighting, mesh-terrain blending, and distant lights.",
            Self::VolumetricLight => "Adjusts atmospheric air scattering strength, volumetric light, and sun shafts.",
            Self::Tonemapping => "Selects color-grading presets and live exposure, contrast, highlight roll-off, and gamma overrides.",
            Self::GlowBloom => "Configures HDR bloom, light glow, eye adaptation, neon glow, and CAS sharpening.",
            Self::WaterMisc => "Controls planar/SSR water reflections, caustics, and terrain surface blending.",
            Self::Status => "Live runtime diagnostics for authored PBR, Bend SSS hook state, weather, and config path.",
        }
    }

    pub fn primary_switch(self) -> Option<GfxBoolKey> {
        match self {
            Self::Clouds => Some(GfxBoolKey::VolumetricClouds),
            Self::Shadows => Some(GfxBoolKey::ScreenSpaceShadows),
            Self::VolumetricLight => Some(GfxBoolKey::VolumetricLight),
            _ => None,
        }
    }

    pub fn from_env(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sky" => Some(Self::Sky),
            "clouds" | "volumetric_clouds" => Some(Self::Clouds),
            "fog" => Some(Self::Fog),
            "shadows" | "bend" | "bend_sss" => Some(Self::Shadows),
            "indirect" | "ao" => Some(Self::Indirect),
            "volumetric" | "volumetric_light" | "air" => Some(Self::VolumetricLight),
            "tonemap" | "tonemapping" => Some(Self::Tonemapping),
            "bloom" | "glow" | "glow_bloom" => Some(Self::GlowBloom),
            "water" | "water_misc" => Some(Self::WaterMisc),
            "status" | "overview" => Some(Self::Status),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuDrop {
    File,
    View,
    Help,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DragMode {
    #[default]
    None,
    MoveWindow { grab_dx: f32, grab_dy: f32 },
    ResizeWindow { start_w: f32, start_h: f32, start_cursor: Vec2 },
    SplitSidebar { start_w: f32, start_cursor_x: f32 },
}

#[derive(Resource)]
pub struct ShaderOverlayState {
    pub open: bool,
    /// Keeps `OverlayCapture(true)` through the closing frame so `Escape` closes the overlay
    /// without opening the pause menu on the same frame.
    pub closed_this_frame: bool,
    pub active_page: PageId,
    pub collapsed_folders: [bool; 4],
    pub search: String,
    pub search_focused: bool,
    pub config: ShaderConfig,
    pub saved_config: ShaderConfig,
    pub session_snapshot: ShaderConfig,
    pub snapshot_taken: bool,
    pub status_line: String,
    pub fps: f32,
    pub frame_ms: f32,
    pub fps_accum_secs: f32,
    pub fps_accum_frames: u32,
    pub was_tonemap_override: bool,
    pub win_x: f32,
    pub win_y: f32,
    pub win_w: f32,
    pub win_h: f32,
    pub open_dropdown: Option<MenuDrop>,
    pub drag: DragMode,
    toggle_slides: HashMap<ToggleKey, f32>,
}

impl Default for ShaderOverlayState {
    fn default() -> Self {
        Self {
            open: false,
            closed_this_frame: false,
            active_page: PageId::Shadows,
            collapsed_folders: [false; 4],
            search: String::new(),
            search_focused: false,
            config: ShaderConfig::default(),
            saved_config: ShaderConfig::default(),
            session_snapshot: ShaderConfig::default(),
            snapshot_taken: false,
            status_line: "Ready - O toggle | Esc close | ShaderSettings.toml".into(),
            fps: 0.0,
            frame_ms: 0.0,
            fps_accum_secs: 0.0,
            fps_accum_frames: 0,
            was_tonemap_override: false,
            win_x: 32.0,
            win_y: 28.0,
            win_w: 960.0,
            win_h: 620.0,
            open_dropdown: None,
            drag: DragMode::None,
            toggle_slides: HashMap::new(),
        }
    }
}

impl ShaderOverlayState {
    pub fn dirty(&self) -> bool {
        self.config != self.saved_config
    }

    pub fn active_skin(&self) -> &'static skin::SkinDef {
        skin::skin_by_name(&self.config.style.skin)
    }

    pub fn palette(&self) -> skin::Palette {
        skin::Palette::from_skin(self.active_skin())
    }

    pub fn page_dirty(&self, page: PageId) -> bool {
        match page {
            PageId::Sky => self.config.sky != self.saved_config.sky,
            PageId::Fog => self.config.fog != self.saved_config.fog,
            PageId::Shadows => self.config.bend_sss != self.saved_config.bend_sss,
            PageId::Tonemapping => self.config.tonemapping != self.saved_config.tonemapping,
            _ => false,
        }
    }

    pub fn folder_dirty(&self, folder: FolderId) -> bool {
        folder.pages().iter().any(|&p| self.page_dirty(p))
    }

    pub fn set_open(&mut self, open: bool) {
        if open && !self.snapshot_taken {
            self.session_snapshot = self.config.clone();
            self.snapshot_taken = true;
        }
        if !open && self.open {
            self.closed_this_frame = true;
            self.search_focused = false;
            self.open_dropdown = None;
            self.drag = DragMode::None;
        }
        self.open = open;
    }

    pub fn reset_page(&mut self, air_strength: Option<&mut AirStrengthSetting>) {
        let def = ShaderConfig::default();
        match self.active_page {
            PageId::Sky => self.config.sky = def.sky,
            PageId::Fog => self.config.fog = def.fog,
            PageId::Shadows => self.config.bend_sss = def.bend_sss,
            PageId::Tonemapping => self.config.tonemapping = def.tonemapping,
            PageId::VolumetricLight => {
                if let Some(air) = air_strength {
                    *air = AirStrengthSetting::default();
                }
            }
            _ => {}
        }
        self.status_line = format!("Reset {} values to defaults", self.active_page.label());
    }

    pub fn reset_all(&mut self, air_strength: Option<&mut AirStrengthSetting>) {
        let def = ShaderConfig::default();
        self.config.sky = def.sky;
        self.config.fog = def.fog;
        self.config.bend_sss = def.bend_sss;
        self.config.tonemapping = def.tonemapping;
        if let Some(air) = air_strength {
            *air = AirStrengthSetting::default();
        }
        self.status_line = "Reset all shader overlay values to defaults".into();
    }
}

pub struct ShaderOverlayPlugin;

impl Plugin for ShaderOverlayPlugin {
    fn build(&self, app: &mut App) {
        let (mut cfg, found_file, load_err) = config::load_from_disk();
        // If no ShaderSettings.toml exists yet, preserve any NVF_PLAY_DEBUG_BEND_* env overrides.
        if !found_file {
            if let Some(bend) = app.world().get_resource::<BendTuning>().copied() {
                cfg.bend_sss = bend.into();
            }
        }
        if let Ok(skin_env) = std::env::var("NVF_SHADER_OVERLAY_SKIN") {
            let trimmed = skin_env.trim();
            if !trimmed.is_empty() {
                cfg.style.skin = skin::skin_by_name(trimmed).name.to_string();
            }
        }
        cfg.clamp_all();

        let open_at_start = std::env::var("NVF_SHADER_OVERLAY_OPEN")
            .ok()
            .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"));
        let start_page = std::env::var("NVF_SHADER_OVERLAY_PAGE")
            .ok()
            .and_then(|v| PageId::from_env(&v))
            .unwrap_or(PageId::Shadows);

        let mut state = ShaderOverlayState {
            config: cfg.clone(),
            saved_config: cfg.clone(),
            session_snapshot: cfg,
            snapshot_taken: open_at_start,
            open: open_at_start,
            active_page: start_page,
            ..default()
        };
        if let Some(err) = load_err {
            warn!("shader overlay: {err}");
            state.status_line = err;
        } else if found_file {
            info!("shader overlay: loaded ShaderSettings.toml");
            state.status_line = "Loaded ShaderSettings.toml".into();
        }

        let bend_tuning: BendTuning = state.config.bend_sss.into();
        let fog_tuning: FogTuning = state.config.fog.into();
        let sky_tuning: SkyTuning = state.config.sky.into();

        app.init_resource::<OverlayCapture>()
            .init_resource::<ShaderOverlayFont>()
            .insert_resource(state)
            .insert_resource(bend_tuning)
            .insert_resource(fog_tuning)
            .insert_resource(sky_tuning)
            .add_systems(Startup, load_overlay_font)
            .add_systems(
                PreUpdate,
                handle_hotkeys
                    .after(bevy::input::InputSystems)
                    .before(nvf_play::PlaySet::Input),
            )
            .add_systems(
                Update,
                (update_fps_stats, ui::update_overlay_ui, sync_live_tuning).chain(),
            )
            .add_systems(
                PostUpdate,
                apply_tonemap_override.after(crate::tone_presets::apply_preset),
            );
    }
}

fn load_overlay_font(
    fonts: Option<ResMut<Assets<Font>>>,
    mut font_res: ResMut<ShaderOverlayFont>,
) {
    if font_res.0.is_none() {
        if let Some(mut assets) = fonts {
            font_res.0 = Some(assets.add(bevy::text::Font::from_bytes(FONT_BYTES.to_vec())));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_hotkeys(
    keys: Res<ButtonInput<KeyCode>>,
    mut typed: MessageReader<KeyboardInput>,
    mut state: ResMut<ShaderOverlayState>,
    mut capture: ResMut<OverlayCapture>,
    menu_flags: (
        Option<Res<MainMenu>>,
        Option<Res<Console>>,
        Option<Res<Paused>>,
        Option<Res<ActiveMenu>>,
        Option<Res<KeyboardCapture>>,
    ),
) {
    state.closed_this_frame = false;
    let (main_menu, console, paused, active_menu, external_kb) = menu_flags;
    let blocked_by_game_ui = main_menu.is_some_and(|m| m.open)
        || console.is_some_and(|c| c.open)
        || paused.is_some_and(|p| p.0)
        || active_menu.is_some_and(|a| a.0.is_some())
        || external_kb.is_some_and(|k| k.0);

    if blocked_by_game_ui {
        if state.open {
            state.set_open(false);
        }
        capture.set_if_neq(OverlayCapture(false));
        typed.clear();
        return;
    }

    if state.open && state.search_focused {
        for ev in typed.read() {
            if ev.state != ButtonState::Pressed {
                continue;
            }
            match &ev.logical_key {
                Key::Escape => {
                    if !state.search.is_empty() {
                        state.search.clear();
                    }
                    state.search_focused = false;
                }
                Key::Enter => {
                    state.search_focused = false;
                }
                Key::Backspace => {
                    state.search.pop();
                }
                Key::Space => {
                    if state.search.len() < 48 {
                        state.search.push(' ');
                    }
                }
                _ => {
                    if let Some(txt) = &ev.text {
                        for ch in txt.chars() {
                            if !ch.is_control() && state.search.len() < 48 {
                                state.search.push(ch);
                            }
                        }
                    }
                }
            }
        }
    } else {
        typed.clear();
        let mods = keys.any_pressed([
            KeyCode::ControlLeft,
            KeyCode::ControlRight,
            KeyCode::AltLeft,
            KeyCode::AltRight,
            KeyCode::SuperLeft,
            KeyCode::SuperRight,
        ]);
        if !mods && keys.just_pressed(KeyCode::KeyO) {
            let next = !state.open;
            state.set_open(next);
        } else if state.open && keys.just_pressed(KeyCode::Escape) {
            if state.open_dropdown.is_some() {
                state.open_dropdown = None;
            } else {
                state.set_open(false);
            }
        }
    }

    capture.set_if_neq(OverlayCapture(state.open || state.closed_this_frame));
}

fn update_fps_stats(time: Res<Time<Real>>, mut state: ResMut<ShaderOverlayState>) {
    if !state.open {
        state.fps_accum_secs = 0.0;
        state.fps_accum_frames = 0;
        return;
    }
    state.fps_accum_secs += time.delta_secs();
    state.fps_accum_frames += 1;
    if state.fps_accum_secs >= 0.25 {
        let frames = state.fps_accum_frames.max(1) as f32;
        state.frame_ms = (state.fps_accum_secs / frames) * 1000.0;
        state.fps = frames / state.fps_accum_secs.max(1e-5);
        state.fps_accum_secs = 0.0;
        state.fps_accum_frames = 0;
    }
}

fn sync_live_tuning(
    state: Res<ShaderOverlayState>,
    mut bend: ResMut<BendTuning>,
    mut fog: ResMut<FogTuning>,
    mut sky: ResMut<SkyTuning>,
) {
    bend.set_if_neq(state.config.bend_sss.into());
    fog.set_if_neq(state.config.fog.into());
    sky.set_if_neq(state.config.sky.into());
}

fn apply_tonemap_override(
    mut state: ResMut<ShaderOverlayState>,
    presets: Res<TonePresets>,
    mut cams: Query<&mut ColorGrading, With<FlyCam>>,
) {
    let tm = state.config.tonemapping;
    if tm.enabled {
        let mut want = presets.active_preset().grading();
        want.global.exposure = tm.exposure;
        want.global.post_saturation = tm.saturation;
        for section in [&mut want.shadows, &mut want.midtones, &mut want.highlights] {
            section.contrast = tm.contrast;
            section.gamma = tm.gamma;
        }
        want.highlights.gain = 1.0 - HIGHLIGHTS_GAIN_DROP * tm.highlights;
        for mut grading in &mut cams {
            if *grading != want {
                *grading = want.clone();
            }
        }
        state.was_tonemap_override = true;
    } else if state.was_tonemap_override {
        let base = presets.active_preset().grading();
        for mut grading in &mut cams {
            if *grading != base {
                *grading = base.clone();
            }
        }
        state.was_tonemap_override = false;
    }
}

/// Graphics switches accessible through the overlay UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GfxBoolKey {
    NightSkyDetail,
    PhysicalPbr,
    VolumetricClouds,
    CloudShadows,
    AerialPerspective,
    DesertHaze,
    HeatHaze,
    ScreenSpaceShadows,
    TerrainShadows,
    FineShadows,
    SubsurfaceScattering,
    AmbientOcclusion,
    Ssgi,
    MeshTerrainBlend,
    DistantLights,
    VolumetricLight,
    LightShafts,
    Bloom,
    Glow,
    EyeAdaptation,
    NeonGlow,
    Sharpen,
    WaterMirror,
    WaterReflections,
    WaterEffects,
    TerrainHeightBlend,
    TerrainAntiTiling,
    TerrainParallax,
}

impl GfxBoolKey {
    pub fn get(self, g: &Graphics) -> bool {
        match self {
            Self::NightSkyDetail => g.night_sky_detail,
            Self::PhysicalPbr => g.physical_pbr,
            Self::VolumetricClouds => g.volumetric_clouds,
            Self::CloudShadows => g.cloud_shadows,
            Self::AerialPerspective => g.aerial_perspective,
            Self::DesertHaze => g.desert_haze,
            Self::HeatHaze => g.heat_haze,
            Self::ScreenSpaceShadows => g.screen_space_shadows,
            Self::TerrainShadows => g.terrain_shadows,
            Self::FineShadows => g.fine_shadows,
            Self::SubsurfaceScattering => g.subsurface_scattering,
            Self::AmbientOcclusion => g.ambient_occlusion,
            Self::Ssgi => g.ssgi,
            Self::MeshTerrainBlend => g.mesh_terrain_blend,
            Self::DistantLights => g.distant_lights,
            Self::VolumetricLight => g.volumetric_light,
            Self::LightShafts => g.light_shafts,
            Self::Bloom => g.bloom,
            Self::Glow => g.glow,
            Self::EyeAdaptation => g.eye_adaptation,
            Self::NeonGlow => g.neon_glow,
            Self::Sharpen => g.sharpen,
            Self::WaterMirror => g.water_mirror,
            Self::WaterReflections => g.water_reflections,
            Self::WaterEffects => g.water_effects,
            Self::TerrainHeightBlend => g.terrain_height_blend,
            Self::TerrainAntiTiling => g.terrain_anti_tiling,
            Self::TerrainParallax => g.terrain_parallax,
        }
    }

    pub fn toggle(self, g: &mut Graphics) -> bool {
        let next = !self.get(g);
        match self {
            Self::NightSkyDetail => g.night_sky_detail = next,
            Self::PhysicalPbr => g.physical_pbr = next,
            Self::VolumetricClouds => g.volumetric_clouds = next,
            Self::CloudShadows => g.cloud_shadows = next,
            Self::AerialPerspective => g.aerial_perspective = next,
            Self::DesertHaze => g.desert_haze = next,
            Self::HeatHaze => g.heat_haze = next,
            Self::ScreenSpaceShadows => g.screen_space_shadows = next,
            Self::TerrainShadows => g.terrain_shadows = next,
            Self::FineShadows => g.fine_shadows = next,
            Self::SubsurfaceScattering => g.subsurface_scattering = next,
            Self::AmbientOcclusion => g.ambient_occlusion = next,
            Self::Ssgi => g.ssgi = next,
            Self::MeshTerrainBlend => g.mesh_terrain_blend = next,
            Self::DistantLights => g.distant_lights = next,
            Self::VolumetricLight => g.volumetric_light = next,
            Self::LightShafts => g.light_shafts = next,
            Self::Bloom => g.bloom = next,
            Self::Glow => g.glow = next,
            Self::EyeAdaptation => g.eye_adaptation = next,
            Self::NeonGlow => g.neon_glow = next,
            Self::Sharpen => g.sharpen = next,
            Self::WaterMirror => g.water_mirror = next,
            Self::WaterReflections => g.water_reflections = next,
            Self::WaterEffects => g.water_effects = next,
            Self::TerrainHeightBlend => g.terrain_height_blend = next,
            Self::TerrainAntiTiling => g.terrain_anti_tiling = next,
            Self::TerrainParallax => g.terrain_parallax = next,
        }
        next
    }
}
