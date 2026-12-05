//! Native `bevy_ui` 1-to-1 recreation of Vegas Shaders' ImGui overlay
//! (`MenuSkin.cpp`, `MenuWidgets.cpp`, `ImGuiManager.cpp`, `ImGuiSidebarAndTools.inl`).

use super::config::{
    self, BEND_BILINEAR_RANGE, BEND_CONTRAST_RANGE, BEND_SAMPLES_RANGE, BEND_THICKNESS_RANGE,
    FOG_DENSITY_RANGE, FOG_POWER_RANGE, GAMMA_RANGE, SATURATION_RANGE, SIDEBAR_WIDTH_RANGE,
    SKY_BRIGHTNESS_RANGE, TEXT_SCALE_RANGE,
};
use super::skin::{Palette, BUILT_IN_SKINS};
use super::{
    DragMode, FolderId, GfxBoolKey, MenuDrop, PageId, ShaderOverlayFont, ShaderOverlayState,
};
use crate::bend_shadows::{hook_state, HookState};
use crate::graphics::Graphics;
use crate::medium_air_demand::{AirStrengthSetting, STRENGTH_MOST};
use crate::sky::SkyState;
use crate::ssao::AoLevel;
use crate::tone_presets::{TonePresets, CONTRAST_RANGE, EXPOSURE_RANGE, HIGHLIGHTS_RANGE};
use crate::volumetric_clouds::CloudLevel;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::{FocusPolicy, RelativeCursorPosition, ScrollPosition};
use bevy::window::PrimaryWindow;
use nvf_play::ui_pointer::{Button as UiButton, PointerState};

const Z_OVERLAY: i32 = 180;
const Z_POPUP: i32 = 190;

#[derive(Component)]
pub(super) struct OverlayRoot;
#[derive(Component)]
pub(super) struct SidebarHost;
#[derive(Component)]
pub(super) struct ContentHost;
#[derive(Component)]
pub(super) struct DropdownHost;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayNode {
    Root,
    SidebarPanel,
    Dropdown,
    SliderThumb(SliderKey),
    ToggleKnob(ToggleKey),
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayText {
    HeaderFps,
    SearchBox,
    StatusLeft,
    RowLabelSlider(SliderKey),
    RowLabelToggle(ToggleKey),
    SliderValue(SliderKey),
    ChoiceValue(ChoiceKey),
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayPaint {
    SaveBtn,
    SearchBox,
    ToggleTrack(ToggleKey),
    ToggleKnob(ToggleKey),
    SplitterLine,
    ResizeGrip,
    MenuTab(MenuDrop),
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayVis {
    Root,
    Dropdown,
    UnsavedTop,
    UnsavedStatus,
    ClearSearch,
    SliderReset(SliderKey),
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayScroll {
    Sidebar,
    Content,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TopAction {
    Save,
    Reload,
    ResetPage,
    ResetAll,
    Close,
    FocusSearch,
    ClearSearch,
    ToggleMenu(MenuDrop),
    ScaleText(i8),
    ResetSidebarWidth,
}

#[derive(Component, Clone, Copy)]
pub(super) struct TopButton(TopAction);

#[derive(Component, Clone, Copy)]
pub(super) struct SkinSelect(usize);

#[derive(Component, Clone, Copy)]
pub(super) struct DragHandle(DragKind);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DragKind {
    TitleBar,
    Splitter,
    ResizeGrip,
}

#[derive(Component, Clone, Copy)]
pub(super) struct FolderToggle(FolderId);

#[derive(Component, Clone, Copy)]
pub(super) struct PageSelect(PageId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ToggleKey {
    Gfx(GfxBoolKey),
    TonemapEnable,
    BendDebug,
}

#[derive(Component, Clone, Copy)]
pub(super) struct ToggleButton(ToggleKey);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChoiceKey {
    CloudLevel,
    AoLevel,
    TonemapPreset,
}

#[derive(Component, Clone, Copy)]
pub(super) struct ChoiceStep {
    key: ChoiceKey,
    dir: i8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SliderKey {
    SkyBrightness,
    FogDensity,
    FogPower,
    BendSamples,
    BendThickness,
    BendBilinear,
    BendContrast,
    AirStrength,
    TonemapExposure,
    TonemapContrast,
    TonemapHighlights,
    TonemapSaturation,
    TonemapGamma,
}

impl SliderKey {
    fn bounds(self) -> (f32, f32, f32, bool) {
        match self {
            Self::SkyBrightness => (SKY_BRIGHTNESS_RANGE.0, SKY_BRIGHTNESS_RANGE.1, 0.05, false),
            Self::FogDensity => (FOG_DENSITY_RANGE.0, FOG_DENSITY_RANGE.1, 0.05, false),
            Self::FogPower => (FOG_POWER_RANGE.0, FOG_POWER_RANGE.1, 0.05, false),
            Self::BendSamples => (BEND_SAMPLES_RANGE.0 as f32, BEND_SAMPLES_RANGE.1 as f32, 1.0, true),
            Self::BendThickness => (BEND_THICKNESS_RANGE.0, BEND_THICKNESS_RANGE.1, 0.002, false),
            Self::BendBilinear => (BEND_BILINEAR_RANGE.0, BEND_BILINEAR_RANGE.1, 0.02, false),
            Self::BendContrast => (BEND_CONTRAST_RANGE.0, BEND_CONTRAST_RANGE.1, 0.05, false),
            Self::AirStrength => (0.0, STRENGTH_MOST, 0.05, false),
            Self::TonemapExposure => (EXPOSURE_RANGE.0, EXPOSURE_RANGE.1, 0.05, false),
            Self::TonemapContrast => (CONTRAST_RANGE.0, CONTRAST_RANGE.1, 0.05, false),
            Self::TonemapHighlights => (HIGHLIGHTS_RANGE.0, HIGHLIGHTS_RANGE.1, 0.05, false),
            Self::TonemapSaturation => (SATURATION_RANGE.0, SATURATION_RANGE.1, 0.05, false),
            Self::TonemapGamma => (GAMMA_RANGE.0, GAMMA_RANGE.1, 0.02, false),
        }
    }

    fn read(self, cfg: &config::ShaderConfig, air: Option<&AirStrengthSetting>) -> f32 {
        match self {
            Self::SkyBrightness => cfg.sky.brightness,
            Self::FogDensity => cfg.fog.density_scale,
            Self::FogPower => cfg.fog.power_scale,
            Self::BendSamples => cfg.bend_sss.sample_multiplier as f32,
            Self::BendThickness => cfg.bend_sss.surface_thickness,
            Self::BendBilinear => cfg.bend_sss.bilinear_threshold,
            Self::BendContrast => cfg.bend_sss.shadow_contrast,
            Self::AirStrength => air.map_or(1.0, |a| a.0),
            Self::TonemapExposure => cfg.tonemapping.exposure,
            Self::TonemapContrast => cfg.tonemapping.contrast,
            Self::TonemapHighlights => cfg.tonemapping.highlights,
            Self::TonemapSaturation => cfg.tonemapping.saturation,
            Self::TonemapGamma => cfg.tonemapping.gamma,
        }
    }

    fn write(self, cfg: &mut config::ShaderConfig, air: Option<&mut AirStrengthSetting>, val: f32) {
        let (lo, hi, _, int_only) = self.bounds();
        let clamped = if int_only { val.round().clamp(lo, hi) } else { val.clamp(lo, hi) };
        match self {
            Self::SkyBrightness => cfg.sky.brightness = clamped,
            Self::FogDensity => cfg.fog.density_scale = clamped,
            Self::FogPower => cfg.fog.power_scale = clamped,
            Self::BendSamples => cfg.bend_sss.sample_multiplier = clamped as u32,
            Self::BendThickness => cfg.bend_sss.surface_thickness = clamped,
            Self::BendBilinear => cfg.bend_sss.bilinear_threshold = clamped,
            Self::BendContrast => cfg.bend_sss.shadow_contrast = clamped,
            Self::AirStrength => {
                if let Some(a) = air {
                    a.0 = clamped;
                }
            }
            Self::TonemapExposure => {
                cfg.tonemapping.enabled = true;
                cfg.tonemapping.exposure = clamped;
            }
            Self::TonemapContrast => {
                cfg.tonemapping.enabled = true;
                cfg.tonemapping.contrast = clamped;
            }
            Self::TonemapHighlights => {
                cfg.tonemapping.enabled = true;
                cfg.tonemapping.highlights = clamped;
            }
            Self::TonemapSaturation => {
                cfg.tonemapping.enabled = true;
                cfg.tonemapping.saturation = clamped;
            }
            Self::TonemapGamma => {
                cfg.tonemapping.enabled = true;
                cfg.tonemapping.gamma = clamped;
            }
        }
    }

    fn is_dirty(self, cfg: &config::ShaderConfig, snap: &config::ShaderConfig) -> bool {
        match self {
            Self::SkyBrightness => (cfg.sky.brightness - snap.sky.brightness).abs() > 1e-4,
            Self::FogDensity => (cfg.fog.density_scale - snap.fog.density_scale).abs() > 1e-4,
            Self::FogPower => (cfg.fog.power_scale - snap.fog.power_scale).abs() > 1e-4,
            Self::BendSamples => cfg.bend_sss.sample_multiplier != snap.bend_sss.sample_multiplier,
            Self::BendThickness => (cfg.bend_sss.surface_thickness - snap.bend_sss.surface_thickness).abs() > 1e-4,
            Self::BendBilinear => (cfg.bend_sss.bilinear_threshold - snap.bend_sss.bilinear_threshold).abs() > 1e-4,
            Self::BendContrast => (cfg.bend_sss.shadow_contrast - snap.bend_sss.shadow_contrast).abs() > 1e-4,
            Self::AirStrength => false,
            Self::TonemapExposure => (cfg.tonemapping.exposure - snap.tonemapping.exposure).abs() > 1e-4,
            Self::TonemapContrast => (cfg.tonemapping.contrast - snap.tonemapping.contrast).abs() > 1e-4,
            Self::TonemapHighlights => (cfg.tonemapping.highlights - snap.tonemapping.highlights).abs() > 1e-4,
            Self::TonemapSaturation => (cfg.tonemapping.saturation - snap.tonemapping.saturation).abs() > 1e-4,
            Self::TonemapGamma => (cfg.tonemapping.gamma - snap.tonemapping.gamma).abs() > 1e-4,
        }
    }

    fn revert_from(self, cfg: &mut config::ShaderConfig, snap: &config::ShaderConfig) {
        match self {
            Self::SkyBrightness => cfg.sky.brightness = snap.sky.brightness,
            Self::FogDensity => cfg.fog.density_scale = snap.fog.density_scale,
            Self::FogPower => cfg.fog.power_scale = snap.fog.power_scale,
            Self::BendSamples => cfg.bend_sss.sample_multiplier = snap.bend_sss.sample_multiplier,
            Self::BendThickness => cfg.bend_sss.surface_thickness = snap.bend_sss.surface_thickness,
            Self::BendBilinear => cfg.bend_sss.bilinear_threshold = snap.bend_sss.bilinear_threshold,
            Self::BendContrast => cfg.bend_sss.shadow_contrast = snap.bend_sss.shadow_contrast,
            Self::AirStrength => {}
            Self::TonemapExposure => cfg.tonemapping.exposure = snap.tonemapping.exposure,
            Self::TonemapContrast => cfg.tonemapping.contrast = snap.tonemapping.contrast,
            Self::TonemapHighlights => cfg.tonemapping.highlights = snap.tonemapping.highlights,
            Self::TonemapSaturation => cfg.tonemapping.saturation = snap.tonemapping.saturation,
            Self::TonemapGamma => cfg.tonemapping.gamma = snap.tonemapping.gamma,
        }
    }

    fn format(self, v: f32) -> String {
        match self {
            Self::BendSamples => format!("{:.0}x", v.round()),
            Self::BendThickness => format!("{v:.3}"),
            Self::AirStrength => format!("{:.0}%", v * 100.0),
            Self::TonemapExposure => format!("{v:+.2} EV"),
            _ => format!("{v:.2}"),
        }
    }
}

#[derive(Component, Clone, Copy)]
pub(super) struct SliderTrack(SliderKey);
#[derive(Component, Clone, Copy)]
pub(super) struct SliderStep {
    key: SliderKey,
    dir: i8,
}
#[derive(Component, Clone, Copy)]
pub(super) struct SliderRevert(SliderKey);

#[derive(Default)]
pub(super) struct UiStructure {
    spawned: bool,
    last_page: Option<PageId>,
    last_search: String,
    last_collapsed: [bool; 4],
    last_open: bool,
    last_skin: String,
    last_scale: f32,
    last_dropdown: Option<MenuDrop>,
    last_dirty_mask: u8,
}

#[derive(Clone, Copy)]
struct Metrics {
    scale: f32,
    font_px: f32,
    track_h: f32,
    track_w: f32,
    knob_d: f32,
}

impl Metrics {
    fn from_scale(scale: f32) -> Self {
        let s = scale.clamp(TEXT_SCALE_RANGE.0, TEXT_SCALE_RANGE.1);
        let font_px = 13.0 * s;
        let line_h = font_px + 8.0;
        let track_h = (line_h * 0.72).round().max(13.0);
        let track_w = (track_h * 1.85).round();
        let knob_d = (track_h - 4.0).max(8.0);
        Self { scale: s, font_px, track_h, track_w, knob_d }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn update_overlay_ui(
    mut commands: Commands,
    mut state: ResMut<ShaderOverlayState>,
    mut cache: Local<UiStructure>,
    env: (
        Option<Res<ShaderOverlayFont>>,
        Option<Res<Time<Real>>>,
        Option<Res<ButtonInput<MouseButton>>>,
        Query<&Window, With<PrimaryWindow>>,
    ),
    mut game_res: (
        Option<ResMut<Graphics>>,
        Option<ResMut<AirStrengthSetting>>,
        Option<ResMut<TonePresets>>,
        Option<Res<SkyState>>,
    ),
    mut wheel: MessageReader<MouseWheel>,
    hosts: (
        Query<Entity, With<OverlayRoot>>,
        Query<Entity, With<SidebarHost>>,
        Query<Entity, With<ContentHost>>,
        Query<Entity, With<DropdownHost>>,
        Query<&Children>,
    ),
    interactions: (
        Query<(&PointerState, &TopButton), Changed<PointerState>>,
        Query<(&PointerState, &SkinSelect), Changed<PointerState>>,
        Query<(&PointerState, &FolderToggle), Changed<PointerState>>,
        Query<(&PointerState, &PageSelect), Changed<PointerState>>,
        Query<(&PointerState, &ToggleButton), Changed<PointerState>>,
        Query<(&PointerState, &ChoiceStep), Changed<PointerState>>,
        Query<(&PointerState, &SliderStep), Changed<PointerState>>,
        Query<(&PointerState, &SliderRevert), Changed<PointerState>>,
        Query<(&PointerState, &RelativeCursorPosition, &SliderTrack)>,
        Query<(&PointerState, &DragHandle)>,
    ),
    mut visual: (
        Query<(&OverlayNode, &mut Node)>,
        Query<(&OverlayText, &mut Text, &mut TextFont, &mut TextColor)>,
        Query<(&OverlayPaint, &mut BackgroundColor, &mut BorderColor)>,
        Query<(&OverlayVis, &mut Visibility)>,
        Query<(&OverlayScroll, &mut ScrollPosition, Option<&PointerState>)>,
    ),
) {
    if !state.open {
        wheel.clear();
        for (kind, mut vis) in &mut visual.3 {
            if *kind == OverlayVis::Root && *vis != Visibility::Hidden {
                *vis = Visibility::Hidden;
            }
        }
        cache.last_open = false;
        return;
    }

    let font_handle = env.0.as_ref().and_then(|f| f.0.clone());
    let dt = env.1.as_ref().map_or(1.0 / 60.0, |t| t.delta_secs()).clamp(0.0, 0.1);
    let skin_or_scale_changed = cache.spawned
        && (cache.last_skin != state.config.style.skin
            || (cache.last_scale - state.config.style.text_scale).abs() > 1e-4);

    if skin_or_scale_changed {
        for e in &hosts.0 {
            commands.entity(e).despawn();
        }
        cache.spawned = false;
        cache.last_open = false;
        cache.last_dropdown = None;
    }

    let pal = state.palette();
    let metrics = Metrics::from_scale(state.config.style.text_scale);

    if !cache.spawned {
        spawn_overlay_shell(&mut commands, &state, &pal, &metrics, font_handle.clone());
        cache.spawned = true;
        cache.last_skin = state.config.style.skin.clone();
        cache.last_scale = state.config.style.text_scale;
        cache.last_page = None;
        cache.last_search.clear();
        cache.last_open = false;
        cache.last_dropdown = None;
        // Deferred commands flush at frame end: wait one frame before populating child hosts.
        return;
    }

    // Show overlay root (dropdown visibility handled below).
    for (kind, mut vis) in &mut visual.3 {
        match *kind {
            OverlayVis::Root => {
                if *vis != Visibility::Inherited {
                    *vis = Visibility::Inherited;
                }
            }
            OverlayVis::Dropdown => {
                let want = if state.open_dropdown.is_some() { Visibility::Inherited } else { Visibility::Hidden };
                if *vis != want {
                    *vis = want;
                }
            }
            OverlayVis::UnsavedTop | OverlayVis::UnsavedStatus => {
                let want = if state.dirty() { Visibility::Inherited } else { Visibility::Hidden };
                if *vis != want {
                    *vis = want;
                }
            }
            OverlayVis::ClearSearch => {
                let want = if state.search.is_empty() { Visibility::Hidden } else { Visibility::Inherited };
                if *vis != want {
                    *vis = want;
                }
            }
            OverlayVis::SliderReset(skey) => {
                let want = if skey.is_dirty(&state.config, &state.session_snapshot) {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
                if *vis != want {
                    *vis = want;
                }
            }
        }
    }

    // 1. Handle window/splitter drag gestures (titlebar move, splitter width, corner resize).
    let (viewport_w, viewport_h, cursor_pos) = env
        .3
        .iter()
        .next()
        .map(|w| (w.width().max(640.0), w.height().max(400.0), w.cursor_position()))
        .unwrap_or((1920.0, 1080.0, None));
    let left_held = env.2.as_ref().is_some_and(|m| m.pressed(MouseButton::Left));
    let left_just_pressed = env.2.as_ref().is_some_and(|m| m.just_pressed(MouseButton::Left));

    let mut hovered_splitter = false;
    let mut hovered_grip = false;
    for (p, DragHandle(kind)) in &interactions.9 {
        if *p == PointerState::Hovered || *p == PointerState::Pressed {
            match kind {
                DragKind::Splitter => hovered_splitter = true,
                DragKind::ResizeGrip => hovered_grip = true,
                DragKind::TitleBar => {}
            }
        }
        if *p == PointerState::Pressed && state.drag == DragMode::None {
            if let Some(cp) = cursor_pos {
                state.open_dropdown = None;
                state.drag = match kind {
                    DragKind::TitleBar => DragMode::MoveWindow {
                        grab_dx: cp.x - state.win_x,
                        grab_dy: cp.y - state.win_y,
                    },
                    DragKind::Splitter => DragMode::SplitSidebar {
                        start_w: state.config.style.sidebar_width,
                        start_cursor_x: cp.x,
                    },
                    DragKind::ResizeGrip => DragMode::ResizeWindow {
                        start_w: state.win_w,
                        start_h: state.win_h,
                        start_cursor: cp,
                    },
                };
            }
        }
    }

    if !left_held {
        state.drag = DragMode::None;
    } else if let Some(cp) = cursor_pos {
        match state.drag {
            DragMode::MoveWindow { grab_dx, grab_dy } => {
                state.win_x = (cp.x - grab_dx).clamp(0.0, (viewport_w - 240.0).max(0.0));
                state.win_y = (cp.y - grab_dy).clamp(0.0, (viewport_h - 120.0).max(0.0));
            }
            DragMode::SplitSidebar { start_w, start_cursor_x } => {
                let max_w = (state.win_w - 240.0).min(SIDEBAR_WIDTH_RANGE.1).max(SIDEBAR_WIDTH_RANGE.0);
                state.config.style.sidebar_width =
                    (start_w + (cp.x - start_cursor_x)).clamp(SIDEBAR_WIDTH_RANGE.0, max_w);
            }
            DragMode::ResizeWindow { start_w, start_h, start_cursor } => {
                state.win_w = (start_w + (cp.x - start_cursor.x)).clamp(500.0, (viewport_w - 24.0).max(500.0));
                state.win_h = (start_h + (cp.y - start_cursor.y)).clamp(300.0, (viewport_h - 24.0).max(300.0));
            }
            DragMode::None => {}
        }
    }

    // 2. Menu / top bar / dropdown actions.
    let mut clicked_menu_tab = false;
    for (p, TopButton(act)) in &interactions.0 {
        if *p != PointerState::Pressed {
            continue;
        }
        match act {
            TopAction::Save => match config::save_to_disk(&state.config) {
                Ok(_) => {
                    state.saved_config = state.config.clone();
                    state.status_line = "Saved ShaderSettings.toml".into();
                    state.open_dropdown = None;
                }
                Err(e) => state.status_line = format!("Save failed: {e}"),
            },
            TopAction::Reload => {
                let (cfg, found, err) = config::load_from_disk();
                if let Some(e) = err {
                    state.status_line = e;
                } else {
                    state.config = cfg.clone();
                    state.saved_config = cfg;
                    state.status_line = if found {
                        "Reloaded ShaderSettings.toml".into()
                    } else {
                        "No ShaderSettings.toml yet; loaded defaults".into()
                    };
                }
                state.open_dropdown = None;
            }
            TopAction::ResetPage => {
                state.reset_page(game_res.1.as_deref_mut());
                state.open_dropdown = None;
            }
            TopAction::ResetAll => {
                state.reset_all(game_res.1.as_deref_mut());
                state.open_dropdown = None;
            }
            TopAction::Close => {
                state.set_open(false);
                return;
            }
            TopAction::FocusSearch => {
                state.search_focused = true;
                state.open_dropdown = None;
            }
            TopAction::ClearSearch => {
                state.search.clear();
                state.search_focused = false;
                state.open_dropdown = None;
            }
            TopAction::ToggleMenu(drop) => {
                clicked_menu_tab = true;
                state.open_dropdown = if state.open_dropdown == Some(*drop) { None } else { Some(*drop) };
            }
            TopAction::ScaleText(dir) => {
                clicked_menu_tab = true;
                let next = (state.config.style.text_scale + (*dir as f32) * 0.1)
                    .clamp(TEXT_SCALE_RANGE.0, TEXT_SCALE_RANGE.1);
                state.config.style.text_scale = (next * 10.0).round() / 10.0;
                state.status_line = format!("Text size {:.0}%", state.config.style.text_scale * 100.0);
            }
            TopAction::ResetSidebarWidth => {
                state.config.style.sidebar_width = 260.0;
                state.open_dropdown = None;
                state.status_line = "Sidebar width reset to 260 px".into();
            }
        }
    }

    for (p, SkinSelect(idx)) in &interactions.1 {
        if *p == PointerState::Pressed {
            if let Some(sk) = BUILT_IN_SKINS.get(*idx) {
                state.config.style.skin = sk.name.to_string();
                state.status_line = format!("Skin: {}", sk.name);
                state.open_dropdown = None;
            }
        }
    }

    for (p, FolderToggle(fid)) in &interactions.2 {
        if *p == PointerState::Pressed {
            let idx = fid.index();
            state.collapsed_folders[idx] = !state.collapsed_folders[idx];
            state.open_dropdown = None;
        }
    }

    for (p, PageSelect(pid)) in &interactions.3 {
        if *p == PointerState::Pressed {
            state.active_page = *pid;
            state.search.clear();
            state.search_focused = false;
            state.open_dropdown = None;
        }
    }

    if left_just_pressed && !clicked_menu_tab && state.open_dropdown.is_some() {
        let mut inside_dropdown = false;
        for (p, _) in &interactions.1 {
            if *p != PointerState::None {
                inside_dropdown = true;
            }
        }
        if !inside_dropdown {
            // Leave open only if clicking an action inside dropdown (TopAction::ScaleText already set clicked_menu_tab).
            state.open_dropdown = None;
        }
    }

    // 3. Toggles & choices.
    for (p, ToggleButton(tk)) in &interactions.4 {
        if *p != PointerState::Pressed {
            continue;
        }
        state.open_dropdown = None;
        match tk {
            ToggleKey::Gfx(gk) => {
                if let Some(ref mut g) = game_res.0 {
                    let next = gk.toggle(g);
                    state.status_line = format!("Toggled {:?} -> {}", gk, if next { "ON" } else { "OFF" });
                }
            }
            ToggleKey::TonemapEnable => {
                state.config.tonemapping.enabled = !state.config.tonemapping.enabled;
            }
            ToggleKey::BendDebug => {
                state.config.bend_sss.debug_view = !state.config.bend_sss.debug_view;
            }
        }
    }

    for (p, ChoiceStep { key, dir }) in &interactions.5 {
        if *p != PointerState::Pressed {
            continue;
        }
        state.open_dropdown = None;
        match key {
            ChoiceKey::CloudLevel => {
                if let Some(ref mut g) = game_res.0 {
                    g.volumetric_clouds_level = cycle_cloud_level(g.volumetric_clouds_level, *dir);
                }
            }
            ChoiceKey::AoLevel => {
                if let Some(ref mut g) = game_res.0 {
                    g.ambient_occlusion_level = cycle_ao_level(g.ambient_occlusion_level, *dir);
                }
            }
            ChoiceKey::TonemapPreset => {
                if let Some(ref mut tp) = game_res.2 {
                    let names = tp.names();
                    if !names.is_empty() {
                        let cur = names.iter().position(|n| n.eq_ignore_ascii_case(&tp.active)).unwrap_or(0);
                        let next = (cur as isize + (*dir as isize)).rem_euclid(names.len() as isize) as usize;
                        tp.active = names[next].clone();
                        state.config.tonemapping.enabled = false;
                        state.status_line = format!("Preset: {}", tp.active);
                    }
                }
            }
        }
    }

    // 4. Sliders (step buttons, revert ~, drag on track).
    for (p, SliderStep { key, dir }) in &interactions.6 {
        if *p != PointerState::Pressed {
            continue;
        }
        let (_, _, step, _) = key.bounds();
        let cur = key.read(&state.config, game_res.1.as_deref());
        key.write(&mut state.config, game_res.1.as_deref_mut(), cur + (*dir as f32) * step);
    }

    for (p, SliderRevert(key)) in &interactions.7 {
        if *p == PointerState::Pressed {
            let snap = state.session_snapshot.clone();
            key.revert_from(&mut state.config, &snap);
            state.status_line = "Reverted parameter to session start".into();
        }
    }

    for (p, rel, SliderTrack(key)) in &interactions.8 {
        if *p != PointerState::Pressed {
            continue;
        }
        if let Some(norm) = rel.normalized {
            let t = (norm.x + 0.5).clamp(0.0, 1.0);
            let (lo, hi, _, _) = key.bounds();
            let v = lo + t * (hi - lo);
            key.write(&mut state.config, game_res.1.as_deref_mut(), v);
        }
    }

    // 5. Mouse wheel scrolling (sidebar when hovered, otherwise content).
    let mut scroll_delta = 0.0f32;
    for ev in wheel.read() {
        scroll_delta -= match ev.unit {
            MouseScrollUnit::Line => ev.y * 28.0,
            MouseScrollUnit::Pixel => ev.y,
        };
    }
    if scroll_delta.abs() > 0.01 {
        let mut sb_hovered = false;
        for (kind, _, ptr) in &visual.4 {
            if *kind == OverlayScroll::Sidebar
                && ptr.is_some_and(|p| *p == PointerState::Hovered || *p == PointerState::Pressed)
            {
                sb_hovered = true;
            }
        }
        let want_kind = if sb_hovered { OverlayScroll::Sidebar } else { OverlayScroll::Content };
        for (kind, mut sp, _) in &mut visual.4 {
            if *kind == want_kind {
                sp.y = (sp.y + scroll_delta).max(0.0);
            }
        }
    }

    // 6. Advance smooth toggle knob slides (MenuWidgets.cpp: DeltaTime * 10.0).
    let is_on = |tk: ToggleKey, cfg: &config::ShaderConfig| match tk {
        ToggleKey::Gfx(gk) => game_res.0.as_deref().is_some_and(|g| gk.get(g)),
        ToggleKey::TonemapEnable => cfg.tonemapping.enabled,
        ToggleKey::BendDebug => cfg.bend_sss.debug_view,
    };
    let all_toggle_keys = [
        ToggleKey::Gfx(GfxBoolKey::NightSkyDetail),
        ToggleKey::Gfx(GfxBoolKey::PhysicalPbr),
        ToggleKey::Gfx(GfxBoolKey::VolumetricClouds),
        ToggleKey::Gfx(GfxBoolKey::CloudShadows),
        ToggleKey::Gfx(GfxBoolKey::AerialPerspective),
        ToggleKey::Gfx(GfxBoolKey::DesertHaze),
        ToggleKey::Gfx(GfxBoolKey::HeatHaze),
        ToggleKey::Gfx(GfxBoolKey::ScreenSpaceShadows),
        ToggleKey::Gfx(GfxBoolKey::TerrainShadows),
        ToggleKey::Gfx(GfxBoolKey::FineShadows),
        ToggleKey::Gfx(GfxBoolKey::SubsurfaceScattering),
        ToggleKey::Gfx(GfxBoolKey::AmbientOcclusion),
        ToggleKey::Gfx(GfxBoolKey::Ssgi),
        ToggleKey::Gfx(GfxBoolKey::MeshTerrainBlend),
        ToggleKey::Gfx(GfxBoolKey::DistantLights),
        ToggleKey::Gfx(GfxBoolKey::VolumetricLight),
        ToggleKey::Gfx(GfxBoolKey::LightShafts),
        ToggleKey::Gfx(GfxBoolKey::Bloom),
        ToggleKey::Gfx(GfxBoolKey::Glow),
        ToggleKey::Gfx(GfxBoolKey::EyeAdaptation),
        ToggleKey::Gfx(GfxBoolKey::NeonGlow),
        ToggleKey::Gfx(GfxBoolKey::Sharpen),
        ToggleKey::Gfx(GfxBoolKey::WaterMirror),
        ToggleKey::Gfx(GfxBoolKey::WaterReflections),
        ToggleKey::Gfx(GfxBoolKey::WaterEffects),
        ToggleKey::Gfx(GfxBoolKey::TerrainHeightBlend),
        ToggleKey::Gfx(GfxBoolKey::TerrainAntiTiling),
        ToggleKey::Gfx(GfxBoolKey::TerrainParallax),
        ToggleKey::TonemapEnable,
        ToggleKey::BendDebug,
    ];
    for tk in all_toggle_keys {
        let on = is_on(tk, &state.config);
        let goal = if on { 1.0 } else { 0.0 };
        let slide = state.toggle_slides.entry(tk).or_insert(goal);
        let step = dt * 10.0;
        *slide = if goal > *slide { (*slide + step).min(goal) } else { (*slide - step).max(goal) };
    }

    // Compute coarse dirty bitmask for sidebar folder/page ` *` marks.
    let dirty_mask = ((state.page_dirty(PageId::Sky) as u8) << 0)
        | ((state.page_dirty(PageId::Fog) as u8) << 1)
        | ((state.page_dirty(PageId::Shadows) as u8) << 2)
        | ((state.page_dirty(PageId::Tonemapping) as u8) << 3);

    // 7. Structural rebuild ONLY when hosts exist and page/search/folders/dirty/open changed.
    let structure_dirty = !cache.last_open
        || cache.last_page != Some(state.active_page)
        || cache.last_search != state.search
        || cache.last_collapsed != state.collapsed_folders
        || cache.last_dirty_mask != dirty_mask;

    if structure_dirty {
        if let (Ok(sb), Ok(ct)) = (hosts.1.single(), hosts.2.single()) {
            clear_children(&mut commands, sb, &hosts.4);
            build_sidebar(&mut commands, sb, &state, &pal, &metrics, font_handle.as_ref(), game_res.0.as_deref());
            clear_children(&mut commands, ct, &hosts.4);
            build_content(
                &mut commands,
                ct,
                &state,
                &pal,
                &metrics,
                font_handle.as_ref(),
                game_res.0.as_deref(),
                game_res.1.as_deref(),
                game_res.2.as_deref(),
                game_res.3.as_deref(),
            );
            cache.last_open = true;
            cache.last_page = Some(state.active_page);
            cache.last_search = state.search.clone();
            cache.last_collapsed = state.collapsed_folders;
            cache.last_dirty_mask = dirty_mask;
        }
    }

    // Rebuild dropdown contents when open_dropdown changes.
    if cache.last_dropdown != state.open_dropdown {
        if let Ok(dd) = hosts.3.single() {
            clear_children(&mut commands, dd, &hosts.4);
            if let Some(menu) = state.open_dropdown {
                build_dropdown(&mut commands, dd, menu, &state, &pal, &metrics, font_handle.as_ref());
            }
            cache.last_dropdown = state.open_dropdown;
        }
    }

    // 8. In-place visual sync (positions, sizes, animated toggles, grab sliders, text, colors).
    for (kind, mut node) in &mut visual.0 {
        match *kind {
            OverlayNode::Root => {
                node.left = Val::Px(state.win_x);
                node.top = Val::Px(state.win_y);
                node.width = Val::Px(state.win_w);
                node.height = Val::Px(state.win_h);
            }
            OverlayNode::SidebarPanel => {
                node.width = Val::Px(state.config.style.sidebar_width);
            }
            OverlayNode::Dropdown => {
                node.left = Val::Px(match state.open_dropdown {
                    Some(MenuDrop::View) => 46.0 * metrics.scale,
                    Some(MenuDrop::Help) => 88.0 * metrics.scale,
                    _ => 8.0,
                });
            }
            OverlayNode::SliderThumb(skey) => {
                let (lo, hi, _, _) = skey.bounds();
                let v = skey.read(&state.config, game_res.1.as_deref());
                let frac = ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                // Keep 10 px grab thumb inside the track from edge to edge (~93% span).
                node.left = Val::Percent(frac * 93.0);
            }
            OverlayNode::ToggleKnob(tk) => {
                let slide = state.toggle_slides.get(&tk).copied().unwrap_or_else(|| if is_on(tk, &state.config) { 1.0 } else { 0.0 });
                node.left = Val::Px(2.0 + slide * (metrics.track_w - metrics.track_h));
            }
        }
    }

    let fps_str = if state.fps > 0.0 {
        format!("{:.0} FPS | {:.1} ms", state.fps, state.frame_ms)
    } else {
        "-- FPS | -- ms".into()
    };
    let search_label = if state.search.is_empty() {
        if state.search_focused { "Type to filter...".into() } else { "Search...".into() }
    } else {
        state.search.clone()
    };

    for (kind, mut t, _, mut tc) in &mut visual.1 {
        let (desired_str, desired_col) = match *kind {
            OverlayText::HeaderFps => (fps_str.clone(), pal.text_disabled),
            OverlayText::SearchBox => (
                search_label.clone(),
                if state.search.is_empty() { pal.text_disabled } else { pal.text },
            ),
            OverlayText::StatusLeft => (format!("Vegas Shaders // NVForever | {}", state.status_line), pal.text_disabled),
            OverlayText::RowLabelSlider(skey) => {
                let base = slider_label(skey);
                let dirty = skey.is_dirty(&state.config, &state.saved_config);
                (if dirty { format!("{base} *") } else { base.to_string() }, pal.text)
            }
            OverlayText::RowLabelToggle(tk) => {
                let base = toggle_label(tk);
                let dirty = match tk {
                    ToggleKey::TonemapEnable => state.config.tonemapping.enabled != state.saved_config.tonemapping.enabled,
                    ToggleKey::BendDebug => state.config.bend_sss.debug_view != state.saved_config.bend_sss.debug_view,
                    ToggleKey::Gfx(_) => false,
                };
                (if dirty { format!("{base} *") } else { base.to_string() }, pal.text)
            }
            OverlayText::SliderValue(skey) => (
                skey.format(skey.read(&state.config, game_res.1.as_deref())),
                pal.text,
            ),
            OverlayText::ChoiceValue(ck) => (
                match ck {
                    ChoiceKey::CloudLevel => game_res.0.as_deref().map_or("Normal", |g| g.volumetric_clouds_level.name()).to_string(),
                    ChoiceKey::AoLevel => game_res.0.as_deref().map_or("Quality", |g| g.ambient_occlusion_level.name()).to_string(),
                    ChoiceKey::TonemapPreset => game_res.2.as_deref().map_or("Default".into(), |p| p.active_preset().name),
                },
                pal.text,
            ),
        };
        if t.0 != desired_str {
            t.0 = desired_str;
        }
        if tc.0 != desired_col {
            tc.0 = desired_col;
        }
    }

    for (kind, mut bg, mut bc) in &mut visual.2 {
        match *kind {
            OverlayPaint::SaveBtn => {
                bg.0 = if state.dirty() { pal.warn_btn } else { pal.button };
            }
            OverlayPaint::SearchBox => {
                *bc = BorderColor::all(if state.search_focused { pal.accent } else { pal.border });
                bg.0 = if state.search_focused { pal.frame_bg_hovered } else { pal.field };
            }
            OverlayPaint::ToggleTrack(tk) => {
                let slide = state.toggle_slides.get(&tk).copied().unwrap_or_else(|| if is_on(tk, &state.config) { 1.0 } else { 0.0 });
                bg.0 = Palette::lerp_color(pal.frame_bg_raw, pal.accent_raw, slide);
            }
            OverlayPaint::ToggleKnob(tk) => {
                let slide = state.toggle_slides.get(&tk).copied().unwrap_or_else(|| if is_on(tk, &state.config) { 1.0 } else { 0.0 });
                bg.0 = Palette::lerp_color(pal.text_disabled_raw, pal.text_raw, slide);
            }
            OverlayPaint::SplitterLine => {
                let active = matches!(state.drag, DragMode::SplitSidebar { .. });
                bg.0 = if active {
                    pal.separator_active
                } else if hovered_splitter {
                    pal.separator_hovered
                } else {
                    Color::NONE
                };
            }
            OverlayPaint::ResizeGrip => {
                let active = matches!(state.drag, DragMode::ResizeWindow { .. });
                bg.0 = if active {
                    pal.accent
                } else if hovered_grip {
                    pal.resize_grip_hovered
                } else {
                    pal.resize_grip
                };
            }
            OverlayPaint::MenuTab(drop) => {
                bg.0 = if state.open_dropdown == Some(drop) { pal.header } else { Color::NONE };
            }
        }
    }
}

fn clear_children(commands: &mut Commands, parent: Entity, children_q: &Query<&Children>) {
    if let Ok(children) = children_q.get(parent) {
        for child in children.iter() {
            commands.entity(child).despawn();
        }
    }
}

fn txt(s: impl Into<String>, px: f32, col: Color, font: Option<&Handle<Font>>) -> (Text, TextFont, TextColor) {
    let mut tf = TextFont { font_size: FontSize::Px(px), ..default() };
    if let Some(h) = font {
        tf = tf.with_font(h.clone());
    }
    (Text::new(s), tf, TextColor(col))
}

fn spawn_btn(
    p: &mut ChildSpawnerCommands,
    label: &str,
    marker: impl Component,
    width: Option<f32>,
    height: f32,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<&Handle<Font>>,
) {
    p.spawn((
        UiButton,
        marker,
        Node {
            width: width.map_or(Val::Auto, Val::Px),
            height: Val::Px(height),
            padding: UiRect::horizontal(Val::Px(if width.is_some() { 0.0 } else { 8.0 })),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
            ..default()
        },
        BackgroundColor(pal.button),
        children![txt(label, metrics.font_px, pal.text, font)],
    ));
}

fn spawn_pill_toggle(
    p: &mut ChildSpawnerCommands,
    tk: ToggleKey,
    on: bool,
    pal: &Palette,
    metrics: &Metrics,
) {
    let slide = if on { 1.0 } else { 0.0 };
    p.spawn((
        UiButton,
        ToggleButton(tk),
        OverlayPaint::ToggleTrack(tk),
        Node {
            width: Val::Px(metrics.track_w),
            height: Val::Px(metrics.track_h),
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BackgroundColor(Palette::lerp_color(pal.frame_bg_raw, pal.accent_raw, slide)),
        BorderColor::all(pal.border),
    ))
    .with_children(|track| {
        track.spawn((
            OverlayNode::ToggleKnob(tk),
            OverlayPaint::ToggleKnob(tk),
            Pickable::IGNORE,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(2.0 + slide * (metrics.track_w - metrics.track_h)),
                top: Val::Px(2.0),
                width: Val::Px(metrics.knob_d),
                height: Val::Px(metrics.knob_d),
                border_radius: BorderRadius::MAX,
                ..default()
            },
            BackgroundColor(Palette::lerp_color(pal.text_disabled_raw, pal.text_raw, slide)),
            BorderColor::all(Color::NONE),
        ));
    });
}

fn spawn_overlay_shell(
    commands: &mut Commands,
    state: &ShaderOverlayState,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<Handle<Font>>,
) {
    let fref = font.as_ref();
    let r = pal.rounding;
    let frame_r = pal.frame_rounding;
    let top_radius = BorderRadius {
        top_left: Val::Px(r).into(),
        top_right: Val::Px(r).into(),
        bottom_left: Val::ZERO.into(),
        bottom_right: Val::ZERO.into(),
    };

    commands
        .spawn((
            OverlayRoot,
            OverlayNode::Root,
            OverlayVis::Root,
            GlobalZIndex(Z_OVERLAY),
            FocusPolicy::Block,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(state.win_x),
                top: Val::Px(state.win_y),
                width: Val::Px(state.win_w),
                height: Val::Px(state.win_h),
                flex_direction: FlexDirection::Column,
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(r)),
                ..default()
            },
            BackgroundColor(pal.window_bg),
            BorderColor::all(pal.border),
        ))
        .with_children(|root| {
            // 1. Centered draggable ImGui Title Bar ("Vegas Shaders")
            root.spawn((
                UiButton,
                DragHandle(DragKind::TitleBar),
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(26.0 * metrics.scale),
                    padding: UiRect::horizontal(Val::Px(10.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    border: UiRect::bottom(Val::Px(1.0)),
                    border_radius: top_radius,
                    ..default()
                },
                BackgroundColor(pal.title_bg_active),
                BorderColor::all(pal.border),
            ))
            .with_children(|tb| {
                tb.spawn(Node { width: Val::Px(20.0), ..default() });
                tb.spawn(txt("Vegas Shaders", metrics.font_px, pal.text, fref));
                spawn_btn(tb, "X", TopButton(TopAction::Close), Some(20.0), 18.0, pal, metrics, fref);
            });

            // 2. Menu Bar (File | View | Help  ...  o Unsaved  [Save]  FPS)
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(26.0 * metrics.scale),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    border: UiRect::bottom(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(pal.menu_bar_bg),
                BorderColor::all(pal.border),
            ))
            .with_children(|mb| {
                mb.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(2.0),
                    ..default()
                })
                .with_children(|left| {
                    for (drop, lbl) in [(MenuDrop::File, "File"), (MenuDrop::View, "View"), (MenuDrop::Help, "Help")] {
                        left.spawn((
                            UiButton,
                            TopButton(TopAction::ToggleMenu(drop)),
                            OverlayPaint::MenuTab(drop),
                            Node {
                                height: Val::Px(20.0 * metrics.scale),
                                padding: UiRect::horizontal(Val::Px(8.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border_radius: BorderRadius::all(Val::Px(frame_r)),
                                ..default()
                            },
                            BackgroundColor(Color::NONE),
                            BorderColor::all(Color::NONE),
                            children![txt(lbl, metrics.font_px, pal.text, fref)],
                        ));
                    }
                });

                mb.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|right| {
                    right.spawn((
                        OverlayVis::UnsavedTop,
                        Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(5.0),
                            ..default()
                        },
                        if state.dirty() { Visibility::Inherited } else { Visibility::Hidden },
                    ))
                    .with_children(|u| {
                        u.spawn((
                            Node {
                                width: Val::Px(7.0),
                                height: Val::Px(7.0),
                                border_radius: BorderRadius::MAX,
                                ..default()
                            },
                            BackgroundColor(pal.warn_amber),
                        ));
                        u.spawn(txt("Unsaved", metrics.font_px, pal.warn_amber, fref));
                    });

                    right.spawn((
                        UiButton,
                        TopButton(TopAction::Save),
                        OverlayPaint::SaveBtn,
                        Node {
                            height: Val::Px(20.0 * metrics.scale),
                            padding: UiRect::horizontal(Val::Px(10.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border_radius: BorderRadius::all(Val::Px(frame_r)),
                            ..default()
                        },
                        BackgroundColor(if state.dirty() { pal.warn_btn } else { pal.button }),
                        BorderColor::all(Color::NONE),
                        children![txt("Save", metrics.font_px, pal.text, fref)],
                    ));

                    right.spawn((OverlayText::HeaderFps, txt("-- FPS | -- ms", metrics.font_px * 0.92, pal.text_disabled, fref)));
                });
            });

            // 3. Two-Panel Split Body (Sidebar Child + 8px Splitter + Content Child)
            root.spawn(Node {
                width: Val::Percent(100.0),
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Row,
                padding: UiRect::axes(Val::Px(14.0), Val::Px(10.0)),
                ..default()
            })
            .with_children(|body| {
                // Left child window: pinned Search box + scrollable SidebarHost
                body.spawn((
                    OverlayNode::SidebarPanel,
                    Node {
                        width: Val::Px(state.config.style.sidebar_width),
                        height: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::all(Val::Px(8.0)),
                        row_gap: Val::Px(6.0),
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(r)),
                        ..default()
                    },
                    BackgroundColor(pal.child_bg),
                    BorderColor::all(pal.border),
                ))
                .with_children(|sb_panel| {
                    // Search box at top of sidebar
                    sb_panel.spawn(Node {
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        ..default()
                    })
                    .with_children(|sr| {
                        sr.spawn((
                            UiButton,
                            TopButton(TopAction::FocusSearch),
                            OverlayPaint::SearchBox,
                            Node {
                                flex_grow: 1.0,
                                height: Val::Px(22.0 * metrics.scale),
                                padding: UiRect::horizontal(Val::Px(8.0)),
                                align_items: AlignItems::Center,
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(frame_r)),
                                ..default()
                            },
                            BackgroundColor(pal.field),
                            BorderColor::all(pal.border),
                            children![(OverlayText::SearchBox, txt("Search...", metrics.font_px, pal.text_disabled, fref))],
                        ));
                        sr.spawn((
                            UiButton,
                            TopButton(TopAction::ClearSearch),
                            OverlayVis::ClearSearch,
                            Node {
                                width: Val::Px(22.0 * metrics.scale),
                                height: Val::Px(22.0 * metrics.scale),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                border_radius: BorderRadius::all(Val::Px(frame_r)),
                                ..default()
                            },
                            BackgroundColor(pal.button),
                            if state.search.is_empty() { Visibility::Hidden } else { Visibility::Inherited },
                            children![txt("x", metrics.font_px, pal.text, fref)],
                        ));
                    });

                    sb_panel.spawn((
                        SidebarHost,
                        OverlayScroll::Sidebar,
                        UiButton,
                        Node {
                            width: Val::Percent(100.0),
                            flex_grow: 1.0,
                            min_height: Val::Px(0.0),
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(2.0),
                            overflow: Overflow::scroll_y(),
                            ..default()
                        },
                        ScrollPosition::default(),
                    ));
                });

                // Draggable 8 px splitter
                body.spawn((
                    UiButton,
                    DragHandle(DragKind::Splitter),
                    Node {
                        width: Val::Px(8.0),
                        height: Val::Percent(100.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                ))
                .with_children(|sp| {
                    sp.spawn((
                        OverlayPaint::SplitterLine,
                        Pickable::IGNORE,
                        Node {
                            width: Val::Px(2.0),
                            height: Val::Percent(100.0),
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE),
                    ));
                });

                // Right child window: ContentHost
                body.spawn((
                    ContentHost,
                    OverlayScroll::Content,
                    Node {
                        flex_grow: 1.0,
                        min_width: Val::Px(200.0),
                        height: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::axes(Val::Px(14.0), Val::Px(12.0)),
                        row_gap: Val::Px(6.0),
                        overflow: Overflow::scroll_y(),
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(r)),
                        ..default()
                    },
                    ScrollPosition::default(),
                    BackgroundColor(pal.child_bg),
                    BorderColor::all(pal.border),
                ));
            });

            // 4. Status Bar (separator line + version/status + Unsaved changes + Resize grip)
            root.spawn(Node {
                width: Val::Percent(100.0),
                padding: UiRect::horizontal(Val::Px(14.0)),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|sb_wrap| {
                sb_wrap.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(1.0),
                        ..default()
                    },
                    BackgroundColor(pal.separator),
                ));
                sb_wrap.spawn(Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(26.0 * metrics.scale),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|bar| {
                    bar.spawn((
                        OverlayText::StatusLeft,
                        txt("Vegas Shaders // NVForever | Ready", metrics.font_px * 0.92, pal.text_disabled, fref),
                    ));
                    bar.spawn(Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(10.0),
                        ..default()
                    })
                    .with_children(|right| {
                        right.spawn((
                            OverlayVis::UnsavedStatus,
                            if state.dirty() { Visibility::Inherited } else { Visibility::Hidden },
                            txt("/!\\ Unsaved changes", metrics.font_px * 0.92, pal.warn_amber, fref),
                        ));
                        right.spawn((
                            UiButton,
                            DragHandle(DragKind::ResizeGrip),
                            OverlayPaint::ResizeGrip,
                            Node {
                                width: Val::Px(12.0),
                                height: Val::Px(12.0),
                                border_radius: BorderRadius::all(Val::Px(2.0)),
                                ..default()
                            },
                            BackgroundColor(pal.resize_grip),
                            BorderColor::all(Color::NONE),
                        ));
                    });
                });
            });

            // 5. Floating Dropdown Popup Anchor
            root.spawn((
                DropdownHost,
                OverlayNode::Dropdown,
                OverlayVis::Dropdown,
                GlobalZIndex(Z_POPUP),
                FocusPolicy::Block,
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(10.0),
                    top: Val::Px(52.0 * metrics.scale),
                    min_width: Val::Px(210.0),
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(Val::Px(6.0)),
                    row_gap: Val::Px(2.0),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(r)),
                    ..default()
                },
                BackgroundColor(pal.popup_bg),
                BorderColor::all(pal.border),
                Visibility::Hidden,
            ));
        });
}

fn dropdown_item(
    dd: &mut ChildSpawnerCommands,
    label: &str,
    act: TopAction,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<&Handle<Font>>,
) {
    dd.spawn((
        UiButton,
        TopButton(act),
        Node {
            width: Val::Percent(100.0),
            height: Val::Px(22.0 * metrics.scale),
            padding: UiRect::horizontal(Val::Px(8.0)),
            align_items: AlignItems::Center,
            border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
            ..default()
        },
        BackgroundColor(Color::NONE),
        children![txt(label, metrics.font_px, pal.text, font)],
    ));
}

fn dropdown_sep(dd: &mut ChildSpawnerCommands, pal: &Palette) {
    dd.spawn((
        Node {
            width: Val::Percent(100.0),
            height: Val::Px(1.0),
            margin: UiRect::vertical(Val::Px(3.0)),
            ..default()
        },
        BackgroundColor(pal.separator),
    ));
}

fn build_dropdown(
    commands: &mut Commands,
    host: Entity,
    menu: MenuDrop,
    state: &ShaderOverlayState,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<&Handle<Font>>,
) {
    commands.entity(host).with_children(|dd| {
        match menu {
            MenuDrop::File => {
                dropdown_item(dd, "Save (ShaderSettings.toml)", TopAction::Save, pal, metrics, font);
                dropdown_item(dd, "Reload from disk", TopAction::Reload, pal, metrics, font);
                dropdown_item(dd, "Reset current page", TopAction::ResetPage, pal, metrics, font);
                dropdown_sep(dd, pal);
                dropdown_item(dd, "Close [Esc]", TopAction::Close, pal, metrics, font);
            }
            MenuDrop::View => {
                dd.spawn(Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(24.0 * metrics.scale),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|sz| {
                    sz.spawn(txt("Text size", metrics.font_px, pal.text, font));
                    sz.spawn(Node {
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        ..default()
                    })
                    .with_children(|btns| {
                        spawn_btn(btns, "A-", TopButton(TopAction::ScaleText(-1)), Some(26.0), 20.0 * metrics.scale, pal, metrics, font);
                        btns.spawn(txt(format!("{:.0}%", state.config.style.text_scale * 100.0), metrics.font_px, pal.text_disabled, font));
                        spawn_btn(btns, "A+", TopButton(TopAction::ScaleText(1)), Some(26.0), 20.0 * metrics.scale, pal, metrics, font);
                    });
                });
                dropdown_item(dd, "Reset sidebar width (260 px)", TopAction::ResetSidebarWidth, pal, metrics, font);
                dropdown_sep(dd, pal);
                dd.spawn(Node {
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(2.0)),
                    ..default()
                })
                .with_children(|h| {
                    h.spawn(txt("SKIN", metrics.font_px * 0.85, pal.text_disabled, font));
                });
                for (i, sk) in BUILT_IN_SKINS.iter().enumerate() {
                    let active = sk.name.eq_ignore_ascii_case(&state.config.style.skin);
                    let lbl = if active { format!("* {}", sk.name) } else { format!("  {}", sk.name) };
                    dd.spawn((
                        UiButton,
                        SkinSelect(i),
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(21.0 * metrics.scale),
                            padding: UiRect::horizontal(Val::Px(8.0)),
                            align_items: AlignItems::Center,
                            border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                            ..default()
                        },
                        BackgroundColor(if active { pal.header } else { Color::NONE }),
                        children![txt(lbl, metrics.font_px, if active { pal.accent } else { pal.text }, font)],
                    ));
                }
            }
            MenuDrop::Help => {
                dd.spawn((
                    UiButton,
                    PageSelect(PageId::Status),
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(22.0 * metrics.scale),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        align_items: AlignItems::Center,
                        border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                    children![txt("Status / Overview", metrics.font_px, pal.text, font)],
                ));
                dropdown_sep(dd, pal);
                dropdown_item(dd, "Reset all settings to defaults", TopAction::ResetAll, pal, metrics, font);
            }
        }
    });
}

fn build_sidebar(
    commands: &mut Commands,
    host: Entity,
    state: &ShaderOverlayState,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<&Handle<Font>>,
    graphics: Option<&Graphics>,
) {
    commands.entity(host).with_children(|sb| {
        for folder in FolderId::ALL {
            let collapsed = state.collapsed_folders[folder.index()];
            let arrow = if collapsed { ">" } else { "v" };
            let dirty = state.folder_dirty(folder);
            let upper = folder.label().to_ascii_uppercase();
            let title = if dirty { format!("{upper} *") } else { upper };
            sb.spawn((
                UiButton,
                FolderToggle(folder),
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(20.0 * metrics.scale),
                    padding: UiRect::horizontal(Val::Px(4.0)),
                    margin: UiRect::top(Val::Px(6.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(Color::NONE),
                children![
                    txt(title, metrics.font_px * 0.85, pal.text_disabled, font),
                    txt(arrow, metrics.font_px * 0.85, pal.text_disabled, font),
                ],
            ));
            if collapsed {
                continue;
            }
            for &pid in folder.pages() {
                let active = state.search.is_empty() && state.active_page == pid;
                let p_dirty = state.page_dirty(pid);
                let label = if p_dirty { format!("{} *", pid.label()) } else { pid.label().to_string() };
                sb.spawn(Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(23.0 * metrics.scale),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                    ..default()
                })
                .insert(BackgroundColor(if active { pal.header } else { Color::NONE }))
                .with_children(|row| {
                    if let Some(gk) = pid.primary_switch() {
                        spawn_pill_toggle(row, ToggleKey::Gfx(gk), graphics.is_some_and(|g| gk.get(g)), pal, metrics);
                    }
                    row.spawn((
                        UiButton,
                        PageSelect(pid),
                        Node {
                            flex_grow: 1.0,
                            height: Val::Percent(100.0),
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        children![txt(label, metrics.font_px, if active { pal.text } else { pal.muted(0.35) }, font)],
                    ));
                });
            }
        }
    });
}

enum RowSpec {
    Toggle { label: &'static str, key: ToggleKey, restart: bool },
    Slider { label: &'static str, key: SliderKey, revertable: bool },
    Choice { label: &'static str, key: ChoiceKey },
    SubHeader(&'static str),
    Note(&'static str),
}

fn slider_label(skey: SliderKey) -> &'static str {
    match skey {
        SliderKey::SkyBrightness => "Sky brightness",
        SliderKey::FogDensity => "Fog density scale",
        SliderKey::FogPower => "Fog power scale",
        SliderKey::BendSamples => "Sample multiplier",
        SliderKey::BendThickness => "Surface thickness",
        SliderKey::BendBilinear => "Bilinear threshold",
        SliderKey::BendContrast => "Shadow contrast",
        SliderKey::AirStrength => "Volumetric light strength",
        SliderKey::TonemapExposure => "Exposure (EV)",
        SliderKey::TonemapContrast => "Contrast",
        SliderKey::TonemapHighlights => "Highlight roll-off",
        SliderKey::TonemapSaturation => "Post saturation",
        SliderKey::TonemapGamma => "Gamma",
    }
}

fn toggle_label(tk: ToggleKey) -> &'static str {
    match tk {
        ToggleKey::Gfx(GfxBoolKey::NightSkyDetail) => "Night sky detail",
        ToggleKey::Gfx(GfxBoolKey::PhysicalPbr) => "Physical PBR lighting",
        ToggleKey::Gfx(GfxBoolKey::VolumetricClouds) => "Volumetric clouds",
        ToggleKey::Gfx(GfxBoolKey::CloudShadows) => "Cloud shadows",
        ToggleKey::Gfx(GfxBoolKey::AerialPerspective) => "Aerial perspective",
        ToggleKey::Gfx(GfxBoolKey::DesertHaze) => "Desert haze",
        ToggleKey::Gfx(GfxBoolKey::HeatHaze) => "Heat haze",
        ToggleKey::Gfx(GfxBoolKey::ScreenSpaceShadows) => "Screen-space shadows (Bend)",
        ToggleKey::Gfx(GfxBoolKey::TerrainShadows) => "Terrain shadows",
        ToggleKey::Gfx(GfxBoolKey::FineShadows) => "Longer shadows (Fine)",
        ToggleKey::Gfx(GfxBoolKey::SubsurfaceScattering) => "Subsurface scattering",
        ToggleKey::Gfx(GfxBoolKey::AmbientOcclusion) => "Ambient occlusion",
        ToggleKey::Gfx(GfxBoolKey::Ssgi) => "SSGI bounce light",
        ToggleKey::Gfx(GfxBoolKey::MeshTerrainBlend) => "Mesh-terrain blend",
        ToggleKey::Gfx(GfxBoolKey::DistantLights) => "Distant lights",
        ToggleKey::Gfx(GfxBoolKey::VolumetricLight) => "Volumetric light",
        ToggleKey::Gfx(GfxBoolKey::LightShafts) => "Sun shafts",
        ToggleKey::Gfx(GfxBoolKey::Bloom) => "Bloom",
        ToggleKey::Gfx(GfxBoolKey::Glow) => "Light glow (HDR)",
        ToggleKey::Gfx(GfxBoolKey::EyeAdaptation) => "Eye adaptation",
        ToggleKey::Gfx(GfxBoolKey::NeonGlow) => "Neon glow",
        ToggleKey::Gfx(GfxBoolKey::Sharpen) => "Sharpening (CAS)",
        ToggleKey::Gfx(GfxBoolKey::WaterMirror) => "Water mirror reflections",
        ToggleKey::Gfx(GfxBoolKey::WaterReflections) => "SSR water reflections",
        ToggleKey::Gfx(GfxBoolKey::WaterEffects) => "Water effects / caustics",
        ToggleKey::Gfx(GfxBoolKey::TerrainHeightBlend) => "Terrain height blend",
        ToggleKey::Gfx(GfxBoolKey::TerrainAntiTiling) => "Terrain anti-tiling",
        ToggleKey::Gfx(GfxBoolKey::TerrainParallax) => "Terrain parallax",
        ToggleKey::TonemapEnable => "Override color grading",
        ToggleKey::BendDebug => "Bend mask debug view",
    }
}

fn page_rows(page: PageId) -> Vec<RowSpec> {
    match page {
        PageId::Sky => vec![
            RowSpec::SubHeader("Sky & Atmosphere"),
            RowSpec::Slider { label: slider_label(SliderKey::SkyBrightness), key: SliderKey::SkyBrightness, revertable: true },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::NightSkyDetail)), key: ToggleKey::Gfx(GfxBoolKey::NightSkyDetail), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::PhysicalPbr)), key: ToggleKey::Gfx(GfxBoolKey::PhysicalPbr), restart: true },
            RowSpec::Note("VS Physical Sky (SkyTrans / SkyMS / SkyView) slot ready to mount here."),
        ],
        PageId::Clouds => vec![
            RowSpec::SubHeader("Clouds"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::VolumetricClouds)), key: ToggleKey::Gfx(GfxBoolKey::VolumetricClouds), restart: false },
            RowSpec::Choice { label: "Cloud quality level", key: ChoiceKey::CloudLevel },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::CloudShadows)), key: ToggleKey::Gfx(GfxBoolKey::CloudShadows), restart: false },
            RowSpec::Note("VS Volumetric Clouds & 3D Shadow Map slot ready to mount here."),
        ],
        PageId::Fog => vec![
            RowSpec::SubHeader("Outdoor Fog & Haze"),
            RowSpec::Slider { label: slider_label(SliderKey::FogDensity), key: SliderKey::FogDensity, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::FogPower), key: SliderKey::FogPower, revertable: true },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::AerialPerspective)), key: ToggleKey::Gfx(GfxBoolKey::AerialPerspective), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::DesertHaze)), key: ToggleKey::Gfx(GfxBoolKey::DesertHaze), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::HeatHaze)), key: ToggleKey::Gfx(GfxBoolKey::HeatHaze), restart: false },
        ],
        PageId::Shadows => vec![
            RowSpec::SubHeader("Bend Studio Contact Shadows"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::ScreenSpaceShadows)), key: ToggleKey::Gfx(GfxBoolKey::ScreenSpaceShadows), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::BendDebug), key: ToggleKey::BendDebug, restart: false },
            RowSpec::Slider { label: slider_label(SliderKey::BendSamples), key: SliderKey::BendSamples, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::BendThickness), key: SliderKey::BendThickness, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::BendBilinear), key: SliderKey::BendBilinear, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::BendContrast), key: SliderKey::BendContrast, revertable: true },
            RowSpec::SubHeader("Cascades & Skin"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::TerrainShadows)), key: ToggleKey::Gfx(GfxBoolKey::TerrainShadows), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::FineShadows)), key: ToggleKey::Gfx(GfxBoolKey::FineShadows), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::SubsurfaceScattering)), key: ToggleKey::Gfx(GfxBoolKey::SubsurfaceScattering), restart: true },
        ],
        PageId::Indirect => vec![
            RowSpec::SubHeader("Ambient Occlusion & Bounce"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::AmbientOcclusion)), key: ToggleKey::Gfx(GfxBoolKey::AmbientOcclusion), restart: false },
            RowSpec::Choice { label: "AO quality", key: ChoiceKey::AoLevel },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::Ssgi)), key: ToggleKey::Gfx(GfxBoolKey::Ssgi), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::MeshTerrainBlend)), key: ToggleKey::Gfx(GfxBoolKey::MeshTerrainBlend), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::DistantLights)), key: ToggleKey::Gfx(GfxBoolKey::DistantLights), restart: false },
        ],
        PageId::VolumetricLight => vec![
            RowSpec::SubHeader("Volumetric Scattering"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::VolumetricLight)), key: ToggleKey::Gfx(GfxBoolKey::VolumetricLight), restart: false },
            RowSpec::Slider { label: slider_label(SliderKey::AirStrength), key: SliderKey::AirStrength, revertable: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::LightShafts)), key: ToggleKey::Gfx(GfxBoolKey::LightShafts), restart: false },
        ],
        PageId::Tonemapping => vec![
            RowSpec::SubHeader("Color Grading"),
            RowSpec::Choice { label: "Tonemapping preset", key: ChoiceKey::TonemapPreset },
            RowSpec::Toggle { label: toggle_label(ToggleKey::TonemapEnable), key: ToggleKey::TonemapEnable, restart: false },
            RowSpec::Slider { label: slider_label(SliderKey::TonemapExposure), key: SliderKey::TonemapExposure, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::TonemapContrast), key: SliderKey::TonemapContrast, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::TonemapHighlights), key: SliderKey::TonemapHighlights, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::TonemapSaturation), key: SliderKey::TonemapSaturation, revertable: true },
            RowSpec::Slider { label: slider_label(SliderKey::TonemapGamma), key: SliderKey::TonemapGamma, revertable: true },
            RowSpec::Note("Adjusting any slider turns Override color grading ON automatically."),
        ],
        PageId::GlowBloom => vec![
            RowSpec::SubHeader("Bloom & Sharpening"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::Bloom)), key: ToggleKey::Gfx(GfxBoolKey::Bloom), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::Glow)), key: ToggleKey::Gfx(GfxBoolKey::Glow), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::EyeAdaptation)), key: ToggleKey::Gfx(GfxBoolKey::EyeAdaptation), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::NeonGlow)), key: ToggleKey::Gfx(GfxBoolKey::NeonGlow), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::Sharpen)), key: ToggleKey::Gfx(GfxBoolKey::Sharpen), restart: false },
        ],
        PageId::WaterMisc => vec![
            RowSpec::SubHeader("Water & Terrain Surfaces"),
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::WaterMirror)), key: ToggleKey::Gfx(GfxBoolKey::WaterMirror), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::WaterReflections)), key: ToggleKey::Gfx(GfxBoolKey::WaterReflections), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::WaterEffects)), key: ToggleKey::Gfx(GfxBoolKey::WaterEffects), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::TerrainHeightBlend)), key: ToggleKey::Gfx(GfxBoolKey::TerrainHeightBlend), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::TerrainAntiTiling)), key: ToggleKey::Gfx(GfxBoolKey::TerrainAntiTiling), restart: false },
            RowSpec::Toggle { label: toggle_label(ToggleKey::Gfx(GfxBoolKey::TerrainParallax)), key: ToggleKey::Gfx(GfxBoolKey::TerrainParallax), restart: false },
        ],
        PageId::Status => Vec::new(),
    }
}

fn spawn_row(
    p: &mut ChildSpawnerCommands,
    row: &RowSpec,
    state: &ShaderOverlayState,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<&Handle<Font>>,
    graphics: Option<&Graphics>,
    air: Option<&AirStrengthSetting>,
    presets: Option<&TonePresets>,
) {
    let label_col_w = Val::Px((185.0 * metrics.scale).min(230.0));
    let row_h = Val::Px(24.0 * metrics.scale);

    match row {
        RowSpec::SubHeader(heading) => {
            p.spawn(Node {
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                margin: UiRect::top(Val::Px(6.0)),
                ..default()
            })
            .with_children(|sh| {
                sh.spawn(txt(format!("v {heading}"), metrics.font_px, pal.text, font));
                sh.spawn((
                    Node {
                        flex_grow: 1.0,
                        height: Val::Px(1.0),
                        ..default()
                    },
                    BackgroundColor(pal.separator),
                ));
            });
        }
        RowSpec::Note(msg) => {
            p.spawn(Node {
                width: Val::Percent(100.0),
                padding: UiRect::vertical(Val::Px(4.0)),
                ..default()
            })
            .with_children(|n| {
                n.spawn(txt(*msg, metrics.font_px * 0.92, pal.text_disabled, font));
            });
        }
        RowSpec::Toggle { label, key, restart } => {
            let on = match key {
                ToggleKey::Gfx(gk) => graphics.is_some_and(|g| gk.get(g)),
                ToggleKey::TonemapEnable => state.config.tonemapping.enabled,
                ToggleKey::BendDebug => state.config.bend_sss.debug_view,
            };
            p.spawn(Node {
                width: Val::Percent(100.0),
                min_height: row_h,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|r| {
                r.spawn(Node {
                    width: label_col_w,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|left| {
                    left.spawn((OverlayText::RowLabelToggle(*key), txt(*label, metrics.font_px, pal.text, font)));
                    if *restart {
                        left.spawn(txt("[Restart]", metrics.font_px * 0.85, pal.restart_orange, font));
                    }
                });
                r.spawn(Node {
                    flex_grow: 1.0,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|ctrl| {
                    spawn_pill_toggle(ctrl, *key, on, pal, metrics);
                });
                r.spawn(Node { width: Val::Px(22.0), ..default() });
            });
        }
        RowSpec::Choice { label, key } => {
            let val = match key {
                ChoiceKey::CloudLevel => graphics.map_or("Normal", |g| g.volumetric_clouds_level.name()).to_string(),
                ChoiceKey::AoLevel => graphics.map_or("Quality", |g| g.ambient_occlusion_level.name()).to_string(),
                ChoiceKey::TonemapPreset => presets.map_or("Default".into(), |tp| tp.active_preset().name),
            };
            p.spawn(Node {
                width: Val::Percent(100.0),
                min_height: row_h,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|r| {
                r.spawn(Node { width: label_col_w, ..default() })
                    .with_children(|l| { l.spawn(txt(*label, metrics.font_px, pal.text, font)); });
                r.spawn(Node {
                    flex_grow: 1.0,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|ctrl| {
                    spawn_btn(ctrl, "<", ChoiceStep { key: *key, dir: -1 }, Some(22.0), 21.0 * metrics.scale, pal, metrics, font);
                    ctrl.spawn((
                        Node {
                            flex_grow: 1.0,
                            height: Val::Px(21.0 * metrics.scale),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                            ..default()
                        },
                        BackgroundColor(pal.field),
                        children![(OverlayText::ChoiceValue(*key), txt(val, metrics.font_px, pal.text, font))],
                    ));
                    spawn_btn(ctrl, ">", ChoiceStep { key: *key, dir: 1 }, Some(22.0), 21.0 * metrics.scale, pal, metrics, font);
                });
                r.spawn(Node { width: Val::Px(22.0), ..default() });
            });
        }
        RowSpec::Slider { label, key, revertable } => {
            let (lo, hi, _, _) = key.bounds();
            let v = key.read(&state.config, air);
            let frac = ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
            let dirty_snap = *revertable && key.is_dirty(&state.config, &state.session_snapshot);
            p.spawn(Node {
                width: Val::Percent(100.0),
                min_height: row_h,
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|r| {
                r.spawn(Node { width: label_col_w, ..default() })
                    .with_children(|l| {
                        l.spawn((OverlayText::RowLabelSlider(*key), txt(*label, metrics.font_px, pal.text, font)));
                    });

                r.spawn(Node {
                    flex_grow: 1.0,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|ctrl| {
                    ctrl.spawn((
                        UiButton,
                        RelativeCursorPosition::default(),
                        SliderTrack(*key),
                        Node {
                            flex_grow: 1.0,
                            height: Val::Px(21.0 * metrics.scale),
                            border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                            ..default()
                        },
                        BackgroundColor(pal.field),
                    ))
                    .with_children(|track| {
                        // VS ImGui grab handle inside the track (semi-translucent so centered text stays sharp)
                        track.spawn((
                            OverlayNode::SliderThumb(*key),
                            Pickable::IGNORE,
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Percent(frac * 93.0),
                                top: Val::Px(2.0),
                                bottom: Val::Px(2.0),
                                width: Val::Px(10.0),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                                ..default()
                            },
                            BackgroundColor(pal.slider_grab),
                            BorderColor::all(pal.accent),
                        ));
                        // Centered value inside the track (ImGui SliderFloat style)
                        track.spawn((
                            Pickable::IGNORE,
                            Node {
                                position_type: PositionType::Absolute,
                                left: Val::Px(0.0),
                                right: Val::Px(0.0),
                                top: Val::Px(0.0),
                                bottom: Val::Px(0.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            children![(OverlayText::SliderValue(*key), txt(key.format(v), metrics.font_px, pal.text, font))],
                        ));
                    });
                    spawn_btn(ctrl, "-", SliderStep { key: *key, dir: -1 }, Some(21.0), 21.0 * metrics.scale, pal, metrics, font);
                    spawn_btn(ctrl, "+", SliderStep { key: *key, dir: 1 }, Some(21.0), 21.0 * metrics.scale, pal, metrics, font);
                });

                // Aligned trailing reset slot (`~`)
                if *revertable {
                    r.spawn((
                        UiButton,
                        SliderRevert(*key),
                        OverlayVis::SliderReset(*key),
                        Node {
                            width: Val::Px(22.0),
                            height: Val::Px(21.0 * metrics.scale),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border_radius: BorderRadius::all(Val::Px(pal.frame_rounding)),
                            ..default()
                        },
                        BackgroundColor(pal.button),
                        if dirty_snap { Visibility::Inherited } else { Visibility::Hidden },
                        children![txt("~", metrics.font_px, pal.text, font)],
                    ));
                } else {
                    r.spawn(Node { width: Val::Px(22.0), ..default() });
                }
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_content(
    commands: &mut Commands,
    host: Entity,
    state: &ShaderOverlayState,
    pal: &Palette,
    metrics: &Metrics,
    font: Option<&Handle<Font>>,
    graphics: Option<&Graphics>,
    air: Option<&AirStrengthSetting>,
    presets: Option<&TonePresets>,
    sky: Option<&SkyState>,
) {
    let q = state.search.trim().to_ascii_lowercase();
    commands.entity(host).with_children(|ct| {
        if !q.is_empty() {
            ct.spawn(txt(format!("Search: \"{}\"", state.search.trim()), metrics.font_px * 1.3, pal.heading, font));
            let mut hits = 0usize;
            for folder in FolderId::ALL {
                for &pid in folder.pages() {
                    let rows: Vec<RowSpec> = page_rows(pid)
                        .into_iter()
                        .filter(|r| match r {
                            RowSpec::Toggle { label, .. }
                            | RowSpec::Slider { label, .. }
                            | RowSpec::Choice { label, .. } => label.to_ascii_lowercase().contains(&q),
                            RowSpec::SubHeader(_) | RowSpec::Note(_) => false,
                        })
                        .collect();
                    if rows.is_empty() {
                        continue;
                    }
                    ct.spawn(txt(format!("{} > {}", folder.label(), pid.label()), metrics.font_px * 0.92, pal.text_disabled, font));
                    for r in &rows {
                        spawn_row(ct, r, state, pal, metrics, font, graphics, air, presets);
                        hits += 1;
                    }
                }
            }
            if hits == 0 {
                ct.spawn(txt("No matching shader settings found.", metrics.font_px, pal.text_disabled, font));
            }
            return;
        }

        let title = if state.page_dirty(state.active_page) {
            format!("{} *", state.active_page.label())
        } else {
            state.active_page.label().to_string()
        };
        ct.spawn(txt(title, metrics.font_px * 1.3, pal.heading, font));
        ct.spawn(Node {
            margin: UiRect::bottom(Val::Px(4.0)),
            ..default()
        })
        .with_children(|h| {
            h.spawn(txt(state.active_page.help(), metrics.font_px * 0.92, pal.text_disabled, font));
        });

        if state.active_page == PageId::Status {
            let pbr = if nvf_assets::authored::physical_pbr() { "ON" } else { "OFF" };
            let sss = if nvf_assets::authored::sss_enabled() { "ON" } else { "OFF" };
            let bend_hook = match hook_state() {
                HookState::Installed => "Installed",
                HookState::Pending => "Pending",
                HookState::Failed => "Failed",
            };
            let weather = sky.map_or("Unknown".to_string(), |s| {
                format!(
                    "{} ({:02}:{:02})",
                    s.weather.edid.as_deref().unwrap_or("Weather"),
                    s.hour.floor() as u32 % 24,
                    ((s.hour.fract() * 60.0) as u32) % 60
                )
            });
            let tp_name = presets.map_or("Default".into(), |p| p.active_preset().name);
            let cfg_loc = config::config_path()
                .map_or_else(|| "Unavailable".into(), |p| p.display().to_string());
            for (k, v) in [
                ("Active Skin", state.active_skin().name.to_string()),
                ("Physical PBR", pbr.to_string()),
                ("Subsurface Scattering", sss.to_string()),
                ("Bend SSS Shader Hook", bend_hook.to_string()),
                ("Active Weather & Time", weather),
                ("Tonemapping Preset", tp_name),
                ("Shader Config File", cfg_loc),
            ] {
                ct.spawn(Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(22.0 * metrics.scale),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|r| {
                    r.spawn(txt(k, metrics.font_px, pal.text_disabled, font));
                    r.spawn(txt(v, metrics.font_px, pal.text, font));
                });
            }
            return;
        }

        for r in page_rows(state.active_page) {
            spawn_row(ct, &r, state, pal, metrics, font, graphics, air, presets);
        }
    });
}

fn cycle_cloud_level(cur: CloudLevel, dir: i8) -> CloudLevel {
    const ALL: [CloudLevel; 3] = [CloudLevel::Performance, CloudLevel::Normal, CloudLevel::High];
    let idx = ALL.iter().position(|&x| x == cur).unwrap_or(1);
    let next = (idx as isize + (dir as isize)).rem_euclid(ALL.len() as isize) as usize;
    ALL[next]
}

fn cycle_ao_level(cur: AoLevel, dir: i8) -> AoLevel {
    const ALL: [AoLevel; 2] = [AoLevel::Performance, AoLevel::Quality];
    let idx = ALL.iter().position(|&x| x == cur).unwrap_or(1);
    let next = (idx as isize + (dir as isize)).rem_euclid(ALL.len() as isize) as usize;
    ALL[next]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_ui_system_updates_without_ecs_conflicts() {
        let mut app = App::new();
        app.init_resource::<ShaderOverlayState>()
            .init_resource::<Messages<MouseWheel>>()
            .add_systems(Update, update_overlay_ui);
        app.update();
        app.world_mut().resource_mut::<ShaderOverlayState>().set_open(true);
        app.update();
        app.update();
        app.update();
        assert_eq!(app.world_mut().query::<&OverlayRoot>().iter(app.world()).count(), 1);
        let sb_children = app
            .world_mut()
            .query_filtered::<&Children, With<SidebarHost>>()
            .single(app.world())
            .expect("sidebar host populated");
        assert!(!sb_children.is_empty());
        let ct_children = app
            .world_mut()
            .query_filtered::<&Children, With<ContentHost>>()
            .single(app.world())
            .expect("content host populated");
        assert!(!ct_children.is_empty());

        // Switching skin at runtime respawns the shell and repopulates both hosts cleanly.
        app.world_mut().resource_mut::<ShaderOverlayState>().config.style.skin = "Pip-Boy".into();
        app.update();
        app.update();
        assert_eq!(app.world_mut().query::<&OverlayRoot>().iter(app.world()).count(), 1);
        let sb_children = app
            .world_mut()
            .query_filtered::<&Children, With<SidebarHost>>()
            .single(app.world())
            .expect("sidebar host populated after skin switch");
        assert!(!sb_children.is_empty());
        let ct_children = app
            .world_mut()
            .query_filtered::<&Children, With<ContentHost>>()
            .single(app.world())
            .expect("content host populated after skin switch");
        assert!(!ct_children.is_empty());

        // Scaling text while a dropdown is open also repopulates sidebar, content, and dropdown cleanly.
        {
            let mut st = app.world_mut().resource_mut::<ShaderOverlayState>();
            st.config.style.text_scale = 1.2;
            st.open_dropdown = Some(MenuDrop::View);
        }
        app.update();
        app.update();
        assert_eq!(app.world_mut().query::<&OverlayRoot>().iter(app.world()).count(), 1);
        let dd_children = app
            .world_mut()
            .query_filtered::<&Children, With<DropdownHost>>()
            .single(app.world())
            .expect("dropdown host populated after scale change");
        assert!(!dd_children.is_empty());
        let ct_children = app
            .world_mut()
            .query_filtered::<&Children, With<ContentHost>>()
            .single(app.world())
            .expect("content host populated after scale change");
        assert!(!ct_children.is_empty());
    }
}
