//! Native `bevy_ui` renderer and interaction loop for [`ShaderOverlayPlugin`].
//! Styled after Vegas Shaders (`MenuSkin.cpp`): dark translucent slate with Mojave amber accents.

use super::config::{
    self, BEND_BILINEAR_RANGE, BEND_CONTRAST_RANGE, BEND_SAMPLES_RANGE, BEND_THICKNESS_RANGE,
    FOG_DENSITY_RANGE, FOG_POWER_RANGE, GAMMA_RANGE, SATURATION_RANGE, SKY_BRIGHTNESS_RANGE,
    ShaderConfig,
};
use super::{FolderId, GfxBoolKey, PageId, ShaderOverlayState};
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
use nvf_play::ui_pointer::{Button as UiButton, PointerState};

const Z_OVERLAY: i32 = 180;

const C_PANEL_BG: Color = Color::srgba(0.055, 0.062, 0.078, 0.92);
const C_HEADER_BG: Color = Color::srgba(0.035, 0.040, 0.052, 0.98);
const C_SIDEBAR_BG: Color = Color::srgba(0.042, 0.048, 0.062, 0.95);
const C_ROW_BG: Color = Color::srgba(0.090, 0.102, 0.125, 0.85);
const C_ROW_HOVER: Color = Color::srgba(0.130, 0.145, 0.175, 0.92);
const C_BORDER: Color = Color::srgba(0.28, 0.32, 0.38, 0.90);
const C_BORDER_FOCUS: Color = Color::srgb(0.95, 0.68, 0.22);
const C_AMBER: Color = Color::srgb(0.95, 0.68, 0.22);
const C_AMBER_DIM: Color = Color::srgba(0.95, 0.68, 0.22, 0.22);
const C_BTN_BG: Color = Color::srgba(0.14, 0.16, 0.20, 0.95);
const C_BTN_ACTIVE: Color = Color::srgb(0.84, 0.56, 0.15);
const C_TRACK_BG: Color = Color::srgba(0.03, 0.035, 0.045, 0.95);
const C_TEXT: Color = Color::srgb(0.90, 0.92, 0.95);
const C_TEXT_DIM: Color = Color::srgb(0.62, 0.67, 0.74);
const C_BADGE: Color = Color::srgb(0.85, 0.45, 0.28);

#[derive(Component)]
pub(super) struct OverlayRoot;
#[derive(Component)]
pub(super) struct SidebarHost;
#[derive(Component)]
pub(super) struct ContentHost;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayText {
    HeaderTitle,
    HeaderFps,
    SearchBox,
    StatusLeft,
    SliderValue(SliderKey),
    ToggleValue(ToggleKey),
    ChoiceValue(ChoiceKey),
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlayPaint {
    SaveBtn,
    SearchBox,
    ToggleBtn(ToggleKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TopAction {
    Save,
    Reload,
    ResetPage,
    Close,
    FocusSearch,
    ClearSearch,
}

#[derive(Component, Clone, Copy)]
pub(super) struct TopButton(TopAction);

#[derive(Component, Clone, Copy)]
pub(super) struct FolderToggle(FolderId);

#[derive(Component, Clone, Copy)]
pub(super) struct PageSelect(PageId);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
            Self::TonemapExposure => (EXPOSURE_RANGE.0, EXPOSURE_RANGE.1, 0.1, false),
            Self::TonemapContrast => (CONTRAST_RANGE.0, CONTRAST_RANGE.1, 0.02, false),
            Self::TonemapHighlights => (HIGHLIGHTS_RANGE.0, HIGHLIGHTS_RANGE.1, 0.02, false),
            Self::TonemapSaturation => (SATURATION_RANGE.0, SATURATION_RANGE.1, 0.05, false),
            Self::TonemapGamma => (GAMMA_RANGE.0, GAMMA_RANGE.1, 0.02, false),
        }
    }

    fn read(self, cfg: &ShaderConfig, air: Option<&AirStrengthSetting>) -> f32 {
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

    fn write(self, cfg: &mut ShaderConfig, air: Option<&mut AirStrengthSetting>, val: f32) {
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

    fn revert_from(self, cfg: &mut ShaderConfig, snap: &ShaderConfig) {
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
pub(super) struct SliderFill(SliderKey);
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
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn update_overlay_ui(
    mut commands: Commands,
    mut state: ResMut<ShaderOverlayState>,
    mut cache: Local<UiStructure>,
    mut graphics: Option<ResMut<Graphics>>,
    mut air: Option<ResMut<AirStrengthSetting>>,
    mut presets: Option<ResMut<TonePresets>>,
    sky: Option<Res<SkyState>>,
    mut wheel: MessageReader<MouseWheel>,
    mut roots: Query<(Entity, &mut Visibility), With<OverlayRoot>>,
    mut hosts: (
        Query<Entity, With<SidebarHost>>,
        Query<&Children>,
        Query<(Entity, &mut ScrollPosition), With<ContentHost>>,
    ),
    interactions: (
        Query<(&PointerState, &TopButton), Changed<PointerState>>,
        Query<(&PointerState, &FolderToggle), Changed<PointerState>>,
        Query<(&PointerState, &PageSelect), Changed<PointerState>>,
        Query<(&PointerState, &ToggleButton), Changed<PointerState>>,
        Query<(&PointerState, &ChoiceStep), Changed<PointerState>>,
        Query<(&PointerState, &SliderStep), Changed<PointerState>>,
        Query<(&PointerState, &SliderRevert), Changed<PointerState>>,
        Query<(&PointerState, &RelativeCursorPosition, &SliderTrack)>,
    ),
    mut texts: Query<(&OverlayText, &mut Text)>,
    mut paints: Query<(&OverlayPaint, &mut BackgroundColor, &mut BorderColor)>,
    mut fills: Query<(&SliderFill, &mut Node)>,
) {
    if !state.open {
        wheel.clear();
        for (_, mut vis) in &mut roots {
            if *vis != Visibility::Hidden {
                *vis = Visibility::Hidden;
            }
        }
        cache.last_open = false;
        return;
    }

    if !cache.spawned {
        spawn_overlay_shell(&mut commands);
        cache.spawned = true;
        cache.last_page = None;
        cache.last_search.clear();
        cache.last_collapsed = [!state.collapsed_folders[0], false, false, false];
    }

    for (_, mut vis) in &mut roots {
        if *vis != Visibility::Inherited {
            *vis = Visibility::Inherited;
        }
    }

    // 1. Handle top bar / search / folder / page buttons.
    for (p, TopButton(act)) in &interactions.0 {
        if *p != PointerState::Pressed {
            continue;
        }
        match act {
            TopAction::Save => match config::save_to_disk(&state.config) {
                Ok(_) => {
                    state.saved_config = state.config;
                    state.status_line = "Saved ShaderSettings.toml".into();
                }
                Err(e) => state.status_line = format!("Save failed: {e}"),
            },
            TopAction::Reload => {
                let (cfg, found, err) = config::load_from_disk();
                if let Some(e) = err {
                    state.status_line = e;
                } else {
                    state.config = cfg;
                    state.saved_config = cfg;
                    state.status_line = if found {
                        "Reloaded ShaderSettings.toml".into()
                    } else {
                        "No ShaderSettings.toml yet; loaded defaults".into()
                    };
                }
            }
            TopAction::ResetPage => state.reset_page(air.as_deref_mut()),
            TopAction::Close => {
                state.set_open(false);
                return;
            }
            TopAction::FocusSearch => state.search_focused = true,
            TopAction::ClearSearch => {
                state.search.clear();
                state.search_focused = false;
            }
        }
    }

    for (p, FolderToggle(fid)) in &interactions.1 {
        if *p == PointerState::Pressed {
            let idx = fid.index();
            state.collapsed_folders[idx] = !state.collapsed_folders[idx];
        }
    }

    for (p, PageSelect(pid)) in &interactions.2 {
        if *p == PointerState::Pressed {
            state.active_page = *pid;
            state.search.clear();
            state.search_focused = false;
        }
    }

    // 2. Toggle switches.
    for (p, ToggleButton(tkey)) in &interactions.3 {
        if *p != PointerState::Pressed {
            continue;
        }
        match tkey {
            ToggleKey::Gfx(gk) => {
                if let Some(g) = graphics.as_deref_mut() {
                    let on = gk.toggle(g);
                    if matches!(gk, GfxBoolKey::PhysicalPbr | GfxBoolKey::SubsurfaceScattering) {
                        state.status_line = format!(
                            "{:?}: {} (takes effect on next restart)",
                            gk,
                            if on { "ON" } else { "OFF" }
                        );
                    }
                }
            }
            ToggleKey::TonemapEnable => state.config.tonemapping.enabled = !state.config.tonemapping.enabled,
            ToggleKey::BendDebug => state.config.bend_sss.debug_view = !state.config.bend_sss.debug_view,
        }
    }

    // 3. Choice cyclers.
    for (p, ChoiceStep { key, dir }) in &interactions.4 {
        if *p != PointerState::Pressed {
            continue;
        }
        let delta = *dir as isize;
        match key {
            ChoiceKey::CloudLevel => {
                if let Some(g) = graphics.as_deref_mut() {
                    let order = [CloudLevel::Performance, CloudLevel::Normal, CloudLevel::High];
                    let pos = order.iter().position(|c| *c == g.volumetric_clouds_level).unwrap_or(1) as isize;
                    let next = (pos + delta).rem_euclid(order.len() as isize) as usize;
                    g.volumetric_clouds_level = order[next];
                }
            }
            ChoiceKey::AoLevel => {
                if let Some(g) = graphics.as_deref_mut() {
                    g.ambient_occlusion_level = match g.ambient_occlusion_level {
                        AoLevel::Performance => AoLevel::Quality,
                        AoLevel::Quality => AoLevel::Performance,
                    };
                }
            }
            ChoiceKey::TonemapPreset => {
                if let Some(tp) = presets.as_deref_mut() {
                    let names = tp.names();
                    if !names.is_empty() {
                        let cur = tp.active_preset().name;
                        let pos = names.iter().position(|n| *n == cur).unwrap_or(0) as isize;
                        let next = (pos + delta).rem_euclid(names.len() as isize) as usize;
                        tp.pick(&names[next]);
                    }
                }
            }
        }
    }

    // 4. Slider drags, fine steps, and ~ session revert.
    for (p, rel, SliderTrack(skey)) in &interactions.7 {
        if *p == PointerState::Pressed {
            if let Some(pos) = rel.normalized {
                let t = (pos.x + 0.5).clamp(0.0, 1.0);
                let (lo, hi, _, _) = skey.bounds();
                let v = lo + (hi - lo) * t;
                skey.write(&mut state.config, air.as_deref_mut(), v);
            }
        }
    }
    for (p, SliderStep { key, dir }) in &interactions.5 {
        if *p == PointerState::Pressed {
            let cur = key.read(&state.config, air.as_deref());
            let (_, _, step, _) = key.bounds();
            key.write(&mut state.config, air.as_deref_mut(), cur + (*dir as f32) * step);
        }
    }
    for (p, SliderRevert(skey)) in &interactions.6 {
        if *p == PointerState::Pressed {
            let snap = state.session_snapshot;
            skey.revert_from(&mut state.config, &snap);
        }
    }

    // 5. Scroll wheel on content pane.
    let mut scroll_delta = 0.0f32;
    for ev in wheel.read() {
        scroll_delta -= match ev.unit {
            MouseScrollUnit::Line => ev.y * 28.0,
            MouseScrollUnit::Pixel => ev.y,
        };
    }
    if scroll_delta.abs() > 0.01 {
        if let Ok((_, mut sp)) = hosts.2.single_mut() {
            sp.y = (sp.y + scroll_delta).max(0.0);
        }
    }

    // 6. Structural rebuild ONLY when page, search, folder collapse, or open changes (so slider drags stay intact!).
    let structure_dirty = !cache.last_open
        || cache.last_page != Some(state.active_page)
        || cache.last_search != state.search
        || cache.last_collapsed != state.collapsed_folders;

    if structure_dirty {
        if let (Ok(sb), Ok((ct, _))) = (hosts.0.single(), hosts.2.single()) {
            clear_children(&mut commands, sb, &hosts.1);
            build_sidebar(&mut commands, sb, &state);
            clear_children(&mut commands, ct, &hosts.1);
            build_content(
                &mut commands,
                ct,
                &state,
                graphics.as_deref(),
                air.as_deref(),
                presets.as_deref(),
                sky.as_deref(),
            );
            cache.last_open = true;
            cache.last_page = Some(state.active_page);
            cache.last_search = state.search.clone();
            cache.last_collapsed = state.collapsed_folders;
        }
    }

    // 7. In-place visual sync every frame (header, fills, values, button states).
    let title = if state.dirty() {
        "VEGAS SHADERS // NVFOREVER [O] *"
    } else {
        "VEGAS SHADERS // NVFOREVER [O]"
    };
    let fps_str = if state.fps > 0.0 {
        format!("{:.0} FPS | {:.1} ms", state.fps, state.frame_ms)
    } else {
        "-- FPS | -- ms".into()
    };
    let search_label = if state.search.is_empty() {
        if state.search_focused {
            "Type to filter settings...".to_string()
        } else {
            "Search all settings (click to type)...".to_string()
        }
    } else {
        format!("Filter: {}", state.search)
    };
    let is_on = |tk: ToggleKey| match tk {
        ToggleKey::Gfx(gk) => graphics.as_deref().is_some_and(|g| gk.get(g)),
        ToggleKey::TonemapEnable => state.config.tonemapping.enabled,
        ToggleKey::BendDebug => state.config.bend_sss.debug_view,
    };

    for (kind, mut t) in &mut texts {
        let desired = match *kind {
            OverlayText::HeaderTitle => title.to_string(),
            OverlayText::HeaderFps => fps_str.clone(),
            OverlayText::SearchBox => search_label.clone(),
            OverlayText::StatusLeft => state.status_line.clone(),
            OverlayText::SliderValue(skey) => skey.format(skey.read(&state.config, air.as_deref())),
            OverlayText::ToggleValue(tk) => if is_on(tk) { "ON" } else { "OFF" }.to_string(),
            OverlayText::ChoiceValue(ck) => match ck {
                ChoiceKey::CloudLevel => graphics.as_deref().map_or("Normal", |g| g.volumetric_clouds_level.name()).to_string(),
                ChoiceKey::AoLevel => graphics.as_deref().map_or("Quality", |g| g.ambient_occlusion_level.name()).to_string(),
                ChoiceKey::TonemapPreset => presets.as_deref().map_or("Default".into(), |p| p.active_preset().name),
            },
        };
        if t.0 != desired {
            t.0 = desired;
        }
    }

    for (kind, mut bg, mut bc) in &mut paints {
        match *kind {
            OverlayPaint::SaveBtn => {
                bg.0 = if state.dirty() { C_BTN_ACTIVE } else { C_BTN_BG };
            }
            OverlayPaint::SearchBox => {
                *bc = BorderColor::all(if state.search_focused { C_BORDER_FOCUS } else { C_BORDER });
                bg.0 = if state.search_focused { C_ROW_HOVER } else { C_TRACK_BG };
            }
            OverlayPaint::ToggleBtn(tk) => {
                bg.0 = if is_on(tk) { C_BTN_ACTIVE } else { C_BTN_BG };
            }
        }
    }

    for (SliderFill(skey), mut node) in &mut fills {
        let (lo, hi, _, _) = skey.bounds();
        let v = skey.read(&state.config, air.as_deref());
        let pct = ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0) * 100.0;
        node.width = Val::Percent(pct);
    }
}

fn clear_children(commands: &mut Commands, parent: Entity, children_q: &Query<&Children>) {
    if let Ok(children) = children_q.get(parent) {
        for child in children.iter() {
            commands.entity(child).despawn();
        }
    }
}

fn txt(s: impl Into<String>, px: f32, col: Color) -> (Text, TextFont, TextColor) {
    (Text::new(s), TextFont { font_size: FontSize::Px(px), ..default() }, TextColor(col))
}

fn spawn_small_btn(p: &mut ChildSpawnerCommands, label: &str, marker: impl Component, width: f32, bg: Color) {
    p.spawn((
        UiButton,
        marker,
        Node {
            width: if width > 0.0 { Val::Px(width) } else { Val::Auto },
            height: Val::Px(22.0),
            padding: UiRect::horizontal(Val::Px(8.0)),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border: UiRect::all(Val::Px(1.0)),
            ..default()
        },
        BackgroundColor(bg),
        BorderColor::all(C_BORDER),
    ))
    .with_children(|b| {
        b.spawn(txt(label, 12.0, C_TEXT));
    });
}

fn spawn_overlay_shell(commands: &mut Commands) {
    commands
        .spawn((
            OverlayRoot,
            GlobalZIndex(Z_OVERLAY),
            FocusPolicy::Block,
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(14.0),
                top: Val::Px(14.0),
                width: Val::Px(690.0),
                height: Val::Vh(78.0),
                max_height: Val::Px(820.0),
                flex_direction: FlexDirection::Column,
                border: UiRect::all(Val::Px(1.0)),
                ..default()
            },
            BackgroundColor(C_PANEL_BG),
            BorderColor::all(C_BORDER),
        ))
        .with_children(|root| {
            // Header bar
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(36.0),
                    padding: UiRect::horizontal(Val::Px(10.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    border: UiRect::bottom(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(C_HEADER_BG),
                BorderColor::all(C_BORDER),
            ))
            .with_children(|hdr| {
                hdr.spawn((OverlayText::HeaderTitle, txt("VEGAS SHADERS // NVFOREVER [O]", 13.5, C_AMBER)));
                hdr.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|right| {
                    right.spawn((OverlayText::HeaderFps, txt("-- FPS | -- ms", 12.0, C_TEXT_DIM)));
                    right.spawn((
                        UiButton,
                        TopButton(TopAction::Save),
                        OverlayPaint::SaveBtn,
                        Node {
                            height: Val::Px(22.0),
                            padding: UiRect::horizontal(Val::Px(8.0)),
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            border: UiRect::all(Val::Px(1.0)),
                            ..default()
                        },
                        BackgroundColor(C_BTN_BG),
                        BorderColor::all(C_BORDER),
                        children![txt("Save", 12.0, C_TEXT)],
                    ));
                    spawn_small_btn(right, "Reload", TopButton(TopAction::Reload), 0.0, C_BTN_BG);
                    spawn_small_btn(right, "Reset Page", TopButton(TopAction::ResetPage), 0.0, C_BTN_BG);
                    spawn_small_btn(right, "X", TopButton(TopAction::Close), 24.0, C_BTN_BG);
                });
            });

            // Search bar
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(30.0),
                    padding: UiRect::axes(Val::Px(10.0), Val::Px(4.0)),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    border: UiRect::bottom(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(C_SIDEBAR_BG),
                BorderColor::all(C_BORDER),
            ))
            .with_children(|row| {
                row.spawn((
                    UiButton,
                    TopButton(TopAction::FocusSearch),
                    OverlayPaint::SearchBox,
                    Node {
                        flex_grow: 1.0,
                        height: Val::Px(22.0),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(C_TRACK_BG),
                    BorderColor::all(C_BORDER),
                    children![(OverlayText::SearchBox, txt("Search all settings (click to type)...", 12.0, C_TEXT_DIM))],
                ));
                spawn_small_btn(row, "Clear", TopButton(TopAction::ClearSearch), 48.0, C_BTN_BG);
            });

            // Body: left sidebar + right content
            root.spawn(Node {
                width: Val::Percent(100.0),
                flex_grow: 1.0,
                min_height: Val::Px(0.0),
                flex_direction: FlexDirection::Row,
                ..default()
            })
            .with_children(|body| {
                body.spawn((
                    SidebarHost,
                    Node {
                        width: Val::Px(182.0),
                        height: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::all(Val::Px(6.0)),
                        row_gap: Val::Px(2.0),
                        overflow: Overflow::scroll_y(),
                        border: UiRect::right(Val::Px(1.0)),
                        ..default()
                    },
                    ScrollPosition::default(),
                    BackgroundColor(C_SIDEBAR_BG),
                    BorderColor::all(C_BORDER),
                ));
                body.spawn((
                    ContentHost,
                    Node {
                        flex_grow: 1.0,
                        height: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        padding: UiRect::all(Val::Px(10.0)),
                        row_gap: Val::Px(6.0),
                        overflow: Overflow::scroll_y(),
                        ..default()
                    },
                    ScrollPosition::default(),
                ));
            });

            // Bottom status bar
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(24.0),
                    padding: UiRect::horizontal(Val::Px(10.0)),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    border: UiRect::top(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(C_HEADER_BG),
                BorderColor::all(C_BORDER),
                children![
                    (OverlayText::StatusLeft, txt("Ready", 11.5, C_TEXT_DIM)),
                    txt("Esc: close | Wheel: scroll", 11.5, C_TEXT_DIM),
                ],
            ));
        });
}

fn build_sidebar(commands: &mut Commands, host: Entity, state: &ShaderOverlayState) {
    commands.entity(host).with_children(|sb| {
        for folder in FolderId::ALL {
            let collapsed = state.collapsed_folders[folder.index()];
            let arrow = if collapsed { ">" } else { "v" };
            sb.spawn((
                UiButton,
                FolderToggle(folder),
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(24.0),
                    padding: UiRect::horizontal(Val::Px(6.0)),
                    align_items: AlignItems::Center,
                    margin: UiRect::top(Val::Px(4.0)),
                    ..default()
                },
                BackgroundColor(Color::NONE),
                children![txt(format!("{arrow} {}", folder.label()), 12.5, C_AMBER)],
            ));
            if collapsed {
                continue;
            }
            for &pid in folder.pages() {
                let active = state.search.is_empty() && state.active_page == pid;
                sb.spawn((
                    UiButton,
                    PageSelect(pid),
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Px(24.0),
                        padding: UiRect::left(Val::Px(16.0)),
                        align_items: AlignItems::Center,
                        border: UiRect::left(Val::Px(if active { 2.0 } else { 0.0 })),
                        ..default()
                    },
                    BackgroundColor(if active { C_AMBER_DIM } else { Color::NONE }),
                    BorderColor::all(C_AMBER),
                    children![txt(pid.label(), 12.0, if active { C_TEXT } else { C_TEXT_DIM })],
                ));
            }
        }
    });
}

enum RowSpec {
    Toggle {
        label: &'static str,
        key: ToggleKey,
        restart: bool,
    },
    Slider {
        label: &'static str,
        key: SliderKey,
        revertable: bool,
    },
    Choice {
        label: &'static str,
        key: ChoiceKey,
    },
    Note(&'static str),
}

fn page_rows(page: PageId) -> Vec<RowSpec> {
    match page {
        PageId::Sky => vec![
            RowSpec::Slider { label: "Sky Brightness", key: SliderKey::SkyBrightness, revertable: true },
            RowSpec::Toggle { label: "Night Sky Detail", key: ToggleKey::Gfx(GfxBoolKey::NightSkyDetail), restart: false },
            RowSpec::Toggle { label: "Physical PBR Lighting", key: ToggleKey::Gfx(GfxBoolKey::PhysicalPbr), restart: true },
            RowSpec::Note("VS Physical Sky (SkyTrans / SkyMS / SkyView) slot ready to mount here."),
        ],
        PageId::Clouds => vec![
            RowSpec::Toggle { label: "Volumetric Clouds", key: ToggleKey::Gfx(GfxBoolKey::VolumetricClouds), restart: false },
            RowSpec::Choice { label: "Cloud Quality Level", key: ChoiceKey::CloudLevel },
            RowSpec::Toggle { label: "Cloud Shadows", key: ToggleKey::Gfx(GfxBoolKey::CloudShadows), restart: false },
            RowSpec::Note("VS Volumetric Clouds & 3D Shadow Map slot ready to mount here."),
        ],
        PageId::Fog => vec![
            RowSpec::Slider { label: "Fog Density Scale", key: SliderKey::FogDensity, revertable: true },
            RowSpec::Slider { label: "Fog Power Scale", key: SliderKey::FogPower, revertable: true },
            RowSpec::Toggle { label: "Aerial Perspective", key: ToggleKey::Gfx(GfxBoolKey::AerialPerspective), restart: false },
            RowSpec::Toggle { label: "Desert Haze", key: ToggleKey::Gfx(GfxBoolKey::DesertHaze), restart: false },
            RowSpec::Toggle { label: "Heat Haze", key: ToggleKey::Gfx(GfxBoolKey::HeatHaze), restart: false },
        ],
        PageId::Shadows => vec![
            RowSpec::Toggle { label: "Screen-Space Shadows (Bend)", key: ToggleKey::Gfx(GfxBoolKey::ScreenSpaceShadows), restart: false },
            RowSpec::Toggle { label: "Bend Mask Debug View", key: ToggleKey::BendDebug, restart: false },
            RowSpec::Slider { label: "Bend Sample Multiplier", key: SliderKey::BendSamples, revertable: true },
            RowSpec::Slider { label: "Bend Surface Thickness", key: SliderKey::BendThickness, revertable: true },
            RowSpec::Slider { label: "Bend Bilinear Threshold", key: SliderKey::BendBilinear, revertable: true },
            RowSpec::Slider { label: "Bend Shadow Contrast", key: SliderKey::BendContrast, revertable: true },
            RowSpec::Toggle { label: "Terrain Shadows", key: ToggleKey::Gfx(GfxBoolKey::TerrainShadows), restart: false },
            RowSpec::Toggle { label: "Longer Shadows (Fine)", key: ToggleKey::Gfx(GfxBoolKey::FineShadows), restart: false },
            RowSpec::Toggle { label: "Subsurface Scattering", key: ToggleKey::Gfx(GfxBoolKey::SubsurfaceScattering), restart: true },
        ],
        PageId::Indirect => vec![
            RowSpec::Toggle { label: "Ambient Occlusion", key: ToggleKey::Gfx(GfxBoolKey::AmbientOcclusion), restart: false },
            RowSpec::Choice { label: "AO Quality", key: ChoiceKey::AoLevel },
            RowSpec::Toggle { label: "SSGI Bounce Light", key: ToggleKey::Gfx(GfxBoolKey::Ssgi), restart: false },
            RowSpec::Toggle { label: "Mesh-Terrain Blend", key: ToggleKey::Gfx(GfxBoolKey::MeshTerrainBlend), restart: false },
            RowSpec::Toggle { label: "Distant Lights", key: ToggleKey::Gfx(GfxBoolKey::DistantLights), restart: false },
        ],
        PageId::VolumetricLight => vec![
            RowSpec::Toggle { label: "Volumetric Light", key: ToggleKey::Gfx(GfxBoolKey::VolumetricLight), restart: false },
            RowSpec::Slider { label: "Volumetric Light Strength", key: SliderKey::AirStrength, revertable: false },
            RowSpec::Toggle { label: "Sun Shafts", key: ToggleKey::Gfx(GfxBoolKey::LightShafts), restart: false },
        ],
        PageId::Tonemapping => vec![
            RowSpec::Choice { label: "Tonemapping Preset", key: ChoiceKey::TonemapPreset },
            RowSpec::Toggle { label: "Override Color Grading", key: ToggleKey::TonemapEnable, restart: false },
            RowSpec::Slider { label: "Exposure (EV)", key: SliderKey::TonemapExposure, revertable: true },
            RowSpec::Slider { label: "Contrast", key: SliderKey::TonemapContrast, revertable: true },
            RowSpec::Slider { label: "Highlight Roll-off", key: SliderKey::TonemapHighlights, revertable: true },
            RowSpec::Slider { label: "Post Saturation", key: SliderKey::TonemapSaturation, revertable: true },
            RowSpec::Slider { label: "Gamma", key: SliderKey::TonemapGamma, revertable: true },
            RowSpec::Note("Adjusting any slider turns Override Color Grading ON automatically."),
        ],
        PageId::GlowBloom => vec![
            RowSpec::Toggle { label: "Bloom", key: ToggleKey::Gfx(GfxBoolKey::Bloom), restart: false },
            RowSpec::Toggle { label: "Light Glow (HDR)", key: ToggleKey::Gfx(GfxBoolKey::Glow), restart: false },
            RowSpec::Toggle { label: "Eye Adaptation", key: ToggleKey::Gfx(GfxBoolKey::EyeAdaptation), restart: false },
            RowSpec::Toggle { label: "Neon Glow", key: ToggleKey::Gfx(GfxBoolKey::NeonGlow), restart: false },
            RowSpec::Toggle { label: "Sharpening (CAS)", key: ToggleKey::Gfx(GfxBoolKey::Sharpen), restart: false },
        ],
        PageId::WaterMisc => vec![
            RowSpec::Toggle { label: "Water Mirror Reflections", key: ToggleKey::Gfx(GfxBoolKey::WaterMirror), restart: false },
            RowSpec::Toggle { label: "SSR Water Reflections", key: ToggleKey::Gfx(GfxBoolKey::WaterReflections), restart: false },
            RowSpec::Toggle { label: "Water Effects / Caustics", key: ToggleKey::Gfx(GfxBoolKey::WaterEffects), restart: false },
            RowSpec::Toggle { label: "Terrain Height Blend", key: ToggleKey::Gfx(GfxBoolKey::TerrainHeightBlend), restart: false },
            RowSpec::Toggle { label: "Terrain Anti-Tiling", key: ToggleKey::Gfx(GfxBoolKey::TerrainAntiTiling), restart: false },
            RowSpec::Toggle { label: "Terrain Parallax", key: ToggleKey::Gfx(GfxBoolKey::TerrainParallax), restart: false },
        ],
        PageId::Status => Vec::new(),
    }
}

fn spawn_row(
    p: &mut ChildSpawnerCommands,
    row: &RowSpec,
    state: &ShaderOverlayState,
    graphics: Option<&Graphics>,
    air: Option<&AirStrengthSetting>,
    presets: Option<&TonePresets>,
) {
    match row {
        RowSpec::Note(msg) => {
            p.spawn((
                Node {
                    width: Val::Percent(100.0),
                    padding: UiRect::all(Val::Px(8.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(C_SIDEBAR_BG),
                BorderColor::all(C_BORDER),
                children![txt(*msg, 11.5, C_TEXT_DIM)],
            ));
        }
        RowSpec::Toggle { label, key, restart } => {
            let on = match key {
                ToggleKey::Gfx(gk) => graphics.is_some_and(|g| gk.get(g)),
                ToggleKey::TonemapEnable => state.config.tonemapping.enabled,
                ToggleKey::BendDebug => state.config.bend_sss.debug_view,
            };
            p.spawn((
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(32.0),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(C_ROW_BG),
            ))
            .with_children(|r| {
                r.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|left| {
                    left.spawn(txt(*label, 12.5, C_TEXT));
                    if *restart {
                        left.spawn(txt("[Restart]", 11.0, C_BADGE));
                    }
                });
                r.spawn((
                    UiButton,
                    ToggleButton(*key),
                    OverlayPaint::ToggleBtn(*key),
                    Node {
                        width: Val::Px(54.0),
                        height: Val::Px(22.0),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border: UiRect::all(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(if on { C_BTN_ACTIVE } else { C_BTN_BG }),
                    BorderColor::all(C_BORDER),
                    children![(OverlayText::ToggleValue(*key), txt(if on { "ON" } else { "OFF" }, 12.0, C_TEXT))],
                ));
            });
        }
        RowSpec::Choice { label, key } => {
            let val = match key {
                ChoiceKey::CloudLevel => graphics.map_or("Normal", |g| g.volumetric_clouds_level.name()).to_string(),
                ChoiceKey::AoLevel => graphics.map_or("Quality", |g| g.ambient_occlusion_level.name()).to_string(),
                ChoiceKey::TonemapPreset => presets.map_or("Default".into(), |tp| tp.active_preset().name),
            };
            p.spawn((
                Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(32.0),
                    padding: UiRect::horizontal(Val::Px(8.0)),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(C_ROW_BG),
            ))
            .with_children(|r| {
                r.spawn(txt(*label, 12.5, C_TEXT));
                r.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|right| {
                    spawn_small_btn(right, "<", ChoiceStep { key: *key, dir: -1 }, 24.0, C_BTN_BG);
                    right.spawn(Node {
                        width: Val::Px(112.0),
                        justify_content: JustifyContent::Center,
                        ..default()
                    })
                    .with_children(|mid| {
                        mid.spawn((OverlayText::ChoiceValue(*key), txt(val, 12.0, C_TEXT)));
                    });
                    spawn_small_btn(right, ">", ChoiceStep { key: *key, dir: 1 }, 24.0, C_BTN_BG);
                });
            });
        }
        RowSpec::Slider { label, key, revertable } => {
            let (lo, hi, _, _) = key.bounds();
            let v = key.read(&state.config, air);
            let pct = ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0) * 100.0;
            p.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                    row_gap: Val::Px(4.0),
                    ..default()
                },
                BackgroundColor(C_ROW_BG),
            ))
            .with_children(|col| {
                col.spawn(Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|top| {
                    top.spawn(txt(*label, 12.5, C_TEXT));
                    top.spawn((OverlayText::SliderValue(*key), txt(key.format(v), 12.0, C_AMBER)));
                });
                col.spawn(Node {
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|bar_row| {
                    bar_row
                        .spawn((
                            UiButton,
                            RelativeCursorPosition::default(),
                            SliderTrack(*key),
                            Node {
                                flex_grow: 1.0,
                                height: Val::Px(16.0),
                                border: UiRect::all(Val::Px(1.0)),
                                ..default()
                            },
                            BackgroundColor(C_TRACK_BG),
                            BorderColor::all(C_BORDER),
                        ))
                        .with_children(|track| {
                            track.spawn((
                                SliderFill(*key),
                                Node {
                                    width: Val::Percent(pct),
                                    height: Val::Percent(100.0),
                                    ..default()
                                },
                                BackgroundColor(C_AMBER),
                            ));
                        });
                    spawn_small_btn(bar_row, "-", SliderStep { key: *key, dir: -1 }, 22.0, C_BTN_BG);
                    spawn_small_btn(bar_row, "+", SliderStep { key: *key, dir: 1 }, 22.0, C_BTN_BG);
                    if *revertable {
                        spawn_small_btn(bar_row, "~", SliderRevert(*key), 22.0, C_BTN_BG);
                    }
                });
            });
        }
    }
}

fn build_content(
    commands: &mut Commands,
    host: Entity,
    state: &ShaderOverlayState,
    graphics: Option<&Graphics>,
    air: Option<&AirStrengthSetting>,
    presets: Option<&TonePresets>,
    sky: Option<&SkyState>,
) {
    let q = state.search.trim().to_ascii_lowercase();
    commands.entity(host).with_children(|ct| {
        if !q.is_empty() {
            ct.spawn(txt(format!("SEARCH RESULTS FOR \"{}\"", state.search.trim()), 13.0, C_AMBER));
            let mut hits = 0usize;
            for folder in FolderId::ALL {
                for &pid in folder.pages() {
                    let rows: Vec<RowSpec> = page_rows(pid)
                        .into_iter()
                        .filter(|r| match r {
                            RowSpec::Toggle { label, .. }
                            | RowSpec::Slider { label, .. }
                            | RowSpec::Choice { label, .. } => label.to_ascii_lowercase().contains(&q),
                            RowSpec::Note(_) => false,
                        })
                        .collect();
                    if rows.is_empty() {
                        continue;
                    }
                    ct.spawn(txt(format!("{} > {}", folder.label(), pid.label()), 11.5, C_TEXT_DIM));
                    for r in &rows {
                        spawn_row(ct, r, state, graphics, air, presets);
                        hits += 1;
                    }
                }
            }
            if hits == 0 {
                ct.spawn(txt("No matching shader settings found.", 12.0, C_TEXT_DIM));
            }
            return;
        }

        ct.spawn(txt(state.active_page.label(), 14.0, C_AMBER));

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
                ("Physical PBR", pbr.to_string()),
                ("Subsurface Scattering", sss.to_string()),
                ("Bend SSS Shader Hook", bend_hook.to_string()),
                ("Active Weather & Time", weather),
                ("Tonemapping Preset", tp_name),
                ("Shader Config File", cfg_loc),
            ] {
                ct.spawn((
                    Node {
                        width: Val::Percent(100.0),
                        padding: UiRect::axes(Val::Px(8.0), Val::Px(6.0)),
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        ..default()
                    },
                    BackgroundColor(C_ROW_BG),
                    children![txt(k, 12.0, C_TEXT_DIM), txt(v, 12.0, C_TEXT)],
                ));
            }
            return;
        }

        for r in page_rows(state.active_page) {
            spawn_row(ct, &r, state, graphics, air, presets);
        }
    });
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
    }
}
