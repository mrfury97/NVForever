//! Persistent shader overlay tuning (`ShaderSettings.toml` under `<EngineHome>`).
//! Kept completely separate from `NVForever.ini` and user tonemapping presets.

use crate::bend_shadows::{
    BendTuning, DEFAULT_BILINEAR_THRESHOLD, DEFAULT_SAMPLE_MULTIPLIER, DEFAULT_SHADOW_CONTRAST,
    DEFAULT_SURFACE_THICKNESS,
};
use crate::fog::FogTuning;
use crate::sky::SkyTuning;
use crate::tone_presets::{CONTRAST_RANGE, EXPOSURE_RANGE, HIGHLIGHTS_RANGE};
use serde::Deserialize;
use std::path::PathBuf;

pub const SATURATION_RANGE: (f32, f32) = (0.0, 2.0);
pub const GAMMA_RANGE: (f32, f32) = (0.5, 1.5);
pub const BEND_SAMPLES_RANGE: (u32, u32) = (1, 4);
pub const BEND_THICKNESS_RANGE: (f32, f32) = (0.005, 0.05);
pub const BEND_BILINEAR_RANGE: (f32, f32) = (0.02, 1.0);
pub const BEND_CONTRAST_RANGE: (f32, f32) = (0.0, 4.0);
pub const FOG_DENSITY_RANGE: (f32, f32) = (0.0, 2.0);
pub const FOG_POWER_RANGE: (f32, f32) = (0.25, 2.5);
pub const SKY_BRIGHTNESS_RANGE: (f32, f32) = (0.2, 2.5);
pub const TEXT_SCALE_RANGE: (f32, f32) = (0.75, 1.5);
pub const SIDEBAR_WIDTH_RANGE: (f32, f32) = (160.0, 420.0);

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct StyleConfig {
    pub skin: String,
    pub text_scale: f32,
    pub sidebar_width: f32,
}

impl Default for StyleConfig {
    fn default() -> Self {
        Self {
            skin: "Default".to_string(),
            text_scale: 1.0,
            sidebar_width: 260.0,
        }
    }
}

fn sanitize_skin_name(s: &str) -> String {
    let clean: String = s
        .chars()
        .filter(|&c| c >= ' ' && c != '"' && c != '\\' && c != '\n' && c != '\r')
        .take(48)
        .collect();
    if clean.trim().is_empty() {
        "Default".to_string()
    } else {
        clean.trim().to_string()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct TonemappingConfig {
    pub enabled: bool,
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub saturation: f32,
    pub gamma: f32,
}

impl Default for TonemappingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            exposure: 0.0,
            contrast: 1.0,
            highlights: 0.0,
            saturation: 1.0,
            gamma: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct BendSssConfig {
    pub sample_multiplier: u32,
    pub surface_thickness: f32,
    pub bilinear_threshold: f32,
    pub shadow_contrast: f32,
    pub debug_view: bool,
}

impl Default for BendSssConfig {
    fn default() -> Self {
        Self {
            sample_multiplier: DEFAULT_SAMPLE_MULTIPLIER,
            surface_thickness: DEFAULT_SURFACE_THICKNESS,
            bilinear_threshold: DEFAULT_BILINEAR_THRESHOLD,
            shadow_contrast: DEFAULT_SHADOW_CONTRAST,
            debug_view: false,
        }
    }
}

impl From<BendTuning> for BendSssConfig {
    fn from(t: BendTuning) -> Self {
        Self {
            sample_multiplier: t.sample_multiplier,
            surface_thickness: t.surface_thickness,
            bilinear_threshold: t.bilinear_threshold,
            shadow_contrast: t.shadow_contrast,
            debug_view: t.debug_view,
        }
    }
}

impl From<BendSssConfig> for BendTuning {
    fn from(c: BendSssConfig) -> Self {
        Self {
            sample_multiplier: c.sample_multiplier,
            surface_thickness: c.surface_thickness,
            bilinear_threshold: c.bilinear_threshold,
            shadow_contrast: c.shadow_contrast,
            debug_view: c.debug_view,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct FogConfig {
    pub density_scale: f32,
    pub power_scale: f32,
}

impl Default for FogConfig {
    fn default() -> Self {
        Self { density_scale: 1.0, power_scale: 1.0 }
    }
}

impl From<FogConfig> for FogTuning {
    fn from(c: FogConfig) -> Self {
        Self { density_scale: c.density_scale, power_scale: c.power_scale }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct SkyConfig {
    pub brightness: f32,
}

impl Default for SkyConfig {
    fn default() -> Self {
        Self { brightness: 1.0 }
    }
}

impl From<SkyConfig> for SkyTuning {
    fn from(c: SkyConfig) -> Self {
        Self { brightness: c.brightness }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ShaderConfig {
    pub style: StyleConfig,
    pub tonemapping: TonemappingConfig,
    pub bend_sss: BendSssConfig,
    pub fog: FogConfig,
    pub sky: SkyConfig,
}

fn sanitize_f32(v: f32, default: f32, (lo, hi): (f32, f32)) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { default }
}

impl ShaderConfig {
    pub fn clamp_all(&mut self) {
        let dt = TonemappingConfig::default();
        self.tonemapping.exposure = sanitize_f32(self.tonemapping.exposure, dt.exposure, EXPOSURE_RANGE);
        self.tonemapping.contrast = sanitize_f32(self.tonemapping.contrast, dt.contrast, CONTRAST_RANGE);
        self.tonemapping.highlights = sanitize_f32(self.tonemapping.highlights, dt.highlights, HIGHLIGHTS_RANGE);
        self.tonemapping.saturation = sanitize_f32(self.tonemapping.saturation, dt.saturation, SATURATION_RANGE);
        self.tonemapping.gamma = sanitize_f32(self.tonemapping.gamma, dt.gamma, GAMMA_RANGE);

        let db = BendSssConfig::default();
        self.bend_sss.sample_multiplier = self.bend_sss.sample_multiplier.clamp(BEND_SAMPLES_RANGE.0, BEND_SAMPLES_RANGE.1);
        self.bend_sss.surface_thickness = sanitize_f32(self.bend_sss.surface_thickness, db.surface_thickness, BEND_THICKNESS_RANGE);
        self.bend_sss.bilinear_threshold = sanitize_f32(self.bend_sss.bilinear_threshold, db.bilinear_threshold, BEND_BILINEAR_RANGE);
        self.bend_sss.shadow_contrast = sanitize_f32(self.bend_sss.shadow_contrast, db.shadow_contrast, BEND_CONTRAST_RANGE);

        let df = FogConfig::default();
        self.fog.density_scale = sanitize_f32(self.fog.density_scale, df.density_scale, FOG_DENSITY_RANGE);
        self.fog.power_scale = sanitize_f32(self.fog.power_scale, df.power_scale, FOG_POWER_RANGE);

        let ds = SkyConfig::default();
        self.sky.brightness = sanitize_f32(self.sky.brightness, ds.brightness, SKY_BRIGHTNESS_RANGE);

        let st = StyleConfig::default();
        self.style.skin = sanitize_skin_name(&self.style.skin);
        self.style.text_scale = sanitize_f32(self.style.text_scale, st.text_scale, TEXT_SCALE_RANGE);
        self.style.sidebar_width = sanitize_f32(self.style.sidebar_width, st.sidebar_width, SIDEBAR_WIDTH_RANGE);
    }

    pub fn from_toml(text: &str) -> Result<Self, String> {
        let mut cfg: Self = toml::from_str(text).map_err(|e| e.message().to_string())?;
        cfg.clamp_all();
        Ok(cfg)
    }

    pub fn to_toml(&self) -> String {
        let mut c = self.clone();
        c.clamp_all();
        format!(
            "# NVForever live shader overlay settings (toggle overlay with O in game)\n\
             # Safe to edit or delete; missing keys fall back to defaults.\n\n\
             [style]\n\
             skin = \"{}\"\n\
             text_scale = {:.2}\n\
             sidebar_width = {:.1}\n\n\
             [tonemapping]\n\
             enabled = {}\n\
             exposure = {:.4}\n\
             contrast = {:.4}\n\
             highlights = {:.4}\n\
             saturation = {:.4}\n\
             gamma = {:.4}\n\n\
             [bend_sss]\n\
             sample_multiplier = {}\n\
             surface_thickness = {:.4}\n\
             bilinear_threshold = {:.4}\n\
             shadow_contrast = {:.4}\n\
             debug_view = {}\n\n\
             [fog]\n\
             density_scale = {:.4}\n\
             power_scale = {:.4}\n\n\
             [sky]\n\
             brightness = {:.4}\n",
            c.style.skin,
            c.style.text_scale,
            c.style.sidebar_width,
            c.tonemapping.enabled,
            c.tonemapping.exposure,
            c.tonemapping.contrast,
            c.tonemapping.highlights,
            c.tonemapping.saturation,
            c.tonemapping.gamma,
            c.bend_sss.sample_multiplier,
            c.bend_sss.surface_thickness,
            c.bend_sss.bilinear_threshold,
            c.bend_sss.shadow_contrast,
            c.bend_sss.debug_view,
            c.fog.density_scale,
            c.fog.power_scale,
            c.sky.brightness,
        )
    }
}

pub fn config_path() -> Option<PathBuf> {
    fnv_install::EngineHome::default_root().map(|h| h.join("ShaderSettings.toml"))
}

pub fn load_from_disk() -> (ShaderConfig, bool, Option<String>) {
    let Some(path) = config_path() else {
        return (ShaderConfig::default(), false, None);
    };
    if !path.exists() {
        return (ShaderConfig::default(), false, None);
    }
    match std::fs::read_to_string(&path) {
        Ok(text) => match ShaderConfig::from_toml(&text) {
            Ok(cfg) => (cfg, true, None),
            Err(e) => (ShaderConfig::default(), true, Some(format!("ShaderSettings.toml parse error: {e}"))),
        },
        Err(e) => (ShaderConfig::default(), true, Some(format!("ShaderSettings.toml read error: {e}"))),
    }
}

pub fn save_to_disk(cfg: &ShaderConfig) -> Result<PathBuf, String> {
    let path = config_path().ok_or_else(|| "no NVForever home folder found".to_string())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(&path, cfg.to_toml()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_preserves_values_within_bounds() {
        let mut cfg = ShaderConfig::default();
        cfg.style.skin = "Pip-Boy".to_string();
        cfg.style.text_scale = 1.1;
        cfg.style.sidebar_width = 280.0;
        cfg.tonemapping.enabled = true;
        cfg.tonemapping.exposure = 0.75;
        cfg.tonemapping.contrast = 1.15;
        cfg.tonemapping.highlights = 0.4;
        cfg.tonemapping.saturation = 1.25;
        cfg.tonemapping.gamma = 0.9;
        cfg.bend_sss.sample_multiplier = 2;
        cfg.bend_sss.surface_thickness = 0.035;
        cfg.bend_sss.bilinear_threshold = 0.12;
        cfg.bend_sss.shadow_contrast = 1.6;
        cfg.bend_sss.debug_view = true;
        cfg.fog.density_scale = 0.85;
        cfg.fog.power_scale = 1.25;
        cfg.sky.brightness = 1.35;

        let reparsed = ShaderConfig::from_toml(&cfg.to_toml()).expect("valid toml");
        assert_eq!(reparsed.style.skin, "Pip-Boy");
        assert!((reparsed.style.text_scale - 1.1).abs() < 1e-3);
        assert!((reparsed.style.sidebar_width - 280.0).abs() < 1e-2);
        assert!((reparsed.tonemapping.exposure - cfg.tonemapping.exposure).abs() < 1e-4);
        assert_eq!(reparsed.tonemapping.enabled, true);
        assert_eq!(reparsed.bend_sss.sample_multiplier, 2);
        assert_eq!(reparsed.bend_sss.debug_view, true);
        assert!((reparsed.fog.density_scale - 0.85).abs() < 1e-4);
        assert!((reparsed.sky.brightness - 1.35).abs() < 1e-4);
    }

    #[test]
    fn partial_toml_uses_defaults_and_clamps_outliers() {
        let text = "
[tonemapping]
exposure = 42.0
contrast = -5.0

[sky]
brightness = 0.01
";
        let cfg = ShaderConfig::from_toml(text).expect("partial toml");
        assert_eq!(cfg.tonemapping.exposure, EXPOSURE_RANGE.1);
        assert_eq!(cfg.tonemapping.contrast, CONTRAST_RANGE.0);
        assert_eq!(cfg.tonemapping.saturation, 1.0);
        assert_eq!(cfg.sky.brightness, SKY_BRIGHTNESS_RANGE.0);
        assert_eq!(cfg.fog, FogConfig::default());
        assert_eq!(cfg.bend_sss, BendSssConfig::default());
    }

    #[test]
    fn malformed_toml_returns_error() {
        let err = ShaderConfig::from_toml("[tonemapping\nbroken =").expect_err("must reject invalid syntax");
        assert!(!err.is_empty());
    }
}
