//! Persistent shader overlay tuning (`ShaderSettings.toml` under `<EngineHome>`).
//! Kept completely separate from `NVForever.ini` and user tonemapping presets.

use crate::bend_shadows::{
    BendTuning, DEFAULT_BILINEAR_THRESHOLD, DEFAULT_SAMPLE_MULTIPLIER, DEFAULT_SHADOW_CONTRAST,
    DEFAULT_SURFACE_THICKNESS,
};
use crate::fog::FogTuning;
use crate::sky::SkyTuning;
use crate::tone_presets::{
    AdaptationPreset, AtmospherePreset, BloomPreset, LightingPreset, LightingSlot, PostPreset,
    PresetCurve, SectionGrading, TonePreset, ADAPT_EV_BIAS_RANGE, ADAPT_SPEED_RANGE,
    AO_SCALE_RANGE, BLOOM_HALATION_RANGE, BLOOM_INTENSITY_RANGE, BLOOM_THRESHOLD_RANGE,
    CONTRAST_RANGE, EXPOSURE_RANGE, FILM_GRAIN_RANGE, FOG_DENSITY_RANGE as PRESET_FOG_DENSITY_RANGE,
    HAZE_SCALE_RANGE, HIGHLIGHTS_RANGE, LIGHTING_SCALE_RANGE, POST_SATURATION_RANGE,
    SECTION_GAIN_RANGE, SECTION_GAMMA_RANGE, SECTION_LIFT_RANGE, SECTION_SATURATION_RANGE,
    SHAFTS_SCALE_RANGE, SHARPENING_RANGE, SKY_SATURATION_RANGE, TEMPERATURE_RANGE, TINT_RANGE,
    VIGNETTE_RANGE, WARMTH_RANGE,
};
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

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct SectionGradeConfig {
    pub saturation: f32,
    pub gamma: f32,
    pub gain: f32,
    pub lift: f32,
}

impl Default for SectionGradeConfig {
    fn default() -> Self {
        let d = SectionGrading::default();
        Self { saturation: d.saturation, gamma: d.gamma, gain: d.gain, lift: d.lift }
    }
}

impl SectionGradeConfig {
    pub fn clamp_all(&mut self) {
        let d = Self::default();
        self.saturation = sanitize_f32(self.saturation, d.saturation, SECTION_SATURATION_RANGE);
        self.gamma = sanitize_f32(self.gamma, d.gamma, SECTION_GAMMA_RANGE);
        self.gain = sanitize_f32(self.gain, d.gain, SECTION_GAIN_RANGE);
        self.lift = sanitize_f32(self.lift, d.lift, SECTION_LIFT_RANGE);
    }

    pub fn from_preset(s: SectionGrading) -> Self {
        Self { saturation: s.saturation, gamma: s.gamma, gain: s.gain, lift: s.lift }
    }

    pub fn to_preset(self) -> SectionGrading {
        SectionGrading {
            saturation: self.saturation,
            gamma: self.gamma,
            gain: self.gain,
            lift: self.lift,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct LightingSlotConfig {
    pub sun: f32,
    pub sky: f32,
    pub ambient: f32,
    pub ao: f32,
}

impl Default for LightingSlotConfig {
    fn default() -> Self {
        let d = LightingSlot::default();
        Self { sun: d.sun, sky: d.sky, ambient: d.ambient, ao: d.ao }
    }
}

impl LightingSlotConfig {
    pub fn clamp_all(&mut self) {
        let d = Self::default();
        self.sun = sanitize_f32(self.sun, d.sun, LIGHTING_SCALE_RANGE);
        self.sky = sanitize_f32(self.sky, d.sky, LIGHTING_SCALE_RANGE);
        self.ambient = sanitize_f32(self.ambient, d.ambient, LIGHTING_SCALE_RANGE);
        self.ao = sanitize_f32(self.ao, d.ao, AO_SCALE_RANGE);
    }

    pub fn from_slot(s: LightingSlot) -> Self {
        Self { sun: s.sun, sky: s.sky, ambient: s.ambient, ao: s.ao }
    }

    pub fn to_slot(self) -> LightingSlot {
        LightingSlot { sun: self.sun, sky: self.sky, ambient: self.ambient, ao: self.ao }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct LightingPresetConfig {
    pub day: LightingSlotConfig,
    pub sunset: LightingSlotConfig,
    pub night: LightingSlotConfig,
    pub interior: LightingSlotConfig,
}

impl LightingPresetConfig {
    pub fn clamp_all(&mut self) {
        self.day.clamp_all();
        self.sunset.clamp_all();
        self.night.clamp_all();
        self.interior.clamp_all();
    }

    pub fn from_preset(l: LightingPreset) -> Self {
        Self {
            day: LightingSlotConfig::from_slot(l.day),
            sunset: LightingSlotConfig::from_slot(l.sunset),
            night: LightingSlotConfig::from_slot(l.night),
            interior: LightingSlotConfig::from_slot(l.interior),
        }
    }

    pub fn to_preset(self) -> LightingPreset {
        LightingPreset {
            day: self.day.to_slot(),
            sunset: self.sunset.to_slot(),
            night: self.night.to_slot(),
            interior: self.interior.to_slot(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default)]
pub struct VisualPresetConfig {
    pub enabled: bool,
    pub curve: String,
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub temperature: f32,
    pub tint: f32,
    pub post_saturation: f32,
    pub shadows: SectionGradeConfig,
    pub midtones: SectionGradeConfig,
    pub highlights_section: SectionGradeConfig,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub bloom_halation: f32,
    pub sharpening: f32,
    pub warmth: f32,
    pub vignette: f32,
    pub film_grain: f32,
    pub adapt_ev_bias: f32,
    pub adapt_speed: f32,
    pub lighting: LightingPresetConfig,
    pub fog_density: f32,
    pub haze_density: f32,
    pub sky_saturation: f32,
    pub shafts_strength: f32,
}

impl Default for VisualPresetConfig {
    fn default() -> Self {
        Self::from_tone_preset(&TonePreset::default_preset())
    }
}

impl VisualPresetConfig {
    pub fn from_tone_preset(p: &TonePreset) -> Self {
        Self {
            enabled: false,
            curve: p.curve.as_str().to_string(),
            exposure: p.exposure,
            contrast: p.contrast,
            highlights: p.highlights,
            temperature: p.temperature,
            tint: p.tint,
            post_saturation: p.post_saturation,
            shadows: SectionGradeConfig::from_preset(p.shadows),
            midtones: SectionGradeConfig::from_preset(p.midtones),
            highlights_section: SectionGradeConfig::from_preset(p.highlights_grade),
            bloom_intensity: p.bloom.intensity,
            bloom_threshold: p.bloom.threshold,
            bloom_halation: p.bloom.halation,
            sharpening: p.post.sharpening,
            warmth: p.post.warmth,
            vignette: p.post.vignette,
            film_grain: p.post.film_grain,
            adapt_ev_bias: p.adaptation.ev_bias,
            adapt_speed: p.adaptation.speed,
            lighting: LightingPresetConfig::from_preset(p.lighting),
            fog_density: p.atmosphere.fog_density,
            haze_density: p.atmosphere.haze,
            sky_saturation: p.atmosphere.sky_saturation,
            shafts_strength: p.atmosphere.shafts,
        }
    }

    pub fn parsed_curve(&self) -> PresetCurve {
        PresetCurve::parse(&self.curve).unwrap_or(PresetCurve::Default)
    }

    pub fn to_tone_preset(&self) -> TonePreset {
        let mut c = self.clone();
        c.clamp_all();
        TonePreset {
            name: "Overlay Custom".into(),
            author: None,
            description: None,
            curve: c.parsed_curve(),
            exposure: c.exposure,
            contrast: c.contrast,
            highlights: c.highlights,
            temperature: c.temperature,
            tint: c.tint,
            post_saturation: c.post_saturation,
            shadows: c.shadows.to_preset(),
            midtones: c.midtones.to_preset(),
            highlights_grade: c.highlights_section.to_preset(),
            bloom: BloomPreset {
                intensity: c.bloom_intensity,
                threshold: c.bloom_threshold,
                halation: c.bloom_halation,
            },
            post: PostPreset {
                sharpening: c.sharpening,
                warmth: c.warmth,
                vignette: c.vignette,
                film_grain: c.film_grain,
            },
            lighting: c.lighting.to_preset(),
            adaptation: AdaptationPreset {
                ev_bias: c.adapt_ev_bias,
                speed: c.adapt_speed,
            },
            atmosphere: AtmospherePreset {
                fog_density: c.fog_density,
                haze: c.haze_density,
                sky_saturation: c.sky_saturation,
                shafts: c.shafts_strength,
            },
        }
    }

    pub fn clamp_all(&mut self) {
        let d = Self::default();
        self.curve = self.parsed_curve().as_str().to_string();
        self.exposure = sanitize_f32(self.exposure, d.exposure, EXPOSURE_RANGE);
        self.contrast = sanitize_f32(self.contrast, d.contrast, CONTRAST_RANGE);
        self.highlights = sanitize_f32(self.highlights, d.highlights, HIGHLIGHTS_RANGE);
        self.temperature = sanitize_f32(self.temperature, d.temperature, TEMPERATURE_RANGE);
        self.tint = sanitize_f32(self.tint, d.tint, TINT_RANGE);
        self.post_saturation = sanitize_f32(self.post_saturation, d.post_saturation, POST_SATURATION_RANGE);
        self.shadows.clamp_all();
        self.midtones.clamp_all();
        self.highlights_section.clamp_all();
        self.bloom_intensity = sanitize_f32(self.bloom_intensity, d.bloom_intensity, BLOOM_INTENSITY_RANGE);
        self.bloom_threshold = sanitize_f32(self.bloom_threshold, d.bloom_threshold, BLOOM_THRESHOLD_RANGE);
        self.bloom_halation = sanitize_f32(self.bloom_halation, d.bloom_halation, BLOOM_HALATION_RANGE);
        self.sharpening = sanitize_f32(self.sharpening, d.sharpening, SHARPENING_RANGE);
        self.warmth = sanitize_f32(self.warmth, d.warmth, WARMTH_RANGE);
        self.vignette = sanitize_f32(self.vignette, d.vignette, VIGNETTE_RANGE);
        self.film_grain = sanitize_f32(self.film_grain, d.film_grain, FILM_GRAIN_RANGE);
        self.adapt_ev_bias = sanitize_f32(self.adapt_ev_bias, d.adapt_ev_bias, ADAPT_EV_BIAS_RANGE);
        self.adapt_speed = sanitize_f32(self.adapt_speed, d.adapt_speed, ADAPT_SPEED_RANGE);
        self.lighting.clamp_all();
        self.fog_density = sanitize_f32(self.fog_density, d.fog_density, PRESET_FOG_DENSITY_RANGE);
        self.haze_density = sanitize_f32(self.haze_density, d.haze_density, HAZE_SCALE_RANGE);
        self.sky_saturation = sanitize_f32(self.sky_saturation, d.sky_saturation, SKY_SATURATION_RANGE);
        self.shafts_strength = sanitize_f32(self.shafts_strength, d.shafts_strength, SHAFTS_SCALE_RANGE);
    }

    pub fn is_stage2_post_dirty(&self, other: &Self) -> bool {
        (self.bloom_intensity - other.bloom_intensity).abs() > 1e-4
            || (self.bloom_threshold - other.bloom_threshold).abs() > 1e-4
            || (self.bloom_halation - other.bloom_halation).abs() > 1e-4
            || (self.sharpening - other.sharpening).abs() > 1e-4
            || (self.warmth - other.warmth).abs() > 1e-4
            || (self.vignette - other.vignette).abs() > 1e-4
            || (self.film_grain - other.film_grain).abs() > 1e-4
            || (self.adapt_ev_bias - other.adapt_ev_bias).abs() > 1e-4
            || (self.adapt_speed - other.adapt_speed).abs() > 1e-4
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ShaderConfig {
    pub style: StyleConfig,
    pub tonemapping: TonemappingConfig,
    pub visual_preset: VisualPresetConfig,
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

        self.visual_preset.clamp_all();

        let st = StyleConfig::default();
        self.style.skin = sanitize_skin_name(&self.style.skin);
        self.style.text_scale = sanitize_f32(self.style.text_scale, st.text_scale, TEXT_SCALE_RANGE);
        self.style.sidebar_width = sanitize_f32(self.style.sidebar_width, st.sidebar_width, SIDEBAR_WIDTH_RANGE);
    }

    pub fn from_toml(text: &str) -> Result<Self, String> {
        let mut cfg: Self = toml::from_str(text).map_err(|e| e.message().to_string())?;
        // Migrate legacy [tonemapping] overrides from pre-stage2 ShaderSettings.toml files
        // when [visual_preset] was not explicitly enabled yet.
        if !cfg.visual_preset.enabled && cfg.tonemapping.enabled && cfg.visual_preset == VisualPresetConfig::default() {
            cfg.visual_preset.enabled = true;
            cfg.visual_preset.exposure = cfg.tonemapping.exposure;
            cfg.visual_preset.contrast = cfg.tonemapping.contrast;
            cfg.visual_preset.highlights = cfg.tonemapping.highlights;
            cfg.visual_preset.post_saturation = cfg.tonemapping.saturation;
            cfg.visual_preset.shadows.gamma = cfg.tonemapping.gamma;
            cfg.visual_preset.midtones.gamma = cfg.tonemapping.gamma;
            cfg.visual_preset.highlights_section.gamma = cfg.tonemapping.gamma;
        }
        cfg.clamp_all();
        Ok(cfg)
    }

    pub fn to_toml(&self) -> String {
        let mut c = self.clone();
        c.clamp_all();
        let vp = &c.visual_preset;
        let slot_toml = |name: &str, s: &LightingSlotConfig| -> String {
            format!(
                "[visual_preset.lighting.{name}]\n\
                 sun = {:.4}\n\
                 sky = {:.4}\n\
                 ambient = {:.4}\n\
                 ao = {:.4}\n\n",
                s.sun, s.sky, s.ambient, s.ao
            )
        };
        let sec_toml = |name: &str, s: &SectionGradeConfig| -> String {
            format!(
                "[visual_preset.{name}]\n\
                 saturation = {:.4}\n\
                 gamma = {:.4}\n\
                 gain = {:.4}\n\
                 lift = {:.4}\n\n",
                s.saturation, s.gamma, s.gain, s.lift
            )
        };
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
             [visual_preset]\n\
             enabled = {}\n\
             curve = \"{}\"\n\
             exposure = {:.4}\n\
             contrast = {:.4}\n\
             highlights = {:.4}\n\
             temperature = {:.4}\n\
             tint = {:.4}\n\
             post_saturation = {:.4}\n\
             bloom_intensity = {:.4}\n\
             bloom_threshold = {:.4}\n\
             bloom_halation = {:.4}\n\
             sharpening = {:.4}\n\
             warmth = {:.4}\n\
             vignette = {:.4}\n\
             film_grain = {:.4}\n\
             adapt_ev_bias = {:.4}\n\
             adapt_speed = {:.4}\n\
             fog_density = {:.4}\n\
             haze_density = {:.4}\n\
             sky_saturation = {:.4}\n\
             shafts_strength = {:.4}\n\n\
             {}{}{}{}{}{}{}\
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
            vp.enabled,
            vp.curve,
            vp.exposure,
            vp.contrast,
            vp.highlights,
            vp.temperature,
            vp.tint,
            vp.post_saturation,
            vp.bloom_intensity,
            vp.bloom_threshold,
            vp.bloom_halation,
            vp.sharpening,
            vp.warmth,
            vp.vignette,
            vp.film_grain,
            vp.adapt_ev_bias,
            vp.adapt_speed,
            vp.fog_density,
            vp.haze_density,
            vp.sky_saturation,
            vp.shafts_strength,
            sec_toml("shadows", &vp.shadows),
            sec_toml("midtones", &vp.midtones),
            sec_toml("highlights_section", &vp.highlights_section),
            slot_toml("day", &vp.lighting.day),
            slot_toml("sunset", &vp.lighting.sunset),
            slot_toml("night", &vp.lighting.night),
            slot_toml("interior", &vp.lighting.interior),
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
        assert!(reparsed.tonemapping.enabled);
        assert_eq!(reparsed.bend_sss.sample_multiplier, 2);
        assert!(reparsed.bend_sss.debug_view);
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

    #[test]
    fn visual_preset_config_round_trips_and_migrates_legacy_tonemapping() {
        let mut cfg = ShaderConfig::default();
        cfg.visual_preset.enabled = true;
        cfg.visual_preset.curve = "agx".into();
        cfg.visual_preset.exposure = 0.35;
        cfg.visual_preset.temperature = 0.08;
        cfg.visual_preset.shadows = SectionGradeConfig { saturation: 0.9, gamma: 1.05, gain: 1.1, lift: 0.01 };
        cfg.visual_preset.bloom_halation = 0.3;
        cfg.visual_preset.vignette = 0.2;
        cfg.visual_preset.adapt_ev_bias = -0.25;
        cfg.visual_preset.lighting.day.sun = 1.25;
        cfg.visual_preset.lighting.night.ambient = 0.65;
        cfg.visual_preset.fog_density = 1.4;
        cfg.visual_preset.shafts_strength = 1.5;

        let reparsed = ShaderConfig::from_toml(&cfg.to_toml()).expect("valid toml");
        assert!(reparsed.visual_preset.enabled);
        assert_eq!(reparsed.visual_preset.curve, "agx");
        assert!((reparsed.visual_preset.exposure - 0.35).abs() < 1e-4);
        assert!((reparsed.visual_preset.temperature - 0.08).abs() < 1e-4);
        assert!((reparsed.visual_preset.shadows.gamma - 1.05).abs() < 1e-4);
        assert!((reparsed.visual_preset.bloom_halation - 0.3).abs() < 1e-4);
        assert!((reparsed.visual_preset.vignette - 0.2).abs() < 1e-4);
        assert!((reparsed.visual_preset.adapt_ev_bias + 0.25).abs() < 1e-4);
        assert!((reparsed.visual_preset.lighting.day.sun - 1.25).abs() < 1e-4);
        assert!((reparsed.visual_preset.lighting.night.ambient - 0.65).abs() < 1e-4);
        assert!((reparsed.visual_preset.fog_density - 1.4).abs() < 1e-4);
        assert!((reparsed.visual_preset.shafts_strength - 1.5).abs() < 1e-4);
        let tp = reparsed.visual_preset.to_tone_preset();
        assert_eq!(tp.curve, PresetCurve::AgX);
        assert!((tp.lighting.day.sun - 1.25).abs() < 1e-4);

        let legacy = "
[tonemapping]
enabled = true
exposure = 0.6
contrast = 1.1
highlights = 0.25
saturation = 1.2
gamma = 0.92
";
        let migrated = ShaderConfig::from_toml(legacy).expect("legacy toml");
        assert!(migrated.visual_preset.enabled);
        assert!((migrated.visual_preset.exposure - 0.6).abs() < 1e-4);
        assert!((migrated.visual_preset.contrast - 1.1).abs() < 1e-4);
        assert!((migrated.visual_preset.highlights - 0.25).abs() < 1e-4);
        assert!((migrated.visual_preset.post_saturation - 1.2).abs() < 1e-4);
        assert!((migrated.visual_preset.midtones.gamma - 0.92).abs() < 1e-4);
    }
}
