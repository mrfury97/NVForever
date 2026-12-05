//! Exact port of Vegas Shaders `MenuSkin.cpp` (built-in 11 skins and derived palette rules).

use bevy::prelude::Color;

#[derive(Clone, Copy, Debug)]
pub struct SkinDef {
    pub name: &'static str,
    pub background: [u8; 3],
    pub panel: [u8; 3],
    pub field: [u8; 3],
    pub accent: [u8; 3],
    pub text: [u8; 3],
    pub rounding: f32,
    pub opacity: f32,
    pub heading: Option<[u8; 3]>,
    pub border: Option<[u8; 3]>,
    pub slider: Option<[u8; 3]>,
    pub selection: Option<[u8; 3]>,
}

pub const BUILT_IN_SKINS: &[SkinDef] = &[
    SkinDef {
        name: "Default",
        background: [22, 23, 26],
        panel: [27, 29, 33],
        field: [37, 40, 46],
        accent: [214, 162, 72],
        text: [228, 225, 218],
        rounding: 6.0,
        opacity: 0.97,
        heading: None,
        border: None,
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "Pip-Boy",
        background: [6, 16, 9],
        panel: [9, 22, 12],
        field: [14, 34, 19],
        accent: [88, 230, 128],
        text: [170, 245, 190],
        rounding: 2.0,
        opacity: 0.96,
        heading: None,
        border: None,
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "Vault-Tec",
        background: [14, 26, 46],
        panel: [18, 33, 58],
        field: [27, 46, 78],
        accent: [242, 194, 48],
        text: [232, 238, 248],
        rounding: 4.0,
        opacity: 0.97,
        heading: None,
        border: None,
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "Amber Terminal",
        background: [14, 10, 4],
        panel: [20, 14, 6],
        field: [33, 24, 10],
        accent: [255, 176, 40],
        text: [255, 206, 128],
        rounding: 0.0,
        opacity: 0.97,
        heading: Some([255, 190, 70]),
        border: Some([92, 64, 22]),
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "NCR",
        background: [38, 33, 25],
        panel: [46, 40, 30],
        field: [61, 53, 40],
        accent: [200, 78, 56],
        text: [238, 228, 206],
        rounding: 3.0,
        opacity: 0.97,
        heading: Some([222, 186, 118]),
        border: None,
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "Legion",
        background: [22, 9, 9],
        panel: [30, 12, 12],
        field: [48, 20, 19],
        accent: [204, 44, 38],
        text: [238, 222, 206],
        rounding: 1.0,
        opacity: 0.97,
        heading: Some([214, 168, 88]),
        border: None,
        slider: None,
        selection: Some([78, 24, 22]),
    },
    SkinDef {
        name: "Brotherhood",
        background: [26, 28, 31],
        panel: [32, 35, 39],
        field: [46, 50, 56],
        accent: [124, 164, 212],
        text: [220, 224, 230],
        rounding: 2.0,
        opacity: 0.97,
        heading: Some([212, 180, 108]),
        border: None,
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "Strip Neon",
        background: [16, 10, 24],
        panel: [22, 13, 32],
        field: [35, 21, 50],
        accent: [255, 72, 172],
        text: [238, 230, 255],
        rounding: 8.0,
        opacity: 0.96,
        heading: Some([90, 222, 255]),
        border: None,
        slider: Some([90, 222, 255]),
        selection: None,
    },
    SkinDef {
        name: "Midnight",
        background: [16, 19, 26],
        panel: [20, 24, 32],
        field: [31, 36, 47],
        accent: [112, 152, 255],
        text: [222, 228, 240],
        rounding: 6.0,
        opacity: 0.97,
        heading: None,
        border: None,
        slider: None,
        selection: None,
    },
    SkinDef {
        name: "High Contrast",
        background: [0, 0, 0],
        panel: [0, 0, 0],
        field: [30, 30, 30],
        accent: [255, 222, 0],
        text: [255, 255, 255],
        rounding: 0.0,
        opacity: 1.0,
        heading: Some([255, 222, 0]),
        border: Some([200, 200, 200]),
        slider: None,
        selection: Some([96, 80, 0]),
    },
    SkinDef {
        name: "Light",
        background: [234, 231, 224],
        panel: [244, 242, 236],
        field: [218, 214, 204],
        accent: [170, 94, 20],
        text: [32, 30, 26],
        rounding: 6.0,
        opacity: 0.98,
        heading: Some([140, 72, 12]),
        border: Some([184, 178, 166]),
        slider: None,
        selection: Some([232, 206, 168]),
    },
];

pub fn skin_by_name(name: &str) -> &'static SkinDef {
    let needle = name.trim();
    BUILT_IN_SKINS
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(needle))
        .unwrap_or(&BUILT_IN_SKINS[0])
}

#[inline]
fn rgb(c: [u8; 3]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0]
}

#[inline]
fn mix(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ]
}

#[inline]
fn alpha(mut c: [f32; 4], a: f32) -> [f32; 4] {
    c[3] = a;
    c
}

#[inline]
pub fn to_color(c: [f32; 4]) -> Color {
    Color::srgba(c[0], c[1], c[2], c[3])
}

#[derive(Clone, Copy, Debug)]
pub struct Palette {
    pub rounding: f32,
    pub frame_rounding: f32,
    pub window_bg: Color,
    pub child_bg: Color,
    pub popup_bg: Color,
    pub menu_bar_bg: Color,
    pub title_bg_active: Color,
    pub border: Color,
    pub separator: Color,
    pub separator_hovered: Color,
    pub separator_active: Color,
    pub text: Color,
    pub text_disabled: Color,
    pub text_raw: [f32; 4],
    pub text_disabled_raw: [f32; 4],
    pub heading: Color,
    pub accent: Color,
    pub accent_raw: [f32; 4],
    pub field: Color,
    pub frame_bg_raw: [f32; 4],
    pub frame_bg_hovered: Color,
    pub button: Color,
    pub header: Color,
    pub slider_grab: Color,
    pub resize_grip: Color,
    pub resize_grip_hovered: Color,
    pub warn_amber: Color,
    pub warn_btn: Color,
    pub restart_orange: Color,
}

impl Palette {
    pub fn from_skin(s: &SkinDef) -> Self {
        let bg = rgb(s.background);
        let panel = rgb(s.panel);
        let field = rgb(s.field);
        let acc = rgb(s.accent);
        let text = rgb(s.text);
        let white = [1.0, 1.0, 1.0, 1.0];

        let heading = s.heading.map(rgb).unwrap_or_else(|| mix(acc, text, 0.25));
        let border = s.border.map(rgb).unwrap_or_else(|| mix(bg, text, 0.12));
        let slider = s.slider.map(rgb).unwrap_or_else(|| mix(acc, field, 0.15));
        let sel = s.selection.map(rgb).unwrap_or_else(|| mix(panel, acc, 0.14));
        let text_disabled = mix(text, bg, 0.5);
        let frame_hovered = mix(field, acc, 0.15);
        let warn_amber = [0.95, 0.72, 0.24, 1.0];

        Self {
            rounding: s.rounding,
            frame_rounding: s.rounding * 0.6,
            window_bg: to_color(alpha(bg, s.opacity)),
            child_bg: to_color(panel),
            popup_bg: to_color(alpha(mix(bg, white, 0.03), 0.98)),
            menu_bar_bg: to_color(panel),
            title_bg_active: to_color(mix(bg, acc, 0.12)),
            border: to_color(alpha(border, 1.0)),
            separator: to_color(border),
            separator_hovered: to_color(mix(bg, acc, 0.6)),
            separator_active: to_color(acc),
            text: to_color(text),
            text_disabled: to_color(text_disabled),
            text_raw: text,
            text_disabled_raw: text_disabled,
            heading: to_color(heading),
            accent: to_color(acc),
            accent_raw: acc,
            field: to_color(field),
            frame_bg_raw: field,
            frame_bg_hovered: to_color(frame_hovered),
            button: to_color(mix(field, text, 0.04)),
            header: to_color(sel),
            slider_grab: to_color(alpha(slider, 0.45)),
            resize_grip: to_color(alpha(acc, 0.25)),
            resize_grip_hovered: to_color(alpha(acc, 0.75)),
            warn_amber: to_color(warn_amber),
            warn_btn: Color::srgba(warn_amber[0] * 0.55, warn_amber[1] * 0.55, warn_amber[2] * 0.55, 1.0),
            restart_orange: Color::srgb(0.95, 0.58, 0.24),
        }
    }

    pub fn muted(&self, t: f32) -> Color {
        to_color(mix(self.text_raw, self.text_disabled_raw, t.clamp(0.0, 1.0)))
    }

    pub fn lerp_color(a: [f32; 4], b: [f32; 4], t: f32) -> Color {
        to_color(mix(a, b, t.clamp(0.0, 1.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_all_built_in_skins_and_falls_back_to_default() {
        assert_eq!(BUILT_IN_SKINS.len(), 11);
        for s in BUILT_IN_SKINS {
            assert_eq!(skin_by_name(s.name).name, s.name);
            assert_eq!(skin_by_name(&s.name.to_ascii_lowercase()).name, s.name);
            let _ = Palette::from_skin(s);
        }
        assert_eq!(skin_by_name("NonExistentSkin").name, "Default");
    }
}
