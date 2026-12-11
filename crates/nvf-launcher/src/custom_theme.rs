//! Player-made themes on disk: `<home>/themes/<folder>/theme.json`, their names and the
//! INI's `Theme=custom:<folder>` (docs/design/launcher-custom-themes.md, "Where themes live"
//! and "theme.json"). All of it [design].

use crate::theme::{builtin, Field, Palette, THEMES};
use eframe::egui::Color32;
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The theme-format number this launcher writes. A file with less gets the colours it lacks
/// from its built-in theme, and the update popup.
pub const FORMAT: u64 = 1;
/// `[Launcher] Theme=custom:<folder>`.
pub const PREFIX: &str = "custom:";
pub const FILE: &str = "theme.json";
/// `theme.json` is not read past this size.
pub const MAX_FILE: u64 = 64 * 1024;
pub const MAX_NAME: usize = 40;
pub const MAX_AUTHOR: usize = 60;
pub const MAX_CORNER: u8 = 16;
/// The folder of a save under way, removed at start when a save was cut short.
const STAGING: &str = ".staging-";

/// One player-made theme.
#[derive(Debug, Clone, PartialEq)]
pub struct Custom {
    /// Its folder under `themes`: the id after `custom:`.
    pub folder: String,
    pub name: String,
    pub author: String,
    /// The built-in theme it was made from (its id).
    pub based_on: &'static str,
    /// Simple mode (Background and Accent) rather than Advanced.
    pub simple: bool,
    pub background: Color32,
    pub accent: Color32,
    /// Colours the player picked by hand: Simple mode never works them out again.
    pub hand_picked: BTreeSet<Field>,
    /// The colours and look switches, as saved.
    pub palette: Palette,
    /// Some colours were missing from the file (an older format) and came from the built-in.
    pub filled: bool,
    /// The file's format number.
    pub version: u64,
    /// Whether it passed the readability table when it was last saved.
    pub passed: bool,
    /// The file's fields this launcher does not know, written back unchanged.
    pub extra: Map<String, Value>,
}

impl Custom {
    /// A new theme made from `palette`, based on the built-in `based_on`.
    pub fn new(name: &str, based_on: &'static str, palette: Palette) -> Custom {
        Custom {
            folder: String::new(),
            name: name.to_string(),
            author: String::new(),
            based_on,
            simple: true,
            background: palette.bg,
            accent: palette.gold,
            hand_picked: BTreeSet::new(),
            palette,
            filled: false,
            version: FORMAT,
            passed: true,
            extra: Map::new(),
        }
    }

    pub fn id(&self) -> String {
        format!("{PREFIX}{}", self.folder)
    }

    pub fn base(&self) -> &'static Palette {
        &builtin(self.based_on).palette
    }

    /// The colours Simple mode gives for this theme's Background and Accent, with the
    /// hand-picked ones and the look switches kept, and the Background it used.
    pub fn simple_palette(&self) -> (Palette, Color32) {
        let (mut p, used) = crate::readable::derive(self.base(), self.background, self.accent, self.palette.scanlines);
        for &f in &self.hand_picked {
            p.set(f, self.palette.get(f));
        }
        p.corner = self.palette.corner;
        p.upper_headings = self.palette.upper_headings;
        p.glow = self.palette.glow;
        p.scanlines = self.palette.scanlines;
        (p, used)
    }

    /// `theme.json`'s text.
    pub fn to_json(&self) -> String {
        let mut o = self.extra.clone();
        o.insert("version".into(), FORMAT.into());
        o.insert("name".into(), self.name.clone().into());
        o.insert("author".into(), self.author.clone().into());
        o.insert("based_on".into(), self.based_on.into());
        o.insert("mode".into(), if self.simple { "simple" } else { "advanced" }.into());
        let mut simple = Map::new();
        simple.insert("background".into(), hex(self.background).into());
        simple.insert("accent".into(), hex(self.accent).into());
        o.insert("simple".into(), simple.into());
        o.insert("hand_picked".into(), self.hand_picked.iter().map(|f| Value::from(f.key())).collect::<Vec<_>>().into());
        let mut pal = match o.get("palette") {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        };
        for f in Field::ALL {
            pal.insert(f.key().into(), hex(self.palette.get(f)).into());
        }
        o.insert("palette".into(), pal.into());
        let mut look = match o.get("look") {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        };
        let p = &self.palette;
        look.insert("corner".into(), p.corner.into());
        look.insert("upper_headings".into(), p.upper_headings.into());
        look.insert("glow".into(), p.glow.into());
        look.insert("scanlines".into(), p.scanlines.into());
        o.insert("look".into(), look.into());
        o.insert("passed".into(), self.passed.into());
        let mut s = serde_json::to_string_pretty(&Value::Object(o)).unwrap_or_default();
        s.push('\n');
        s
    }

    /// Reads `theme.json`'s text for the theme in `folder`. Missing colours come from the
    /// built-in it names (Classic when it names none it knows) and mark the theme `filled`.
    pub fn from_json(folder: &str, text: &str) -> Result<Custom, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("theme.json is not readable: {e}"))?;
        let Value::Object(mut o) = v else { return Err("theme.json is not a JSON object".into()) };
        let based_on = builtin(o.get("based_on").and_then(Value::as_str).unwrap_or_default()).id;
        let mut palette = builtin(based_on).palette;
        let version = o.get("version").and_then(Value::as_u64).unwrap_or(0);
        let mut filled = false;
        let pal = o.get("palette").and_then(Value::as_object);
        for f in Field::ALL {
            match pal.and_then(|m| m.get(f.key())).and_then(Value::as_str).and_then(parse_hex) {
                Some(c) => palette.set(f, c),
                None => filled = true,
            }
        }
        if let Some(look) = o.get("look").and_then(Value::as_object) {
            if let Some(c) = look.get("corner").and_then(Value::as_u64) {
                palette.corner = c.min(MAX_CORNER as u64) as u8;
            }
            for (key, slot) in [("upper_headings", &mut palette.upper_headings), ("glow", &mut palette.glow), ("scanlines", &mut palette.scanlines)] {
                if let Some(b) = look.get(key).and_then(Value::as_bool) {
                    *slot = b;
                }
            }
        }
        let simple_obj = o.get("simple").and_then(Value::as_object);
        let pick = |k: &str| simple_obj.and_then(|m| m.get(k)).and_then(Value::as_str).and_then(parse_hex);
        let hand_picked = o
            .get("hand_picked")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).filter_map(Field::from_key).collect())
            .unwrap_or_default();
        let name = o.get("name").and_then(Value::as_str).map(str::trim).unwrap_or_default();
        // The shown name is the file's when it maps to this folder (a folder renamed by hand
        // keeps the folder's name, written back on the next save).
        let name = if !name.is_empty() && folder_name(name) == folder { name.to_string() } else { folder.to_string() };
        let c = Custom {
            folder: folder.to_string(),
            name,
            author: one_line(o.get("author").and_then(Value::as_str).unwrap_or_default(), MAX_AUTHOR),
            based_on,
            simple: o.get("mode").and_then(Value::as_str) != Some("advanced"),
            background: pick("background").unwrap_or(palette.bg),
            accent: pick("accent").unwrap_or(palette.gold),
            hand_picked,
            palette,
            filled: filled || version < FORMAT,
            version,
            passed: o.get("passed").and_then(Value::as_bool).unwrap_or(true),
            extra: Map::new(),
        };
        for k in ["version", "name", "author", "based_on", "mode", "simple", "hand_picked", "passed"] {
            o.remove(k);
        }
        // The palette and look objects stay in `extra` only for their unknown keys.
        for k in ["palette", "look"] {
            if let Some(Value::Object(m)) = o.get_mut(k) {
                let known: &[&str] = if k == "look" { &["corner", "upper_headings", "glow", "scanlines"] } else { &[] };
                m.retain(|key, _| !known.contains(&key.as_str()) && Field::from_key(key).is_none());
            }
        }
        Ok(Custom { extra: o, ..c })
    }
}

/// `#RRGGBB`.
pub fn hex(c: Color32) -> String {
    format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b())
}

/// `#RRGGBB` (case ignored, the `#` optional, spaces around trimmed).
pub fn parse_hex(s: &str) -> Option<Color32> {
    let s = s.trim();
    let s = s.strip_prefix('#').unwrap_or(s);
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let n = u32::from_str_radix(s, 16).ok()?;
    Some(Color32::from_rgb((n >> 16) as u8, (n >> 8) as u8, n as u8))
}

fn one_line(s: &str, max: usize) -> String {
    s.lines().next().unwrap_or_default().trim().chars().take(max).collect()
}

/// The folder a theme's name gives: characters a Windows folder name cannot hold, and a
/// trailing dot or space, become `-`.
pub fn folder_name(name: &str) -> String {
    let mut s: String = name.trim().chars().map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { '-' } else { c }).collect();
    // Trailing dots and spaces (one byte each) become `-`: Windows drops them.
    let n = s.len() - s.trim_end_matches(['.', ' ']).len();
    s.truncate(s.len() - n);
    s.push_str(&"-".repeat(n));
    s
}

fn reserved(folder: &str) -> bool {
    let stem = folder.split('.').next().unwrap_or_default().trim_end().to_ascii_uppercase();
    matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.as_bytes()[3].is_ascii_digit() && stem.as_bytes()[3] != b'0')
}

/// The folder for a theme named `name`, or why the name is refused. `taken` are the other
/// themes' folders (the theme's own is left out of it when renaming).
pub fn check_name(name: &str, taken: &[&str]) -> Result<String, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("Give the theme a name.".into());
    }
    if name.chars().count() > MAX_NAME {
        return Err(format!("A theme's name has at most {MAX_NAME} characters."));
    }
    if let Some(c) = name.chars().find(|c| ";#=[]".contains(*c)) {
        return Err(format!("A theme's name cannot hold \"{c}\"."));
    }
    if name.starts_with('.') {
        return Err("A theme's name cannot start with a dot.".into());
    }
    if THEMES.iter().any(|t| t.name.eq_ignore_ascii_case(name) || t.id.eq_ignore_ascii_case(name)) {
        return Err("That is a built-in theme's name.".into());
    }
    let folder = folder_name(name);
    if reserved(&folder) {
        return Err("Windows keeps that name for itself: pick another.".into());
    }
    if taken.iter().any(|t| t.to_lowercase() == folder.to_lowercase()) {
        return Err("Another theme has that name.".into());
    }
    Ok(folder)
}

/// A name for a new theme made from `base`: "<Built-in> custom", then "… 2" and on.
pub fn suggest_name(base: &str, taken: &[&str]) -> String {
    let first = format!("{base} custom");
    (1..1000)
        .map(|n| if n == 1 { first.clone() } else { format!("{first} {n}") })
        .find(|n| check_name(n, taken).is_ok())
        .unwrap_or(first)
}

/// What `[Launcher] Theme` names.
#[derive(Debug, PartialEq)]
pub enum Lookup<'a> {
    Builtin(&'static crate::theme::Theme),
    Custom(&'a Custom),
    /// A custom theme that is not there (its folder as the INI spells it): Classic is shown
    /// and the INI is left as it is.
    Missing(String),
}

/// The theme `id` names: `custom:<folder>` (the folder compared ignoring case) or a built-in
/// (exact spelling; anything else is Classic).
pub fn lookup<'a>(customs: &'a [Custom], id: &str) -> Lookup<'a> {
    match id.strip_prefix(PREFIX) {
        Some(folder) => match customs.iter().find(|c| c.folder.to_lowercase() == folder.to_lowercase()) {
            Some(c) => Lookup::Custom(c),
            None => Lookup::Missing(folder.to_string()),
        },
        None => Lookup::Builtin(builtin(id)),
    }
}

/// `[Launcher] ThemeUpdateSeen` with the update popup for `folder` at this format recorded:
/// `folder@format` entries with `|` between them (a character no theme folder holds).
pub fn seen_with(seen: &str, folder: &str) -> String {
    let mark = format!("{folder}@{FORMAT}");
    let mut all: Vec<&str> = seen.split('|').filter(|s| !s.is_empty() && *s != mark).collect();
    all.push(&mark);
    all.join("|")
}

/// Whether the update popup for `folder` at this format was shown already.
pub fn seen_has(seen: &str, folder: &str) -> bool {
    let mark = format!("{folder}@{FORMAT}");
    seen.split('|').any(|s| s == mark)
}

/// What the theme editor says about files dropped on the launcher while it is open.
pub fn drop_line<'a>(names: impl IntoIterator<Item = &'a str>) -> &'static str {
    let picture = names.into_iter().any(|n| {
        let n = n.to_lowercase();
        [".png", ".jpg", ".jpeg", ".webp"].iter().any(|e| n.ends_with(e))
    });
    if picture { "Pictures come in a later version." } else { "Close the theme editor to install mods." }
}

/// `<home>/themes`.
pub fn dir(home: &Path) -> PathBuf {
    home.join("themes")
}

/// The themes in `themes` (a missing folder holds none), by folder name ignoring case, and a
/// line for each folder skipped. With `at_start`, leftovers of cut-short saves are removed.
pub fn scan(themes: &Path, at_start: bool) -> (Vec<Custom>, Vec<String>) {
    let mut found = Vec::new();
    let mut notes = Vec::new();
    let Ok(entries) = std::fs::read_dir(themes) else { return (found, notes) };
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    for e in entries.flatten() {
        let Ok(name) = e.file_name().into_string() else { continue };
        let path = e.path();
        if !path.is_dir() {
            continue;
        }
        if name.starts_with(STAGING) && at_start {
            let _ = std::fs::remove_dir_all(&path);
        }
        if name.starts_with('.') {
            continue;
        }
        dirs.push((name, path));
    }
    dirs.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()).then(a.0.cmp(&b.0)));
    for (folder, path) in dirs {
        if found.iter().any(|c: &Custom| c.folder.to_lowercase() == folder.to_lowercase()) {
            notes.push(format!("Theme folder \"{folder}\" was skipped: another has the same name."));
            continue;
        }
        let file = path.join(FILE);
        match read_capped(&file).and_then(|t| Custom::from_json(&folder, &t)) {
            Ok(c) => found.push(c),
            Err(e) if file.exists() => notes.push(format!("Theme \"{folder}\" was skipped: {e}")),
            Err(_) => {}
        }
    }
    (found, notes)
}

fn read_capped(file: &Path) -> Result<String, String> {
    let len = std::fs::metadata(file).map_err(|e| e.to_string())?.len();
    if len > MAX_FILE {
        return Err(format!("theme.json is over {} KB", MAX_FILE / 1024));
    }
    std::fs::read_to_string(file).map_err(|e| e.to_string())
}

/// Writes `theme` into `themes/<theme.folder>`: a new theme through a staging folder and one
/// rename, so a cut-short save leaves no half theme; an existing one file by file.
pub fn save(themes: &Path, theme: &Custom) -> Result<(), String> {
    let dest = themes.join(&theme.folder);
    let text = theme.to_json();
    if dest.is_dir() {
        return fnv_install::write_whole(&dest.join(FILE), text.as_bytes()).map_err(|e| e.to_string());
    }
    std::fs::create_dir_all(themes).map_err(|e| format!("{}: {e}", themes.display()))?;
    let staging = themes.join(format!("{STAGING}{}", uuid::Uuid::new_v4().simple()));
    let made = std::fs::create_dir(&staging)
        .map_err(|e| e.to_string())
        .and_then(|_| fnv_install::write_whole(&staging.join(FILE), text.as_bytes()).map_err(|e| e.to_string()))
        .and_then(|_| std::fs::rename(&staging, &dest).map_err(|e| e.to_string()));
    if made.is_err() {
        let _ = std::fs::remove_dir_all(&staging);
    }
    made
}

/// Renames a theme's folder (a name change on Save & Apply).
pub fn rename(themes: &Path, from: &str, to: &str) -> Result<(), String> {
    if from == to {
        return Ok(());
    }
    let (a, b) = (themes.join(from), themes.join(to));
    if b.exists() && from.to_lowercase() != to.to_lowercase() {
        return Err("Another theme has that name.".into());
    }
    std::fs::rename(&a, &b).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_ini_ids() {
        let mut t = Custom::new("Hot Pink", "mojave", builtin("mojave").palette);
        t.folder = "Hot Pink".into();
        let all = [t.clone()];
        assert_eq!(lookup(&all, &t.id()), Lookup::Custom(&all[0]));
        assert_eq!(lookup(&all, "custom:hot pink"), Lookup::Custom(&all[0]));
        assert_eq!(lookup(&all, "custom:Gone"), Lookup::Missing("Gone".into()));
        assert_eq!(lookup(&all, "phosphor"), Lookup::Builtin(&THEMES[2]));
        assert_eq!(lookup(&all, "Hot Pink"), Lookup::Builtin(&THEMES[0]));
        assert_eq!(lookup(&all, ""), Lookup::Builtin(&THEMES[0]));
        // The INI keeps what Save & Apply writes.
        let ini = fnv_install::ini_set("", "Launcher", "Theme", &t.id());
        assert_eq!(fnv_install::ini_get(&ini, "Launcher", "Theme").as_deref(), Some("custom:Hot Pink"));
    }

    #[test]
    fn popup_seen_once_per_format() {
        assert!(!seen_has("", "A"));
        let s = seen_with("", "A");
        assert!(seen_has(&s, "A") && !seen_has(&s, "B"));
        let s = seen_with(&s, "B");
        assert_eq!(seen_with(&s, "A"), format!("B@{FORMAT}|A@{FORMAT}"));
        assert!(!seen_has("A@0", "A"));
    }

    #[test]
    fn drops_while_editing() {
        assert_eq!(drop_line(["/x/wallpaper.PNG"]), "Pictures come in a later version.");
        assert_eq!(drop_line(["a.zip", "b.webp"]), "Pictures come in a later version.");
        assert_eq!(drop_line(["mod.7z"]), "Close the theme editor to install mods.");
        assert_eq!(drop_line([]), "Close the theme editor to install mods.");
    }

    #[test]
    fn hex_round_trip() {
        for c in [Color32::BLACK, Color32::from_rgb(0xFF, 0x69, 0xB4), Color32::from_rgb(1, 2, 3)] {
            assert_eq!(parse_hex(&hex(c)), Some(c));
        }
        assert_eq!(parse_hex("ff69b4"), Some(Color32::from_rgb(0xFF, 0x69, 0xB4)));
        for bad in ["", "#FFF", "#GG0000", "#FF69B4FF", "red"] {
            assert_eq!(parse_hex(bad), None, "{bad}");
        }
    }

    #[test]
    fn names() {
        assert_eq!(check_name("Hot Pink", &[]), Ok("Hot Pink".into()));
        assert_eq!(check_name("  Hot Pink ", &[]), Ok("Hot Pink".into()));
        assert_eq!(check_name("a/b:c", &[]), Ok("a-b-c".into()));
        assert_eq!(check_name("trailing.", &[]), Ok("trailing-".into()));
        for bad in ["", "   ", "a;b", "a#b", "a=b", "[x]", ".hidden", "classic", "Mojave Amber", "PHOSPHOR", "con", "Nul.txt", "COM1", "lpt9", &"x".repeat(41)] {
            assert!(check_name(bad, &[]).is_err(), "{bad}");
        }
        assert!(check_name("COM0", &[]).is_ok());
        assert!(check_name("Console", &[]).is_ok());
        assert!(check_name(&"x".repeat(40), &[]).is_ok());
        assert!(check_name("hot pink", &["Hot Pink"]).is_err());
        assert!(check_name("a/b", &["a-b"]).is_err());
        assert_eq!(suggest_name("Classic", &[]), "Classic custom");
        assert_eq!(suggest_name("Classic", &["classic custom", "Classic custom 2"]), "Classic custom 3");
    }

    #[test]
    fn json_round_trip_keeps_unknown_fields() {
        let mut t = Custom::new("Hot Pink", "mojave", builtin("mojave").palette);
        t.folder = "Hot Pink".into();
        t.author = "someone".into();
        t.hand_picked.insert(Field::Text);
        t.palette.bg = Color32::from_rgb(0xFF, 0x69, 0xB4);
        t.palette.corner = 9;
        let mut v: Value = serde_json::from_str(&t.to_json()).unwrap();
        v["future"] = "kept".into();
        v["palette"]["future_colour"] = "#010203".into();
        v["look"]["future_switch"] = true.into();
        let back = Custom::from_json("Hot Pink", &v.to_string()).unwrap();
        assert_eq!(back.palette, t.palette);
        assert_eq!(back.hand_picked, t.hand_picked);
        assert_eq!((back.name.as_str(), back.author.as_str(), back.based_on), ("Hot Pink", "someone", "mojave"));
        assert!(!back.filled);
        let again: Value = serde_json::from_str(&back.to_json()).unwrap();
        assert_eq!(again["future"], "kept");
        assert_eq!(again["palette"]["future_colour"], "#010203");
        assert_eq!(again["look"]["future_switch"], true);
        assert_eq!(again["palette"]["bg"], "#FF69B4");
    }

    #[test]
    fn missing_fields_come_from_the_base() {
        let t = Custom::from_json("Old", r##"{"version":0,"based_on":"phosphor","palette":{"bg":"#101010"},"look":{"corner":99}}"##).unwrap();
        assert!(t.filled);
        assert_eq!(t.palette.bg, Color32::from_rgb(0x10, 0x10, 0x10));
        assert_eq!(t.palette.gold, builtin("phosphor").palette.gold);
        assert_eq!(t.palette.corner, MAX_CORNER);
        // A folder renamed by hand: the folder is the name.
        let t = Custom::from_json("Renamed", r#"{"name":"Original"}"#).unwrap();
        assert_eq!((t.name.as_str(), t.based_on), ("Renamed", "classic"));
        assert!(Custom::from_json("x", "[1]").is_err());
        assert!(Custom::from_json("x", "{").is_err());
    }

    /// Screenshot aid: `NVF_THEME_SAMPLES=<home>/themes cargo test -p nvf-launcher --lib
    /// write_sample_themes -- --ignored` writes four themes to look at with
    /// `NVF_LAUNCHER_SHOT`: hot pink, a light one, an unreadable one and one from an older format.
    #[test]
    #[ignore]
    fn write_sample_themes() {
        let Some(dir) = std::env::var_os("NVF_THEME_SAMPLES").map(PathBuf::from) else { return };
        let simple = |name: &str, base: &'static str, bg: Color32, accent: Color32| {
            let mut t = Custom::new(name, base, builtin(base).palette);
            t.folder = folder_name(name);
            t.background = bg;
            t.accent = accent;
            t.palette = t.simple_palette().0;
            t
        };
        let pink = simple("Hot Pink", "classic", Color32::from_rgb(0xFF, 0x69, 0xB4), Color32::from_rgb(0x7A, 0x1F, 0xA2));
        let light = simple("Paper", "mojave", Color32::from_rgb(0xF4, 0xF1, 0xE8), Color32::from_rgb(0x1F, 0x5F, 0xA8));
        let mut flat = Custom::new("Unreadable", "phosphor", builtin("phosphor").palette);
        flat.folder = "Unreadable".into();
        flat.simple = false;
        flat.palette.text = flat.palette.bg;
        flat.palette.weak = flat.palette.bg;
        flat.passed = false;
        for t in [&pink, &light, &flat] {
            save(&dir, t).unwrap();
        }
        let old = dir.join("Older");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join(FILE), r##"{"version":0,"name":"Older","based_on":"classic","palette":{"bg":"#202830"}}"##).unwrap();
    }

    #[test]
    fn scan_save_and_rename() {
        let root = std::env::temp_dir().join(format!("nvf-themes-{}", uuid::Uuid::new_v4().simple()));
        let themes = dir(&root);
        assert!(scan(&themes, true).0.is_empty());
        let mut t = Custom::new("Hot Pink", "classic", builtin("classic").palette);
        t.folder = check_name(&t.name, &[]).unwrap();
        save(&themes, &t).unwrap();
        std::fs::create_dir_all(themes.join(".staging-left")).unwrap();
        std::fs::create_dir_all(themes.join("broken")).unwrap();
        std::fs::write(themes.join("broken").join(FILE), "{").unwrap();
        std::fs::create_dir_all(themes.join("big")).unwrap();
        std::fs::write(themes.join("big").join(FILE), " ".repeat(MAX_FILE as usize + 1)).unwrap();
        let (found, notes) = scan(&themes, true);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "Hot Pink");
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!(!themes.join(".staging-left").exists());
        t.palette.text = Color32::WHITE;
        save(&themes, &t).unwrap();
        rename(&themes, "Hot Pink", "Pinker").unwrap();
        let (found, _) = scan(&themes, false);
        assert!(found.iter().any(|c| c.folder == "Pinker"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
