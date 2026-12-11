//! Play-session ownership of the code-mod host (code-mods.md §9–10).

use bevy::prelude::*;
pub use fnv_codemod as host_api;
use fnv_codemod::{Discovery, DiscoveryOptions, GameTime, Host, PinnedPackage, Plan, Settings};
use fnv_game::{functions::codemod::ParamKind, game::RunCtx, Game};
use fnv_install::EngineHome;
use fnv_save::CodeModSaveState;
use fnv_script::vm::{number_text, Value, XVal};
use fnv_sim::FormId;
use fnv_vfs::Vfs;
use semver::Version;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

/// Pass a value already computed by the live engine through the M3a hook chain.
pub(crate) fn hook(
    script: Option<&mut crate::script::ScriptState>,
    sim: &mut crate::sim::SimState,
    hook: fnv_game::code_mod::Hook,
    original: f32,
) -> f32 {
    let Some(rt) = script
        .and_then(|state| state.rt.as_mut())
        .filter(|rt| rt.codemods.as_ref().is_some_and(|mods| mods.host.is_some()))
    else {
        return original;
    };
    let base = f64::from(original);
    let result = crate::script::with_world(rt, sim, |rt| rt.game.code_mod_hook(hook, base));
    if result.to_bits() == base.to_bits() {
        original
    } else {
        result as f32
    }
}

mod preferences;
mod ui_xml;
pub(crate) use preferences::display as config_value_text;
pub(crate) use ui_xml::MenuSource;

type Records = BTreeMap<String, CodeModSaveState>;

#[derive(Default)]
pub(crate) struct Saved {
    pub records: Records,
    pub versions: Vec<(String, String)>,
}

/// Startup plan made using the same mounted Data and plugins as the game.
#[derive(Resource)]
pub struct Launch {
    discovery: Discovery,
    plan: Plan,
    vfs: Arc<Vfs>,
    options: DiscoveryOptions,
    home: Option<preferences::Home>,
    legacy: Settings,
    ini: preferences::Ini,
    order: Vec<String>,
    plugins: Vec<String>,
    schemas: BTreeMap<String, fnv_codemod::ConfigSchema>,
    visual: Option<Arc<dyn host_api::VisualHost>>,
}

impl Launch {
    pub fn discover(
        home: Option<&EngineHome>,
        vfs: Arc<Vfs>,
        plugins: &[String],
        dev_folder: Option<&Path>,
    ) -> Option<Self> {
        let root = home.map(|home| home.root.as_path());
        let legacy = match root.map(Settings::read).transpose() {
            Ok(settings) => settings.unwrap_or_default(),
            Err(error) => {
                warn!("codemod[host]: could not read settings: {error:#}");
                return None;
            }
        };
        let dev_folder = dev_folder.and_then(|folder| match std::path::absolute(folder) {
            Ok(folder) => Some(folder),
            Err(error) => {
                warn!("codemod[dev]: could not resolve package folder: {error}");
                None
            }
        });
        let options = DiscoveryOptions {
            no_codemods: false,
            dev_override: dev_folder.clone(),
        };
        let found = fnv_codemod::discover_with_home(root, Some(&vfs), &options).or_else(|error| {
            if options.dev_override.is_none() {
                return Err(error);
            }
            warn!("codemod[dev]: {error:#}");
            fnv_codemod::discover_with_home(root, Some(&vfs), &DiscoveryOptions::default())
        });
        let discovery = match found {
            Ok(discovery) => discovery,
            Err(error) => {
                warn!("codemod[host]: discovery failed: {error:#}");
                return None;
            }
        };
        if discovery.packages.is_empty() {
            return None;
        }
        let order = root
            .map(Plan::read_order)
            .transpose()
            .unwrap_or_else(|error| {
                warn!("codemod[host]: could not read load order: {error:#}");
                None
            });
        let home = root.and_then(|path| match preferences::Home::open(path) {
            Ok(home) => Some(home),
            Err(error) => {
                warn!("codemod[host]: could not anchor settings directory: {error}");
                None
            }
        });
        let ini = home
            .as_ref()
            .map_or_else(preferences::Ini::default, |home| {
                home.read().unwrap_or_else(|error| {
                    warn!("codemod[host]: could not read codemods.ini: {error}");
                    preferences::Ini::default()
                })
            });
        let schemas = discovery
            .packages
            .iter()
            .filter_map(|(id, package)| {
                if !package.manifest.permissions.contains("config") {
                    return None;
                }
                match package.config_schema() {
                    Ok(schema) => Some((id.clone(), schema)),
                    Err(error) => {
                        warn!("codemod[{id}]: could not read config.toml: {error:#}");
                        None
                    }
                }
            })
            .collect();
        let mut launch = Self {
            discovery,
            plan: Plan::default(),
            vfs,
            options,
            home,
            legacy,
            ini,
            order: order.unwrap_or_default(),
            plugins: plugins.to_vec(),
            schemas,
            visual: None,
        };
        launch.resolve();
        Some(launch)
    }

    /// Load order and frame budget when the plan includes a visual guest.
    pub fn visual_plan(&self) -> Option<(&[String], Duration)> {
        self.plan
            .order
            .iter()
            .any(|id| {
                self.discovery.packages[id]
                    .manifest
                    .permissions
                    .contains("visual.bones")
            })
            .then_some((&self.plan.order, self.legacy.visual_budget()))
    }

    /// The engine supplies the render adapter before the play session starts.
    pub fn set_visual_host(&mut self, visual: Arc<dyn host_api::VisualHost>) {
        self.visual = Some(visual);
    }

    fn resolve(&mut self) {
        let mods = self
            .discovery
            .packages
            .keys()
            .map(|id| (id.clone(), self.enabled(id)))
            .collect();
        let settings = Settings {
            mods,
            enabled: self.legacy.enabled,
            visual_budget_ms: self.legacy.visual_budget_ms,
        };
        self.plan = fnv_codemod::resolve(
            &self.discovery,
            &settings,
            &self.options,
            &self.order,
            &self.plugins,
        );
        if settings.enabled {
            for (id, reason) in &mut self.plan.disabled {
                if settings.mods.get(id) == Some(&false) {
                    *reason = "off in codemods.ini or permissions have not been approved".into();
                }
            }
        }
    }

    pub(crate) fn packages(&self) -> impl Iterator<Item = (&str, &fnv_codemod::Package)> {
        self.discovery
            .packages
            .iter()
            .map(|(id, package)| (id.as_str(), package))
    }

    pub(crate) fn enabled(&self, id: &str) -> bool {
        let Some(package) = self.discovery.packages.get(id) else {
            return false;
        };
        self.legacy.enabled
            && (self.discovery.dev_id() == Some(id)
                || self.ini.enabled(id, &permissions(package)))
    }

    pub(crate) fn can_toggle(&self, id: &str) -> bool {
        self.home.is_some() && self.legacy.enabled && self.discovery.dev_id() != Some(id)
    }

    pub(crate) fn can_configure(&self, id: &str) -> bool {
        self.home.is_some()
            && self.enabled(id)
            && self.discovery.packages[id]
                .manifest
                .permissions
                .contains("config")
    }

    pub(crate) fn disabled_reason(&self, id: &str) -> Option<&str> {
        self.enabled(id)
            .then(|| self.plan.disabled.get(id).map(String::as_str))
            .flatten()
    }

    pub(crate) fn schema(&self, id: &str) -> Option<&fnv_codemod::ConfigSchema> {
        self.schemas.get(id)
    }

    pub(crate) fn configurable_value(
        &self,
        id: &str,
        key: &str,
        row: &fnv_codemod::ConfigKey,
    ) -> String {
        self.ini.value(id, key, row)
    }

    pub(crate) fn set_enabled(&mut self, id: &str, approved: Option<&str>) -> std::io::Result<()> {
        if !self.can_toggle(id) {
            return Err(std::io::Error::other("code mod cannot be toggled"));
        }
        let package = self
            .discovery
            .packages
            .get(id)
            .ok_or_else(|| std::io::Error::other("unknown code mod"))?;
        if approved.is_some_and(|summary| summary != permissions(package)) {
            return Err(std::io::Error::other("code-mod permissions changed"));
        }
        self.ini =
            preferences::Ini::enable(self.home.as_ref().expect("settings home"), id, approved)?;
        self.resolve();
        Ok(())
    }

    fn set_config(&mut self, id: &str, key: &str, text: &str) -> std::io::Result<PathBuf> {
        if !self.can_configure(id) {
            return Err(std::io::Error::other(
                "code mod is disabled or has no settings home",
            ));
        }
        let value = self
            .schema(id)
            .and_then(|schema| schema.keys.get(key))
            .and_then(|row| preferences::validated_text(row, text))
            .ok_or_else(|| std::io::Error::other("invalid code-mod setting value"))?;
        let home = self.home.as_ref().expect("settings home");
        self.ini = home.edit(&[(id, key, &value)])?;
        Ok(home.path.clone())
    }

    pub(crate) fn xml(&self) -> Vec<(&str, Vec<fnv_codemod::UiXml>)> {
        self.plan
            .order
            .iter()
            .filter_map(|id| match self.discovery.packages[id].ui_xml() {
                Ok(files) if !files.is_empty() => Some((id.as_str(), files)),
                Ok(_) => None,
                Err(error) => {
                    warn!("codemod[{id}]: could not read UI XML: {error:#}");
                    None
                }
            })
            .collect()
    }
}

pub(crate) fn permissions(package: &fnv_codemod::Package) -> String {
    package
        .manifest
        .permissions
        .iter()
        .cloned()
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn change_config(
    world: &mut World,
    id: &str,
    key: &str,
    text: &str,
) -> std::io::Result<()> {
    let home = world.resource_mut::<Launch>().set_config(id, key, text)?;
    if world.contains_resource::<crate::sim::SimState>() {
        world.resource_scope(|world, mut sim: Mut<crate::sim::SimState>| {
            if let Some(rt) = world
                .get_resource_mut::<crate::script::ScriptState>()
                .and_then(|state| state.into_inner().rt.as_mut())
            {
                crate::script::with_world(rt, &mut sim, |rt| {
                    if let Some(host) = rt.codemods.as_ref().and_then(|mods| mods.host.as_ref()) {
                        host.lock()
                            .unwrap()
                            .reload_config(&home, Some(&mut rt.game));
                    }
                });
            }
        });
    }
    Ok(())
}

/// The current play session's host, for the engine's render stage.
pub fn visual_host(script: &crate::script::ScriptState) -> Option<Arc<Mutex<Host>>> {
    script.rt.as_ref()?.codemods.as_deref()?.host.clone()
}

enum PlannedState {
    Enabled,
    Disabled(String),
    Faulted(String),
}

struct ModStatus {
    version: Version,
    state: PlannedState,
}

pub(crate) struct Session {
    host: Option<Arc<Mutex<Host>>>,
    parked: Records,
    status: BTreeMap<String, ModStatus>,
    dev: Option<(String, PinnedPackage)>,
    engine_frame: Option<u32>,
}

impl Session {
    pub(crate) fn start(
        launch: Option<&Launch>,
        saved: Saved,
        game: &mut Game<'_>,
    ) -> Option<Box<Self>> {
        if launch.is_none() && saved.records.is_empty() && saved.versions.is_empty() {
            return None;
        }
        let mut session = Box::new(Self {
            host: None,
            parked: saved.records,
            status: BTreeMap::new(),
            dev: None,
            engine_frame: None,
        });
        if let Some(launch) = launch {
            for (id, package) in &launch.discovery.packages {
                let state = launch
                    .plan
                    .disabled
                    .get(id)
                    .map_or(PlannedState::Enabled, |reason| {
                        PlannedState::Disabled(reason.clone())
                    });
                session.status.insert(
                    id.clone(),
                    ModStatus {
                        version: package.manifest.version.clone(),
                        state,
                    },
                );
            }
            if let Some(id) = launch.discovery.dev_id() {
                if launch.plan.order.iter().any(|planned| planned == id) {
                    session.dev = launch
                        .options.dev_override
                        .clone()
                        .map(|folder| (id.to_owned(), launch.discovery.packages[id].pin(folder)));
                }
            }
            if !launch.plan.order.is_empty() {
                match Host::new(None, game.world.config().seed, Duration::ZERO) {
                    Ok(mut host) => {
                        if let Some(adapter) = &launch.visual {
                            host.set_visual_host(Arc::clone(adapter))
                                .expect("fresh code-mod host has no guests");
                        }
                        host.begin_frame(game_time(game, &game.world));
                        match host.restore(session.parked.clone()) {
                            Ok(()) => {
                                session.parked.clear();
                                let host = Arc::new(Mutex::new(host));
                                Host::attach_to_game(Arc::clone(&host), game);
                                {
                                    let mut runtime = host.lock().unwrap();
                                    for (id, error) in runtime.load_plan_in_game(
                                        &launch.discovery,
                                        &launch.plan,
                                        Some(&launch.vfs),
                                        game,
                                    ) {
                                        session.status.get_mut(&id).expect("planned package").state =
                                            PlannedState::Faulted(error);
                                    }
                                }
                                session.host = Some(host);
                            }
                            Err(error) => {
                                warn!(
                                    "codemod[host]: could not restore code-mod records: {error:#}"
                                );
                            }
                        }
                    }
                    Err(error) => warn!("codemod[host]: initialization failed: {error:#}"),
                }
            }
        }
        let notices = save_warnings(&saved.versions, |id| session.loaded_version(id));
        for notice in notices {
            warn!("{notice}");
        }
        Some(session)
    }

    fn loaded_version(&self, id: &str) -> Option<&Version> {
        let host = self.host.as_ref()?.lock().unwrap();
        if !host.gameplay_active(id) {
            return None;
        }
        self.status.get(id).map(|status| &status.version)
    }

    pub(crate) fn game_loaded(&self, game: &mut Game<'_>) {
        if let Some(host) = &self.host {
            host.lock().unwrap().game_loaded(game);
            game.code_mod_game_loaded();
        }
    }

    pub(crate) fn snapshot(&self) -> Records {
        self.host.as_ref().map_or_else(
            || self.parked.clone(),
            |host| host.lock().unwrap().snapshot(),
        )
    }

    pub(crate) fn begin_frame(&mut self, game: &Game<'_>, world: &fnv_sim::World<'_>, frame: Option<u32>) {
        if let Some(host) = &self.host {
            let mut host = host.lock().unwrap();
            let time = game_time(game, world);
            if let Some(frame) = frame {
                host.begin_engine_frame(time, frame);
            } else {
                host.begin_frame(time);
            }
            self.engine_frame = frame;
        }
    }

    pub(crate) fn tick(&self, game: &mut Game<'_>) {
        if let Some(host) = &self.host {
            host.lock().unwrap().gameplay_frame(game);
        }
    }

    fn list(&self) -> Vec<String> {
        let host = self.host.as_ref().map(|host| host.lock().unwrap());
        let times: BTreeMap<_, _> = host
            .iter()
            .flat_map(|host| host.last_frame_times())
            .collect();
        self.status
            .iter()
            .map(|(id, status)| {
                let state = match &status.state {
                    PlannedState::Disabled(reason) => format!("disabled ({reason})"),
                    PlannedState::Faulted(error) => format!("faulted ({error})"),
                    PlannedState::Enabled
                        if host.as_ref().is_some_and(|host| host.gameplay_active(id)) =>
                    {
                        "loaded".into()
                    }
                    PlannedState::Enabled => "faulted".into(),
                };
                let ms = times
                    .get(id.as_str())
                    .map_or(0.0, |time| time.as_secs_f64() * 1000.0);
                format!(
                    "codemod[{id}]: {} {state}, {ms:.3} ms last frame",
                    status.version
                )
            })
            .collect()
    }

    fn reload(&mut self, id: &str, game: &mut Game<'_>) -> Result<String, String> {
        let Some((dev_id, pinned)) = &self.dev else {
            return Err(format!(
                "codemod[{id}]: reload requires --codemod for this mod"
            ));
        };
        if dev_id != id {
            return Err(format!(
                "codemod[{id}]: reload is available only for the --codemod package"
            ));
        }
        let host = self
            .host
            .as_ref()
            .ok_or_else(|| format!("codemod[{id}]: host unavailable"))?;
        let package =
            pinned.reopen().map_err(|e| format!("codemod[{id}]: reload failed: {e:#}"))?;
        if package.manifest.id != id {
            return Err(format!(
                "codemod[{id}]: reload failed: package ID changed to {}",
                package.manifest.id
            ));
        }
        let mut host = host.lock().unwrap();
        let status = self.status.get_mut(id).expect("dev package");
        match host.reload_in_game(&package, game) {
            Ok(()) => {
                status.version = package.manifest.version;
                status.state = PlannedState::Enabled;
                Ok(format!("codemod[{id}]: reloaded {}", status.version))
            }
            Err(e) => {
                let error = format!("{e:#}");
                if !host.gameplay_active(id) {
                    status.version = package.manifest.version;
                    status.state = PlannedState::Faulted(error.clone());
                }
                Err(format!("codemod[{id}]: reload failed: {error}"))
            }
        }
    }

    pub(crate) fn call(
        &self,
        game: &mut Game<'_>,
        name: &str,
        words: &[String],
        on: Option<FormId>,
    ) -> Option<Result<String, String>> {
        let host = self.host.as_ref()?.lock().unwrap();
        let (id, signature) = host.function_signature(game, name)?;
        let id = id.to_owned();
        let result = parse_args(game, words, signature);
        // The VM dispatch itself acquires the host lock.
        drop(host);
        Some(
            result
                .and_then(|args| {
                    let ctx = RunCtx {
                        self_ref: on,
                        ..Default::default()
                    };
                    let value = game.run_function(
                        &XVal::Str(name.into()),
                        on.map(|id| Value::Ref(id.0)),
                        args,
                        None,
                        ctx,
                    )?;
                    let shown = match value {
                        XVal::Num(n) => number_text(n),
                        XVal::Ref(0) => "none".into(),
                        XVal::Ref(r) => format!("{} {}", FormId(r), game.data.name(FormId(r))),
                        XVal::Str(text) => format!("{text:?}"),
                        XVal::Array(id) => format!("array #{id}"),
                    };
                    Ok(format!("codemod[{id}]: {name} >> {shown}"))
                })
                .map_err(|error| format!("codemod[{id}]: {name}: {error}")),
        )
    }
}

fn parse_args(
    game: &Game<'_>,
    words: &[String],
    signature: &fnv_game::functions::codemod::Signature,
) -> Result<Vec<XVal>, String> {
    if words.len() > signature.params.len() {
        return Err("too many arguments".into());
    }
    words
        .iter()
        .zip(&signature.params)
        .map(|(word, param)| {
            let quoted = word
                .strip_prefix('"')
                .and_then(|text| text.strip_suffix('"'));
            let text = quoted.unwrap_or(word);
            let form = || {
                fnv_game::runner::resolve(game, text)
                    .ok()
                    .or_else(|| crate::console::parse_form_id(text))
                    .map(|id| XVal::Ref(id.0))
            };
            let number = || text.parse::<f64>().ok().map(XVal::Num);
            let value = match param.kind {
                _ if param.optional && quoted.is_none() && text.eq_ignore_ascii_case("none") => {
                    Some(XVal::Ref(0))
                }
                ParamKind::Int | ParamKind::Number => number(),
                ParamKind::Form | ParamKind::Ref => form(),
                ParamKind::Text | ParamKind::ActorValue => Some(XVal::Str(text.into())),
                ParamKind::Any if quoted.is_some() => Some(XVal::Str(text.into())),
                ParamKind::Any => number()
                    .or_else(form)
                    .or_else(|| Some(XVal::Str(text.into()))),
            };
            value.ok_or_else(|| format!("invalid argument {}", param.name))
        })
        .collect()
}

fn game_time(game: &Game<'_>, world: &fnv_sim::World<'_>) -> GameTime {
    let calendar = world.calendar().ok();
    GameTime {
        frame: game.frame,
        game_days_passed: calendar
            .as_ref()
            .map_or(0.0, |calendar| f64::from(calendar.days_passed)),
        game_hour: calendar.map_or(0.0, |calendar| calendar.hour),
        time_scale: world.time_scale().unwrap_or(0.0) as f32,
        in_menu_mode: game.in_menu(),
    }
}

/// Compare save metadata against the live session, or the enabled plan on the title screen.
pub(crate) fn load_menu_warnings(
    script: Option<&crate::script::ScriptState>,
    launch: Option<&Launch>,
    header: &fnv_save::SaveHeader,
) -> Vec<String> {
    if let Some(rt) = script.and_then(|script| script.rt.as_ref()) {
        return save_warnings(&header.codemods, |id| rt.codemods.as_deref()?.loaded_version(id));
    }
    save_warnings(&header.codemods, |id| {
        let launch = launch?;
        if !launch.plan.order.iter().any(|enabled| enabled == id) {
            return None;
        }
        launch.discovery.packages.get(id).map(|package| &package.manifest.version)
    })
}

fn save_warnings<'a>(
    versions: &[(String, String)],
    mut loaded: impl FnMut(&str) -> Option<&'a Version>,
) -> Vec<String> {
    versions
        .iter()
        .filter_map(|(id, version)| match loaded(id) {
            None => Some(format!(
                "codemod[{id}]: save used {version}, but the mod is missing or inactive"
            )),
            Some(current)
                if Version::parse(version)
                    .is_ok_and(|saved| current.cmp_precedence(&saved).is_lt()) =>
            {
                Some(format!(
                    "codemod[{id}]: save used {version}, but loaded version {current} is older"
                ))
            }
            Some(_) => None,
        })
        .collect()
}

pub(crate) fn console_command(
    rt: &mut crate::script::Runtime,
    word: &str,
    args: &[String],
) -> Option<Vec<String>> {
    if word.eq_ignore_ascii_case("codemods") {
        let mut lines = rt.codemods.as_deref().map_or_else(Vec::new, Session::list);
        if lines.is_empty() {
            lines.push("codemod[host]: no code mods available".into());
        }
        return Some(lines);
    }
    if word.eq_ignore_ascii_case("codemod") {
        let [verb, id] = args else {
            return Some(vec!["codemod[host]: usage: codemod reload <id>".into()]);
        };
        if !verb.eq_ignore_ascii_case("reload") {
            return Some(vec!["codemod[host]: usage: codemod reload <id>".into()]);
        }
        let result = match rt.codemods.as_deref_mut() {
            Some(session) => session.reload(id, &mut rt.game),
            None => Err(format!(
                "codemod[{id}]: reload requires --codemod for this mod"
            )),
        };
        return Some(vec![result.unwrap_or_else(|error| error)]);
    }
    None
}

pub(crate) fn schedule_frame_begin(app: &mut App) {
    app.add_systems(PreUpdate, begin_frame);
}

/// Roll over before gameplay systems in Update can invoke inline hooks.
fn begin_frame(
    mut script: ResMut<crate::script::ScriptState>,
    sim: Res<crate::sim::SimState>,
    frame: Option<Res<bevy::diagnostic::FrameCount>>,
) {
    if let Some(rt) = script.rt.as_mut() {
        if let Some(mods) = rt.codemods.as_deref_mut() {
            mods.begin_frame(&rt.game, &sim.world, frame.as_deref().map(|frame| frame.0));
        }
    }
}

pub fn frame_times(script: &crate::script::ScriptState, frame: u32) -> BTreeMap<String, u64> {
    let Some(session) = script.rt.as_ref().and_then(|rt| rt.codemods.as_deref()) else {
        return BTreeMap::new();
    };
    if session.engine_frame != Some(frame) {
        return BTreeMap::new();
    }
    let Some(host) = &session.host else {
        return BTreeMap::new();
    };
    host.lock()
        .unwrap()
        .frame_times()
        .map(|(id, time)| {
            (
                id.to_owned(),
                time.as_nanos().try_into().unwrap_or(u64::MAX),
            )
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
pub(crate) mod m3b_tests;
