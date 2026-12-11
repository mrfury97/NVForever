use super::*;
use crate::codemods::{
    tests::{console, fixture, open_dev},
    Saved, Session,
};
use fnv_install::EngineHome;
use fnv_save::{CodeModRngState, CodeModSaveState};
use std::{io, path::Path};
use tracing_subscriber::util::SubscriberInitExt;

fn play_world(dir: &Path) -> World {
    let play = crate::script_draw::tests::play_over(&[]);
    let mut world = World::new();
    world.insert_resource(ScriptState::over_plugins(play.lo.plugins));
    world.insert_resource(SimState::new(play.lo, play.schema, play.index));
    world.insert_resource(play);
    world.insert_resource(SaveConfig::with_dir(Some(dir.to_owned())));
    world.init_resource::<SaveHooks>();
    world.init_resource::<SaveWrites>();
    world
}

fn write_now(world: &mut World, name: &str, plugins: &[PluginEntry]) -> PathBuf {
    save_now(
        world,
        &SaveRequest {
            name: name.into(),
            kind: SaveKind::Manual,
        },
    )
    .unwrap();
    let mut queued = world.resource_mut::<SaveWrites>().waiting.pop().unwrap();
    queued.header.plugins = plugins.to_vec();
    fnv_save::write(
        &queued.path,
        &queued.header,
        &[],
        &queued.body.into_bytes().unwrap(),
        false,
    )
    .unwrap();
    queued.path
}

#[test]
#[ignore = "run with NVF_M3A_COMPONENT pointing to the compiled M3a fixture"]
fn gameplay_lifecycle_events_round_trip_through_the_code_mod_save_sidecar() {
    let component = std::env::var_os("NVF_M3A_COMPONENT").expect("compiled M3a fixture");
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("guest");
    std::fs::create_dir(&folder).unwrap();
    std::fs::copy(component, folder.join("mod.wasm")).unwrap();
    let manifest = r#"id = "lifecycle-budget"
name = "Lifecycle"
version = "0.1.0"
api = "0.1"
component = "mod.wasm"
authors = ["Fixture"]
license = "MIT"
description = "Records lifecycle events in save storage."
function-prefix = "Lifecycle_"
permissions = ["game.read", "game.write", "events", "hooks", "save", "ui", "config"]
"#;
    fnv_codemod::Manifest::parse(manifest).expect("valid lifecycle fixture manifest");
    std::fs::write(folder.join("codemod.toml"), manifest).unwrap();
    let launch = crate::codemods::Launch::discover(
        Some(&EngineHome::new(dir.path())),
        Arc::new(fnv_vfs::Vfs::open(dir.path(), &[]).unwrap()),
        &[],
        Some(&folder),
    ).unwrap();
    let mut world = play_world(dir.path());
    {
        let mut script = world.resource_mut::<ScriptState>();
        let rt = script.rt.as_mut().unwrap();
        rt.codemods = Session::start(Some(&launch), Saved::default(), &mut rt.game);
        rt.game.queue_code_mod_event(fnv_game::code_mod::Event::NewGame);
        rt.game.run_code_mod_stage(None);
    }
    let path = write_now(&mut world, "events", &[]);
    let (header, body, _) = read_for_load(&path, &[]).unwrap();
    assert_eq!(body.codemods["lifecycle-budget"].storage["trace"], b"NS");
    let mut restored = play_world(dir.path());
    restore_codemods(&mut restored, Some(&launch), header, body);
    let path = write_now(&mut restored, "events-reloaded", &[]);
    let (_, body, _) = read_for_load(&path, &[]).unwrap();
    assert_eq!(body.codemods["lifecycle-budget"].storage["trace"], b"NSLS");
}

fn inactive_record() -> CodeModSaveState {
    CodeModSaveState {
        version: "2.1.0".into(),
        storage: BTreeMap::from([
            ("ref".into(), vec![1, 4, 61, 255]),
            ("opaque".into(), vec![0, 255, 77]),
        ]),
        rng: CodeModRngState {
            seed: [42; 32],
            stream: 85,
            word_pos: (1_u128 << 67) + 907,
        },
    }
}

fn restore_codemods(
    world: &mut World,
    launch: Option<&crate::codemods::Launch>,
    header: SaveHeader,
    body: SaveBody,
) {
    let (_, crate::script::PendingGame(game, path, saved)) = PendingLoad {
        path: PathBuf::from("fixture.nvfsave"),
        body,
        code_mod_versions: header.codemods,
        order: None,
    }
    .into_parts();
    world.resource_scope(|world, mut sim: Mut<SimState>| {
        let mut script = world.resource_mut::<ScriptState>();
        let rt = script.rt.as_mut().unwrap();
        rt.restore_save(&mut sim, *game).unwrap();
        crate::script::with_world(rt, &mut sim, |rt| {
            rt.codemods = Session::start(launch, saved, &mut rt.game);
            crate::script::run_restored_hooks_for_test(rt, path);
        });
    });
}

#[test]
fn inactive_code_mod_records_survive_load_remapping_and_a_second_save() {
    let dir = tempfile::tempdir().unwrap();
    let mut world = play_world(dir.path());
    let mut header = SaveHeader::new(SaveKind::Manual);
    header.codemods = vec![("unloaded".into(), "2.1.0".into())];
    header.plugins = ["A.esm", "B.esm"]
        .map(|name| PluginEntry {
            name: name.into(),
            size: 5,
        })
        .into();
    let game = &world.resource::<ScriptState>().rt.as_ref().unwrap().game;
    let mut body = SaveBody::new(game.snapshot(), EngineSnapshot::new());
    body.codemods.insert("unloaded".into(), inactive_record());
    let path = dir.path().join("original.nvfsave");
    fnv_save::write(
        &path,
        &header,
        &[],
        &serde_json::to_vec(&body).unwrap(),
        false,
    )
    .unwrap();

    let mut plugins = header.plugins.clone();
    plugins.reverse();
    let (header, remapped, order) = read_for_load(&path, &plugins).unwrap();
    assert!(order.is_some());
    assert_eq!(remapped.codemods, body.codemods);
    restore_codemods(&mut world, None, header, remapped);
    let saved = write_now(&mut world, "second-save", &plugins);
    let (header, resaved, _) = read_for_load(&saved, &plugins).unwrap();
    assert_eq!(header.codemods, [("unloaded".into(), "2.1.0".into())]);
    assert_eq!(resaved.codemods, body.codemods);
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl io::Write for Log {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
#[ignore = "run with NVF_HELLO_COMPONENT pointing to the compiled Rust hello example"]
fn hello_console_reload_and_save_load_keep_storage_and_reset_instance_state() {
    let bytes =
        std::fs::read(std::env::var_os("NVF_HELLO_COMPONENT").expect("compiled hello example"))
            .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (folder, launch) = open_dev(&EngineHome::new(dir.path()), &bytes);
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let _guard = subscriber.set_default();
    let mut world = play_world(dir.path());
    {
        let mut script = world.resource_mut::<ScriptState>();
        let rt = script.rt.as_mut().unwrap();
        let saved = Saved {
            records: BTreeMap::from([("unloaded".into(), inactive_record())]),
            versions: vec![
                ("unloaded".into(), "2.1.0".into()),
                ("hello".into(), "2.0.0".into()),
            ],
        };
        rt.codemods = Session::start(Some(&launch), saved, &mut rt.game);
        assert_eq!(
            console(rt, "Hello_Add 2 3"),
            "codemod[hello]: Hello_Add >> 5"
        );
        std::fs::write(folder.join("mod.wasm"), b"invalid component").unwrap();
        assert!(console(rt, "codemod reload hello").contains("reload failed"));
        assert_eq!(
            console(rt, "hello_add 3 4"),
            "codemod[hello]: hello_add >> 7"
        );
        std::fs::write(folder.join("mod.wasm"), fixture("unreachable", "", "")).unwrap();
        assert!(console(rt, "codemod reload hello").contains("init failed"));
        assert!(console(rt, "codemods").contains("faulted"));
        assert!(console(rt, "Hello_Add 2 3")
            .to_ascii_lowercase()
            .contains("unknown function"));
        std::fs::write(folder.join("mod.wasm"), &bytes).unwrap();
        assert_eq!(
            console(rt, "codemod reload hello"),
            "codemod[hello]: reloaded 0.1.0"
        );
        assert_eq!(
            console(rt, "Hello_Add 2 3"),
            "codemod[hello]: Hello_Add >> 5"
        );
    }

    let path = write_now(&mut world, "hello-round-trip", &[]);
    let (header, body, _) = read_for_load(&path, &[]).unwrap();
    assert_eq!(
        header.codemods,
        [
            ("hello".into(), "0.1.0".into()),
            ("unloaded".into(), "2.1.0".into())
        ]
    );
    assert_eq!(body.codemods["hello"].storage["calls"], 3_u64.to_le_bytes());
    assert_eq!(body.codemods["unloaded"], inactive_record());
    let expected_rng = body.codemods["hello"].rng.clone();
    let mut next = play_world(dir.path());
    restore_codemods(&mut next, Some(&launch), header, body);
    let mut script = next.resource_mut::<ScriptState>();
    let rt = script.rt.as_mut().unwrap();
    assert_eq!(
        console(rt, "Hello_Add 2 3"),
        "codemod[hello]: Hello_Add >> 5"
    );
    let saved = rt.codemods.as_ref().unwrap().snapshot();
    assert_eq!(saved["hello"].storage["calls"], 4_u64.to_le_bytes());
    assert_eq!(saved["hello"].rng.seed, expected_rng.seed);
    assert_eq!(saved["hello"].rng.stream, expected_rng.stream);
    assert_eq!(saved["hello"].rng.word_pos, expected_rng.word_pos + 1);
    assert_eq!(saved["unloaded"], inactive_record());

    let output = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    for line in [
        "codemod[unloaded]: save used 2.1.0, but the mod is missing or inactive",
        "codemod[hello]: save used 2.0.0, but loaded version 0.1.0 is older",
        "codemod[hello]: Hello_Add: saved calls 2, instance calls 2",
        "codemod[hello]: Hello_Add: saved calls 3, instance calls 1",
        "codemod[hello]: game-loaded: saved calls 3",
        "codemod[hello]: Hello_Add: saved calls 4, instance calls 1",
    ] {
        assert!(output.contains(line), "{line} missing from {output}");
    }
}
