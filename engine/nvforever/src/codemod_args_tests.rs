use super::{install_code_mods, restart_args, Args, GameData};
use bevy::prelude::App;
use clap::Parser;
use std::sync::Arc;

#[test]
fn no_codemods_wins_over_a_dev_folder_before_discovery() {
    let args = Args::try_parse_from([
        "nvforever",
        "--play",
        "--codemod",
        "missing-test-folder",
        "--no-codemods",
    ])
    .unwrap();
    let mut app = App::new();
    // The early opt-out must not read the dev folder or touch a VFS resource.
    install_code_mods(&mut app, &args, || {
        panic!("the opt-out must not open the home")
    });
    assert!(!app
        .world()
        .contains_resource::<nvf_play::codemods::Launch>());
}

#[test]
fn a_dev_package_is_discovered_and_the_arguments_survive_load_handoff() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(
        folder.path().join("codemod.toml"),
        include_str!("../../../examples/codemods/hello/codemod.toml"),
    )
    .unwrap();
    let argv = [
        "--play",
        "--codemod",
        folder.path().to_str().unwrap(),
        "--cell",
        "Goodsprings",
    ];
    let args = Args::try_parse_from(std::iter::once("nvforever").chain(argv)).unwrap();
    let mut app = App::new();
    app.insert_resource(GameData::new(
        Arc::new(fnv_vfs::Vfs::open(folder.path(), &[]).unwrap()),
        Arc::default(),
    ));
    install_code_mods(&mut app, &args, || {
        Some(fnv_install::EngineHome::new(folder.path()))
    });
    assert!(app
        .world()
        .contains_resource::<nvf_play::codemods::Launch>());
    let forwarded = restart_args(&argv.map(String::from));
    assert_eq!(forwarded, argv[..3]);
}
