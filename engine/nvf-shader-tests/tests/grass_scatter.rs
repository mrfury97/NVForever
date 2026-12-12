//! Validates `nvforever/src/grass_scatter.wgsl` through Naga: all 3 compute entry points
//! (`scatter`, `prefix_sum`, `compact`) and both bind groups.

#[test]
fn grass_scatter_compute_wgsl_parses_and_validates() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../nvforever/src/grass_scatter.wgsl");
    let src = std::fs::read_to_string(&path).expect("read grass_scatter.wgsl");
    let module = naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}", e.emit_to_string(&src)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{}", e.emit_to_string(&src)));

    for entry in ["scatter", "prefix_sum", "compact"] {
        assert!(
            module
                .entry_points
                .iter()
                .any(|e| e.stage == naga::ShaderStage::Compute && e.name == entry),
            "missing compute entry point {entry}"
        );
    }
}
