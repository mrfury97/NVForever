//! Modern PBR Depth of Field shader composition checks (`nvforever/src/pbr_dof/*`).
//!
//! Validates all 7 compute/vertex/fragment shaders through WESL composition and Naga
//! for both single-sampled and MSAA depth targets.

mod support;
use support::Compiler;

#[test]
fn pbr_dof_shaders_compile_and_validate() {
    let mut compiler = Compiler::with_bend_shadows(true);

    for (shader, entry_points, msaa_variants) in [
        ("nvforever/pbr_dof/pbr_dof_focus.wesl", &["focus"][..], true),
        ("nvforever/pbr_dof/pbr_dof_prefilter.wesl", &["prefilter"][..], true),
        (
            "nvforever/pbr_dof/pbr_dof_tile.wesl",
            &["tile_reduce", "tile_dilate_h", "tile_dilate_v"][..],
            false,
        ),
        ("nvforever/pbr_dof/pbr_dof_scatter.wesl", &["vs_scatter", "fs_scatter"][..], false),
        ("nvforever/pbr_dof/pbr_dof_gather.wesl", &["gather"][..], false),
        ("nvforever/pbr_dof/pbr_dof_temporal.wesl", &["temporal"][..], true),
        ("nvforever/pbr_dof/pbr_dof_combine.wesl", &["fs_combine"][..], true),
    ] {
        let variants: &[&[&str]] = if msaa_variants { &[&[], &["MULTISAMPLED"]] } else { &[&[]] };
        for defs in variants {
            let compiled = compiler.compile(shader, defs);
            for ep in entry_points {
                assert!(
                    compiled.module.entry_points.iter().any(|e| e.name == *ep),
                    "{shader} {defs:?}: missing entry point {ep}"
                );
            }
        }
    }
}
