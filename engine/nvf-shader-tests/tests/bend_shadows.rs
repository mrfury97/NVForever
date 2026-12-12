//! Bend Studio screen-space shadows shader composition checks (nvforever `bend_shadows.rs`).
//!
//! Composes and validates through Naga:
//! - the compute shader (`bend_shadows_compute.wesl`) for both single-sampled and MSAA depth;
//! - world material shaders with `pbr_functions` patched for both display-value and Physical PBR
//!   lighting, with and without `NVF_BEND_SHADOWS`, verifying binding 57 is declared iff
//!   `NVF_BEND_SHADOWS && !FIRST_PERSON_DEPTH`.

mod support;
use support::{Compiled, Compiler};

fn binds(compiled: &Compiled, group: u32, binding: u32) -> bool {
    compiled
        .module
        .global_variables
        .iter()
        .any(|(_, g)| g.binding.as_ref().is_some_and(|b| b.group == group && b.binding == binding))
}

#[test]
fn compute_shader_compiles_single_and_multisampled() {
    let mut compiler = Compiler::with_bend_shadows(false);
    for multi in [false, true] {
        let defs: &[&'static str] = if multi { &["MULTISAMPLED"] } else { &[] };
        let compiled = compiler.compile("nvforever/bend_shadows_compute.wesl", defs);
        assert!(binds(&compiled, 0, 0), "msaa={multi}: depth binding 0");
        assert!(binds(&compiled, 0, 1), "msaa={multi}: output storage binding 1");
        assert!(binds(&compiled, 0, 2), "msaa={multi}: uniform binding 2");
        assert!(
            compiled.module.entry_points.iter().any(|e| e.stage == naga::ShaderStage::Compute && e.name == "raymarch"),
            "msaa={multi}: compute entry point raymarch"
        );
    }
}

#[test]
fn world_materials_compile_with_bend_shadows_in_display_and_physical_lighting() {
    for physical in [false, true] {
        let mut compiler = Compiler::with_bend_shadows(physical);
        for (shader, extra) in [
            ("nvf_assets/nif_material.wesl", &[][..]),
            ("nvf_assets/nif_material.wesl", &["FIRST_PERSON_DEPTH"][..]),
            ("nvforever/terrain.wesl", &[][..]),
            ("nvforever/grass.wesl", &[][..]),
            ("nvforever/tree.wesl", &["TREE_LEAVES", "NVF_CROWN_SHADOW"][..]),
            ("bevy_pbr/render/pbr.wesl", &["FORWARD_DECAL", "DEPTH_PREPASS"][..]),
        ] {
            for on in [false, true] {
                let mut defs = extra.to_vec();
                defs.push("NVF_AMBIENT_OCCLUSION");
                if on {
                    defs.push("NVF_BEND_SHADOWS");
                }
                let compiled = compiler.compile(shader, &defs);
                let first_person = defs.contains(&"FIRST_PERSON_DEPTH");
                assert_eq!(
                    binds(&compiled, 0, 57),
                    on && !first_person,
                    "physical={physical} {shader} {defs:?}: binding 57 iff NVF_BEND_SHADOWS && !FIRST_PERSON_DEPTH"
                );
                assert!(
                    compiled.module.entry_points.iter().any(|e| e.stage == naga::ShaderStage::Fragment),
                    "physical={physical} {shader} {defs:?}: fragment entry point"
                );
            }
        }
    }
}

#[test]
fn grass_backlit_translucency_and_foliage_sss_compose_with_bend_shadows() {
    for physical in [false, true] {
        let mut compiler = Compiler::with_all_hooks(physical);
        for foliage_sss in [false, true] {
            for bend_on in [false, true] {
                let mut defs = vec!["NVF_CANOPY", "NVF_AMBIENT_OCCLUSION"];
                if physical {
                    defs.push("NVF_PHYSICAL_PBR");
                }
                if foliage_sss {
                    defs.push("NVF_FOLIAGE_SSS");
                }
                if bend_on {
                    defs.push("NVF_BEND_SHADOWS");
                }
                let compiled = compiler.compile("nvforever/grass.wesl", &defs);
                assert_eq!(
                    binds(&compiled, 0, 57),
                    bend_on,
                    "physical={physical} foliage_sss={foliage_sss} bend={bend_on}: binding 57"
                );
                assert!(
                    compiled.module.entry_points.iter().any(|e| e.stage == naga::ShaderStage::Fragment),
                    "physical={physical} {defs:?}: fragment entry point"
                );
            }
        }
    }
}
