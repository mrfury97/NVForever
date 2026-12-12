//! Two-Level Radiance Caching GI-1.0 text hook in `bevy_pbr`'s `pbr_functions.wesl`.
//!
//! Plain text and standard library only, so `engine/nvf-shader-tests` applies the exact same
//! edits when validating shader composition. Every added statement is guarded by
//! `@if(NVF_GI_RADIANCE && !FIRST_PERSON_DEPTH)`, so views without `NvfGiBindings` compile
//! identically to before.

/// Where an edit's text goes against its anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Before,
    After,
}

const IMPORT_ANCHOR: &str = "import bevy_render::maths::{E, powsafe};\n";
const IMPORT_TEXT: &str = "// NVForever Two-Level GI-1.0 radiance cache (nvforever gi.rs).
@if(NVF_GI_RADIANCE && !FIRST_PERSON_DEPTH) import nvforever::gi_lighting::{nvf_gi_active, nvf_gi_bounce_strength, nvf_gi_debug_mode, nvf_gi_ibl_balance, nvf_gi_sample, nvf_gi_sample_bilateral, nvf_gi_sky_occlusion, nvf_gi_split_divider, nvf_gi_split_left};
";

/// Right before `// Total light`: in world views (`nvf_display`), occlude sky IBL / ambient
/// by hardware ray-traced sky visibility (`.a`) and add multi-bounce indirect irradiance
/// (`.rgb * diffuse_color * bounce_strength`) to pre-exposure `indirect_light`.
const TOTAL_LIGHT_ANCHOR: &str = "    // Total light\n";
const PHYSICAL_GI_TEXT: &str = "    // NVForever Two-Level GI-1.0 (Physical PBR): ray-traced sky visibility & multi-bounce irradiance.
    @if(NVF_GI_RADIANCE && !FIRST_PERSON_DEPTH)
    if nvf_display && nvf_gi_active() && !nvf_gi_split_left(in.frag_coord.xy) {
        let nvf_gi_val = nvf_gi_sample_bilateral(in.frag_coord.xy, in.frag_coord.z, in.N);
        let nvf_gi_sky = mix(1.0, clamp(nvf_gi_val.a, 0.0, 1.0), nvf_gi_sky_occlusion()) * nvf_gi_ibl_balance();
        let nvf_gi_w = pow(max(nvf_weights.x, 0.0), 2.2);
        let nvf_gi_pre = max(nvf_gi_val.rgb, vec3<f32>(0.0)) / max(view_bindings::view.exposure, 1e-6);
        indirect_light = indirect_light * nvf_gi_sky
            + diffuse_color * nvf_gi_pre * (nvf_gi_bounce_strength() * nvf_gi_w);
        @if(NVF_SKIN_SSS && NVF_SKIN_SPLIT)
        nvf_skin_spec = nvf_skin_spec_direct + nvf_skin_spec_indirect * nvf_gi_sky;
    }
";

const DISPLAY_GI_TEXT: &str = "    // NVForever Two-Level GI-1.0 (Display): modulate indirect/ambient + add multi-bounce irradiance.
    @if(NVF_GI_RADIANCE && !FIRST_PERSON_DEPTH)
    if nvf_display && nvf_gi_active() && !nvf_gi_split_left(in.frag_coord.xy) {
        let nvf_gi_val = nvf_gi_sample_bilateral(in.frag_coord.xy, in.frag_coord.z, in.N);
        let nvf_gi_sky = mix(1.0, clamp(nvf_gi_val.a, 0.0, 1.0), nvf_gi_sky_occlusion()) * nvf_gi_ibl_balance();
        let nvf_gi_w = pow(max(nvf_weights.x, 0.0), 2.2);
        let nvf_gi_pre = max(nvf_gi_val.rgb, vec3<f32>(0.0)) / max(view_bindings::view.exposure, 1e-6);
        indirect_light *= nvf_gi_sky;
        direct_light += diffuse_color * nvf_gi_pre * (nvf_gi_bounce_strength() * nvf_gi_w);
    }
";

/// End of `main_pass_post_lighting_processing`, before alpha premultiply.
const DEBUG_ANCHOR: &str = "    @if(PREMULTIPLY_ALPHA)\n    output_color = premultiply_alpha(pbr_input.material.flags, output_color);\n";
const DEBUG_FUNCTION: &str = "\nfn main_pass_post_lighting_processing(";
const DEBUG_TEXT: &str = "    // NVForever Two-Level GI-1.0 debug visualizers (1=Bounce, 2=SkyVis, 3=SHaRC Hash, 4=Screen Probes, 5=Split).
    @if(NVF_GI_RADIANCE && !FIRST_PERSON_DEPTH)
    if nvf_gi_active() {
        let nvf_gi_dbg = nvf_gi_debug_mode();
        if nvf_gi_dbg == 1u {
            let nvf_gi_dbg_s = nvf_gi_sample(pbr_input.frag_coord.xy);
            output_color = vec4<f32>(max(nvf_gi_dbg_s.rgb, vec3<f32>(0.0)), output_color.a);
        } else if nvf_gi_dbg == 3u || nvf_gi_dbg == 4u {
            let nvf_gi_dbg_s = nvf_gi_sample(pbr_input.frag_coord.xy);
            output_color = vec4<f32>(max(nvf_gi_dbg_s.rgb, vec3<f32>(0.0)), output_color.a);
        } else if nvf_gi_dbg == 2u {
            let nvf_gi_dbg_s = nvf_gi_sample(pbr_input.frag_coord.xy);
            output_color = vec4<f32>(vec3<f32>(clamp(nvf_gi_dbg_s.a, 0.0, 1.0)), output_color.a);
        } else if nvf_gi_split_divider(pbr_input.frag_coord.xy) {
            output_color = vec4<f32>(1.0, 0.75, 0.25, output_color.a);
        }
    }
";

/// Patch `pbr_functions.wesl` (display-value or physical-PBR, after `bend_shadows`).
/// Returns `None` if an expected anchor is missing.
pub fn hook_patched(source: &str, physical: bool) -> Option<String> {
    let total_text = if physical { PHYSICAL_GI_TEXT } else { DISPLAY_GI_TEXT };
    let edits: [(&str, &str, Place); 3] = [
        (IMPORT_ANCHOR, IMPORT_TEXT, Place::After),
        (TOTAL_LIGHT_ANCHOR, total_text, Place::Before),
        (DEBUG_ANCHOR, DEBUG_TEXT, Place::Before),
    ];
    let mut out = String::with_capacity(source.len() + 2048);
    let mut rest = source;
    for (i, &(anchor, text, place)) in edits.iter().enumerate() {
        let at = rest.find(anchor)?;
        if i == 2 {
            let head = &rest[..at];
            if !head.rfind("\nfn ").is_some_and(|f| head[f..].starts_with(DEBUG_FUNCTION)) {
                return None;
            }
        }
        out.push_str(&rest[..at]);
        match place {
            Place::Before => {
                out.push_str(text);
                out.push_str(anchor);
            }
            Place::After => {
                out.push_str(anchor);
                out.push_str(text);
            }
        }
        rest = &rest[at + anchor.len()..];
    }
    out.push_str(rest);
    Some(out)
}
