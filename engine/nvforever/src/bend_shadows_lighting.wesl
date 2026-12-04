// Bend Studio screen-space shadows reader (nvforever bend_shadows.rs).
//
// Imported by the patched `bevy_pbr::pbr_functions` only under the shader def
// `NVF_BEND_SHADOWS`, which depth-writing pipelines receive exactly when the view's mesh view
// bind group carries `NvfBendShadowsBindings` at binding 53.
//
// Every texture read uses `textureLoad` (no implicit derivatives), safe in non-uniform control
// flow inside `apply_pbr_lighting`.

@group(0) @binding(53) var nvf_bend_shadow_texture: texture_2d<f32>;

// Returns (shadow_factor, debug_flag) at fragment pixel coordinates `frag`.
// `.x` is 1.0 lit .. 0.0 shadowed; `.y` > 0.5 when `NVF_PLAY_DEBUG_BEND_SHADOWS=1`.
fn nvf_bend_debug_texel(frag: vec2<f32>) -> vec2<f32> {
    let size = vec2<i32>(textureDimensions(nvf_bend_shadow_texture));
    let max_coord = max(size - vec2<i32>(1), vec2<i32>(0));
    let coord = clamp(vec2<i32>(floor(frag)), vec2<i32>(0), max_coord);
    return textureLoad(nvf_bend_shadow_texture, coord, 0).rg;
}

fn nvf_bend_shadow(frag: vec2<f32>) -> f32 {
    return nvf_bend_debug_texel(frag).x;
}
