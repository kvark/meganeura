// Identity load/store hook definitions for templates with typed hook slots.
//
// Each section provides the unfused default body substituted when no prologue
// or epilogue overrides the hook. Keeping identity WGSL here rather than in
// Rust string literals keeps all static shader code in `.wgsl` files.

// @section gemv_load_fwd
fn load_a(tc: u32) -> f32 {
    return matrix_a[tc];
}

// @section gemv_load_bt
fn load_a(tc: u32) -> f32 {
    return matrix_a[tc / 4u][tc % 4u];
}
fn load_a4(kk_v4: u32) -> vec4<f32> {
    return matrix_a[kk_v4];
}

// @section gemv_load_a4_from_scalar
fn load_a4(kk_v4: u32) -> vec4<f32> {
    let at = kk_v4 * 4u;
    return vec4<f32>(load_a(at), load_a(at + 1u), load_a(at + 2u), load_a(at + 3u));
}

// @section gemv_store_fwd
fn store_c4(col4: u32, val_in: vec4<f32>) {
    matrix_c[col4] = val_in;
}

// @section gemv_store_bt
fn store_c(col: u32, val_in: f32) {
    matrix_c[col] = val_in;
}

// @section conv_store
fn store_c(_n: u32, _row: u32, _col: u32, _m_total: u32, _output_stride: u32, idx: u32, val_in: f32) {
    dst[idx] = val_in;
}

// @section winograd_store
fn store_pixel(_n: u32, _co: u32, _oh: u32, _ow: u32, index: u32, val_in: f32) {
    dst[index] = val_in;
}

// @section winograd_store_add
fn store_pixel(_n: u32, _co: u32, _oh: u32, _ow: u32, index: u32, val_in: f32) {
    dst[index] = val_in + residual[index];
}
