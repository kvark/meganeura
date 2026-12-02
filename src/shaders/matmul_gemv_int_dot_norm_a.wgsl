fn a_val(at: u32) -> f32 {
    return load_a(at) * inv_rms * norm_w[at];
}
