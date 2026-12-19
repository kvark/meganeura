// `d * (d8 * sum(q8w * q8a))` over one nine-word block;
// `matmul_gemv_q8_q8.wgsl` derives it. `s8` has no part: Q8_0 is symmetric.
fn q8_block_dot(
    col: u32,
    blk: u32,
    u: ptr<function, array<u32, 8u>>,
    d8: f32,
    s8: f32,
) -> f32 {
    let base = (col * (params.k / 32u) + blk) * 9u;
    var sumi = 0;
    for (var j = 0u; j < 8u; j++) {
        sumi += dot_q8_q8_packed(matrix_b[base + 1u + j], (*u)[j]);
    }
    return unpack2x16float(matrix_b[base] & 0xFFFFu).x * (d8 * f32(sumi));
}
