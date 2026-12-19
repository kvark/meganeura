// Four consecutive K elements of column `col` of a GGML Q6_K `[K, N]`
// weight from `k0` (a multiple of four), as F16, for a staged product.
// 210-byte (2-aligned) superblocks: 128 bytes of low nibbles, 64 of 2-bit
// high parts, 16 signed scales per 16 elements, then d. Values are
// d * scale * (q - 32).

// Four bytes at a 2-aligned byte offset, stitched from two words.
fn b_word_at(at: u32) -> u32 {
    let lo = matrix_b[at / 4u];
    let hi = matrix_b[at / 4u + 1u];
    return select(lo, (lo >> 16u) | (hi << 16u), (at & 2u) != 0u);
}
fn dequant_b4(image: u32, col: u32, k0: u32, end: u32) -> vec4<f16> {
    if k0 >= end { return vec4<f16>(0.0); }
    let base = (col * (params.k / 256u) + k0 / 256u) * 210u;
    let t = k0 % 256u;
    let half = t / 128u;
    let j6 = (t / 32u) % 4u;
    let e = t % 32u;
    let low = b_word_at(base + half * 64u + (j6 & 1u) * 32u + e);
    let nib = select(low >> 4u, low, j6 < 2u) & 0x0F0F0F0Fu;
    let high = (b_word_at(base + 128u + half * 32u + e) >> (j6 * 2u)) & 0x03030303u;
    let bytes = nib | (high << 4u);
    let elements = vec4<u32>(bytes, bytes >> 8u, bytes >> 16u, bytes >> 24u) & vec4<u32>(0xFFu);
    let q = vec4<f32>(elements) - 32.0;
    let s_at = base + 192u + half * 8u + j6 * 2u + e / 16u;
    let raw = (matrix_b[s_at / 4u] >> ((s_at % 4u) * 8u)) & 0xFFu;
    let dw = matrix_b[(base + 208u) / 4u];
    let d = unpack2x16float(select(dw, dw >> 16u, ((base + 208u) & 2u) != 0u)).x;
    return vec4<f16>(q * (d * f32(bitcast<i32>(raw << 24u) >> 24u)));
}
