// Four consecutive K elements of column `col` of a GGML Q5_K `[K, N]`
// weight from `k0` (a multiple of four), as F16, for a staged product.
// Q4_K's layout (`kq_scale_min`) with 32 bytes of high bits (bit j of byte
// 16 + e) ahead of the nibbles, which start at byte 48.
fn dequant_b4(image: u32, col: u32, k0: u32, end: u32) -> vec4<f16> {
    if k0 >= end { return vec4<f16>(0.0); }
    let base = (col * (params.k / 256u) + k0 / 256u) * 44u;
    let hdr = unpack2x16float(matrix_b[base]);
    let j = (k0 / 32u) % 8u;
    let e = k0 & 31u;
    let sm = kq_scale_min(base, j);
    let w = matrix_b[base + 12u + (j / 2u) * 8u + e / 4u];
    let nib = select(w >> 4u, w, (j & 1u) == 0u) & 0x0F0F0F0Fu;
    let high = (matrix_b[base + 4u + e / 4u] >> j) & 0x01010101u;
    let q = nib | (high << 4u);
    let elements = vec4<u32>(q, q >> 8u, q >> 16u, q >> 24u) & vec4<u32>(0xFFu);
    return vec4<f16>(vec4<f32>(elements) * (hdr.x * sm.x) - hdr.y * sm.y);
}
