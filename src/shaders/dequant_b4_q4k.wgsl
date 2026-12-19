// Four consecutive K elements of column `col` of a GGML Q4_K `[K, N]`
// weight from `k0` (a multiple of four), as F16, for a staged product.
// 144-byte superblocks of 256: d and dmin, packed 6-bit scales and minimums
// per 32 elements (`kq_scale_min`), then nibble pairs: element e of
// sub-block j is byte 16 + (j / 2) * 32 + e, low nibble for even j.
fn dequant_b4(image: u32, col: u32, k0: u32, end: u32) -> vec4<f16> {
    if k0 >= end { return vec4<f16>(0.0); }
    let base = (col * (params.k / 256u) + k0 / 256u) * 36u;
    let hdr = unpack2x16float(matrix_b[base]);
    let j = (k0 / 32u) % 8u;
    let sm = kq_scale_min(base, j);
    let w = matrix_b[base + 4u + (j / 2u) * 8u + (k0 & 31u) / 4u];
    let q = select(w >> 4u, w, (j & 1u) == 0u) & 0x0F0F0F0Fu;
    let elements = vec4<u32>(q, q >> 8u, q >> 16u, q >> 24u) & vec4<u32>(0xFFu);
    return vec4<f16>(vec4<f32>(elements) * (hdr.x * sm.x) - hdr.y * sm.y);
}
