// Four consecutive K elements of column `col` of a GGML Q4_0 `[K, N]`
// weight from `k0` (a multiple of four), as F16, for a staged product.
// 18 bytes a block: an f16 scale and sixteen bytes whose low nibbles are
// elements 0..16 and high nibbles 16..32, biased by 8. Blocks start 2-byte
// aligned, so four nibble bytes straddle at most two words. The scale
// multiply stays in F32, as llama.cpp does, and rounds once to F16.
fn dequant_b4(image: u32, col: u32, k0: u32, end: u32) -> vec4<f16> {
    if k0 >= end { return vec4<f16>(0.0); }
    let byte_base = (col * (params.k / 32u) + k0 / 32u) * 18u;
    let sw = matrix_b[byte_base / 4u];
    let d = unpack2x16float(select(sw, sw >> 16u, (byte_base & 2u) != 0u)).x;
    let at = byte_base + 2u + (k0 & 15u);
    let lo = matrix_b[at / 4u];
    let hi = matrix_b[at / 4u + 1u];
    let bytes = select(lo, (lo >> 16u) | (hi << 16u), (at & 2u) != 0u);
    let q = select(bytes, bytes >> 4u, (k0 & 16u) != 0u) & 0x0F0F0F0Fu;
    let elements = vec4<u32>(q, q >> 8u, q >> 16u, q >> 24u) & vec4<u32>(0xFFu);
    return vec4<f16>((vec4<f32>(elements) - 8.0) * d);
}
