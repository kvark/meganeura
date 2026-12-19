// Four consecutive K elements of column `col` of a Meganeura Q4 (GGML Q4_1
// repacked) `[K, N]` weight from `k0` (a multiple of four), as F16, for a
// staged product. One word of f16 scale and minimum per block for every
// block, then four words of sequential nibbles per block.
fn dequant_b4(image: u32, col: u32, k0: u32, end: u32) -> vec4<f16> {
    if k0 >= end { return vec4<f16>(0.0); }
    let blocks_per_col = params.k / 32u;
    let block = col * blocks_per_col + k0 / 32u;
    let dm = unpack2x16float(matrix_b[block]);
    let word = matrix_b[blocks_per_col * params.n + block * 4u + (k0 & 31u) / 8u];
    let bits = word >> ((k0 & 7u) * 4u);
    let q = vec4<u32>(bits, bits >> 4u, bits >> 8u, bits >> 12u) & vec4<u32>(0xFu);
    return vec4<f16>(vec4<f32>(q) * dm.x + dm.y);
}
