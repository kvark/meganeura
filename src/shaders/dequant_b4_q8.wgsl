// Four consecutive K elements of column `col` of a Meganeura Q8 `[K, N]`
// weight from `k0` (a multiple of four), as F16, for a staged product.
// Nine words a block: an f16 scale in the low half of the first, then 32
// signed bytes.
fn dequant_b4(image: u32, col: u32, k0: u32, end: u32) -> vec4<f16> {
    if k0 >= end { return vec4<f16>(0.0); }
    let word = (col * (params.k / 32u) + k0 / 32u) * 9u;
    let d = unpack2x16float(matrix_b[word]).x;
    let q = matrix_b[word + 1u + (k0 & 31u) / 4u];
    let elements = bitcast<vec4<i32>>(vec4<u32>(q << 24u, q << 16u, q << 8u, q)) >> vec4<u32>(24u);
    return vec4<f16>(vec4<f32>(elements) * d);
}
