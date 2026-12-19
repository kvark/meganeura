// Embedding gather from a GGML Q6_K table -> f32 output. The table is a Q6_K
// [hidden, vocab] parameter, the layout a Q6_K matmul reads as [K, N], so a
// tied output head shares it: token `t` is its column, `hidden / 256`
// consecutive 210-byte superblocks. Each holds 128 bytes of low nibbles, 64
// of 2-bit high parts, sixteen int8 scales (one per 16 elements) and the f16
// `d`; an element is `d * scale * (q - 32)`, as in GGML's
// `dequantize_row_q6_K`. Superblocks are only 2-byte aligned, so every
// field is read a byte at a time.
struct Params {
    seq: u32,
    hidden: u32,
    rows: u32, // vocabulary size
    _pad: u32,
}

var<storage> indices: array<u32>;
var<storage> src: array<u32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;

fn byte_at(at: u32) -> u32 {
    return (src[at / 4u] >> ((at % 4u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = params.seq * params.hidden;
    if i >= total { return; }
    let row = i / params.hidden;
    let col = i % params.hidden;
    // An id past the table reads its last token rather than past its end.
    let token_id = min(indices[row], params.rows - 1u);
    let base = (token_id * (params.hidden / 256u) + col / 256u) * 210u;
    let e = col % 256u;
    let half = e / 128u;
    let j = (e % 128u) / 32u;
    let l = e % 32u;
    let ql = byte_at(base + half * 64u + (j & 1u) * 32u + l);
    let lo = select(ql >> 4u, ql & 0xFu, j < 2u);
    let hi = (byte_at(base + 128u + half * 32u + l) >> (j * 2u)) & 3u;
    let q = i32(lo | (hi << 4u)) - 32;
    // Shift the scale byte to the top so the right shift sign-extends it.
    let sc = bitcast<i32>(byte_at(base + 192u + half * 8u + j * 2u + l / 16u) << 24u) >> 24u;
    let d = unpack2x16float(byte_at(base + 208u) | (byte_at(base + 209u) << 8u)).x;
    dst[i] = d * f32(sc) * f32(q);
}
