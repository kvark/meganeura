// Embedding gather from a Q8 table -> f32 output. The table is a Q8
// [hidden, vocab] parameter, the layout a Q8 matmul reads as [K, N], so a
// tied output head shares it: token `t` is its column, `hidden / 32`
// consecutive nine-word blocks, each an f16 scale in the low half of word
// zero and then thirty-two int8 values, four to a word.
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

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let total = params.seq * params.hidden;
    if i >= total { return; }
    let row = i / params.hidden;
    let col = i % params.hidden;
    // An id past the table reads its last token rather than past its end.
    let token_id = min(indices[row], params.rows - 1u);
    let block = (token_id * (params.hidden >> 5u) + (col >> 5u)) * 9u;
    let scale = unpack2x16float(src[block]).x;
    let lane = col & 31u;
    let word = src[block + 1u + (lane >> 2u)];
    // Shift the wanted byte to the top so the right shift sign-extends it.
    let q = bitcast<i32>(word << ((3u - (lane & 3u)) * 8u)) >> 24u;
    dst[i] = f32(q) * scale;
}
