// Embedding gather from a Meganeura Q8_0 [hidden, vocab] table -> f32 [seq, hidden].
// Each token column `token_id` is `hidden / 32` contiguous 9-u32 Q8_0 blocks:
// u32[0] low 16 bits = f16 scale, u32[1..9] = 32 signed i8 values.
// Sharing this layout with Q8_0 MatMul lets tied embeddings and LM heads
// use a single Q8_0 parameter buffer with zero transpose or duplication.
struct Params {
    seq: u32,
    hidden: u32,
    rows: u32, // vocab size (number of token columns)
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
    // An id past the table reads its last token column rather than past its end.
    let token_id = min(indices[row], params.rows - 1u);
    let blocks_per_tok = params.hidden >> 5u;
    let blk = col >> 5u;
    let in_blk = col & 31u;
    let base = (token_id * blocks_per_tok + blk) * 9u;
    let scale = unpack2x16float(src[base]).x;
    let word = src[base + 1u + (in_blk >> 2u)];
    let shift = (in_blk & 3u) * 8u;
    let byte = i32((word >> shift) & 0xFFu);
    let q = select(byte, byte - 256, byte >= 128);
    dst[i] = f32(q) * scale;
}
