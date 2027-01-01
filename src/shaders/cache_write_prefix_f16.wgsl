// Write a runtime-valid prefix of [block_len, dim] f32 into a packed-u32 f16
// KV cache ([max_seq, dim / 2] u32) at a dynamic row offset.
// Each thread packs two adjacent f32 lanes via `pack2x16float`, requiring no
// WGSL f16 extension and halving KV cache VRAM and bandwidth.

struct Params {
    dim: u32,
    block_len: u32,
    max_seq: u32,
    ring: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> dst: array<u32>;
var<storage> kv_pos_buf: array<u32>;
var<storage> valid_len_buf: array<u32>;
var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    let half_dim = params.dim / 2u;
    let total_pairs = params.block_len * half_dim;
    if pair >= total_pairs { return; }
    let row = pair / half_dim;
    let col2 = pair - row * half_dim;
    let valid_len = min(valid_len_buf[0], params.block_len);
    let position = kv_pos_buf[0] + row;
    if row >= valid_len || (params.ring == 0u && position >= params.max_seq) { return; }
    let slot = select(position, position % params.max_seq, params.ring != 0u);
    let src_idx = pair * 2u;
    let clamped = clamp(vec2<f32>(src[src_idx], src[src_idx + 1u]), vec2<f32>(-65504.0), vec2<f32>(65504.0));
    dst[slot * half_dim + col2] = pack2x16float(clamped);
}
