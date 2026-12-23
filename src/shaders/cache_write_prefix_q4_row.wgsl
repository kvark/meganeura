// Write a runtime-valid prefix of [block_len, dim] f32 into a row-blocked
// asymmetric 4-bit KV cache (`DType::Q4Row`) at a dynamic row offset.
//
// Each 32-element block along `dim` is five u32 words kept together:
//   word[0]: pack2x16float(vec2<f32>(scale, min_val))
//   word[1..5]: 32 unsigned 4-bit nibbles (8 per u32, element e at (e & 7) * 4)
// Reconstruction: `f32(nibble) * scale + min_val`.
// Uses core `pack2x16float` / `unpack2x16float` (no WGSL f16 extension).
// The host encoder `quantize_q4_row` and the reference interpreter follow
// this arithmetic step for step; change them together.

struct Params {
    dim: u32,
    block_len: u32,
    max_seq: u32,
    _pad: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> dst: array<u32>;
var<storage> kv_pos_buf: array<u32>;
var<storage> valid_len_buf: array<u32>;
var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let blk_flat = gid.x;
    let blocks_per_row = params.dim / 32u;
    let total_blocks = params.block_len * blocks_per_row;
    if blk_flat >= total_blocks { return; }
    let row = blk_flat / blocks_per_row;
    let blk = blk_flat - row * blocks_per_row;
    let valid_len = min(valid_len_buf[0], params.block_len);
    let position = kv_pos_buf[0] + row;
    if row >= valid_len || position >= params.max_seq { return; }

    let src_base = blk_flat * 32u;
    var vmin = src[src_base];
    var vmax = vmin;
    for (var i = 1u; i < 32u; i++) {
        let v = src[src_base + i];
        vmin = min(vmin, v);
        vmax = max(vmax, v);
    }
    let scale = clamp((vmax - vmin) / 15.0, 0.0, 65504.0);
    let min_c = clamp(vmin, -65504.0, 65504.0);
    let hdr = pack2x16float(vec2<f32>(scale, min_c));
    // Quantize against the exact f16-rounded scale and min stored in the header.
    let sm = unpack2x16float(hdr);
    let inv_scale = select(0.0, 1.0 / sm.x, sm.x > 0.0);

    let dst_base = (position * blocks_per_row + blk) * 5u;
    dst[dst_base] = hdr;
    for (var w = 0u; w < 4u; w++) {
        var packed = 0u;
        let base = src_base + w * 8u;
        for (var b = 0u; b < 8u; b++) {
            let q = clamp(i32(round((src[base + b] - sm.y) * inv_scale)), 0, 15);
            packed |= (u32(q) & 0xFu) << (b * 4u);
        }
        dst[dst_base + 1u + w] = packed;
    }
}
