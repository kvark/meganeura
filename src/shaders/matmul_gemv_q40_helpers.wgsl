// The f16 scale at the head of the Q4_0 block starting at `byte_base`.
fn q40_scale(byte_base: u32) -> f32 {
    let lo = (matrix_b[byte_base / 4u] >> ((byte_base % 4u) * 8u)) & 0xFFu;
    let at = byte_base + 1u;
    let hi = (matrix_b[at / 4u] >> ((at % 4u) * 8u)) & 0xFFu;
    return unpack2x16float(lo | (hi << 8u)).x;
}

// Nibble word `i` of the block: bytes 2 + 4i .. 2 + 4i + 4.
//
// Blocks are 18 bytes, so this is word-aligned for odd blocks and offset by
// two bytes for even ones; the unaligned case stitches two words. The second
// word is always in bounds: the last read of an even block ends at
// `byte_base + 19`, and a buffer whose final block is even has an odd block
// count, which leaves `18 * blocks` two bytes short of a word and so gets
// padded by exactly the two bytes needed.
fn q40_nibbles(byte_base: u32, i: u32) -> u32 {
    let at = byte_base / 4u + i;
    let lo = matrix_b[at];
    let hi = matrix_b[at + 1u];
    // An even block starts halfway through `lo`; an odd block starts at
    // `hi`. Keep the two fixed alignments explicit: Adreno miscompiles the
    // early-return/dynamic-shift version inside the block accumulation loop.
    return select((lo >> 16u) | (hi << 16u), hi, (byte_base & 2u) != 0u);
}

// `d4 * (d8 * sum(q4 * q8) - 8 * s8)` over one block; `matmul_gemv_q40_q8.wgsl`
// derives it. A nibble word's low halves are elements 4i..4i+3 and its high
// ones 16+4i..16+4i+3, so they pair with quant words i and 4+i.
fn q40_block_dot(
    col: u32,
    blk: u32,
    u: ptr<function, array<u32, 8u>>,
    d8: f32,
    s8: f32,
) -> f32 {
    let byte_base = (col * (params.k / 32u) + blk) * 18u;
    var sumi = 0;
    for (var i = 0u; i < 4u; i++) {
        let vi = q40_nibbles(byte_base, i);
        sumi += dot_q4_q8_packed(vi & 0x0F0F0F0Fu, (*u)[i]);
        sumi += dot_q4_q8_packed((vi >> 4u) & 0x0F0F0F0Fu, (*u)[4u + i]);
    }
    return q40_scale(byte_base) * (d8 * f32(sumi) - 8.0 * s8);
}
