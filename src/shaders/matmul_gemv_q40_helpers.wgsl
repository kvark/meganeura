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
