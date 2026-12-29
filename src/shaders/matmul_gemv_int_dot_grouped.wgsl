// K-split integer-dot GEMV for wide outputs: `GROUPS` groups of four columns
// share each quantized activation block, where the single-group kernels
// (`matmul_gemv_{q8,q40,qk}_q8.wgsl`) quantize it once per four columns. The
// first lane group packs one tile of blocks into workgroup memory, and each
// column's lanes then take one block each. All groups reach the barriers,
// including inactive output/K tails; each group reduces its own F32 dot sum.
// The row bases place the product: at the origin for a GEMV, or at one slot's
// selected slice of B for `MatMulBatch::Indexed`.
struct Params {
    m: u32,
    n: u32,
    k: u32,
    eps_bits: u32,
}

var<storage> matrix_a: array<f32>;
$NORM_DECL
var<storage> matrix_b: array<u32>;
var<storage, read_write> matrix_c: array<vec4<f32>>;
$ADDEND_DECL
var<uniform> params: Params;
const LANES: u32 = $LANESu;
const GROUPS: u32 = $COLUMN_GROUPSu;
var<workgroup> a_scale: array<f32, LANES>;
// `d8 * sum(quants)`, stored only for the formats that read it: storing it
// regardless costs a Q8 decoder 5% on an RTX 5070.
const BLOCK_DOT_READS_SUM: bool = $READS_SUM;
var<workgroup> a_sum: array<f32, LANES>;
// Consecutive packing lanes write consecutive words at each byte position.
var<workgroup> a_quant: array<u32, 8u * LANES>;
var<workgroup> reduce_buf: array<vec4<f32>, LANES * GROUPS>;

$PACKED_DOT_HELPER
$WEIGHT_HELPERS
$A_FN_DECL

@compute @workgroup_size(LANES * GROUPS)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let column_group = lid.x / LANES;
    let lane = lid.x % LANES;
    let col4 = wgid.x * GROUPS + column_group;
    let n_v4 = params.n / 4u;
    let k = params.k;
$NORM_PROLOGUE
$ROW_BASES
    let blocks = k / 32u;
    var acc = vec4<f32>(0.0);
    var tile = 0u;
    loop {
        if tile >= blocks { break; }
        let blk = tile + lane;
        if column_group == 0u && blk < blocks {
            // Preserve the inline Q8_1 quantizer's scale, reciprocal and RNE.
            let abase = a_base + blk * 32u;
            var amax = 0.0;
            for (var i = 0u; i < 32u; i++) {
                amax = max(amax, abs(a_val(abase + i)));
            }
            let d8 = amax / 127.0;
            let inv = select(0.0, 1.0 / d8, amax > 0.0);
            var qsum = 0;
            for (var j = 0u; j < 8u; j++) {
                var word = 0u;
                for (var b = 0u; b < 4u; b++) {
                    let q = clamp(i32(round(a_val(abase + j * 4u + b) * inv)), -127, 127);
                    qsum += q;
                    word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
                }
                a_quant[j * LANES + lane] = word;
            }
            a_scale[lane] = d8;
            if BLOCK_DOT_READS_SUM {
                a_sum[lane] = d8 * f32(qsum);
            }
        }
        workgroupBarrier();
        if col4 < n_v4 && blk < blocks {
            let d8 = a_scale[lane];
            let s8 = a_sum[lane];
            var u: array<u32, 8>;
            for (var j = 0u; j < 8u; j++) {
                u[j] = a_quant[j * LANES + lane];
            }
            let col = col4 * 4u;
            for (var c = 0u; c < 4u; c++) {
                acc[c] += $BLOCK_DOT(col + c + b_base, blk, &u, d8, s8);
            }
        }
        // All readers finish before the packing group overwrites the tile.
        workgroupBarrier();
        tile += LANES;
    }
$REDUCTION
    if lane == 0u && col4 < n_v4 {
        matrix_c[c_base + col4] = $TOTAL$ADDEND;
    }
}
