// Cached causal attention for Q=[block_len, num_heads*head_dim]. K/V for the
// block have already been written into the cache beginning at kv_pos.

struct Params {
    window_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    block_len: u32,
    max_seq: u32,
    splits: u32,
    ring: u32,
}

var<storage> src_a: array<f32>;
var<storage> src_b: array<$KV_STORAGE>;
var<storage> bias: array<$KV_STORAGE>;
var<storage> kv_pos_buf: array<u32>;
var<storage> valid_len_buf: array<u32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;

// Keys per tile; the tile's masked tail costs no extra barrier, so a
// ragged remainder costs one tile instead of one per key.
const BKV: u32 = 16u;
const LANES_PER_KEY: u32 = 64u / BKV;
// One partial per lane, then one score per key of the tile.
var<workgroup> wg_scores: array<f32, 64u + BKV>;
const MAX_VALUES_PER_THREAD: u32 = $VALUES_PER_THREAD;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let query_row = wgid.x;
    let head = wgid.y;
    let tid = lid.x;
    let valid_len = min(valid_len_buf[0], params.block_len);
    if query_row >= valid_len || head >= params.num_heads { return; }

    let query_position = kv_pos_buf[0] + query_row;
    let kv_len = select(
        min(query_position + 1u, params.max_seq),
        query_position + 1u,
        params.ring != 0u,
    );
    let first_kv = select(
        0u,
        kv_len - params.window_size,
        params.window_size != 0u && kv_len > params.window_size,
    );
    let kv_head = head / (params.num_heads / params.num_kv_heads);
    let kv_stride = $KV_STRIDE_DIM;
    let kv_head_off = kv_head * kv_stride;
    let kv_dim = params.num_kv_heads * kv_stride;
    let scale = inverseSqrt(f32($HEAD_DIM));
    let q_base = query_row * params.num_heads * $HEAD_DIM + head * $HEAD_DIM;

    var my_out: array<f32, MAX_VALUES_PER_THREAD>;
    for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
        my_out[lane] = 0.0;
    }
    var max_score = -1e30;
    var sum_exp = 0.0;

    // Each key of a tile takes LANES_PER_KEY lanes, interleaved along the
    // head so neighbouring lanes read neighbouring elements, and one
    // partial sum per lane; a lane per key then adds its key's partials.
    // The tile then rescales once by its own maximum and folds its keys in
    // with independent weights, so the value loads of all BKV keys can be
    // in flight together. Three barriers a tile, where a tree over all 64
    // lanes took eight.
    let key = tid / LANES_PER_KEY;
    let stretch = ($HEAD_DIM + LANES_PER_KEY - 1u) / LANES_PER_KEY;
    let first_d = tid % LANES_PER_KEY;
    var t = first_kv;
    var slot_t = select(t, t % params.max_seq, params.ring != 0u);
    while t < kv_len {
        let at = t + key;
        var partial = 0.0;
        if at < kv_len {
            let k_raw = slot_t + key;
            let k_slot = select(k_raw, k_raw - params.max_seq, params.ring != 0u && k_raw >= params.max_seq);
            let k_base = k_slot * kv_dim + kv_head_off;
            for (var e = 0u; e < stretch; e++) {
                let d = first_d + e * LANES_PER_KEY;
                if d < $HEAD_DIM {
                    $K_DOT
                }
            }
        }
        wg_scores[tid] = partial;
        workgroupBarrier();
        if tid < BKV {
            var score = 0.0;
            for (var j = 0u; j < LANES_PER_KEY; j++) {
                score += wg_scores[tid * LANES_PER_KEY + j];
            }
            wg_scores[64u + tid] = score;
        }
        workgroupBarrier();
        var tile_max = max_score;
        for (var i = 0u; i < BKV; i++) {
            let live = t + i < kv_len;
            tile_max = max(tile_max, select(-1e30, wg_scores[64u + i] * scale, live));
        }
        let correction = exp(max_score - tile_max);
        sum_exp *= correction;
        for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
            my_out[lane] *= correction;
        }
        for (var i = 0u; i < BKV; i++) {
            let v_off = min(i, kv_len - 1u - t);
            let live = t + i < kv_len;
            // A masked slot of the last tile re-reads the last live row, so its
            // load stays unconditional and in flight with the others; the value
            // step selects zero for it, since a zero weight alone would turn a
            // non-finite value into NaN.
            let weight = select(0.0, exp(wg_scores[64u + i] * scale - tile_max), live);
            sum_exp += weight;
            let v_raw = slot_t + v_off;
            let v_slot = select(v_raw, v_raw - params.max_seq, params.ring != 0u && v_raw >= params.max_seq);
            let v_base = v_slot * kv_dim + kv_head_off;
            for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
                let d = lane * 64u + tid;
                if d < $HEAD_DIM {
                    $V_STEP
                }
            }
        }
        max_score = tile_max;
        workgroupBarrier();
        t += BKV;
        slot_t += BKV;
        if params.ring != 0u && slot_t >= params.max_seq {
            slot_t -= params.max_seq;
        }
    }

    let safe_sum = select(sum_exp, 1.0, sum_exp == 0.0);
    let dst_base = query_row * params.num_heads * $HEAD_DIM + head * $HEAD_DIM;
    for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
        let d = lane * 64u + tid;
        if d < $HEAD_DIM {
            dst[dst_base + d] = my_out[lane] / safe_sum;
        }
    }
}
