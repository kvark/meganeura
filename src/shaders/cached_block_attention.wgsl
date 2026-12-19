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
    _pad: u32,
}

var<storage> src_a: array<f32>;
var<storage> src_b: array<$KV_STORAGE>;
var<storage> bias: array<$KV_STORAGE>;
var<storage> kv_pos_buf: array<u32>;
var<storage> valid_len_buf: array<u32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;
var<workgroup> wg_scores: array<f32, 1024>;
var<workgroup> wave_slots: atomic<u32>;

// Tokens per reduction round; the round's masked tail costs no extra
// barrier, so a ragged remainder costs one round instead of one per token.
const BKV: u32 = 16u;
const MAX_VALUES_PER_THREAD: u32 = $VALUES_PER_THREAD;

// One round of the BKV-wide score reduction: every thread's per-token
// partial in wg_scores collapses to one value per slot, visible to all
// threads. Tree reduction measured faster here than the subgroup alternative.
fn tree_reduce_bkv(tid: u32, sg_id: u32) {
$SCORE_REDUCE
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
) {
    let query_row = wgid.x;
    let head = wgid.y;
    let tid = lid.x;
    let valid_len = min(valid_len_buf[0], params.block_len);
    if query_row >= valid_len || head >= params.num_heads { return; }

    let query_position = kv_pos_buf[0] + query_row;
    let kv_len = min(query_position + 1u, params.max_seq);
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

    var my_q: array<f32, MAX_VALUES_PER_THREAD>;
    var my_out: array<f32, MAX_VALUES_PER_THREAD>;
    for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
        let d = lane * 64u + tid;
        my_q[lane] = select(0.0, src_a[q_base + d], d < $HEAD_DIM);
        my_out[lane] = 0.0;
    }
    var max_score = -1e30;
    var sum_exp = 0.0;

    // Every tile is a full BKV-wide reduction round; the final one masks the
    // slots past kv_len, so a ragged remainder costs one round instead of a
    // per-token loop of barrier rounds.
    let rounds = (kv_len - first_kv + BKV - 1u) / BKV;
    for (var round = 0u; round < rounds; round++) {
        for (var i = 0u; i < BKV; i++) {
            let t = first_kv + round * BKV + i;
            let k_base = t * kv_dim + kv_head_off;
            var partial = 0.0;
            for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
                let d = lane * 64u + tid;
                if d < $HEAD_DIM && t < kv_len {
                    $K_DOT
                }
            }
            wg_scores[i * 64u + tid] = partial;
        }
        tree_reduce_bkv(tid, sg_id);
        for (var i = 0u; i < BKV; i++) {
            let t = first_kv + round * BKV + i;
            let live = t < kv_len;
            let score = select(-1e30, wg_scores[i * 64u] * scale, live);
            let new_max = max(max_score, score);
            let correction = exp(max_score - new_max);
            let weight = select(0.0, exp(score - new_max), live);
            sum_exp = sum_exp * correction + weight;
            let v_base = t * kv_dim + kv_head_off;
            for (var lane = 0u; lane < MAX_VALUES_PER_THREAD; lane++) {
                let d = lane * 64u + tid;
                if d < $HEAD_DIM && live {
                    $V_STEP
                }
            }
            max_score = new_max;
        }
        workgroupBarrier();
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
