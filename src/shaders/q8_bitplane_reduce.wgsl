// Stage 3 of the 2-stage Q8 bit-plane vocab head: single-workgroup reduction
// over the surviving tile winners in `surv_out[0..g_state[1]]`, writing
// `f32(best_col_idx)` to `out_best[0]` (matching `Op::ArgMaxInner`). Ties break
// to lowest index.

var<storage, read_write> g_state: array<atomic<i32>>;
var<storage> surv_out: array<u32>;
var<storage, read_write> out_best: array<f32>;

var<workgroup> wg_val: array<f32, 256>;
var<workgroup> wg_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32) {
    let count = u32(atomicLoad(&g_state[1]));
    var best_v = bitcast<f32>(0xFF800000u);
    var best_i = 0xFFFFFFFFu;
    var i = tid;
    loop {
        if i >= count { break; }
        let idx = surv_out[i * 2u];
        let val = bitcast<f32>(surv_out[i * 2u + 1u]);
        if val > best_v || (val == best_v && idx < best_i) {
            best_v = val;
            best_i = idx;
        }
        i += 256u;
    }
    wg_val[tid] = best_v;
    wg_idx[tid] = best_i;
    workgroupBarrier();
    var s = 128u;
    loop {
        if s == 0u { break; }
        if tid < s {
            let ov = wg_val[tid + s];
            let oi = wg_idx[tid + s];
            if ov > wg_val[tid] || (ov == wg_val[tid] && oi < wg_idx[tid]) {
                wg_val[tid] = ov;
                wg_idx[tid] = oi;
            }
        }
        workgroupBarrier();
        s >>= 1u;
    }
    if tid == 0u {
        let final_i = select(wg_idx[0], 0u, wg_idx[0] == 0xFFFFFFFFu);
        out_best[0] = f32(final_i);
    }
}
