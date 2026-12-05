// LayerNorm per-row statistics for fused contraction prologues:
// writes mean_out[row] and rstd_out[row] = rsqrt(var + eps), matching
// layer_norm.wgsl's two-pass mean / squared-deviation reduction.

struct Params {
    rows: u32,
    cols: u32,
    eps_bits: u32,
    _pad: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> mean_out: array<f32>;
var<storage, read_write> rstd_out: array<f32>;
var<uniform> params: Params;

const WG_SIZE: u32 = 128u;

var<workgroup> partial: array<f32, WG_SIZE>;
var<workgroup> wg_mean: f32;

fn reduce_partial(tid: u32) {
    var stride = WG_SIZE / 2u;
    while stride > 0u {
        if tid < stride {
            partial[tid] += partial[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
}

@compute @workgroup_size(128)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wgid.x;
    if row >= params.rows { return; }
    let offset = row * params.cols;
    let cols = params.cols;
    let eps = bitcast<f32>(params.eps_bits);
    let tid = lid.x;

    var s = 0.0;
    for (var j = tid; j < cols; j = j + WG_SIZE) {
        s += src[offset + j];
    }
    partial[tid] = s;
    workgroupBarrier();
    reduce_partial(tid);
    if tid == 0u {
        wg_mean = partial[0] / f32(cols);
    }
    workgroupBarrier();
    let mean = wg_mean;

    var ss = 0.0;
    for (var j = tid; j < cols; j = j + WG_SIZE) {
        let d = src[offset + j] - mean;
        ss += d * d;
    }
    partial[tid] = ss;
    workgroupBarrier();
    reduce_partial(tid);
    if tid == 0u {
        mean_out[row] = mean;
        rstd_out[row] = inverseSqrt(partial[0] / f32(cols) + eps);
    }
}
