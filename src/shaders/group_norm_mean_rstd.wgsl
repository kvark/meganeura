// GroupNorm per-(batch, group) statistics for fused contraction / Winograd
// prologues: writes mean_out[ng] and rstd_out[ng] = rsqrt(var + eps).
//
// `from_src` reduces directly from NCHW `src` (chunks == 1).
// `from_partials` combines `GroupNormStats` `(sum, M2)` slices via Chan et al.
// (chunks > 1), replacing the full-image `GroupNormApply` write + read.

struct Params {
    batch: u32,
    channels: u32,
    spatial: u32,
    num_groups: u32,
    eps_bits: u32,
    chunks: u32,
    apply_silu: u32,
    _pad2: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> mean_out: array<f32>;
var<storage, read_write> rstd_out: array<f32>;
var<uniform> params: Params;
var<workgroup> wg_data: array<f32, 256>;
var<workgroup> wg_data_sq: array<f32, 256>;

fn sum_eight(v: array<f32, 8>) -> f32 {
    return ((v[0] + v[4]) + (v[2] + v[6]))
         + ((v[1] + v[5]) + (v[3] + v[7]));
}

@compute @workgroup_size(256)
fn from_src(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ng = wgid.x;
    if ng >= params.batch * params.num_groups { return; }

    let n = ng / params.num_groups;
    let group = ng % params.num_groups;
    let tid = lid.x;
    let eps = bitcast<f32>(params.eps_bits);

    let channels_per_group = params.channels / params.num_groups;
    let group_size = channels_per_group * params.spatial;
    let c_start = group * channels_per_group;

    var sum_val = 0.0;
    var j = tid;
    loop {
        if j >= group_size { break; }
        let idx = (n * params.channels + c_start) * params.spatial + j;
        sum_val += src[idx];
        j += 256u;
    }
    wg_data[tid] = sum_val;
    workgroupBarrier();

    var stride = 64u;
    loop {
        if stride == 0u { break; }
        if tid < stride {
            wg_data[tid] = (wg_data[tid] + wg_data[tid + 2u * stride])
                + (wg_data[tid + stride] + wg_data[tid + 3u * stride]);
        }
        workgroupBarrier();
        stride >>= 2u;
    }
    let mean = wg_data[0] / f32(group_size);
    workgroupBarrier();

    var var_val = 0.0;
    j = tid;
    loop {
        if j >= group_size { break; }
        let idx = (n * params.channels + c_start) * params.spatial + j;
        let d = src[idx] - mean;
        var_val += d * d;
        j += 256u;
    }
    wg_data[tid] = var_val;
    workgroupBarrier();

    stride = 64u;
    loop {
        if stride == 0u { break; }
        if tid < stride {
            wg_data[tid] = (wg_data[tid] + wg_data[tid + 2u * stride])
                + (wg_data[tid + stride] + wg_data[tid + 3u * stride]);
        }
        workgroupBarrier();
        stride >>= 2u;
    }
    if tid == 0u {
        mean_out[ng] = mean;
        rstd_out[ng] = inverseSqrt(wg_data[0] / f32(group_size) + eps);
    }
}

@compute @workgroup_size(256)
fn from_partials(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ng = wgid.x;
    if ng >= params.batch * params.num_groups { return; }

    let chunks = params.chunks;
    let tid = lid.x;
    let eps = bitcast<f32>(params.eps_bits);
    let channels_per_group = params.channels / params.num_groups;
    let group_size = channels_per_group * params.spatial;
    let chunk_size = group_size / chunks;

    var mean = 0.0;
    var variance = 0.0;
    if chunks <= 8u {
        // Only the invocation that writes the result needs the partials.
        if tid == 0u {
            var sums: array<f32, 8>;
            var m2: array<f32, 8>;
            for (var p = 0u; p < chunks; p++) {
                sums[p] = src[(ng * chunks + p) * 2u];
                m2[p] = src[(ng * chunks + p) * 2u + 1u];
            }
            mean = sum_eight(sums) / f32(group_size);
            for (var p = 0u; p < chunks; p++) {
                let d = sums[p] / f32(chunk_size) - mean;
                m2[p] += f32(chunk_size) * d * d;
            }
            variance = sum_eight(m2) / f32(group_size);
        }
    } else {
        var sum_val = 0.0;
        var p = tid;
        loop {
            if p >= chunks { break; }
            sum_val += src[(ng * chunks + p) * 2u];
            p += 256u;
        }
        wg_data[tid] = sum_val;
        workgroupBarrier();
        var stride = 64u;
        loop {
            if stride == 0u { break; }
            if tid < stride {
                wg_data[tid] = (wg_data[tid] + wg_data[tid + 2u * stride])
                    + (wg_data[tid + stride] + wg_data[tid + 3u * stride]);
            }
            workgroupBarrier();
            stride >>= 2u;
        }
        let count = f32(group_size);
        mean = wg_data[0] / count;
        workgroupBarrier();

        var m2_val = 0.0;
        p = tid;
        loop {
            if p >= chunks { break; }
            let chunk_mean = src[(ng * chunks + p) * 2u] / f32(chunk_size);
            let d = chunk_mean - mean;
            m2_val += src[(ng * chunks + p) * 2u + 1u] + f32(chunk_size) * d * d;
            p += 256u;
        }
        wg_data_sq[tid] = m2_val;
        workgroupBarrier();
        stride = 64u;
        loop {
            if stride == 0u { break; }
            if tid < stride {
                wg_data_sq[tid] = (wg_data_sq[tid] + wg_data_sq[tid + 2u * stride])
                    + (wg_data_sq[tid + stride] + wg_data_sq[tid + 3u * stride]);
            }
            workgroupBarrier();
            stride >>= 2u;
        }
        variance = wg_data_sq[0] / count;
    }

    if tid == 0u {
        mean_out[ng] = mean;
        rstd_out[ng] = inverseSqrt(variance + eps);
    }
}
