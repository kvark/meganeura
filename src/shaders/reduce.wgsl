struct Params {
    len: u32,
    // Mean divisor; zero means `len`. Set when this dispatch finishes a mean
    // over partial sums, whose count is not the mean's element count.
    divisor: u32,
    // `argmax_split`: the columns one workgroup scans, or zero in the
    // dispatch that combines the winners.
    chunk: u32,
    _pad2: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;
var<workgroup> wg_data: array<f32, 256>;
var<workgroup> wg_index: array<u32, 256>;

// Sum of a grid-strided slice of `src`. A single workgroup covers the whole
// input; with several, each covers its share and the caller finishes the
// partial sums with a second, single-workgroup dispatch.
fn slice_sum(tid: u32, group: u32, groups: u32) -> f32 {
    var acc = 0.0;
    let start = group * 256u;
    var idx = start + tid;
    let stride = groups * 256u;
    // Every invocation of the workgroup runs the same trip count. Adreno 660
    // (driver 0530.53) returned garbage from this helper when the strided
    // loop's exit diverged within a wave, e.g. 1000 elements in one group.
    let trips = select(0u, (params.len - start - 1u) / stride + 1u, params.len > start);
    for (var trip = 0u; trip < trips; trip++) {
        if idx < params.len {
            acc += src[idx];
        }
        idx += stride;
    }
    wg_data[tid] = acc;
    workgroupBarrier();

    // Tree reduction
    var half = 128u;
    loop {
        if half == 0u { break; }
        if tid < half {
            wg_data[tid] += wg_data[tid + half];
        }
        workgroupBarrier();
        half >>= 1u;
    }
    return wg_data[0];
}

@compute @workgroup_size(256)
fn sum_all(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let total = slice_sum(lid.x, wgid.x, groups.x);
    if lid.x == 0u {
        dst[wgid.x] = total;
    }
}

@compute @workgroup_size(256)
fn mean_all(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let total = slice_sum(lid.x, wgid.x, groups.x);
    if lid.x == 0u {
        if groups.x == 1u {
            dst[0] = total / f32(select(params.len, params.divisor, params.divisor != 0u));
        } else {
            // A partial sum; the finishing dispatch divides.
            dst[wgid.x] = total;
        }
    }
}

const NO_INDEX: u32 = 0xffffffffu;

fn is_nan(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7fffffffu) > 0x7f800000u;
}

// Whether `(value, index)` beats `(best, best_index)`: a larger value, or an
// equal one in an earlier column. `NO_INDEX` marks no candidate.
fn beats(value: f32, index: u32, best: f32, best_index: u32) -> bool {
    return index != NO_INDEX
        && (best_index == NO_INDEX || value > best || (value == best && index < best_index));
}

// Argmax over rows of `len` columns, in two dispatches. With a nonzero
// `chunk`, each workgroup scans `chunk` columns of a row and writes their
// first largest value and its column to `dst` as a pair. NaNs are skipped,
// except one in column 0, which the reference never replaces: it is written
// as (+inf, 0) and so wins every comparison. With a zero `chunk`, each
// workgroup reads the `len` pairs of one row and writes the winning column.
@compute @workgroup_size(256)
fn argmax_split(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let tid = lid.x;
    var best = 0.0;
    var best_index = NO_INDEX;
    if params.chunk != 0u {
        let parts = (params.len + params.chunk - 1u) / params.chunk;
        let row = wgid.x / parts;
        let start = (wgid.x % parts) * params.chunk;
        let end = min(start + params.chunk, params.len);
        let base = row * params.len;
        // Each lane visits its columns in order, so a strictly larger value
        // is the only one that replaces its winner.
        for (var col = start + tid; col < end; col += 256u) {
            let value = src[base + col];
            if !is_nan(value) && (best_index == NO_INDEX || value > best) {
                best = value;
                best_index = col;
            }
        }
        if start == 0u && tid == 0u && is_nan(src[base]) {
            best = bitcast<f32>(0x7f800000u);
            best_index = 0u;
        }
    } else {
        let base = wgid.x * params.len;
        for (var part = tid; part < params.len; part += 256u) {
            let value = src[2u * (base + part)];
            let column = src[2u * (base + part) + 1u];
            let index = select(u32(column), NO_INDEX, column < 0.0);
            if beats(value, index, best, best_index) {
                best = value;
                best_index = index;
            }
        }
    }
    wg_data[tid] = best;
    wg_index[tid] = best_index;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if tid < half && beats(wg_data[tid + half], wg_index[tid + half], wg_data[tid], wg_index[tid]) {
            wg_data[tid] = wg_data[tid + half];
            wg_index[tid] = wg_index[tid + half];
        }
        workgroupBarrier();
    }
    if tid == 0u {
        let index = wg_index[0];
        if params.chunk != 0u {
            // Columns stay below 2^24, so `f32` holds them exactly.
            dst[2u * wgid.x] = wg_data[0];
            dst[2u * wgid.x + 1u] = select(f32(index), -1.0, index == NO_INDEX);
        } else {
            dst[wgid.x] = f32(select(index, 0u, index == NO_INDEX));
        }
    }
}
