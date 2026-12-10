//! Machine profile for measured search.
//!
//! A short calibration with Meganeura's own kernels, bounded by a slice of the
//! tuning budget. It measures how to time this machine (submission round
//! trip, pass and dispatch overhead) and roughly how long work takes there
//! (streaming bandwidth, matmul throughput, parallel width).
//! Nothing is keyed by device name or persisted; a caller can pass a profile
//! through [`crate::TuneCalibration::Profile`] instead.

use super::{Gpu, Pipelines, Session, create_gen_shader, create_profiled_pipeline};
use crate::compile::{BufferRef, Dispatch, ShaderEntry};
use crate::tune::{MachineProfile, median};
use blade_graphics as bg;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// `dst = src * a + b` over vec4 elements: one read and one write per element.
const STREAM_SHADER: &str = "
struct Params { count: u32, columns: u32, pad0: u32, pad1: u32 }
var<storage> src: array<vec4<f32>>;
var<storage, read_write> dst: array<vec4<f32>>;
var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * params.columns + id.x;
    if index < params.count {
        dst[index] = src[index] * 1.0001 + vec4<f32>(0.5);
    }
}
";

/// A fixed amount of dependent arithmetic per workgroup, with 16 KiB of
/// workgroup memory so that residency resembles a tiled matmul.
const WIDTH_SHADER: &str = "
struct Params { iterations: u32, pad0: u32, pad1: u32, pad2: u32 }
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;
var<workgroup> tile: array<f32, 4096>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    for (var i = lid; i < 4096u; i += 256u) {
        tile[i] = f32(i) * 0.001;
    }
    workgroupBarrier();
    // Two dependent chains that converge instead of overflowing.
    var x = tile[lid];
    var y = tile[4095u - lid];
    for (var i = 0u; i < params.iterations; i++) {
        x = fma(x, 0.9999, 0.0001);
        y = fma(y, 0.9999, 0.0002);
    }
    workgroupBarrier();
    tile[lid] = x + y;
    workgroupBarrier();
    if lid == 0u {
        dst[group.x] = tile[(group.x + 1u) % 256u];
    }
}
";

#[derive(blade_macros::ShaderData)]
struct StreamData {
    src: bg::BufferPiece,
    dst: bg::BufferPiece,
    params: StreamParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct StreamParams {
    count: u32,
    columns: u32,
    pad0: u32,
    pad1: u32,
}

#[derive(blade_macros::ShaderData)]
struct WidthData {
    dst: bg::BufferPiece,
    params: WidthParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct WidthParams {
    iterations: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Largest workgroup count the parallel-width probe tries.
const MAX_WIDTH: u32 = 8192;
/// Largest square matmul the throughput probe tries.
const MAX_MATMUL: usize = 2048;
/// Largest streaming buffer, per direction.
const MAX_STREAM_BYTES: usize = 64 << 20;

#[derive(Clone, Copy)]
struct Resources {
    budget: Duration,
    scratch_bytes: usize,
    /// Also the measurements only a per-candidate estimate reads.
    candidates: bool,
}

impl Resources {
    fn covers(self, other: Self) -> bool {
        self.budget >= other.budget
            && self.scratch_bytes >= other.scratch_bytes
            && self.candidates >= other.candidates
    }
}

#[derive(Default)]
struct ProfileState {
    profile: Option<MachineProfile>,
    // Keep the resource frontier, not independent maxima: (long, small) and
    // (short, large) have not tried the combination (long, large).
    attempted: Vec<Resources>,
}

#[derive(Default)]
struct ProfileCache {
    state: Mutex<ProfileState>,
    measuring: Mutex<()>,
}

impl ProfileCache {
    fn get(&self) -> Option<MachineProfile> {
        self.state.lock().unwrap().profile.clone()
    }

    fn measure(
        &self,
        resources: Resources,
        calibrate: impl FnOnce(&mut MachineProfile),
    ) -> MachineProfile {
        // Do not spend this caller's search budget waiting for another search.
        // Readers keep seeing the last completed profile during an upgrade.
        let Ok(_measuring) = self.measuring.try_lock() else {
            return self.get().unwrap_or_default();
        };
        let mut state = self.state.lock().unwrap();
        let mut profile = state.profile.get_or_insert_default().clone();
        if (complete(&profile) && !resources.candidates)
            || resources.budget.is_zero()
            || resources.scratch_bytes <= super::tuning::ENCODER_SCRATCH_BYTES
            || state.attempted.iter().any(|&old| old.covers(resources))
        {
            return profile;
        }
        state.attempted.retain(|&old| !resources.covers(old));
        state.attempted.push(resources);
        drop(state);
        calibrate(&mut profile);
        self.state.lock().unwrap().profile = Some(profile.clone());
        profile
    }
}

/// Empty submissions timed for the round trip.
const ROUND_TRIPS: usize = 4;

/// The empty round trip from `trips`, when every try fit in its slice. One
/// slow try that ran past the slice, such as a submission queued behind other
/// work on a shared queue, is no estimate: kept, it would be subtracted from
/// every later host sample and clip them all to zero.
fn settled_round_trip(trips: &[f64]) -> Option<f64> {
    (trips.len() == ROUND_TRIPS).then(|| trips.iter().copied().fold(f64::INFINITY, f64::min))
}

fn complete(profile: &MachineProfile) -> bool {
    profile.submit_round_trip.is_some()
        && (!profile.gpu_timestamps || profile.pass_overhead.is_some())
        && profile.dispatch_overhead.is_some()
        && profile.parallel_width.is_some()
        && profile.bandwidth.is_some()
        && profile.matmul_flops.is_some()
}

type ProfileEntry = (Weak<Gpu>, bool, Arc<ProfileCache>);
static PROFILES: Mutex<Vec<ProfileEntry>> = Mutex::new(Vec::new());

/// Lookup only: callers asking whether probes are pending must not submit GPU
/// work, compile pipelines, or wait for an in-progress calibration.
pub(super) fn cached_profile(gpu: &Arc<Gpu>, timestamps: bool) -> Option<MachineProfile> {
    let profiles = PROFILES.lock().unwrap();
    profiles
        .iter()
        .find_map(|&(ref context, timing, ref profile)| {
            (std::ptr::eq(context.as_ptr(), Arc::as_ptr(gpu)) && timing == timestamps)
                .then(|| profile.get())
                .flatten()
        })
}

/// Reuse measurements per context/timing mode, within a soft budget. A partial
/// profile can fill missing measurements with a larger resource allowance;
/// repeated short searches do not keep paying for the same unfinished work.
/// Neither the global lock nor the profile-state lock is held during GPU work.
///
/// `candidates` adds what [`crate::TuneClass::estimate_tile`] reads: the
/// streaming sweep and the cooperative and integer-dot rates. They get as
/// long again as `budget`, after the ordinary measurements.
pub(crate) fn machine_profile(
    gpu: &Arc<Gpu>,
    timestamps: bool,
    budget: Duration,
    max_scratch_bytes: usize,
    candidates: bool,
) -> (MachineProfile, Duration) {
    // A listed `Weak` keeps its context address from being reused.
    let slot = {
        let mut profiles = PROFILES.lock().unwrap();
        profiles.retain(|entry| entry.0.strong_count() != 0);
        if let Some(entry) = profiles
            .iter()
            .find(|entry| std::ptr::eq(entry.0.as_ptr(), Arc::as_ptr(gpu)) && entry.1 == timestamps)
        {
            Arc::clone(&entry.2)
        } else {
            let slot = Arc::new(ProfileCache::default());
            profiles.push((Arc::downgrade(gpu), timestamps, Arc::clone(&slot)));
            slot
        }
    };
    let mut elapsed = Duration::ZERO;
    let profile = slot.measure(
        Resources {
            budget,
            scratch_bytes: max_scratch_bytes,
            candidates,
        },
        |profile| {
            let start = Instant::now();
            calibrate(
                gpu,
                timestamps,
                budget,
                max_scratch_bytes,
                candidates,
                profile,
            );
            elapsed = start.elapsed();
            log::info!("machine profile: {profile:?}");
        },
    );
    (profile, elapsed)
}

fn calibrate(
    gpu: &Arc<Gpu>,
    timestamps: bool,
    budget: Duration,
    max_scratch_bytes: usize,
    candidates: bool,
    profile: &mut MachineProfile,
) {
    let Some(buffer_budget) = max_scratch_bytes.checked_sub(super::tuning::ENCODER_SCRATCH_BYTES)
    else {
        return;
    };
    if budget.is_zero() || buffer_budget == 0 {
        return;
    }
    let memory = gpu.memory_stats();
    if memory.budget != 0
        && super::tuning::ENCODER_SCRATCH_BYTES as u64
            > super::safe_device_memory_remaining(memory.usage, memory.budget)
    {
        return;
    }
    let _span = tracing::info_span!("machine_calibration").entered();
    let start = Instant::now();
    // Reserve time for the useful cost-model measurements. Width discovery
    // must not consume the whole allowance before bandwidth/matmul start.
    let mut bench = Bench::new(gpu, timestamps, start + budget / 8, buffer_budget, profile);
    profile.gpu_timestamps = bench.timestamps;
    bench.overheads(profile);
    bench.deadline = start + budget / 4;
    if profile.parallel_width.is_none() {
        profile.parallel_width = bench.parallel_width();
    }
    bench.deadline = start + budget / 2;
    // Retry a cold pipeline after the first short slice.
    bench.overheads(profile);
    if profile.bandwidth.is_none() {
        profile.bandwidth = bench.bandwidth();
    }
    bench.deadline = start + budget;
    if profile.matmul_flops.is_none() {
        bench.matmul(profile);
    }
    if candidates {
        // After the ordinary measurements, which keep their own slices.
        bench.deadline = start + budget * 2;
        if profile.dram_bandwidth.is_none() {
            bench.stream_sweep(profile);
        }
        bench.coop_matmul(profile);
        if profile.int_dot_ops.is_none() {
            bench.int_dot(profile);
        }
    }
    // A round trip no slice could settle gets what is left of the allowance.
    bench.settle_round_trip();
    if let Some(round_trip_ms) = bench.round_trip_ms {
        profile
            .submit_round_trip
            .get_or_insert(Duration::from_secs_f64(round_trip_ms / 1e3));
    }
    bench.finish();
    profile.elapsed += start.elapsed();
}

/// Timing harness: GPU pass timestamps when the context records them, the
/// host clock around one submission otherwise.
struct Bench<'a> {
    gpu: &'a Arc<Gpu>,
    encoder: bg::CommandEncoder,
    timestamps: bool,
    deadline: Instant,
    /// Empty submit-and-wait, in milliseconds, removed from host timings.
    round_trip_ms: Option<f64>,
    /// Measured timed-pass overhead, in milliseconds, removed from timestamps.
    pass_ms: f64,
    buffers: Vec<bg::Buffer>,
    pipelines: Vec<bg::ComputePipeline>,
    /// Index of the streaming pipeline, compiled on first use.
    stream: Option<usize>,
    max_scratch_bytes: usize,
}

impl<'a> Bench<'a> {
    fn new(
        gpu: &'a Arc<Gpu>,
        timestamps: bool,
        deadline: Instant,
        max_scratch_bytes: usize,
        profile: &MachineProfile,
    ) -> Self {
        let encoder = gpu.create_command_encoder(bg::CommandEncoderDesc {
            name: "machine_calibration",
            buffer_count: 1,
            manual_barriers: false,
        });
        let mut bench = Self {
            gpu,
            encoder,
            timestamps: timestamps && gpu.capabilities().timing,
            deadline,
            round_trip_ms: profile
                .submit_round_trip
                .map(|time| time.as_secs_f64() * 1e3),
            pass_ms: profile.pass_overhead.unwrap_or_default().as_secs_f64() * 1e3,
            buffers: Vec::new(),
            pipelines: Vec::new(),
            stream: None,
            max_scratch_bytes,
        };
        bench.settle_round_trip();
        bench
    }

    /// Time the empty round trip in the current slice, unless it is known.
    fn settle_round_trip(&mut self) {
        if self.round_trip_ms.is_some() {
            return;
        }
        let mut trips = Vec::new();
        for _ in 0..ROUND_TRIPS {
            if self.expired() {
                break;
            }
            let start = Instant::now();
            self.encoder.start();
            let sync = self.gpu.submit(&mut self.encoder);
            let _ = super::wait_for_timed_encoder(self.gpu, &sync, &mut self.encoder, false);
            trips.push(start.elapsed().as_secs_f64() * 1e3);
        }
        self.round_trip_ms = settled_round_trip(&trips);
    }

    fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    fn buffer(&mut self, name: &'static str, bytes: usize) -> bg::Buffer {
        let buffer = self.gpu.create_buffer(bg::BufferDesc {
            name,
            size: bytes as u64,
            memory: bg::Memory::Device,
        });
        // Normal, finite values: uninitialized memory can hold denormals or NaNs.
        self.encoder.start();
        self.encoder
            .transfer("calibration_fill")
            .fill_buffer(buffer.into(), bytes as u64, 0x3c);
        let sync = self.gpu.submit(&mut self.encoder);
        let _ = super::wait_for_timed_encoder(self.gpu, &sync, &mut self.encoder, false);
        self.buffers.push(buffer);
        buffer
    }

    fn release(&mut self, buffers: &[bg::Buffer]) {
        for &buffer in buffers {
            self.gpu.destroy_buffer(buffer);
        }
        self.buffers.retain(|buffer| !buffers.contains(buffer));
    }

    fn stream_pipeline(&mut self) -> Option<usize> {
        if self.stream.is_none() {
            self.stream = self.pipeline::<StreamData>("calibration_stream", STREAM_SHADER);
        }
        self.stream
    }

    fn pipeline<D: bg::ShaderData>(&mut self, name: &str, source: &str) -> Option<usize> {
        if self.expired() {
            return None;
        }
        let module = crate::codegen::ShaderModule::new(source);
        let shader = create_gen_shader(self.gpu, module)
            .map_err(|error| log::warn!("calibration shader {name} rejected: {error}"))
            .ok()?;
        let layout = <D as bg::ShaderData>::layout();
        self.pipelines.push(create_profiled_pipeline(
            self.gpu,
            name.to_owned(),
            &layout,
            shader.at("main"),
        ));
        Some(self.pipelines.len() - 1)
    }

    /// Room for `bytes` more without approaching the device budget.
    fn fits_memory(&self, bytes: usize) -> bool {
        if bytes > self.max_scratch_bytes {
            return false;
        }
        let stats = self.gpu.memory_stats();
        stats.budget == 0
            || (bytes as u64) <= super::safe_device_memory_remaining(stats.usage, stats.budget) / 2
    }

    /// Milliseconds of each of `count` runs of `encode`. With timestamps, all
    /// runs share one submission, one pass each; otherwise each run is its own
    /// submission, timed on the host less the empty round trip.
    fn time(
        &mut self,
        count: usize,
        mut encode: impl FnMut(&mut bg::CommandEncoder, &[bg::ComputePipeline]),
    ) -> Vec<f64> {
        if self.expired() {
            return Vec::new();
        }
        if self.timestamps {
            self.encoder.start();
            for _ in 0..count {
                encode(&mut self.encoder, &self.pipelines);
            }
            let sync = self.gpu.submit(&mut self.encoder);
            let timings = super::wait_for_timed_encoder(self.gpu, &sync, &mut self.encoder, true)
                .ok()
                .flatten();
            if let Some(timings) = timings.filter(|t| t.passes.len() == count) {
                return timings
                    .pass_durations()
                    .map(|(_, duration)| (duration.as_secs_f64() * 1e3 - self.pass_ms).max(0.0))
                    .collect();
            }
            return Vec::new();
        }
        // Host samples mean something only less the empty round trip.
        self.settle_round_trip();
        let Some(round_trip_ms) = self.round_trip_ms else {
            return Vec::new();
        };
        let mut samples = Vec::new();
        for _ in 0..count {
            if self.expired() {
                break;
            }
            let start = Instant::now();
            self.encoder.start();
            encode(&mut self.encoder, &self.pipelines);
            let sync = self.gpu.submit(&mut self.encoder);
            let _ = super::wait_for_timed_encoder(self.gpu, &sync, &mut self.encoder, false);
            samples.push((start.elapsed().as_secs_f64() * 1e3 - round_trip_ms).max(0.0));
        }
        samples
    }

    /// Duration worth timing: long enough that the clock and submission jitter
    /// are small next to it.
    fn target_ms(&self) -> f64 {
        if self.timestamps {
            (20.0 * self.pass_ms).clamp(0.25, 8.0)
        } else {
            (20.0 * self.round_trip_ms.unwrap_or_default()).clamp(1.0, 8.0)
        }
    }

    fn record_stream(
        encoder: &mut bg::CommandEncoder,
        pipelines: &[bg::ComputePipeline],
        stream: usize,
        data: &StreamData,
        grid: [u32; 3],
        dispatches: u32,
    ) {
        let mut pass = encoder.compute("calibration_stream");
        for dispatch in 0..dispatches {
            if dispatch != 0 {
                pass.barrier();
            }
            let mut pc = pass.with(&pipelines[stream]);
            pc.bind(0, data);
            pc.dispatch(grid);
        }
    }

    /// Overhead of a timed pass and of one more dispatch inside a pass, from
    /// a one-workgroup streaming dispatch.
    fn overheads(&mut self, profile: &mut MachineProfile) {
        const DISPATCHES: u32 = 32;
        if profile.dispatch_overhead.is_some()
            && (!self.timestamps || profile.pass_overhead.is_some())
        {
            return;
        }
        let Some(stream) = self.stream_pipeline() else {
            return;
        };
        let bytes = 256 * 16;
        if self.expired() || !self.fits_memory(2 * bytes) {
            return;
        }
        let (src, dst) = (
            self.buffer("calibration_src", bytes),
            self.buffer("calibration_dst", bytes),
        );
        let data = StreamData {
            src: src.into(),
            dst: dst.into(),
            params: StreamParams {
                count: 256,
                columns: 256,
                pad0: 0,
                pad1: 0,
            },
        };
        let single = self.time(DISPATCHES as usize, |encoder, pipelines| {
            Self::record_stream(encoder, pipelines, stream, &data, [1, 1, 1], 1)
        });
        let batched = self.time(3, |encoder, pipelines| {
            Self::record_stream(encoder, pipelines, stream, &data, [1, 1, 1], DISPATCHES)
        });
        if !single.is_empty() && !batched.is_empty() {
            let single = median(&single);
            if self.timestamps {
                let overhead = profile
                    .pass_overhead
                    .get_or_insert(Duration::from_secs_f64(single / 1e3));
                self.pass_ms = overhead.as_secs_f64() * 1e3;
            }
            let extra = (median(&batched) - single).max(0.0) / f64::from(DISPATCHES - 1);
            profile
                .dispatch_overhead
                .get_or_insert(Duration::from_secs_f64(extra / 1e3));
        }
        self.release(&[src, dst]);
    }

    /// Workgroups that run concurrently before a fixed-work kernel slows down.
    fn parallel_width(&mut self) -> Option<u32> {
        if self.expired() || !self.fits_memory(MAX_WIDTH as usize * 4) {
            return None;
        }
        let width = self.pipeline::<WidthData>("calibration_width", WIDTH_SHADER)?;
        if self.expired() {
            return None;
        }
        let dst = self.buffer("calibration_width", MAX_WIDTH as usize * 4);
        let measure = |bench: &mut Self, groups: u32, iterations: u32| {
            let samples = bench.time(3, |encoder, pipelines| {
                let mut pass = encoder.compute("calibration_width");
                let mut pc = pass.with(&pipelines[width]);
                pc.bind(
                    0,
                    &WidthData {
                        dst: dst.into(),
                        params: WidthParams {
                            iterations,
                            pad0: 0,
                            pad1: 0,
                            pad2: 0,
                        },
                    },
                );
                pc.dispatch([groups, 1, 1]);
            });
            (!samples.is_empty()).then(|| median(&samples))
        };
        let result = (|| {
            // Lengthen one workgroup's work until it is worth timing.
            let target = self.target_ms();
            let mut iterations = 256;
            let mut single = measure(self, 1, iterations)?;
            while single < target && iterations < 1 << 22 && !self.expired() {
                iterations *= 2;
                single = measure(self, 1, iterations)?;
            }
            let mut width = 1;
            let mut groups = 2;
            while groups <= MAX_WIDTH && !self.expired() {
                let elapsed = measure(self, groups, iterations)?;
                if elapsed <= 1.25 * single {
                    width = groups;
                }
                if elapsed > 1.5 * single {
                    break;
                }
                groups *= 2;
            }
            Some(width)
        })();
        // Also release after missing timings or a deadline: the next stage
        // gets the same scratch allowance, not an additional allocation.
        self.release(&[dst]);
        result
    }

    /// Streaming bandwidth at the first size worth timing.
    fn bandwidth(&mut self) -> Option<f64> {
        let stream = self.stream_pipeline()?;
        let target = self.target_ms();
        let mut bytes = 1 << 16;
        let mut rate = None;
        while bytes <= MAX_STREAM_BYTES && !self.expired() && self.fits_memory(2 * bytes) {
            let (src, dst) = (
                self.buffer("calibration_src", bytes),
                self.buffer("calibration_dst", bytes),
            );
            let count = (bytes / 16) as u32;
            let groups = count.div_ceil(256);
            let columns_groups = groups.min(32768);
            let data = StreamData {
                src: src.into(),
                dst: dst.into(),
                params: StreamParams {
                    count,
                    columns: columns_groups * 256,
                    pad0: 0,
                    pad1: 0,
                },
            };
            let measure = |bench: &mut Self, repeats: u32| {
                bench.time(3, |encoder, pipelines| {
                    Self::record_stream(
                        encoder,
                        pipelines,
                        stream,
                        &data,
                        [columns_groups, groups.div_ceil(columns_groups), 1],
                        repeats,
                    );
                })
            };
            let samples = measure(self, 1);
            if samples.is_empty() {
                self.release(&[src, dst]);
                return rate;
            }
            let mut elapsed = median(&samples);
            if elapsed == 0.0 && !self.timestamps {
                // Amortize a stale cold-submit estimate over enough useful work
                // to avoid clipping every host sample to zero.
                const REPEATS: u32 = 32;
                let samples = measure(self, REPEATS);
                if !samples.is_empty() {
                    elapsed = median(&samples) / f64::from(REPEATS);
                }
            }
            self.release(&[src, dst]);
            if elapsed > 0.0 {
                rate = Some(2.0 * bytes as f64 / (elapsed / 1e3));
            }
            if elapsed >= target {
                break;
            }
            bytes *= 4;
        }
        rate
    }

    /// Streaming rates over working sets of 256 KiB to 128 MiB: the rate
    /// while the data stays in cache, the working set that still gets it, and
    /// the rate once it does not. Nothing is recorded unless the sweep ran
    /// its largest size: one cut short by the deadline or the scratch limit
    /// has no sample past the cache, and a later call with more time or
    /// scratch can finish it.
    fn stream_sweep(&mut self, profile: &mut MachineProfile) {
        const SIZES: [usize; 6] = [
            128 << 10,
            512 << 10,
            2 << 20,
            8 << 20,
            24 << 20,
            MAX_STREAM_BYTES,
        ];
        let Some(stream) = self.stream_pipeline() else {
            return;
        };
        let mut points: Vec<(u64, f64)> = Vec::new();
        for bytes in SIZES {
            if self.expired() || !self.fits_memory(2 * bytes) {
                return;
            }
            let (src, dst) = (
                self.buffer("calibration_src", bytes),
                self.buffer("calibration_dst", bytes),
            );
            let count = (bytes / 16) as u32;
            let groups = count.div_ceil(256);
            let columns_groups = groups.min(32768);
            let data = StreamData {
                src: src.into(),
                dst: dst.into(),
                params: StreamParams {
                    count,
                    columns: columns_groups * 256,
                    pad0: 0,
                    pad1: 0,
                },
            };
            // Repeat a small working set inside one pass, so that it stays
            // in cache and the pass is long enough to time.
            let repeats: u32 = if bytes <= (2 << 20) {
                16
            } else if bytes <= (8 << 20) {
                4
            } else {
                1
            };
            let samples = self.time(3, |encoder, pipelines| {
                Self::record_stream(
                    encoder,
                    pipelines,
                    stream,
                    &data,
                    [columns_groups, groups.div_ceil(columns_groups), 1],
                    repeats,
                );
            });
            self.release(&[src, dst]);
            if samples.is_empty() {
                return;
            }
            // A host clock can clip a small working set to zero.
            let elapsed = median(&samples) / f64::from(repeats);
            if elapsed > 0.0 {
                points.push(((2 * bytes) as u64, 2.0 * bytes as f64 / (elapsed / 1e3)));
            }
        }
        let Some(&(_, dram)) = points
            .last()
            .filter(|point| point.0 == 2 * MAX_STREAM_BYTES as u64)
        else {
            return;
        };
        let cache = points.iter().map(|&(_, rate)| rate).fold(dram, f64::max);
        profile.dram_bandwidth = Some(dram);
        profile.cache_bandwidth = Some(cache);
        // The largest working set still nearer the cache rate than the other.
        let middle = (cache + dram) * 0.5;
        profile.cache_working_set = points
            .iter()
            .rev()
            .find(|&&(_, rate)| rate >= middle)
            .map(|&(bytes, _)| bytes);
    }

    /// Throughput of native cooperative F16 and F32 matrix multiplication,
    /// when supported by the device.
    fn coop_matmul(&mut self, profile: &mut MachineProfile) {
        let capabilities = self.gpu.capabilities();
        let probes = [
            (
                crate::DType::F16,
                1024usize,
                profile.coop_f16_flops.is_none(),
            ),
            (
                crate::DType::F32,
                512usize,
                profile.coop_f32_flops.is_none(),
            ),
        ];
        for (dtype, size, needed) in probes {
            if !needed || self.expired() {
                continue;
            }
            if !crate::runtime::typed_matrix_supported(self.gpu, dtype) {
                continue;
            }
            let elem = crate::codegen::MatrixTypes::bytes(dtype);
            let ab_bytes = size * size * elem;
            let c_bytes = size * size * 4;
            if !self.fits_memory(2 * ab_bytes + c_bytes) {
                continue;
            }
            let (dispatch, knobs) = typed_matmul_dispatch(size, dtype);
            let key = Pipelines::key(&dispatch, &capabilities);
            let Ok(pipeline) = Pipelines::compile(self.gpu, knobs, None, &dispatch, &key, None)
            else {
                continue;
            };
            if self.expired() {
                break;
            }
            let buffers = [
                self.buffer("calibration_coop_a", ab_bytes),
                self.buffer("calibration_coop_b", ab_bytes),
                self.buffer("calibration_coop_c", c_bytes),
            ];
            let pieces: Vec<bg::BufferPiece> = buffers.iter().map(|&b| b.into()).collect();
            let samples = self.time(3, |encoder, _| {
                let mut pass = encoder.compute("calibration_coop");
                let mut pc = pass.with(&pipeline.raw);
                Session::bind_dispatch(&pieces, &dispatch, &mut pc);
                pc.dispatch(dispatch.workgroups);
            });
            self.release(&buffers);
            if !samples.is_empty() {
                let elapsed = median(&samples);
                if elapsed > 0.0 {
                    let workgroups = dispatch.workgroups.iter().map(|&w| u64::from(w)).product();
                    let flops = 2.0 * (size as f64).powi(3);
                    let rate = flops / (elapsed / 1e3) / profile.wave_utilization(workgroups);
                    if dtype == crate::DType::F16 {
                        profile.coop_f16_flops = Some(rate);
                    } else {
                        profile.coop_f32_flops = Some(rate);
                    }
                }
            }
        }
    }

    /// Throughput of packed integer-dot (`dot4I8Packed`) Q8 GEMV, when supported.
    fn int_dot(&mut self, profile: &mut MachineProfile) {
        let capabilities = self.gpu.capabilities();
        if !capabilities.shader_integer_dot_product || self.expired() {
            return;
        }
        let (k, n) = (2048usize, 4096usize);
        let a_bytes = k * 4;
        let b_bytes = n * (k / 32) * 36;
        let c_bytes = n * 4;
        if !self.fits_memory(a_bytes + b_bytes + c_bytes) {
            return;
        }
        let (dispatch, knobs) = int_dot_gemv_dispatch(k, n);
        let key = Pipelines::key(&dispatch, &capabilities);
        let Ok(pipeline) = Pipelines::compile(self.gpu, knobs, None, &dispatch, &key, None) else {
            return;
        };
        if self.expired() {
            return;
        }
        let buffers = [
            self.buffer("calibration_q8_a", a_bytes),
            self.buffer("calibration_q8_b", b_bytes),
            self.buffer("calibration_q8_c", c_bytes),
        ];
        let pieces: Vec<bg::BufferPiece> = buffers.iter().map(|&b| b.into()).collect();
        let samples = self.time(3, |encoder, _| {
            let mut pass = encoder.compute("calibration_int_dot");
            let mut pc = pass.with(&pipeline.raw);
            Session::bind_dispatch(&pieces, &dispatch, &mut pc);
            pc.dispatch(dispatch.workgroups);
        });
        self.release(&buffers);
        if !samples.is_empty() {
            let elapsed = median(&samples);
            if elapsed > 0.0 {
                let workgroups = dispatch.workgroups.iter().map(|&w| u64::from(w)).product();
                let ops = 2.0 * (k as f64) * (n as f64);
                profile.int_dot_ops =
                    Some(ops / (elapsed / 1e3) / profile.wave_utilization(workgroups));
            }
        }
    }

    /// Throughput of the ordinary f32 matmul at the first size worth timing,
    /// scaled to a fully occupied machine.
    fn matmul(&mut self, profile: &mut MachineProfile) {
        let capabilities = self.gpu.capabilities();
        let target = self.target_ms();
        let mut size = 64;
        while size <= MAX_MATMUL && !self.expired() && self.fits_memory(3 * size * size * 4) {
            let (dispatch, knobs) = matmul_dispatch(size);
            let key = Pipelines::key(&dispatch, &capabilities);
            let pipeline = match Pipelines::compile(self.gpu, knobs, None, &dispatch, &key, None) {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    log::warn!("calibration matmul rejected: {error}");
                    return;
                }
            };
            if self.expired() {
                break;
            }
            let bytes = size * size * 4;
            let buffers = [
                self.buffer("calibration_a", bytes),
                self.buffer("calibration_b", bytes),
                self.buffer("calibration_c", bytes),
            ];
            let pieces: Vec<bg::BufferPiece> = buffers.iter().map(|&b| b.into()).collect();
            let samples = self.time(3, |encoder, _| {
                let mut pass = encoder.compute("calibration_matmul");
                let mut pc = pass.with(&pipeline.raw);
                Session::bind_dispatch(&pieces, &dispatch, &mut pc);
                pc.dispatch(dispatch.workgroups);
            });
            let elapsed = (!samples.is_empty()).then(|| median(&samples));
            let done = elapsed.is_none_or(|elapsed| elapsed >= target)
                || size == MAX_MATMUL
                || self.expired();
            if let Some(elapsed) = elapsed.filter(|&elapsed| elapsed > 0.0) {
                let workgroups = dispatch.workgroups.iter().map(|&w| u64::from(w)).product();
                let flops = 2.0 * (size as f64).powi(3);
                profile.matmul_flops =
                    Some(flops / (elapsed / 1e3) / profile.wave_utilization(workgroups));
            }
            self.release(&buffers);
            if done {
                break;
            }
            size *= 2;
        }
    }

    fn finish(mut self) {
        let buffers = std::mem::take(&mut self.buffers);
        self.release(&buffers);
        for mut pipeline in self.pipelines.drain(..) {
            self.gpu.destroy_compute_pipeline(&mut pipeline);
        }
        self.gpu.destroy_command_encoder(&mut self.encoder);
    }
}

/// The ordinary compiled dispatch for a square f32 product, with scratch
/// bindings A=0, B=1, C=2.
fn matmul_dispatch(size: usize) -> (Dispatch, crate::compile::TuningKnobs) {
    let mut graph = crate::Graph::new();
    let a = graph.input("a", &[size, size]);
    let b = graph.input("b", &[size, size]);
    let y = graph.matmul(a, b);
    graph.set_outputs(vec![y]);
    let plan = crate::compile::compile(&graph);
    let mut dispatch = plan
        .dispatches
        .into_iter()
        .find(|dispatch| dispatch.shader == ShaderEntry::MatMul)
        .expect("a square product compiles to MatMul");
    dispatch.input_buffers = vec![BufferRef(0), BufferRef(1)];
    dispatch.output_buffer = BufferRef(2);
    (dispatch, plan.knobs)
}

fn typed_matmul_dispatch(
    size: usize,
    dtype: crate::DType,
) -> (Dispatch, crate::compile::TuningKnobs) {
    let mut graph = crate::Graph::new();
    let (a, b) = match dtype {
        crate::DType::F16 => (
            graph.parameter_f16("a", &[size, size]),
            graph.parameter_f16("b", &[size, size]),
        ),
        _ => (
            graph.input("a", &[size, size]),
            graph.input("b", &[size, size]),
        ),
    };
    let y = graph.matmul(a, b);
    graph.set_outputs(vec![y]);
    let plan = crate::compile::compile(&graph);
    let mut dispatch = plan
        .dispatches
        .into_iter()
        .find(|dispatch| dispatch.shader == ShaderEntry::MatMul)
        .expect("a square product compiles to MatMul");
    let types = if dtype == crate::DType::F16 {
        crate::codegen::MatrixTypes::reduced(crate::DType::F16)
    } else {
        crate::codegen::MatrixTypes::F32
    };
    dispatch.kernel = crate::compile::Kernel::CooperativeTyped {
        types,
        splits: 1,
        specialize: false,
    };
    let n_tiles = (size as u32).div_ceil(32);
    dispatch.workgroups = [n_tiles, n_tiles, 1];
    dispatch.input_buffers = vec![BufferRef(0), BufferRef(1)];
    dispatch.output_buffer = BufferRef(2);
    (dispatch, plan.knobs)
}

fn int_dot_gemv_dispatch(k: usize, n: usize) -> (Dispatch, crate::compile::TuningKnobs) {
    let mut graph = crate::Graph::new();
    let a = graph.input("a", &[1, k]);
    let b = graph.parameter_q8("b", &[k, n]);
    let y = graph.matmul(a, b);
    graph.set_outputs(vec![y]);
    let plan = crate::compile::compile_with_caps(
        &graph,
        &crate::compile::CompileOptions {
            quantized_activations: true,
            ..Default::default()
        },
        crate::codegen::CoopCaps::default(),
        0,
    );
    let mut dispatch = plan
        .dispatches
        .into_iter()
        .find(|dispatch| dispatch.shader == ShaderEntry::MatMulGemv)
        .expect("Q8 M=1 product compiles to MatMulGemv");
    dispatch.input_buffers = vec![BufferRef(0), BufferRef(1)];
    dispatch.output_buffer = BufferRef(2);
    (dispatch, plan.knobs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_profiles_retry_new_resource_combinations_without_repeating_work() {
        let cache = ProfileCache::default();
        let resources = |ms, mib: usize| Resources {
            budget: Duration::from_millis(ms),
            scratch_bytes: mib << 20,
            candidates: false,
        };
        let unused = |_: &mut MachineProfile| panic!("calibration must be reused");
        assert!(cache.get().is_none());
        assert_eq!(
            cache.measure(resources(0, 64), unused),
            MachineProfile::default()
        );
        assert_eq!(
            cache.measure(resources(100, 1), unused),
            MachineProfile::default()
        );
        let first = cache.measure(resources(100, 2), |profile| {
            profile.bandwidth = Some(1e9);
        });
        assert_eq!(cache.measure(resources(100, 2), unused), first);
        assert_eq!(cache.measure(resources(50, 2), unused), first);
        // More memory with less time is a new opportunity, but must not erase
        // the previous time allowance from the frontier.
        let second = cache.measure(resources(50, 4), |profile| {
            assert_eq!(*profile, first);
            assert_eq!(cache.get(), Some(first.clone()));
            // Another search can read or reuse the prior profile during this
            // upgrade; it neither waits nor starts a concurrent calibration.
            assert_eq!(cache.measure(resources(1000, 64), unused), first);
            profile.matmul_flops = Some(2e9);
        });
        assert_eq!(cache.measure(resources(100, 2), unused), second);
        // Independent maxima would incorrectly suppress this combination.
        let third = cache.measure(resources(100, 4), |profile| {
            assert_eq!(*profile, second);
            profile.parallel_width = Some(8);
        });
        assert_eq!(cache.measure(resources(100, 4), unused), third);
        let complete = cache.measure(resources(200, 4), |profile| {
            profile.submit_round_trip = Some(Duration::from_micros(50));
            profile.dispatch_overhead = Some(Duration::from_micros(1));
        });
        assert_eq!(cache.measure(resources(1000, 64), unused), complete);
    }

    #[test]
    fn a_round_trip_needs_every_try_inside_its_slice() {
        assert_eq!(settled_round_trip(&[0.3, 0.2, 0.25, 0.4]), Some(0.2));
        // One try that ran past its slice.
        assert_eq!(settled_round_trip(&[571.0]), None);
        assert_eq!(settled_round_trip(&[]), None);
    }

    /// Calibration on a queue that other work keeps busy, as on a shared test
    /// context: the empty submission waits behind that work. On Lavapipe the
    /// work outlasts the first slice; a faster device finishes it sooner.
    #[test]
    fn a_round_trip_behind_queued_work_is_not_kept() {
        let gpu = crate::reference::gpu::shared_context();
        let unknown = MachineProfile::default();
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut busy = Bench::new(&gpu, false, deadline, 256 << 20, &unknown);
        let stream = busy.stream_pipeline().unwrap();
        let bytes = 32 << 20;
        let (src, dst) = (
            busy.buffer("busy_src", bytes),
            busy.buffer("busy_dst", bytes),
        );
        let count = (bytes / 16) as u32;
        let groups = count.div_ceil(256);
        let columns_groups = groups.min(32768);
        let data = StreamData {
            src: src.into(),
            dst: dst.into(),
            params: StreamParams {
                count,
                columns: columns_groups * 256,
                pad0: 0,
                pad1: 0,
            },
        };
        busy.encoder.start();
        let grid = [columns_groups, groups.div_ceil(columns_groups), 1];
        Bench::record_stream(&mut busy.encoder, &busy.pipelines, stream, &data, grid, 64);
        let sync = gpu.submit(&mut busy.encoder);

        let mut profile = MachineProfile::default();
        let resources = super::super::tuning::ENCODER_SCRATCH_BYTES + (64 << 10);
        calibrate(
            &gpu,
            false,
            Duration::from_secs(1),
            resources,
            false,
            &mut profile,
        );
        let _ = super::super::wait_for_timed_encoder(&gpu, &sync, &mut busy.encoder, false);
        busy.release(&[src, dst]);
        busy.finish();
        // A round trip kept from behind the queued work would clip every
        // host sample of this calibration to zero, leaving it incomplete.
        calibrate(
            &gpu,
            false,
            Duration::from_secs(60),
            64 << 20,
            false,
            &mut profile,
        );
        assert!(complete(&profile), "{profile:?}");
    }

    /// What one calibration adds to a partial profile. The cache frontier is
    /// checked above, and `tests/race.rs` covers the per-context cache.
    #[test]
    fn larger_allowances_fill_missing_measurements_and_preserve_existing_ones() {
        let gpu = crate::reference::gpu::shared_context();
        // An expired first slice must not record an unmeasured zero round trip.
        let mut profile = MachineProfile::default();
        calibrate(
            &gpu,
            false,
            Duration::from_nanos(1),
            64 << 20,
            false,
            &mut profile,
        );
        assert!(profile.submit_round_trip.is_none(), "{profile:?}");
        // Enough for overhead/width and the smallest matmul, but not even the
        // smallest bandwidth probe after reserving the encoder's scratch.
        let resources = super::super::tuning::ENCODER_SCRATCH_BYTES + (64 << 10);
        calibrate(
            &gpu,
            false,
            Duration::from_secs(1),
            resources,
            false,
            &mut profile,
        );
        assert!(profile.bandwidth.is_none(), "{profile:?}");
        let first = profile.clone();
        // Each probe stops at its own target, so a long allowance costs
        // nothing here. A short one fails on a loaded runner, which then
        // misses the slice reserved for bandwidth.
        calibrate(
            &gpu,
            false,
            Duration::from_secs(60),
            64 << 20,
            false,
            &mut profile,
        );
        let second = profile;
        assert!(complete(&second), "{second:?}");
        assert!(second.elapsed >= first.elapsed);
        macro_rules! preserved {
            ($field:ident) => {
                if first.$field.is_some() {
                    assert_eq!(second.$field, first.$field);
                }
            };
        }
        preserved!(submit_round_trip);
        preserved!(dispatch_overhead);
        preserved!(parallel_width);
        preserved!(matmul_flops);
    }

    #[test]
    #[ignore = "GPU calibration; run with --ignored to inspect a profile"]
    fn calibration_measures_within_its_budget() {
        let gpu = crate::reference::gpu::shared_context();
        let budget = Duration::from_millis(500);
        let mut profile = MachineProfile::default();
        let timing = crate::GpuOptions::from_env().timing;
        calibrate(&gpu, timing, budget, 64 << 20, false, &mut profile);
        eprintln!("{profile:#?}");
        // Calibration is soft-bounded: one in-flight measurement may overrun.
        assert!(profile.elapsed < budget * 4, "{profile:?}");
        assert!(profile.bandwidth.is_some_and(|rate| rate > 0.0));
        assert!(profile.matmul_flops.is_some_and(|rate| rate > 0.0));
        assert!(profile.parallel_width.is_some_and(|width| width >= 1));
        assert!(profile.dram_bandwidth.is_none() && profile.int_dot_ops.is_none());
        // What a screened search adds, in as long again.
        let ordinary = profile.elapsed;
        calibrate(&gpu, timing, budget, 64 << 20, true, &mut profile);
        eprintln!("with candidate measurements: {profile:#?}");
        assert!(profile.elapsed - ordinary < budget * 8, "{profile:?}");
    }
}
