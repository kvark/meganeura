//! Measures this device's kernel costs and writes them as JSON, for
//! `TuneOptions::kernel_costs`: `kernel_costs OUT.json [SECONDS]`.
//! `MEGANEURA_DEVICE_ID` picks the device.

use meganeura::{GpuOptions, KernelCosts};
use std::time::{Duration, Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("usage: kernel_costs OUT.json [SECONDS]");
    let seconds = args.next().map_or(600, |s| s.parse().expect("seconds"));
    let gpu = meganeura::init_gpu_context_with(GpuOptions::from_env()).expect("GPU context");
    let start = Instant::now();
    let costs = KernelCosts::measure(&gpu.into(), Duration::from_secs(seconds));
    println!(
        "{} kernels in {:.0} s, {:.1} us per dispatch",
        costs.kernels.len(),
        start.elapsed().as_secs_f64(),
        costs.dispatch_ms * 1e3
    );
    std::fs::write(out, serde_json::to_string(&costs).unwrap()).expect("write");
}
