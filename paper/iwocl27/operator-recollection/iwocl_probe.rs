//! Local diagnostic; raw artifacts live outside the repository.
use meganeura::{DType, Graph, TensorType, graph::Op};
use std::time::Instant;

fn fill(n: usize, seed: usize) -> Vec<f32> {
    if std::env::var_os("GAP_RANDOM").is_some() {
        let mut state = seed as u32;
        return (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                ((state % 251) as f32 - 125.) * 0.004
            })
            .collect();
    }
    (0..n)
        .map(|i| (((i * 31 + seed * 17) % 251) as f32 - 125.) * 0.004)
        .collect()
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
fn sample(s: &mut meganeura::Session, e: &mut blade_graphics::CommandEncoder) -> f64 {
    e.start();
    for _ in 0..30 {
        s.record(e).unwrap();
    }
    let gpu = s.context();
    let sync = gpu.submit(e);
    assert!(gpu.wait_for(&sync, !0).unwrap());
    s.track_submission(sync);
    let t = e.last_timing();
    assert_eq!(t.passes.len(), 30);
    t.done.duration_since(t.passes[0].1).as_secs_f64() * 1e3 / 30.
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let name = &args[1];
    let layout = std::env::var("GAP_LAYOUT").unwrap_or_else(|_| "nn".into());
    let addend = std::env::var_os("GAP_ADDEND").is_some();
    let splits: usize = std::env::var("GAP_SPLITS")
        .map(|s| s.parse().unwrap())
        .unwrap_or(1);
    let output_storage = std::env::var("GAP_OUTPUT_STORAGE").unwrap_or_else(|_| "f32".into());
    let dtype = match args.get(2).map(String::as_str).unwrap_or("f32") {
        "f16" => DType::F16,
        "bf16" => DType::BF16,
        _ => DType::F32,
    };
    let shapes = std::fs::read_to_string(&args[3]).unwrap();
    let line = shapes
        .lines()
        .find(|l| l.split_whitespace().nth(1) == Some(name))
        .unwrap();
    let fields: Vec<_> = line.split_whitespace().collect();
    let dims: Vec<usize> = fields[2..].iter().map(|s| s.parse().unwrap()).collect();
    let mut g = Graph::new();
    let mut leaf = |name: &str, shape: Vec<usize>| {
        let parameter = name == "b";
        let op = if parameter {
            Op::Parameter { name: name.into() }
        } else {
            Op::Input { name: name.into() }
        };
        let stored = if dtype == DType::BF16 || (fields[0] == "conv" && dtype == DType::F16) {
            DType::F32
        } else {
            dtype
        };
        let id = g.add_raw_node(op, vec![], TensorType::new(shape, stored));
        if dtype == DType::BF16 {
            g.to_bf16(id)
        } else {
            id
        }
    };
    let (x, w, x_len, w_len, flops) = if fields[0] == "gemm" {
        let (m, k, n) = (dims[0], dims[1], dims[2]);
        (
            leaf(
                "a",
                if layout == "at" {
                    vec![k, m]
                } else {
                    vec![m, k]
                },
            ),
            leaf(
                "b",
                if layout == "bt" {
                    vec![n, k]
                } else {
                    vec![k, n]
                },
            ),
            m * k,
            k * n,
            2. * (m * k * n) as f64,
        )
    } else {
        let (ci, h, ww, co, k, s, p) = (
            dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6],
        );
        let (oh, ow) = ((h + 2 * p - k) / s + 1, (ww + 2 * p - k) / s + 1);
        (
            leaf("a", vec![ci * h * ww]),
            leaf("b", vec![co * ci * k * k]),
            ci * h * ww,
            co * ci * k * k,
            2. * (co * oh * ow * ci * k * k) as f64,
        )
    };
    let out = if fields[0] == "gemm" {
        match layout.as_str() {
            "at" => g.matmul_at(x, w),
            "bt" => g.matmul_bt(x, w),
            _ => g.matmul(x, w),
        }
    } else {
        g.conv2d(
            x,
            w,
            1,
            dims[0] as u32,
            dims[1] as u32,
            dims[2] as u32,
            dims[3] as u32,
            dims[4] as u32,
            dims[4] as u32,
            dims[5] as u32,
            dims[6] as u32,
        )
    };
    let out_len = g.node(out).ty.num_elements();
    let out = if addend {
        let ty = g.node(out).ty.clone();
        let c = g.input("c", &ty.shape);
        let op = match layout.as_str() {
            "at" => Op::FusedMatMulATAdd,
            "bt" => Op::FusedMatMulBTAdd,
            _ => Op::FusedMatMulAdd,
        };
        g.add_raw_node(op, vec![x, w, c], ty)
    } else {
        out
    };
    g.set_outputs(vec![out]);
    let mut config = meganeura::SessionConfig::inference_from_env();
    config.optimize.mode = meganeura::optimize::OptimizeMode::Off;
    config.runtime.serial_dispatch = true;
    config.optimize.no_winograd = std::env::var_os("GAP_NO_WINOGRAD").is_some();
    if let Ok(tile) = std::env::var("GAP_WORKGROUP_TILE") {
        let d: Vec<u32> = tile.split(',').map(|s| s.parse().unwrap()).collect();
        config.runtime.workgroup_matmul = Some(meganeura::codegen::WorkgroupMatmulShape {
            rows: d[0],
            columns: d[1],
            k_stage: d[2],
            threads: d[3],
            stage_operands: d.get(4).copied().unwrap_or(0) != 0,
            subgroup_rows: d.get(5).copied().unwrap_or(0),
            prefetch: d.get(6).copied().unwrap_or(0) != 0,
        });
    }
    config.tune = false;
    let runtime_options = config.runtime.clone();
    let mut session = meganeura::build(&g, config).0;
    if std::env::var_os("GAP_STATIC_DIMENSIONS").is_some() {
        let mut plan = session.plan().clone();
        let mut count = 0;
        for d in &mut plan.dispatches {
            if let meganeura::compile::Kernel::CooperativeTyped {
                ref mut specialize, ..
            } = d.kernel
            {
                *specialize = true;
                count += 1;
            }
        }
        assert_eq!(count, 1);
        let gpu = session.context();
        drop(session);
        session = meganeura::Session::with_context_opts(plan, gpu, runtime_options.clone());
    }
    if output_storage != "f32" {
        assert_eq!(fields[0], "gemm");
        let mut plan = session.plan().clone();
        let storage = if output_storage == "f16" {
            DType::F16
        } else {
            DType::BF16
        };
        let mut changed = 0;
        for d in &mut plan.dispatches {
            if let meganeura::compile::Kernel::CooperativeWorkgroup {
                types: Some(ref mut types),
                ..
            }
            | meganeura::compile::Kernel::CooperativeTyped { ref mut types, .. } = d.kernel
            {
                types.output = storage;
                plan.buffers[d.output_buffer.0 as usize] /= 2;
                changed += 1;
            }
        }
        assert_eq!(changed, 1, "half-output probe needs a typed kernel");
        let gpu = session.context();
        drop(session);
        session = meganeura::Session::with_context_opts(plan, gpu, runtime_options.clone());
    }
    if splits > 1 {
        assert_eq!(output_storage, "f32");
        assert!(!addend);
        let mut plan = session.plan().clone();
        let mut changed = 0;
        for d in &mut plan.dispatches {
            let count = match d.kernel {
                meganeura::compile::Kernel::CooperativeWorkgroup {
                    shape,
                    splits: ref mut count,
                    ..
                } => {
                    assert!(splits as u32 <= dims[1] as u32 / shape.k_stage);
                    count
                }
                meganeura::compile::Kernel::CooperativeTyped { ref mut splits, .. } => splits,
                _ => continue,
            };
            *count = splits as u32;
            d.workgroups[2] = splits as u32;
            plan.buffers[d.output_buffer.0 as usize] *= splits;
            changed += 1;
        }
        assert_eq!(changed, 1);
        let gpu = session.context();
        drop(session);
        session = meganeura::Session::with_context_opts(plan, gpu, runtime_options.clone());
    }
    if let Ok(storage) = std::env::var("GAP_WINOGRAD_STORAGE") {
        use meganeura::compile::{Kernel, ShaderEntry};
        let storage = if storage == "bf16" {
            DType::BF16
        } else {
            DType::F16
        };
        let gpu = session.context();
        let caps = gpu.capabilities();
        let shapes = if storage == DType::F16 {
            &caps.cooperative_matrix.f16_f32_shapes
        } else {
            &caps.cooperative_matrix.bf16_f32_shapes
        };
        let native = meganeura::codegen::checked_cooperative_shape(shapes).unwrap();
        let mut plan = session.plan().clone();
        let index = plan
            .dispatches
            .iter()
            .position(|d| d.shader == ShaderEntry::WinogradBatchedMatMul)
            .unwrap();
        let [m, n, k, _] = plan.dispatches[index].params[..] else {
            panic!("Winograd shape")
        };
        let tile = if n == 16 {
            [native[0], 16]
        } else {
            [32.min(256 / caps.subgroup_size / 2 * native[0]), 32]
        };
        assert!(
            m.is_multiple_of(tile[0]) && n.is_multiple_of(tile[1]) && k.is_multiple_of(native[2])
        );
        let inputs = plan.dispatches[index].input_buffers.clone();
        for buffer in inputs {
            let p = plan
                .dispatches
                .iter_mut()
                .find(|d| d.output_buffer == buffer)
                .unwrap();
            assert!(matches!(
                p.shader,
                ShaderEntry::WinogradInputTransform | ShaderEntry::WinogradWeightTransform
            ));
            p.kernel = Kernel::WinogradTransform(storage);
            plan.buffers[buffer.0 as usize] /= 2;
        }
        plan.dispatches[index].kernel = Kernel::WinogradMatmul { storage, tile };
        plan.dispatches[index].workgroups = [n / tile[1], m / tile[0], 16];
        drop(session);
        session = meganeura::Session::with_context_opts(
            plan,
            gpu,
            meganeura::runtime::SessionOptions::from_env(),
        );
    }
    let mut uploads = vec![("a", x_len, 7), ("b", w_len, 1)];
    if addend {
        uploads.push(("c", out_len, 13));
    }
    for (name, n, seed) in uploads {
        let mut values = fill(n, seed);
        if fields[0] == "conv" && dtype == DType::F16 {
            for v in &mut values {
                *v = half::f16::from_f32(*v).to_f32();
            }
        }
        if name == "b" {
            session.set_parameter(name, &values);
            continue;
        }
        let storage = if name == "c"
            || dtype == DType::BF16
            || (fields[0] == "conv" && dtype == DType::F16)
        {
            DType::F32
        } else {
            dtype
        };
        let bytes = match storage {
            DType::F16 => values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect::<Vec<_>>(),
            DType::BF16 => values
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                .collect(),
            _ => bytemuck::cast_slice(&values).to_vec(),
        };
        let (ptr, size) = session.input_host_ptr(name).unwrap();
        assert!(bytes.len() <= size);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
    }
    if let Ok(seconds) = std::env::var("GAP_TUNE_SECONDS") {
        let options = meganeura::tune::TuneOptions {
            max_time: std::time::Duration::from_secs(seconds.parse().unwrap()),
            max_scratch_bytes: std::env::var("GAP_TUNE_SCRATCH_MB")
                .map(|mb| mb.parse::<usize>().unwrap() << 20)
                .unwrap_or(meganeura::tune::TuneOptions::default().max_scratch_bytes),
            ..Default::default()
        };
        let report = session.tune_with(options).unwrap();
        if let Ok(path) = std::env::var("GAP_TUNE_REPORT") {
            std::fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        }
    }
    session.step();
    session.wait();
    let gpu = session.context();
    if std::env::var_os("GAP_SHADER_DIR").is_some() {
        eprintln!("PIPELINE_STATS {:?}", session.get_pipeline_statistics());
    }
    let labels: Vec<_> = session
        .plan()
        .dispatches
        .iter()
        .map(|d| format!("{:?} {:?} {:?}", d.shader, d.workgroups, d.kernel))
        .collect();
    let mut encoder = gpu.create_command_encoder(blade_graphics::CommandEncoderDesc {
        name: "instruction-probe",
        buffer_count: 1,
        manual_barriers: false,
    });
    let start = Instant::now();
    while std::env::var_os("GAP_CHECK_ONLY").is_none() && start.elapsed().as_secs_f32() < 1. {
        sample(&mut session, &mut encoder);
    }
    let times: Vec<_> = (0..if std::env::var_os("GAP_CHECK_ONLY").is_some() {
        1
    } else {
        30
    })
        .map(|_| sample(&mut session, &mut encoder))
        .collect();
    gpu.destroy_command_encoder(&mut encoder);
    let values = if output_storage == "f32" {
        let raw = session.read_output(out_len * splits);
        (0..out_len)
            .map(|i| (0..splits).map(|j| raw[j * out_len + i]).sum())
            .collect()
    } else {
        assert_eq!(out_len % 2, 0);
        let raw = session.read_output(out_len / 2);
        bytemuck::cast_slice::<f32, u16>(&raw)
            .iter()
            .map(|&bits| {
                if output_storage == "f16" {
                    half::f16::from_bits(bits).to_f32()
                } else {
                    half::bf16::from_bits(bits).to_f32()
                }
            })
            .collect::<Vec<_>>()
    };
    assert!(values.iter().all(|v| v.is_finite()));
    if let Ok(path) = std::env::var("GAP_OUTPUT") {
        std::fs::write(path, bytemuck::cast_slice(&values)).unwrap();
    }
    let ms = median(&mut times.clone());
    println!(
        "{}",
        serde_json::json!({"shape":name,"layout":layout,"addend":addend,"output_storage":output_storage,"splits":splits,"random":std::env::var_os("GAP_RANDOM").is_some(),"protocol":"supported-internal-bf16-f32-conv-inputs","dtype":format!("{dtype:?}"),"gpu_ms":ms,"tflops":flops/ms/1e9,"samples_ms":times,"dispatches":labels})
    );
}
