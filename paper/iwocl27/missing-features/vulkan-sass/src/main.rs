//! VK_NV_cooperative_matrix2 probe: print the device's flexible matrix shapes,
//! or build one GEMM pipeline, print its executable statistics, time it with
//! GPU timestamps and check sampled outputs against an f64 reference.
//!
//!   cm2probe info
//!   cm2probe run SHADER.spv BM BN M N K
//!   cm2probe compile SHADER.spv BINDINGS PUSH_BYTES [ID=VALUE ...]
//!   cm2probe denorm SHADER.spv
//!
//! `compile` only creates the pipeline (for disassembly). `denorm` checks that
//! a cooperative F16 product keeps subnormal operands.
//!
//! MEGANEURA_DEVICE_ID selects the device (default 12036, the RTX 5070).

use ash::vk;
use std::ffi::{c_void, CStr};
use std::ptr::null_mut;

#[repr(C)]
#[derive(Clone, Copy)]
struct FlexProps {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    m: u32,
    n: u32,
    k: u32,
    a: vk::ComponentTypeKHR,
    b: vk::ComponentTypeKHR,
    c: vk::ComponentTypeKHR,
    result: vk::ComponentTypeKHR,
    saturating: vk::Bool32,
    scope: vk::ScopeKHR,
    invocations: u32,
}

#[repr(C)]
struct Cm2Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    // workgroup scope, flexible dimensions, reductions, conversions,
    // per-element operations, tensor addressing, block loads
    flags: [vk::Bool32; 7],
}

#[repr(C)]
struct Cm2Props {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    max_workgroup_size: u32,
    max_dimension: u32,
    reserved_shared_memory: u32,
}

type FlexFn = unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut FlexProps) -> vk::Result;

fn memory_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> u32 {
    let wanted = [
        vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    ];
    for flags in wanted {
        for i in 0..props.memory_type_count {
            if bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags) {
                return i;
            }
        }
    }
    panic!("no host-visible memory type");
}

unsafe fn print_statistics(instance: &ash::Instance, device: &ash::Device, pipeline: vk::Pipeline) {
    let pe = ash::khr::pipeline_executable_properties::Device::new(instance, device);
    let executables = pe
        .get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline))
        .unwrap();
    for index in 0..executables.len() as u32 {
        let stats = pe
            .get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(pipeline).executable_index(index))
            .unwrap();
        let line: Vec<String> = stats
            .iter()
            .map(|s| {
                let value = match s.format {
                    vk::PipelineExecutableStatisticFormatKHR::BOOL32 => s.value.b32.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64.to_string(),
                    _ => format!("{:.3}", s.value.f64),
                };
                format!("{}={}", s.name_as_c_str().unwrap().to_string_lossy(), value)
            })
            .collect();
        println!("stats: {}", line.join(", "));
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let want_id: u32 = std::env::var("MEGANEURA_DEVICE_ID").ok().and_then(|v| v.parse().ok()).unwrap_or(12036);
    unsafe {
        let entry = ash::Entry::load().unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .unwrap();
        let pdev = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .find(|&d| instance.get_physical_device_properties(d).device_id == want_id)
            .expect("device");
        let props = instance.get_physical_device_properties(pdev);
        let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();

        // Every supported feature in the chain is enabled.
        let mut cm2 = Cm2Features { s_type: vk::StructureType::from_raw(1000593000), p_next: null_mut(), flags: [0; 7] };
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut pexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default();
        coop.p_next = &mut cm2 as *mut _ as *mut c_void;
        pexec.p_next = &mut coop as *mut _ as *mut c_void;
        v13.p_next = &mut pexec as *mut _ as *mut c_void;
        v12.p_next = &mut v13 as *mut _ as *mut c_void;
        v11.p_next = &mut v12 as *mut _ as *mut c_void;
        f2.p_next = &mut v11 as *mut _ as *mut c_void;
        instance.get_physical_device_features2(pdev, &mut f2);

        if args.get(1).map(String::as_str) == Some("info") {
            println!("{name}: coopmat2 features [workgroup, flexible, reductions, conversions, per-element, tensor, block loads] = {:?}", cm2.flags);
            let mut cm2p = Cm2Props { s_type: vk::StructureType::from_raw(1000593002), p_next: null_mut(), max_workgroup_size: 0, max_dimension: 0, reserved_shared_memory: 0 };
            let mut p2 = vk::PhysicalDeviceProperties2::default();
            p2.p_next = &mut cm2p as *mut _ as *mut c_void;
            instance.get_physical_device_properties2(pdev, &mut p2);
            println!(
                "workgroup scope max invocations {}, max flexible dimension {}, reserved shared memory {} B, max shared memory {} B",
                cm2p.max_workgroup_size, cm2p.max_dimension, cm2p.reserved_shared_memory,
                props.limits.max_compute_shared_memory_size
            );
            let f: FlexFn = std::mem::transmute(
                entry
                    .get_instance_proc_addr(instance.handle(), c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV".as_ptr())
                    .expect("flexible dimensions query"),
            );
            let mut count = 0;
            f(pdev, &mut count, null_mut());
            let blank = FlexProps {
                s_type: vk::StructureType::from_raw(1000593001), p_next: null_mut(), m: 0, n: 0, k: 0,
                a: vk::ComponentTypeKHR::FLOAT16, b: vk::ComponentTypeKHR::FLOAT16, c: vk::ComponentTypeKHR::FLOAT16,
                result: vk::ComponentTypeKHR::FLOAT16, saturating: 0, scope: vk::ScopeKHR::DEVICE, invocations: 0,
            };
            let mut list = vec![blank; count as usize];
            f(pdev, &mut count, list.as_mut_ptr());
            for x in &list {
                println!(
                    "  granularity M{} N{} K{}  A {:?} B {:?} C {:?} R {:?}  scope {:?}  invocations {}",
                    x.m, x.n, x.k, x.a, x.b, x.c, x.result, x.scope, x.invocations
                );
            }
            return;
        }

        let family = instance
            .get_physical_device_queue_family_properties(pdev)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .unwrap() as u32;
        let available: Vec<String> = instance
            .enumerate_device_extension_properties(pdev)
            .unwrap()
            .iter()
            .map(|e| e.extension_name_as_c_str().unwrap().to_string_lossy().into_owned())
            .collect();
        let mut extensions = vec![c"VK_KHR_cooperative_matrix".as_ptr()];
        if available.iter().any(|e| e == "VK_NV_cooperative_matrix2") {
            extensions.push(c"VK_NV_cooperative_matrix2".as_ptr());
        } else {
            coop.p_next = null_mut();
        }
        let statistics = available.iter().any(|e| e == "VK_KHR_pipeline_executable_properties");
        if statistics {
            extensions.push(c"VK_KHR_pipeline_executable_properties".as_ptr());
        } else {
            v13.p_next = &mut coop as *mut _ as *mut c_void;
        }
        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&extensions);
        device_info.p_next = &f2 as *const _ as *const c_void;
        let device = instance.create_device(pdev, &device_info, None).unwrap();
        let queue = device.get_device_queue(family, 0);
        let mem_props = instance.get_physical_device_memory_properties(pdev);

        if args[1] == "denorm" {
            // cm2probe denorm SHADER.spv: one 8x16x16 F16 product with A = 2^-20
            // (subnormal) and B = 1; every output should be 2^-16.
            let make = |bytes: u64| {
                let buffer = device
                    .create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None)
                    .unwrap();
                let req = device.get_buffer_memory_requirements(buffer);
                let memory = device
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(memory_type(&mem_props, req.memory_type_bits)),
                        None,
                    )
                    .unwrap();
                device.bind_buffer_memory(buffer, memory, 0).unwrap();
                (buffer, device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()).unwrap())
            };
            let (ba, pa) = make(8 * 16 * 2);
            let (bb, pb) = make(16 * 16 * 2);
            let (bc, pc) = make(8 * 16 * 4);
            let tiny = half::f16::from_f32(2f32.powi(-20));
            assert!(!tiny.is_normal() && tiny.to_f32() > 0.0);
            for i in 0..8 * 16 {
                *(pa as *mut half::f16).add(i) = tiny;
            }
            for i in 0..16 * 16 {
                *(pb as *mut half::f16).add(i) = half::f16::ONE;
            }
            std::ptr::write_bytes(pc as *mut u8, 0xFF, 8 * 16 * 4);
            let bindings: Vec<_> = (0..3)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap();
            let layouts = [set_layout];
            let pipeline_layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None)
                .unwrap();
            let code = ash::util::read_spv(&mut std::fs::File::open(&args[2]).unwrap()).unwrap();
            let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(16);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if props.vendor_id == 0x8086 {
                stage = stage.push_next(&mut subgroup);
            }
            let pipeline = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pipeline_layout)], None)
                .map_err(|(_, e)| e)
                .unwrap()[0];
            let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(3)];
            let pool = device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
                .unwrap();
            let set = device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))
                .unwrap()[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                [ba, bb, bc].iter().map(|&b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]).collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);
            let cmd_pool = device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
                .unwrap();
            let cb = device
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(1))
                .unwrap()[0];
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipeline_layout, 0, &[set], &[]);
            device.cmd_dispatch(cb, 1, 1, 1);
            device.end_command_buffer(cb).unwrap();
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let cbs = [cb];
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            let c = std::slice::from_raw_parts(pc as *const f32, 8 * 16);
            let want = 2f32.powi(-16);
            let exact = c.iter().filter(|&&x| x == want).count();
            let zero = c.iter().filter(|&&x| x == 0.0).count();
            println!("{name}: {exact}/128 outputs exact (2^-16), {zero} zero, first {:e}", c[0]);
            return;
        }

        if args[1] == "compile" {
            // cm2probe compile SHADER.spv BINDINGS PUSH_BYTES [ID=VALUE ...]: create the
            // pipeline with these specialization constants and print its statistics.
            let bindings: Vec<_> = (0..args[3].parse::<u32>().unwrap())
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap();
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(args[4].parse().unwrap())];
            let layouts = [set_layout];
            let pipeline_layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None)
                .unwrap();
            let mut entries = Vec::new();
            let mut data = Vec::<u32>::new();
            for (i, pair) in args[5..].iter().enumerate() {
                let (id, value) = pair.split_once('=').unwrap();
                entries.push(vk::SpecializationMapEntry::default().constant_id(id.parse().unwrap()).offset(4 * i as u32).size(4));
                data.push(value.parse().unwrap());
            }
            let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4);
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(bytes);
            let code = ash::util::read_spv(&mut std::fs::File::open(&args[2]).unwrap()).unwrap();
            let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            let started = std::time::Instant::now();
            let pipeline = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(pipeline_layout)
                        .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)],
                    None,
                )
                .map_err(|(_, e)| e)
                .unwrap()[0];
            println!("pipeline created in {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
            print_statistics(&instance, &device, pipeline);
            return;
        }

        let [spv, bm, bn, m, n, k] = [&args[2], &args[3], &args[4], &args[5], &args[6], &args[7]];
        let (bm, bn): (u32, u32) = (bm.parse().unwrap(), bn.parse().unwrap());
        let (m, n, k): (u32, u32, u32) = (m.parse().unwrap(), n.parse().unwrap(), k.parse().unwrap());

        // Buffers in host-visible memory, device-local when the BAR allows.
        let make = |bytes: u64| {
            let buffer = device
                .create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(vk::BufferUsageFlags::STORAGE_BUFFER), None)
                .unwrap();
            let req = device.get_buffer_memory_requirements(buffer);
            let memory = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(memory_type(&mem_props, req.memory_type_bits)),
                    None,
                )
                .unwrap();
            device.bind_buffer_memory(buffer, memory, 0).unwrap();
            let ptr = device.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()).unwrap();
            (buffer, ptr)
        };
        let (m_, n_, k_) = (m as usize, n as usize, k as usize);
        let (buf_a, ptr_a) = make((m_ * k_ * 2) as u64);
        let (buf_b, ptr_b) = make((k_ * n_ * 2) as u64);
        let (buf_c, ptr_c) = make((m_ * n_ * 4) as u64);
        let mut rng = Lcg(7);
        let a: Vec<half::f16> = (0..m_ * k_).map(|_| half::f16::from_f32(rng.next())).collect();
        let b: Vec<half::f16> = (0..k_ * n_).map(|_| half::f16::from_f32(rng.next())).collect();
        std::ptr::copy_nonoverlapping(a.as_ptr(), ptr_a as *mut half::f16, a.len());
        std::ptr::copy_nonoverlapping(b.as_ptr(), ptr_b as *mut half::f16, b.len());
        std::ptr::write_bytes(ptr_c as *mut u8, 0xFF, m_ * n_ * 4);

        let bindings: Vec<_> = (0..3)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
            .unwrap();
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(12)];
        let layouts = [set_layout];
        let pipeline_layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges), None)
            .unwrap();
        let code = ash::util::read_spv(&mut std::fs::File::open(spv).unwrap()).unwrap();
        let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let started = std::time::Instant::now();
        let pipeline = device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(pipeline_layout)
                    .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR)],
                None,
            )
            .map_err(|(_, e)| e)
            .unwrap()[0];
        println!("pipeline created in {:.1} ms", started.elapsed().as_secs_f64() * 1e3);

        print_statistics(&instance, &device, pipeline);

        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(3)];
        let pool = device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
            .unwrap();
        let set = device
            .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))
            .unwrap()[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = [buf_a, buf_b, buf_c]
            .iter()
            .map(|&b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        device.update_descriptor_sets(&writes, &[]);

        let query_pool = device
            .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)
            .unwrap();
        let cmd_pool = device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
            .unwrap();
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let groups = (m.div_ceil(bm), n.div_ceil(bn));
        let params = [m, n, k];
        let reps = 30;
        let cb = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(1))
            .unwrap()[0];
        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        device.cmd_reset_query_pool(cb, query_pool, 0, 2);
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipeline_layout, 0, &[set], &[]);
        device.cmd_push_constants(cb, pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(params.as_ptr() as *const u8, 12));
        device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, query_pool, 0);
        for _ in 0..reps {
            device.cmd_dispatch(cb, groups.0, groups.1, 1);
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &barrier, &[], &[]);
        }
        device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, query_pool, 1);
        device.end_command_buffer(cb).unwrap();

        let mut samples = Vec::new();
        let warm = std::time::Instant::now();
        let mut submitted = 0;
        while warm.elapsed().as_secs_f64() < 1.0 || samples.len() < 30 {
            let cbs = [cb];
            device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).unwrap();
            device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            device.reset_fences(&[fence]).unwrap();
            submitted += 1;
            let mut ts = [0u64; 2];
            device
                .get_query_pool_results(query_pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                .unwrap();
            if warm.elapsed().as_secs_f64() >= 1.0 {
                samples.push((ts[1] - ts[0]) as f64 * props.limits.timestamp_period as f64 / 1e3 / reps as f64);
            }
        }
        samples.sort_by(f64::total_cmp);
        let median = samples[samples.len() / 2];
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        println!(
            "{name} {m}x{k}x{n}: median {median:.2} us per GEMM ({:.1} TFLOP/s), {} samples of {reps} after {submitted} submissions",
            flops / median / 1e6,
            samples.len()
        );

        let c = std::slice::from_raw_parts(ptr_c as *const f32, m_ * n_);
        let mut worst = 0.0f64;
        for _ in 0..512 {
            let i = ((rng.next() * 0.5 + 0.5) * m as f32) as usize % m_;
            let j = ((rng.next() * 0.5 + 0.5) * n as f32) as usize % n_;
            let (mut sum, mut mag) = (0.0f64, 0.0f64);
            for p in 0..k_ {
                let t = a[i * k_ + p].to_f64() * b[p * n_ + j].to_f64();
                sum += t;
                mag += t.abs();
            }
            worst = worst.max((c[i * n_ + j] as f64 - sum).abs() / mag.max(1e-30));
        }
        println!("worst sampled |error| / sum|terms| = {worst:.2e}");
    }
}
