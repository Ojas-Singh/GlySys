//! Does the host see what a copy into a mapped readback buffer wrote?
//!
//! Each iteration a compute kernel stamps every word of a device buffer with
//! the iteration number, one submission copies it into a staging buffer that
//! is reused every iteration (as the snapshot readbacks do) and the host maps
//! it and counts the words that still hold an earlier stamp. With
//! `--barrier` the copy is followed by the transfer-to-host barrier of
//! `glysys_gpu::make_copies_host_visible`; without it, by nothing, as wgpu 26
//! records it.
//!
//! usage: readback_visibility ITERATIONS WORDS [--barrier] [--wait]
//! (`--wait` waits for the queue before submitting the copy, as GlySys did
//! from the engine-fixes branch until the barrier replaced it.)
use glysys_gpu::{GpuContext, GpuContextOptions};
use wgpu::util::DeviceExt;

const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<uniform> stamp: vec4<u32>;
@compute @workgroup_size(64)
fn stamp_words(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < arrayLength(&words)) { words[id.x] = stamp.x; }
}";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let iterations: u32 = args[1].parse().unwrap();
    let words: u64 = args[2].parse().unwrap();
    let barrier = args.iter().any(|a| a == "--barrier");
    let wait = args.iter().any(|a| a == "--wait");
    pollster::block_on(async {
        let context = GpuContext::new(GpuContextOptions::default()).await.unwrap();
        let (device, queue) = (context.device(), context.queue());
        let bytes = words * 4;
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stamped words"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stamp"),
            contents: bytemuck::cast_slice(&[0u32; 4]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stamp"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("stamp"),
            layout: None,
            module: &module,
            entry_point: Some("stamp_words"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stamp"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: target.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let (mut stale_reads, mut stale_words) = (0u32, 0u64);
        let started = std::time::Instant::now();
        for iteration in 1..=iterations {
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&[iteration, 0, 0, 0]));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(words.div_ceil(64) as u32, 1, 1);
            }
            queue.submit([encoder.finish()]);
            if wait {
                device.poll(wgpu::PollType::Wait).unwrap();
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&target, 0, &staging, 0, bytes);
            if barrier {
                glysys_gpu::make_copies_host_visible(&mut encoder, &staging);
            }
            queue.submit([encoder.finish()]);
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::PollType::Wait).unwrap();
            rx.recv().unwrap().unwrap();
            let stale = {
                let mapped = slice.get_mapped_range();
                bytemuck::cast_slice::<u8, u32>(&mapped)
                    .iter()
                    .filter(|&&w| w != iteration)
                    .count() as u64
            };
            staging.unmap();
            if stale > 0 {
                stale_reads += 1;
                stale_words += stale;
                eprintln!("iteration {iteration}: {stale} of {words} words stale");
            }
        }
        println!(
            "{}",
            serde_json::json!({
                "iterations": iterations,
                "words": words,
                "barrier": barrier,
                "wait_before_copy": wait,
                "stale_reads": stale_reads,
                "stale_words": stale_words,
                "seconds": started.elapsed().as_secs_f64(),
                "adapter": format!("{:?}", context.adapter_info()),
            })
        );
    });
}
