//! What a copy writes into a mapped readback buffer must be what the host
//! reads. wgpu 26 records no transfer-to-host barrier for a mapped read, and
//! on the GB10 (NVIDIA Vulkan, unified memory) the host then now and then read
//! a staging buffer's previous contents: the loop below, a kernel stamping
//! 100,000 words with the iteration number and one reused staging buffer, saw
//! 8 and 9 stale reads in 20,000 iterations without the barrier, 2 with a
//! wait for the queue before the copy, none with
//! `glysys_gpu::make_copies_host_visible` (example `readback_visibility`).
use glysys_gpu::{GpuContext, GpuContextOptions};
use wgpu::util::DeviceExt;

const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> words: array<u32>;
@group(0) @binding(1) var<uniform> stamp: vec4<u32>;
@compute @workgroup_size(64)
fn stamp_words(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < arrayLength(&words)) { words[id.x] = stamp.x; }
}";

#[test]
#[ignore = "GPU stress run of 20,000 readbacks (about 15 s on a physical adapter)"]
fn copies_into_a_mapped_buffer_are_what_the_host_reads() {
    pollster::block_on(async {
        let context = GpuContext::new(GpuContextOptions::default()).await.unwrap();
        let (device, queue) = (context.device(), context.queue());
        let words: u64 = 100_000;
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
        for iteration in 1..=20_000u32 {
            queue.write_buffer(&uniform, 0, bytemuck::cast_slice(&[iteration, 0, 0, 0]));
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(words.div_ceil(64) as u32, 1, 1);
            }
            queue.submit([encoder.finish()]);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&target, 0, &staging, 0, bytes);
            glysys_gpu::make_copies_host_visible(&mut encoder, &staging);
            queue.submit([encoder.finish()]);
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            device.poll(wgpu::PollType::Wait).unwrap();
            rx.recv().unwrap().unwrap();
            let stale = bytemuck::cast_slice::<u8, u32>(&slice.get_mapped_range())
                .iter()
                .filter(|&&word| word != iteration)
                .count();
            staging.unmap();
            assert_eq!(stale, 0, "iteration {iteration}: {stale} stale words");
        }
    });
}
