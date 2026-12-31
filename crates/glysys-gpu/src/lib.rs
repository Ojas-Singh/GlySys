//! Optional resident WebGPU backend. GPU handles stay on the invoking worker.
pub(crate) mod adapter;
pub mod alchemical;
pub mod context;
pub mod device;
pub mod pbc;
pub mod pbc_leapfrog;
pub(crate) mod pbc_pme;
pub(crate) mod pbc_tiles;
pub mod topology;

#[cfg(test)]
mod tests {
    #[test]
    fn pbc_shader_is_valid_portable_wgsl() {
        let source = format!(
            "{}\n{}",
            include_str!("resident_rng.wgsl"),
            include_str!("pbc.wgsl")
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }

    #[test]
    fn shader_is_valid_portable_wgsl() {
        let source = include_str!("energy.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod execution_tests {
    use super::device::*;
    use crate::{GpuContext, GpuContextOptions};
    // Explicit opt-in: a software Vulkan adapter is useful for correctness, never performance evidence.
    #[test]
    #[ignore = "requires a Vulkan adapter; run explicitly for numerical validation"]
    fn two_atom_coulomb_energy_and_gradient() {
        pollster::block_on(async {
            let context = GpuContext::new(GpuContextOptions::default()).await.unwrap();
            let atoms = [
                Atom {
                    ff: [1., 0., 0., 1.5],
                    more: [0.8, 1., 0., 0.],
                    ranges: [0; 4],
                },
                Atom {
                    ff: [-1., 0., 0., 1.5],
                    more: [0.8, 2., 0., 0.],
                    ranges: [0; 4],
                },
            ];
            let mut gpu = ResidentEvaluator::with_context(
                &context,
                Topology {
                    atoms: &atoms,
                    terms: &[],
                    incidence: &[],
                    specials: &[],
                },
                2,
            )
            .await
            .unwrap();
            let config = Config {
                size: [2, 2, 1, 0],
                energy: [0., 1., 0., 0.],
                solvent: [1., 78.5, 1.4, 0.00542],
                spare: [0.; 4],
            };
            let result = gpu
                .evaluate(
                    config,
                    &[
                        [-1., 0., 0., 1.],
                        [1., 0., 0., 1.],
                        [-2., 0., 0., 1.],
                        [2., 0., 0., 1.],
                    ],
                    true,
                )
                .await
                .unwrap();
            assert!((result.components[0][5] + 332.063_72 / 2.).abs() < 0.001);
            assert!((result.components[1][5] + 332.063_72 / 4.).abs() < 0.001);
            let g = result.gradients.unwrap();
            assert!((g[0][0] + 332.063_72 / 4.).abs() < 0.001);
            assert!((g[1][0] - 332.063_72 / 4.).abs() < 0.001);
            // Reuse resident allocations with a smaller batch and scores-only readback.
            let result = gpu
                .evaluate(
                    Config {
                        size: [2, 1, 1, 0],
                        ..config
                    },
                    &[[-1., 0., 0., 1.], [1., 0., 0., 1.]],
                    false,
                )
                .await
                .unwrap();
            assert!(result.gradients.is_none());
            assert!((result.components[0][5] + 332.063_72 / 2.).abs() < 0.001);
        });
    }
}

pub mod steric;

pub mod scoring;

pub mod hydration;

pub mod dynamics;
pub(crate) mod implicit_tiles;

pub mod selftest;

/// WebGPU error scopes are useful on native backends, but Safari's WebGPU
/// implementation has returned a non-`GPUError` object from
/// `popErrorScope()`. wgpu 26 currently performs an internal `dyn_into().unwrap()`
/// for that value, which aborts the WASM worker as an opaque `unreachable`
/// trap. Browser shader/device errors are still surfaced by the device and
/// subsequent operation result paths; avoid the incompatible scope promise on
/// wasm until wgpu provides a fallible conversion.
pub(crate) fn push_error_scope(device: &wgpu::Device, filter: wgpu::ErrorFilter) {
    #[cfg(not(target_arch = "wasm32"))]
    device.push_error_scope(filter);
    #[cfg(target_arch = "wasm32")]
    let _ = (device, filter);
}

pub(crate) async fn pop_error_scope(device: &wgpu::Device) -> Option<wgpu::Error> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        device.pop_error_scope().await
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        None
    }
}

/// Make what the commands recorded so far in `encoder` wrote into `buffer`
/// visible to the host, for a buffer the host maps for reading once the
/// submission completes. Call after the copies into the readback buffer,
/// before `finish()`.
///
/// Vulkan makes device writes visible to a host read only through a
/// dependency whose destination is the host stage (`TRANSFER_WRITE` ->
/// `HOST_READ`); a fence wait alone does not. wgpu 26 does not record it:
/// `Buffer::map_async` sets the buffer's tracked state to `MAP_READ` without
/// a barrier (wgpu-core `resource.rs`, "TODO: we are ignoring the
/// transition here, I think we need to add a barrier at the end of the
/// submission"). On the GB10 (NVIDIA Vulkan, unified memory) the host then
/// read parts of a snapshot from the staging buffer's previous contents:
/// 696 atoms of a 8,097-atom box came back with the coordinates of the
/// snapshot before, bitwise, while a second readback of the same, untouched
/// device state was correct; a run stops on such a snapshot (a water 0.5-2.2
/// A off its geometry, or every water's velocities off their constraints).
/// This records the barrier through wgpu's hal interface on the Vulkan
/// backend. Metal and DX12 make a completed copy visible to the host
/// without it, and in a browser WebGPU itself orders the copy and the map.
pub fn make_copies_host_visible(encoder: &mut wgpu::CommandEncoder, buffer: &wgpu::Buffer) {
    // the targets this crate builds wgpu's Vulkan backend for (Cargo.toml)
    #[cfg(all(not(target_arch = "wasm32"), not(target_vendor = "apple")))]
    {
        use wgpu::hal::CommandEncoder as _;
        // SAFETY: the hal buffer is only borrowed for recording one barrier
        // into the encoder that copied into it; nothing is destroyed, and the
        // barrier only adds a dependency to what wgpu itself records.
        unsafe {
            let Some(raw) = buffer.as_hal::<wgpu::hal::api::Vulkan>() else {
                return;
            };
            encoder.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|encoder| {
                if let Some(encoder) = encoder {
                    encoder.transition_buffers(std::iter::once(wgpu::hal::BufferBarrier {
                        buffer: &*raw,
                        usage: wgpu::hal::StateTransition {
                            from: wgpu::BufferUses::COPY_DST,
                            to: wgpu::BufferUses::MAP_READ,
                        },
                    }));
                }
            });
        }
    }
    #[cfg(any(target_arch = "wasm32", target_vendor = "apple"))]
    let _ = (encoder, buffer);
}

pub use context::{AllocationReservation, AllocationStats, GpuContext, GpuContextOptions};
pub use device::{ADAPTIVE_MEMORY_BUDGET, LOW_MEMORY_BUDGET, MemoryProfile};
/// The reciprocal-space PME mesh, exported for its native validation test
/// (`tests/pbc_pme.rs`); `ResidentPbc` is its user.
#[doc(hidden)]
pub use pbc_pme::{
    BOX_OFFSET_BYTES as PME_BOX_OFFSET_BYTES, PmeKernel, PmeMesh, PmeShared, PmeSizing,
};

#[derive(Clone, Debug, serde::Serialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub features: String,
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_compute_workgroup_size: [u32; 3],
    pub max_compute_invocations_per_workgroup: u32,
}

/// Enumerate adapters visible to native wgpu. This is diagnostic only; the
/// returned limits and adapter type must still be checked for a workload.
#[cfg(not(target_arch = "wasm32"))]
pub fn adapter_report() -> Vec<GpuAdapterInfo> {
    wgpu::Instance::default()
        .enumerate_adapters(wgpu::Backends::all())
        .into_iter()
        .map(|adapter| {
            let info = adapter.get_info();
            let limits = adapter.limits();
            GpuAdapterInfo {
                name: info.name,
                backend: format!("{:?}", info.backend),
                device_type: format!("{:?}", info.device_type),
                vendor: info.vendor,
                device: info.device,
                features: format!("{:?}", adapter.features()),
                max_buffer_size: limits.max_buffer_size,
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size as u64,
                max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
                max_compute_workgroup_size: [
                    limits.max_compute_workgroup_size_x,
                    limits.max_compute_workgroup_size_y,
                    limits.max_compute_workgroup_size_z,
                ],
                max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            }
        })
        .collect()
}

#[cfg(target_arch = "wasm32")]
pub fn adapter_report() -> Vec<GpuAdapterInfo> {
    Vec::new()
}
