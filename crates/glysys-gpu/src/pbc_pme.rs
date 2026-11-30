//! Host side of the reciprocal-space particle-mesh Ewald kernels
//! (`pbc_pme.wgsl`): mesh sizing, the constant tables, the pipelines and the
//! dispatch shapes. The mesh shares the coordinate, pair-gradient and
//! accumulator buffers of [`crate::pbc::ResidentPbc`]; see the shader for the
//! algorithm.
use crate::device::Error;
use crate::pbc_tiles::wide_groups;

/// Smallest and largest mesh size per axis. A mesh line is transformed inside
/// one workgroup, so it has to fit one of the two buffers of its memory; the
/// stencil of an atom (four points) has to fit the mesh.
const MIN_POINTS: u32 = 8;
const MAX_POINTS: u32 = 256;
/// Prime factors a mesh size may have: the radices of the shader's stages.
const RADICES: [u32; 4] = [2, 3, 5, 7];
/// Elements of one workgroup buffer, `LINE` in the shader: a workgroup
/// transforms `GROUP_ELEMENTS / K` (rounded down) neighbouring lines of `K`
/// points.
const GROUP_ELEMENTS: u32 = 256;
/// Bytes of the uniform header: grid and atom count, alpha, mesh rows.
const HEADER_BYTES: u64 = 48;
/// Bytes of the uniform: the header and the box of every replica a batch
/// may have.
const UNIFORM_BYTES: u64 = HEADER_BYTES + 16 * crate::pbc::MAX_REPLICAS as u64;

/// Byte offset in [`PmeMesh::uniform`] of the box lengths of a single system
/// (the first replica of a batch; replica r's are 16 r bytes further): three
/// consecutive `f32` (x, y, z, in angstrom). Every box-dependent quantity of
/// the kernels is derived from these twelve bytes at each dispatch, so a
/// device kernel may rewrite them through a storage binding between
/// evaluations.
pub const BOX_OFFSET_BYTES: u64 = HEADER_BYTES;
/// [`BOX_OFFSET_BYTES`] as a vec4 element of the uniform.
pub(crate) const BOX_ELEMENT: u32 = (HEADER_BYTES / 16) as u32;

/// Entry points with the global bindings each one statically uses. Automatic
/// pipeline layouts are derived from the shader, so a bind group must supply
/// exactly these bindings (checked against naga in the unit tests).
pub(crate) const KERNELS: [(&str, &[u32]); 7] = [
    ("spread", &[0, 1, 2]),
    ("fft_x_forward", &[0, 3, 4, 6]),
    ("fft_y", &[0, 4, 6]),
    ("fft_z", &[0, 4, 6, 7]),
    ("fft_z_energy", &[0, 4, 6, 7, 9]),
    ("fft_x_inverse", &[0, 4, 5, 6]),
    ("gather", &[0, 1, 5, 8]),
];

/// Pipelines in creation order. `FftYForward` and `FftYInverse` are one entry
/// point with different override constants; the two convolutions are separate
/// entry points so that the force-only one does not bind the accumulators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmeKernel {
    /// Charges onto the fixed-point mesh.
    Spread,
    /// Real-to-complex transform along x; clears the charge mesh.
    FftXForward,
    FftYForward,
    /// Forward z, influence function, inverse z.
    Convolve,
    /// [`Self::Convolve`] that also adds the reciprocal energy and virial to
    /// the accumulators.
    ConvolveEnergy,
    FftYInverse,
    /// Complex-to-real transform along x onto the potential mesh.
    FftXInverse,
    /// Adds every atom's reciprocal gradient to its pair gradient.
    Gather,
}

impl PmeKernel {
    const ALL: [PmeKernel; 8] = [
        Self::Spread,
        Self::FftXForward,
        Self::FftYForward,
        Self::Convolve,
        Self::ConvolveEnergy,
        Self::FftYInverse,
        Self::FftXInverse,
        Self::Gather,
    ];

    const FORCES: [PmeKernel; 7] = [
        Self::Spread,
        Self::FftXForward,
        Self::FftYForward,
        Self::Convolve,
        Self::FftYInverse,
        Self::FftXInverse,
        Self::Gather,
    ];

    const ENERGY: [PmeKernel; 7] = [
        Self::Spread,
        Self::FftXForward,
        Self::FftYForward,
        Self::ConvolveEnergy,
        Self::FftYInverse,
        Self::FftXInverse,
        Self::Gather,
    ];

    fn entry(self) -> &'static str {
        match self {
            Self::Spread => "spread",
            Self::FftXForward => "fft_x_forward",
            Self::FftYForward | Self::FftYInverse => "fft_y",
            Self::Convolve => "fft_z",
            Self::ConvolveEnergy => "fft_z_energy",
            Self::FftXInverse => "fft_x_inverse",
            Self::Gather => "gather",
        }
    }

    fn constants(self) -> &'static [(&'static str, f64)] {
        match self {
            Self::ConvolveEnergy => &[("COMPUTE_ENERGY", 1.0)],
            Self::FftYInverse => &[("INVERSE", 1.0)],
            _ => &[],
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|kernel| *kernel == self).unwrap()
    }

    /// Stable code of the kernel for a dispatcher's job table.
    pub fn job(self) -> usize {
        self.index()
    }

    pub fn from_job(job: usize) -> Self {
        Self::ALL[job]
    }

    /// Short name for timing reports.
    pub fn stage_name(self) -> &'static str {
        match self {
            Self::Spread => "pmeSpread",
            Self::FftXForward => "pmeFftXForward",
            Self::FftYForward => "pmeFftYForward",
            Self::Convolve | Self::ConvolveEnergy => "pmeConvolve",
            Self::FftYInverse => "pmeFftYInverse",
            Self::FftXInverse => "pmeFftXInverse",
            Self::Gather => "pmeGather",
        }
    }
}

/// Whether the transforms take a mesh axis of `points`: 8 to 256 points, with
/// no prime factor above 7.
pub fn admissible_points(points: u32) -> bool {
    if !(MIN_POINTS..=MAX_POINTS).contains(&points) {
        return false;
    }
    let mut rest = points;
    for factor in RADICES {
        while rest.is_multiple_of(factor) {
            rest /= factor;
        }
    }
    rest == 1
}

/// The smallest size the transforms take that is at least `requested`, as
/// GROMACS and OpenMM pick a mesh size: `None` above 256 points.
pub fn device_points(requested: u32) -> Option<u32> {
    (requested.max(MIN_POINTS)..=MAX_POINTS).find(|points| admissible_points(*points))
}

/// Mesh size for a box: per axis the smallest admissible size (factors 2, 3,
/// 5 and 7, from 8 to 256 points) that is at least `box / spacing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmeSizing {
    pub n: u32,
    pub grid: [u32; 3],
}

impl PmeSizing {
    pub fn new(n: u32, box_xyz: [f64; 3], fourier_spacing_angstrom: f64) -> Result<Self, Error> {
        if !fourier_spacing_angstrom.is_finite() || fourier_spacing_angstrom <= 0.0 {
            return Err(Error::Input("Fourier spacing must be positive"));
        }
        let mut grid = [0u32; 3];
        for (points, length) in grid.iter_mut().zip(box_xyz) {
            if !length.is_finite() || length <= 0.0 {
                return Err(Error::Input("box lengths must be finite and positive"));
            }
            // The small tolerance keeps an exact fit (32 A at 1 A) from
            // rounding up to the next size, as in `PmeParameters::for_box`.
            let needed = length / fourier_spacing_angstrom;
            let needed = (needed - 1e-9 * needed.max(1.0)).ceil();
            if !needed.is_finite() || needed > f64::from(MAX_POINTS) {
                return Err(Error::Capacity);
            }
            *points = device_points(needed as u32).ok_or(Error::Capacity)?;
        }
        Self::with_grid(n, grid)
    }

    /// Sizing for a given mesh: per axis 8 to 256 points with no prime factor
    /// above 7.
    pub fn with_grid(n: u32, grid: [u32; 3]) -> Result<Self, Error> {
        if grid.iter().any(|points| *points > MAX_POINTS) {
            return Err(Error::Capacity);
        }
        if !grid.iter().all(|points| admissible_points(*points)) {
            return Err(Error::Input(
                "PME mesh sizes must have no prime factor above 7, from 8 to 256 points",
            ));
        }
        // The fixed-point accumulators of the tile engine index 6 words per
        // atom with u32.
        if n == 0 || n >= 1 << 24 {
            return Err(Error::Capacity);
        }
        Ok(Self { n, grid })
    }

    /// Points of the real meshes.
    fn points(&self) -> u64 {
        self.grid.iter().map(|points| u64::from(*points)).product()
    }

    /// Elements of the half spectrum (kx <= Kx/2).
    fn spectrum_points(&self) -> u64 {
        u64::from(self.grid[0] / 2 + 1) * u64::from(self.grid[1]) * u64::from(self.grid[2])
    }

    fn moduli_len(&self) -> u64 {
        self.grid.iter().map(|points| u64::from(*points)).sum()
    }

    /// Mesh rows (x lines), and the complex lines the x transforms make of
    /// them two at a time.
    fn rows(&self) -> [u32; 2] {
        let rows = self.grid[1] * self.grid[2];
        [rows, rows.div_ceil(2)]
    }

    /// Bytes of every buffer [`PmeMesh::new`] creates.
    pub fn allocation_bytes(&self) -> u64 {
        self.batch_allocation_bytes(1)
    }

    /// Bytes of every buffer of a mesh for a batch of `replicas` systems.
    pub fn batch_allocation_bytes(&self, replicas: u32) -> u64 {
        UNIFORM_BYTES
            + self.replica_binding_bytes().iter().sum::<u64>() * u64::from(replicas)
            + 8 * self.moduli_len()
            + 4 * self.moduli_len()
    }

    /// Bytes of one replica in the charge mesh, the half spectrum and the
    /// potential mesh, which hold one copy per replica.
    pub fn replica_binding_bytes(&self) -> [u64; 3] {
        [
            4 * self.points(),
            8 * self.spectrum_points(),
            4 * self.points(),
        ]
    }

    /// The largest single buffer of one system, to compare with the
    /// device's storage binding limit.
    pub fn largest_binding_bytes(&self) -> u64 {
        (8 * self.spectrum_points()).max(4 * self.points())
    }

    /// Workgroup counts `(x, y)` of a kernel's direct dispatch `(x, y, 1)`:
    /// 16 atoms per workgroup, or the neighbouring mesh lines that fit the
    /// workgroup's memory.
    pub fn groups(&self, kernel: PmeKernel) -> (u32, u32) {
        let [kx, ky, kz] = self.grid;
        let [_, complex_lines] = self.rows();
        // `lines_per_group` of the shader.
        let lines = |points: u32, available: u32| (GROUP_ELEMENTS / points).min(available);
        match kernel {
            // Four lanes per atom.
            PmeKernel::Spread | PmeKernel::Gather => wide_groups(self.n.div_ceil(16).max(1)),
            // One complex line is two consecutive mesh rows.
            PmeKernel::FftXForward | PmeKernel::FftXInverse => {
                wide_groups(complex_lines.div_ceil(lines(kx, complex_lines)))
            }
            PmeKernel::FftYForward | PmeKernel::FftYInverse => {
                (kz.div_ceil(lines(ky, kz)), kx / 2 + 1)
            }
            PmeKernel::Convolve | PmeKernel::ConvolveEnergy => {
                (ky.div_ceil(lines(kz, ky)), kx / 2 + 1)
            }
        }
    }
}

/// `1/|b(m)|^2` of the order-4 cardinal B-spline on `points` mesh points
/// (Essmann et al.), the reciprocal of `spline_moduli` in
/// `glysys_energy::pme`.
fn inverse_moduli(points: u32) -> Vec<f32> {
    // The order-4 spline at the mesh points: weights of points 1, 2 and 3.
    const THETA: [f64; 3] = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
    let raw: Vec<f64> = (0..points)
        .map(|m| {
            let (mut re, mut im) = (0.0, 0.0);
            for (k, weight) in THETA.iter().enumerate() {
                let arg =
                    2.0 * std::f64::consts::PI * f64::from(m * (k as u32 + 1)) / f64::from(points);
                re += weight * arg.cos();
                im += weight * arg.sin();
            }
            re * re + im * im
        })
        .collect();
    let size = points as usize;
    (0..size)
        .map(|m| {
            // An even order has no zero on the mesh; the CPU engine's
            // fallback is kept so the two cannot drift apart.
            let modulus = if raw[m] < 1e-7 {
                0.5 * (raw[(m + size - 1) % size] + raw[(m + 1) % size])
            } else {
                raw[m]
            };
            (1.0 / modulus) as f32
        })
        .collect()
}

/// `exp(-2 pi i j / K)` for `j < K` of the x axis, then of y, then of z,
/// rounded from f64. The inverse transforms conjugate them.
fn twiddles(grid: [u32; 3]) -> Vec<[f32; 2]> {
    grid.iter()
        .flat_map(|&points| {
            (0..points).map(move |j| {
                let angle = -2.0 * std::f64::consts::PI * f64::from(j) / f64::from(points);
                [angle.cos() as f32, angle.sin() as f32]
            })
        })
        .collect()
}

/// Buffers owned by the caller.
pub struct PmeShared<'a> {
    /// `array<vec4<f32>>`: `sys[2i] = (charge e, sigma, epsilon, mass)`,
    /// `sys[2i + 1] = (x, y, z, 0)` in angstrom minus half the box, not
    /// wrapped. Read only.
    pub sys: &'a wgpu::Buffer,
    /// `array<vec4<f32>>`, one per atom: `(dE/dx, dE/dy, dE/dz, 0)`. The
    /// reciprocal gradient is added to it.
    pub pair_grad: &'a wgpu::Buffer,
    /// `array<atomic<u32>>` fixed-point accumulators of the tile engine. Only
    /// the energy convolution binds it.
    pub acc: &'a wgpu::Buffer,
}

/// The mesh, tables and pipelines of one system.
///
/// One evaluation is the kernels of [`Self::chain`] dispatched in order with
/// the shapes of [`Self::groups`]. Between the first and the last of them the
/// positions in `sys` and the box in the uniform must not change (spread and
/// gather both derive the spline weights from them), and no second
/// evaluation may start: there is one mesh. The gather has to come after the
/// pair kernel has stored `pair_grad` for the evaluation, since it adds to it.
///
/// Limits: a mesh axis has 8 to 256 points and no prime factor above 7; the
/// charge on one mesh point has to stay below 32 e in magnitude (32-bit fixed
/// point with scale 2^26); atoms without charge or with a non-finite position
/// are left out, silently.
pub struct PmeMesh {
    sizing: PmeSizing,
    alpha: f32,
    uniform: wgpu::Buffer,
    _charge: wgpu::Buffer,
    _spectrum: wgpu::Buffer,
    _potential: wgpu::Buffer,
    _twiddle: wgpu::Buffer,
    _moduli: wgpu::Buffer,
    pipelines: Vec<wgpu::ComputePipeline>,
    bind_groups: Vec<wgpu::BindGroup>,
}

impl PmeMesh {
    /// Create the mesh for a sizing. The caller checks
    /// [`PmeSizing::allocation_bytes`] against its budget and calls
    /// [`Self::upload`] with the box before the first evaluation.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sizing: PmeSizing,
        shared: PmeShared<'_>,
        alpha_per_angstrom: f32,
    ) -> Self {
        Self::new_batched(device, queue, sizing, shared, alpha_per_angstrom, None)
    }

    /// [`Self::new`] for a batch: one mesh per replica, the shared buffers
    /// holding one copy per replica at the strides of `batch` (and one
    /// system's atoms, and accumulator words, per replica of `pair_grad` and
    /// `acc`).
    pub(crate) fn new_batched(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sizing: PmeSizing,
        shared: PmeShared<'_>,
        alpha_per_angstrom: f32,
        batch: Option<(crate::pbc::Replicas, u64)>,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let storage = wgpu::BufferUsages::STORAGE;
        let copies = batch.map_or(1, |(replicas, _)| u64::from(replicas.count));
        let [charge_bytes, spectrum_bytes, potential_bytes] = sizing.replica_binding_bytes();
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pbc pme config"),
            size: UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | storage,
            mapped_at_creation: false,
        });
        // wgpu creates buffers zeroed: the charge mesh starts empty and every
        // evaluation leaves it empty again.
        let charge = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pbc pme charge mesh"),
            size: copies * charge_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let spectrum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pbc pme half spectrum"),
            size: copies * spectrum_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let potential = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pbc pme potential mesh"),
            size: copies * potential_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let twiddle = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pbc pme twiddles"),
            contents: bytemuck::cast_slice(&twiddles(sizing.grid)),
            usage: storage,
        });
        let moduli_data: Vec<f32> = sizing
            .grid
            .iter()
            .flat_map(|points| inverse_moduli(*points))
            .collect();
        let moduli = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pbc pme spline moduli"),
            contents: bytemuck::cast_slice(&moduli_data),
            usage: storage,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GlySys PBC PME"),
            source: wgpu::ShaderSource::Wgsl(include_str!("pbc_pme.wgsl").into()),
        });
        let resource = |binding: u32| -> wgpu::BindingResource<'_> {
            match binding {
                0 => uniform.as_entire_binding(),
                1 => shared.sys.as_entire_binding(),
                2 | 3 => charge.as_entire_binding(),
                4 => spectrum.as_entire_binding(),
                5 => potential.as_entire_binding(),
                6 => twiddle.as_entire_binding(),
                7 => moduli.as_entire_binding(),
                8 => shared.pair_grad.as_entire_binding(),
                9 => shared.acc.as_entire_binding(),
                _ => unreachable!("pbc_pme.wgsl declares bindings 0..=9"),
            }
        };
        let mut pipelines = Vec::with_capacity(PmeKernel::ALL.len());
        let mut bind_groups = Vec::with_capacity(PmeKernel::ALL.len());
        for kernel in PmeKernel::ALL {
            let mut constants = kernel.constants().to_vec();
            if let Some((replicas, accumulator_words)) = batch.filter(|(r, _)| r.count > 1) {
                constants.extend(replicas.constants(&["SYS"]));
                constants.extend([
                    ("MESH_STRIDE", sizing.points() as f64),
                    ("SPECTRUM_STRIDE", sizing.spectrum_points() as f64),
                    ("GRAD_STRIDE", f64::from(sizing.n)),
                    ("ACC_STRIDE", accumulator_words as f64),
                ]);
            }
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.stage_name()),
                layout: None,
                module: &shader,
                entry_point: Some(kernel.entry()),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            });
            let bindings = KERNELS
                .iter()
                .find(|(name, _)| *name == kernel.entry())
                .map(|(_, bindings)| *bindings)
                .expect("every PME kernel has a binding list");
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupEntry {
                    binding,
                    resource: resource(binding),
                })
                .collect();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(kernel.stage_name()),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            pipelines.push(pipeline);
            bind_groups.push(bind_group);
        }
        let mesh = Self {
            sizing,
            alpha: alpha_per_angstrom,
            uniform,
            _charge: charge,
            _spectrum: spectrum,
            _potential: potential,
            _twiddle: twiddle,
            _moduli: moduli,
            pipelines,
            bind_groups,
        };
        // The header, so the uniform is never left half written.
        queue.write_buffer(&mesh.uniform, 0, bytemuck::cast_slice(&mesh.words()));
        mesh
    }

    pub fn sizing(&self) -> &PmeSizing {
        &self.sizing
    }

    /// The uniform header; the boxes are per replica, after it.
    fn words(&self) -> [u32; 12] {
        let [kx, ky, kz] = self.sizing.grid;
        let [rows, complex_lines] = self.sizing.rows();
        [
            kx,
            ky,
            kz,
            self.sizing.n,
            0,
            0,
            0,
            self.alpha.to_bits(),
            rows,
            complex_lines,
            0,
            0,
        ]
    }

    /// Write the uniform for a box (grid, atom count, alpha, box). Called at
    /// start and whenever the host changes the box; the mesh size and alpha
    /// stay fixed, as in GROMACS.
    pub fn upload(&self, queue: &wgpu::Queue, box_xyz: [f32; 3]) {
        self.upload_replica(queue, 0, box_xyz);
    }

    /// [`Self::upload`] for one replica of a batch.
    pub(crate) fn upload_replica(&self, queue: &wgpu::Queue, replica: u32, box_xyz: [f32; 3]) {
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&self.words()));
        queue.write_buffer(
            &self.uniform,
            BOX_OFFSET_BYTES + 16 * u64::from(replica),
            bytemuck::cast_slice(&[box_xyz[0], box_xyz[1], box_xyz[2], 0.0]),
        );
    }

    /// The uniform buffer (`UNIFORM | COPY_DST | STORAGE`), with the box
    /// lengths at [`BOX_OFFSET_BYTES`].
    pub fn uniform(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    /// Kernels of one evaluation in dispatch order: for a force-only step,
    /// or for a step that also adds the reciprocal energy and virial to the
    /// accumulators.
    pub fn chain(energy: bool) -> &'static [PmeKernel] {
        if energy {
            &PmeKernel::ENERGY
        } else {
            &PmeKernel::FORCES
        }
    }

    pub fn kernel(&self, kernel: PmeKernel) -> (&wgpu::ComputePipeline, &wgpu::BindGroup) {
        let index = kernel.index();
        (&self.pipelines[index], &self.bind_groups[index])
    }

    /// Workgroup counts `(x, y)` of the direct dispatch `(x, y, 1)`.
    pub fn groups(&self, kernel: PmeKernel) -> (u32, u32) {
        self.sizing.groups(kernel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_validates_and_binding_table_matches_static_use() {
        let source = include_str!("pbc_pme.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        for (index, entry) in module.entry_points.iter().enumerate() {
            let function = info.get_entry_point(index);
            let mut used: Vec<u32> = module
                .global_variables
                .iter()
                .filter(|(handle, _)| !function[*handle].is_empty())
                .filter_map(|(_, variable)| variable.binding.as_ref().map(|b| b.binding))
                .collect();
            used.sort_unstable();
            let declared = KERNELS
                .iter()
                .find(|(name, _)| *name == entry.name)
                .unwrap_or_else(|| panic!("{} missing from KERNELS", entry.name))
                .1;
            assert_eq!(used, declared, "{} binding table", entry.name);
            let storage = used.iter().filter(|binding| **binding != 0).count();
            assert!(
                storage <= 8,
                "{} exceeds eight storage bindings",
                entry.name
            );
        }
        assert_eq!(module.entry_points.len(), KERNELS.len());
        // The force-only chain never binds the accumulators.
        for kernel in PmeMesh::chain(false) {
            let bindings = KERNELS
                .iter()
                .find(|(name, _)| *name == kernel.entry())
                .unwrap()
                .1;
            assert!(!bindings.contains(&9), "{kernel:?} binds the accumulators");
        }
        for kernel in PmeKernel::ALL {
            assert!(KERNELS.iter().any(|(name, _)| *name == kernel.entry()));
        }
    }

    /// The host's dispatch shapes assume the shader's buffer size.
    #[test]
    fn group_size_matches_the_shader() {
        let source = include_str!("pbc_pme.wgsl");
        assert!(source.contains(&format!("const LINE: u32 = {GROUP_ELEMENTS}u;")));
        assert!(GROUP_ELEMENTS >= MAX_POINTS && GROUP_ELEMENTS.is_power_of_two());
    }

    /// Workgroup memory stays far below the 16 KiB every device grants.
    #[test]
    fn workgroup_memory_is_small() {
        let source = include_str!("pbc_pme.wgsl");
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, variable)| variable.space == naga::AddressSpace::WorkGroup)
            .map(|(_, variable)| layouter[variable.ty].size)
            .sum();
        assert!(bytes <= 8 * 1024, "{bytes} bytes of workgroup memory");
    }

    #[test]
    fn sizing_picks_the_smallest_admissible_size_within_limits() {
        // 33.3, 36.7 and 43.3 points at 1.2 A: the sizes of the CPU engine.
        let sizing = PmeSizing::new(9_000, [40.0, 44.0, 52.0], 1.2).unwrap();
        assert_eq!(sizing.grid, [35, 40, 45]);
        let loose = PmeSizing::new(9_000, [40.0, 44.0, 52.0], 1.5).unwrap();
        assert_eq!(loose.grid, [27, 30, 35]);
        // An exact fit does not round up; a tiny box gets the minimum.
        assert_eq!(
            PmeSizing::new(10, [32.0, 5.0, 256.0], 1.0).unwrap().grid,
            [32, 8, 256]
        );
        assert!(matches!(
            PmeSizing::new(10, [300.0, 30.0, 30.0], 1.0),
            Err(Error::Capacity)
        ));
        // 11 and 13 are not radices; 7 points cannot hold a stencil.
        for bad in [[44, 64, 64], [64, 26, 64], [64, 64, 7]] {
            assert!(
                matches!(PmeSizing::with_grid(10, bad), Err(Error::Input(_))),
                "{bad:?}"
            );
        }
        assert!(matches!(
            PmeSizing::with_grid(10, [512, 64, 64]),
            Err(Error::Capacity)
        ));
        let uniform = 48 + 16 * crate::pbc::MAX_REPLICAS as u64;
        assert_eq!(
            sizing.allocation_bytes(),
            uniform + 4 * 35 * 40 * 45 + 8 * 18 * 40 * 45 + 4 * 35 * 40 * 45 + 8 * 120 + 4 * 120
        );
        assert_eq!(
            sizing.batch_allocation_bytes(3) - sizing.allocation_bytes(),
            2 * (4 * 35 * 40 * 45 + 8 * 18 * 40 * 45 + 4 * 35 * 40 * 45)
        );
        // The sizes GROMACS and OpenMM may pick, and the next one up.
        let admissible: Vec<u32> = (1..=64).filter(|k| admissible_points(*k)).collect();
        assert_eq!(
            admissible,
            [
                8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 24, 25, 27, 28, 30, 32, 35, 36, 40, 42, 45,
                48, 49, 50, 54, 56, 60, 63, 64
            ]
        );
        assert_eq!(
            [1, 11, 33, 37, 44, 46, 129, 250].map(device_points),
            [
                Some(8),
                Some(12),
                Some(35),
                Some(40),
                Some(45),
                Some(48),
                Some(135),
                Some(250)
            ]
        );
        assert_eq!(device_points(257), None);
        // The CPU engine's sizes are taken as they are.
        for points in 8..=256usize {
            let cpu = glysys_energy::pme::fft_grid_size(points);
            if cpu <= 256 {
                assert_eq!(device_points(points as u32), Some(cpu as u32));
            }
        }
    }

    #[test]
    fn dispatch_shapes_cover_the_mesh() {
        let sizing = PmeSizing::with_grid(9_001, [32, 64, 128]).unwrap();
        assert_eq!(sizing.groups(PmeKernel::Spread), (563, 1));
        assert_eq!(sizing.groups(PmeKernel::Gather), (563, 1));
        // Every transform covers each line of its mesh at least once, and no
        // workgroup is left without a line.
        for grid in [
            [32, 64, 128],
            [16, 16, 16],
            [256, 16, 256],
            [64, 64, 64],
            [35, 45, 35],
            [27, 9, 49],
            [8, 25, 21],
            [256, 256, 256],
        ] {
            let sizing = PmeSizing::with_grid(100, grid).unwrap();
            let [kx, ky, kz] = grid;
            let per_group = |points: u32, available: u32| (GROUP_ELEMENTS / points).min(available);
            let complex = (ky * kz).div_ceil(2);
            let (x, y) = sizing.groups(PmeKernel::FftXForward);
            assert_eq!(sizing.groups(PmeKernel::FftXInverse), (x, y));
            let groups = x * y.max(1);
            let lines = per_group(kx, complex);
            assert!(groups * lines >= complex, "{grid:?}");
            assert!((groups - 1) * lines < complex, "{grid:?}");
            let (x, y) = sizing.groups(PmeKernel::FftYForward);
            assert_eq!(sizing.groups(PmeKernel::FftYInverse), (x, y));
            let lines = per_group(ky, kz);
            assert!(x * lines >= kz && (x - 1) * lines < kz, "{grid:?}");
            assert_eq!(y, kx / 2 + 1);
            let (x, y) = sizing.groups(PmeKernel::Convolve);
            assert_eq!(sizing.groups(PmeKernel::ConvolveEnergy), (x, y));
            let lines = per_group(kz, ky);
            assert!(x * lines >= ky && (x - 1) * lines < ky, "{grid:?}");
            assert_eq!(y, kx / 2 + 1);
        }
        let wide = PmeSizing::with_grid(3_000_000, [64, 64, 64]).unwrap();
        assert_eq!(wide.groups(PmeKernel::Spread), (32_768, 6));
        assert_eq!(PmeMesh::chain(false).len(), 7);
        assert_eq!(PmeMesh::chain(true)[3], PmeKernel::ConvolveEnergy);
    }

    /// The moduli are those of the CPU engine: at the origin the spline sums
    /// to one, and at the Nyquist index its transform is 1/3.
    #[test]
    fn tables_match_their_closed_forms() {
        let moduli = inverse_moduli(64);
        assert!((moduli[0] - 1.0).abs() < 1e-6);
        assert!((moduli[32] - 9.0).abs() < 1e-5);
        assert!((moduli[5] - moduli[59]).abs() < 1e-6);
        let table = twiddles([256, 35, 12]);
        assert_eq!(table.len(), 256 + 35 + 12);
        assert_eq!(table[0], [1.0, 0.0]);
        assert!((table[64][0]).abs() < 1e-7 && (table[64][1] + 1.0).abs() < 1e-7);
        assert!((table[128][0] + 1.0).abs() < 1e-7);
        // Each axis starts its own table at exp(0); a third turn of 12 points.
        assert_eq!(table[256], [1.0, 0.0]);
        assert_eq!(table[256 + 35], [1.0, 0.0]);
        let third = table[256 + 35 + 4];
        assert!((third[0] + 0.5).abs() < 1e-7 && (third[1] + 0.75f32.sqrt()).abs() < 1e-7);
    }
}
