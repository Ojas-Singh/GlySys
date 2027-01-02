//! GPU-accelerated dual-topology alchemical evaluator & cross-lambda energy matrix
//! built on top of [`ResidentPbc`] with `ALCHEMICAL = true` (`pbc_tiles.wgsl`).

use glysys::{ParameterizedSystem, Vec3};
use glysys_energy::alchemical::{AlchemicalLambda, AlchemicalSpec};
use glysys_energy::pbc::{BoxVectors, NonbondedElectrostatics};

use crate::context::GpuContext;
use crate::device::Error;
use crate::pbc::{EnergyResult, PbcPacking, ResidentPbc};

/// GPU evaluator for a dual-topology alchemical system, supporting both
/// single-frame force/energy queries and batched cross-`lambda` MBAR re-evaluation.
pub struct GpuAlchemicalEvaluator {
    pbc: ResidentPbc,
    spec: AlchemicalSpec,
    replicas: u32,
}

impl GpuAlchemicalEvaluator {
    pub async fn new(
        context: &GpuContext,
        system: &ParameterizedSystem,
        box_vec: BoxVectors,
        cutoff: f64,
        skin: f64,
        backend: &NonbondedElectrostatics,
        spec: AlchemicalSpec,
        replicas: u32,
    ) -> Result<Self, Error> {
        Self::new_with_c4(context, system, box_vec, cutoff, skin, backend, spec, replicas, false)
            .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn new_with_c4(
        context: &GpuContext,
        system: &ParameterizedSystem,
        box_vec: BoxVectors,
        cutoff: f64,
        skin: f64,
        backend: &NonbondedElectrostatics,
        spec: AlchemicalSpec,
        replicas: u32,
        enable_c4: bool,
    ) -> Result<Self, Error> {
        spec.validate(system)
            .map_err(|_| Error::Input("invalid alchemical specification"))?;
        let mut packing = PbcPacking::new_with_box(system, box_vec.as_array(), cutoff, skin)?;
        if enable_c4 {
            packing = packing.with_c4_params(system);
        }
        let roles: Vec<u8> = spec.roles.iter().map(|&r| r as u8).collect();
        let pbc = ResidentPbc::with_context_alchemical_replicas(
            context,
            &packing,
            backend,
            replicas.max(1),
            &roles,
        )
        .await?;
        Ok(Self {
            pbc,
            spec,
            replicas: replicas.max(1),
        })
    }

    pub fn pbc(&self) -> &ResidentPbc {
        &self.pbc
    }

    pub fn pbc_mut(&mut self) -> &mut ResidentPbc {
        &mut self.pbc
    }

    pub fn spec(&self) -> &AlchemicalSpec {
        &self.spec
    }

    pub fn set_lambda(&mut self, lambda: &AlchemicalLambda) -> Result<(), Error> {
        let q_eff = self.spec.effective_charges(lambda);
        self.pbc
            .set_alchemical_lambda(&q_eff, lambda.vdw_a, lambda.vdw_b, lambda.alpha_sc)
    }

    /// Evaluate energy (and optionally gradients) of one frame at `lambda`.
    pub async fn evaluate_frame(
        &mut self,
        coords: &[Vec3],
        box_vec: BoxVectors,
        lambda: &AlchemicalLambda,
        gradients: bool,
    ) -> Result<EnergyResult, Error> {
        self.set_lambda(lambda)?;
        self.pbc
            .set_coordinates(coords, box_vec.as_array().map(|v| v as f32), gradients);
        self.pbc.energy_and_forces(gradients).await
    }

    /// Evaluate every frame in `frames` at every thermodynamic state in `lambdas`,
    /// returning `energies[frame_idx][lambda_idx]` in **kcal/mol**.
    ///
    /// Outer loop iterates `lambdas` so each `set_lambda` runs once; inner loop
    /// uploads up to `self.replicas` frames per GPU dispatch.
    pub async fn evaluate_energies_at_lambdas(
        &mut self,
        frames: &[Vec<Vec3>],
        box_vecs: &[BoxVectors],
        lambdas: &[AlchemicalLambda],
    ) -> Result<Vec<Vec<f64>>, Error> {
        if frames.len() != box_vecs.len() {
            return Err(Error::Input("frames and box_vecs lengths must match"));
        }
        let m = frames.len();
        let k = lambdas.len();
        let mut energies = vec![vec![0.0_f64; k]; m];
        if m == 0 || k == 0 {
            return Ok(energies);
        }
        let batch = self.replicas as usize;
        for (li, lam) in lambdas.iter().enumerate() {
            self.set_lambda(lam)?;
            let mut offset = 0usize;
            while offset < m {
                let take = (m - offset).min(batch);
                for slot in 0..take {
                    let fidx = offset + slot;
                    self.pbc.upload_replica(
                        slot as u32,
                        &frames[fidx],
                        box_vecs[fidx].as_array().map(|v| v as f32),
                        false,
                    )?;
                }
                // Fill unused replica slots with the last valid frame so dispatches stay finite.
                for slot in take..batch {
                    let fidx = offset + take - 1;
                    self.pbc.upload_replica(
                        slot as u32,
                        &frames[fidx],
                        box_vecs[fidx].as_array().map(|v| v as f32),
                        false,
                    )?;
                }
                let res = self.pbc.energy_and_forces_replicas(false).await?;
                let any_flag = (0..take).any(|slot| res[slot].neighbor_overflow);
                let statuses = if any_flag {
                    Some(self.pbc.dynamics_statuses().await?)
                } else {
                    None
                };
                for slot in 0..take {
                    let e = &res[slot];
                    if e.neighbor_overflow {
                        let msg = statuses
                            .as_ref()
                            .and_then(|s| s.get(slot))
                            .and_then(|o| o.as_deref())
                            .unwrap_or("unknown");
                        // Ghost-state steric overlap evaluated at a distant hard-core lambda
                        // overflows the 2^31 fixed-point accumulator; assign huge penalty so
                        // MBAR gives exact zero Boltzmann weight (as OpenMM/GROMACS inf energies do).
                        if msg.contains("fixed-point sums") || msg.contains("beyond 1e18") {
                            energies[offset + slot][li] = 1.0e9;
                            continue;
                        }
                        return Err(Error::Execution(format!(
                            "GPU error during cross-lambda evaluation (slot={slot}, lam={li}): {msg}"
                        )));
                    }
                    energies[offset + slot][li] =
                        e.lj + e.rf + e.bonds + e.angles + e.proper_torsions + e.improper_torsions;
                }
                offset += take;
            }
        }
        Ok(energies)
    }
}
