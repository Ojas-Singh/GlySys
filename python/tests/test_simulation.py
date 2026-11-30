"""Native dynamics: short CPU runs, checkpoints, protocols, and a GPU run."""

from __future__ import annotations

import _thread
import threading
import time

import numpy as np
import pytest

import glysys

from conftest import THREADS

GOTW_DYNAMICS = """integrator = md
nsteps = {steps}
dt = 0.002
nstenergy = 10
nstxout-compressed = 10
constraints = h-bonds
cutoff-scheme = Verlet
nstlist = 10
rvdw = 0.9
rlist = 0.9
DispCorr = EnerPres
coulombtype = PME
rcoulomb = 0.9
tcoupl = Nose-Hoover
tc-grps = WAT System_&_!WAT
tau_t = 1.0 1.0
ref_t = 300 300
pbc = xyz
gen_vel = yes
nstcomm = 100
comm_mode = linear
comm_grps = WAT System_&_!WAT
pcoupl = no
"""


def test_default_protocol(solvated_glycan, dry_glycan):
    explicit = glysys.default_protocol(solvated_glycan)
    assert explicit["solvent"] == "explicit"
    assert explicit["timestep_fs"] == 2.0
    assert explicit["cutoff_angstrom"] == 9.0
    assert explicit["constraints"] == "settle"
    assert isinstance(explicit["seed"], int)
    implicit = glysys.default_protocol(dry_glycan)
    assert implicit["solvent"] == "implicit"


def test_cpu_run_records_numpy_frames(solvated_glycan):
    sim = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, frame_interval=10, seed=3)
    assert sim.backend is None and sim.step == 0
    energy = sim.minimize(50)
    assert np.isfinite(energy)
    assert sim.backend == "CPU"
    trajectory = sim.run(steps=20)
    assert len(trajectory) == 2
    assert trajectory.coordinates.shape == (2, solvated_glycan.n_atoms, 3)
    assert trajectory.coordinates.dtype == np.float32
    assert list(trajectory.step) == [10, 20]
    assert np.allclose(trajectory.time, [0.02, 0.04])
    assert np.all(np.isfinite(trajectory.potential_energy))
    assert np.all(trajectory.temperature > 0)
    assert np.all(trajectory.density > 0)
    assert trajectory.box.shape == (2, 3)
    frame = trajectory[-1]
    assert isinstance(frame, glysys.Frame) and frame.step == 20
    assert sim.step == 20 and sim.time == pytest.approx(0.04)
    # Frames keep every molecule whole with its first atom in the box; the
    # integrator's coordinates are not wrapped. They agree up to box vectors.
    delta = sim.positions - trajectory.coordinates[-1]
    box = trajectory.box[-1]
    assert np.allclose(delta - np.round(delta / box) * box, 0.0, atol=1e-3)
    assert sim.temperature > 0 and sim.kinetic_energy > 0
    assert sim.diagnostics["actualBackend"] == "CPU"

    more = sim.run(ps=0.04)
    assert list(more.step) == [30, 40]
    assert len(sim.trajectory) == 4
    assert np.array_equal(sim.trajectory.coordinates[2:], more.coordinates)
    with pytest.raises(glysys.SimulationError):
        sim.minimize(10)
    current = sim.current_system()
    assert np.allclose(current.positions, sim.positions)
    assert current.n_atoms == solvated_glycan.n_atoms


def test_solute_frames_and_callback(solvated_glycan, tmp_path):
    seen = []
    sim = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, frame_interval=5,
                            frame_atoms="solute")
    sim.minimize(20)
    trajectory = sim.run(steps=15, callback=seen.append)
    assert [frame.step for frame in seen] == [5, 10, 15]
    assert trajectory.coordinates.shape == (3, solvated_glycan.n_solute_atoms, 3)
    assert np.array_equal(trajectory.atom_indices, np.arange(solvated_glycan.n_solute_atoms))
    saved = np.load(trajectory.save_npz(tmp_path / "trajectory.npz"))
    assert np.array_equal(saved["coordinates"], trajectory.coordinates)
    sim.clear_trajectory()
    assert len(sim.trajectory) == 0


def test_checkpoint_resume_continues_the_run(solvated_glycan, tmp_path):
    def simulation(**kwargs):
        return glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, frame_interval=10,
                                 seed=5, **kwargs)

    straight = simulation()
    straight.minimize(20)
    straight.run(steps=40)

    first = simulation()
    first.minimize(20)
    first.run(steps=20)
    path = first.save_checkpoint(tmp_path / "checkpoint.json")
    resumed = simulation(checkpoint=path)
    assert resumed.step == 20
    resumed.run(steps=20)
    assert resumed.step == 40
    # The restored session rebuilds its pair lists, so the continuation agrees
    # to round-off rather than bit for bit (the runtime's own restore test
    # allows 1e-5 Å).
    assert np.abs(resumed.positions - straight.positions).max() < 1e-5
    assert np.abs(resumed.velocities - straight.velocities).max() < 1e-3


def test_long_calls_release_the_gil(solvated_glycan):
    sim = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, frame_interval=100)
    sim.minimize(10)
    finished = threading.Event()
    errors = []

    def work():
        try:
            sim.run(steps=100)  # one advance: the GIL is released throughout
        except BaseException as error:  # pragma: no cover
            errors.append(error)
        finally:
            finished.set()

    worker = threading.Thread(target=work)
    ticks = 0
    busy = False
    worker.start()
    while not finished.is_set():
        ticks += 1
        if not busy:
            try:
                sim.step
            except glysys.SimulationError as error:
                busy = "busy" in str(error)
        time.sleep(0.001)
    worker.join()
    assert not errors
    assert sim.step == 100
    assert busy, "a second call during a run raises instead of blocking"
    assert ticks > 50, "the main thread ran while the simulation integrated"


def test_keyboard_interrupt_keeps_completed_steps(solvated_glycan):
    sim = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, frame_interval=10)
    sim.minimize(10)
    timer = threading.Timer(1.0, _thread.interrupt_main)
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            sim.run(steps=1_000_000)
    finally:
        timer.cancel()
    assert 0 < sim.step < 1_000_000
    assert sim.step % 10 == 0
    assert len(sim.trajectory) == sim.step // 10
    sim.run(steps=10)  # the simulation is still usable


def test_protocol_overrides(solvated_glycan):
    sim = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS,
                            protocol={"thermostat": "v_rescale", "equilibration_steps": 0,
                                      "production_steps": 30, "save_every": 15},
                            temperature=310.0)
    protocol = sim.protocol
    assert protocol["thermostat"] == "v-rescale"
    assert protocol["temperature_k"] == 310.0
    assert sim.remaining_steps == 30
    sim.minimize(10)
    trajectory = sim.run()  # the rest of the schedule
    assert list(trajectory.step) == [15, 30]
    assert sim.remaining_steps == 0
    assert len(sim.run()) == 0
    with pytest.raises(glysys.InvalidOptionError):
        glysys.Simulation(solvated_glycan, protocol={"no_such_field": 1})
    with pytest.raises(glysys.InvalidOptionError):
        glysys.Simulation(solvated_glycan, backend="tpu")


def test_gpu_backend_refuses_a_cpu_only_protocol(solvated_glycan):
    """``backend="gpu"`` raises with the reason when the GPU engine has no path
    for the protocol (Langevin with the dispersion correction); ``"auto"``
    runs it on the CPU and says why. Neither touches a GPU."""
    protocol = {"langevin_discretization": "lf-middle", "dispersion_correction": True,
                "minimization_iterations": 10}
    with pytest.raises(glysys.SimulationError) as refused:
        glysys.Simulation(solvated_glycan, backend="gpu", threads=THREADS, protocol=protocol)
    assert refused.value.kind == "unsupported-model"
    assert "dispersion correction" in str(refused.value)
    sim = glysys.Simulation(solvated_glycan, backend="auto", threads=THREADS, protocol=protocol,
                            frame_interval=5)
    assert sim.backend is None and sim.fallback_reason is None
    sim.run(steps=5)
    assert sim.backend == "CPU"
    assert "dispersion correction" in sim.fallback_reason


def test_run_time_hydrogen_mass_repartitioning(solvated_glycan, tmp_path):
    """``hmr`` as ``glysys-md run --hmr``: 4 fs steps on a box prepared
    without it; the water follows the integrator unless ``hmr_water`` says."""
    sim = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, hmr=True, timestep_fs=4.0,
                            frame_interval=5, seed=4,
                            protocol={"langevin_discretization": "lf_middle", "equilibration_steps": 0,
                                      "production_steps": 10})
    protocol = sim.protocol
    assert protocol["timestep_fs"] == 4.0
    assert protocol["mass_repartition_factor"] == 3.0
    assert protocol.get("mass_repartition_water", False) is False  # Langevin: ParmEd's rule
    sim.minimize(20)
    trajectory = sim.run()
    assert list(trajectory.step) == [5, 10]
    assert np.all(np.isfinite(trajectory.potential_energy))
    current = sim.current_system()
    water = np.isin(current.residue_names[current.residue_index], ["WAT", "HOH"])
    hydrogen = current.elements == 1
    assert np.allclose(current.masses[hydrogen & ~water], 3.024)
    assert np.allclose(current.masses[hydrogen & water], 1.008)
    assert sim.temperature > 0
    # without repartitioned masses 4 fs is refused
    with pytest.raises(glysys.GlySysError):
        glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, timestep_fs=4.0,
                          protocol={"langevin_discretization": "lf_middle"}).run(steps=5)

    # The leap-frog recipe above 2 fs repartitions the water too (GROMACS'
    # rule), unless told otherwise.
    nvt = tmp_path / "nvt.mdp"
    nvt.write_text(GOTW_DYNAMICS.format(steps=10).replace("dt = 0.002", "dt = 0.004"))
    leapfrog = glysys.Simulation(solvated_glycan, mdp=[nvt], hmr=True, backend="cpu", threads=THREADS)
    assert leapfrog.protocol["mass_repartition_water"] is True
    light = glysys.Simulation(solvated_glycan, mdp=[nvt], hmr=True, hmr_water=False, backend="cpu",
                              threads=THREADS)
    assert light.protocol.get("mass_repartition_water", False) is False
    with pytest.raises(glysys.InvalidOptionError):
        glysys.Simulation(solvated_glycan, hmr_water=True)
    with pytest.raises(glysys.InvalidOptionError):
        glysys.Simulation(solvated_glycan, timestep=2.0, timestep_fs=4.0)


def test_leapfrog_checkpoint_continues(solvated_glycan, tmp_path):
    """A checkpoint of the leap-frog recipe continues in a new Simulation. The
    simulation lengthens the schedule's last stage to run open-ended, and the
    leap-frog checkpoint identity hashes its stage list: the resumed state was
    refused ("checkpoint chemistry fingerprint mismatch")."""
    nvt = tmp_path / "nvt.mdp"
    nvt.write_text(GOTW_DYNAMICS.format(steps=20))
    sim = glysys.Simulation(solvated_glycan, mdp=[nvt], backend="cpu", threads=THREADS,
                            frame_interval=5)
    sim.minimize(20)
    sim.run(steps=10)
    path = sim.save_checkpoint(tmp_path / "leapfrog.json")
    resumed = glysys.Simulation(solvated_glycan, backend="cpu", threads=THREADS, checkpoint=path)
    assert resumed.step == 10
    trajectory = resumed.run()
    assert list(trajectory.step) == [15, 20]
    sim.run(steps=10)
    assert np.max(np.abs(resumed.positions - sim.positions)) < 1e-3


def test_implicit_solvent_run(dry_glycan):
    sim = glysys.Simulation(dry_glycan, backend="cpu", threads=THREADS, frame_interval=10)
    assert sim.protocol["solvent"] == "implicit"
    sim.minimize(20)
    trajectory = sim.run(steps=20)
    assert trajectory.coordinates.shape == (2, dry_glycan.n_atoms, 3)
    assert sim.box is None


def test_gotw_mdp_recipe(solvated_glycan, tmp_path):
    minimisation = tmp_path / "minimisation.mdp"
    minimisation.write_text("integrator = steep\nemtol = 1000.0\nnsteps = 20\ncoulombtype = PME\n")
    nvt = tmp_path / "equilibration_nvt.mdp"
    nvt.write_text(GOTW_DYNAMICS.format(steps=20))
    protocol = glysys.default_protocol(solvated_glycan, mdp=[minimisation, nvt])
    assert protocol["thermostat"] == "nose-hoover"
    assert protocol["electrostatics"] == "pme"
    assert protocol["minimization_iterations"] == 20
    sim = glysys.Simulation(solvated_glycan, mdp=[minimisation, nvt], backend="cpu", threads=THREADS)
    trajectory = sim.run()
    assert list(trajectory.step) == [10, 20]
    assert set(trajectory.segment) == {"equilibration_nvt"}


def test_bundle_directory_input(solvated_glycan, tmp_path):
    solvated_glycan.write(tmp_path / "prepared")
    sim = glysys.Simulation(tmp_path / "prepared", backend="cpu", threads=THREADS)
    assert sim.system.n_atoms == solvated_glycan.n_atoms


def test_devices_is_a_list():
    adapters = glysys.devices()
    assert isinstance(adapters, list)
    for adapter in adapters:
        assert {"name", "backend", "device_type"} <= set(adapter)


@pytest.mark.gpu
def test_gpu_run(solvated_glycan):
    if not glysys.devices():
        pytest.skip("no native GPU adapter")
    sim = glysys.Simulation(solvated_glycan, backend="gpu", threads=THREADS, frame_interval=50, seed=9)
    sim.minimize(50)
    assert sim.backend == "GPU"
    trajectory = sim.run(steps=100)
    assert list(trajectory.step) == [50, 100]
    assert np.all(np.isfinite(trajectory.coordinates))
    assert np.all(np.isfinite(trajectory.potential_energy))
    assert sim.diagnostics["adapterIdentity"]


def test_replicas_refuse_a_protocol_without_a_batched_gpu_form(solvated_glycan):
    """A replica batch runs on the GPU only: a CPU-only protocol is refused
    with the reason before any device is touched."""
    with pytest.raises(glysys.SimulationError) as refused:
        glysys.ReplicaSimulation(solvated_glycan, replicas=2, threads=THREADS,
                                 protocol={"dispersion_correction": True,
                                           "langevin_discretization": "lf-middle"})
    assert "dispersion correction" in str(refused.value)
    with pytest.raises(glysys.InvalidOptionError):
        glysys.ReplicaSimulation(solvated_glycan, replicas=2, seeds=[1])


@pytest.mark.gpu
def test_replicas_follow_their_single_runs(solvated_glycan, tmp_path):
    """Each replica of a batch is the run of a GPU Simulation with its seed
    (to round-off: the batch and the single run are compiled with different
    constants), and its checkpoint continues as a single run."""
    if not glysys.devices():
        pytest.skip("no native GPU adapter")
    protocol = {"langevin_discretization": "lf-middle", "dispersion_correction": False,
                "minimization_iterations": 50}
    replicas = glysys.ReplicaSimulation(solvated_glycan, replicas=2, seed=21, threads=THREADS,
                                        protocol=protocol, frame_interval=10)
    assert replicas.seeds == [21, 22]
    trajectories = replicas.run(steps=20)
    assert [list(t.step) for t in trajectories] == [[10, 20], [10, 20]]
    assert replicas.stopped == [None, None]
    assert not np.allclose(replicas.positions(0), replicas.positions(1))
    single = glysys.Simulation(solvated_glycan, backend="gpu", seed=22, threads=THREADS,
                               protocol=protocol, frame_interval=10)
    single.run(steps=20)
    assert np.max(np.abs(single.positions - replicas.positions(1))) < 1e-3
    path = replicas.save_checkpoint(1, tmp_path / "replica1.json")
    resumed = glysys.Simulation(solvated_glycan, backend="gpu", threads=THREADS, checkpoint=path)
    assert resumed.step == 20
    assert np.allclose(resumed.positions, replicas.positions(1))
