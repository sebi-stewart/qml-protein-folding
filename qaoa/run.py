"""
Run pre-optimised QAOA circuits on IBM quantum hardware (no training happens here).

Workflow:
    1. submit:   for every energy-mapping file and every QAOA depth in QAOA_LAYERS (default 2, 4, 6, 8, 12)
                 load the optimised weights saved by the simulator runs
                 ({PARAMS_FOLDER}/{file_stem}_{layers}_layers.npz -> optimized_params, shape (seeds, 2, layers)),
                 build the (gate-based) QAOA circuit, transpile it for the backend once and bind every selected
                 seed's weights to it. One Sampler job is submitted per energy file containing one PUB per depth.
                 Jobs are tagged and stored on IBM Quantum Platform; their ids and everything needed to
                 post-process them are written to a local manifest ({JOBS_FOLDER}/{run_tag}.json).
    2. retrieve: fetch the finished jobs from IBM (via the manifest, or via the run tag alone if the manifest
                 is lost) and save every measured bitstring, unprocessed, in one NPZ per file and depth
                 ({OUTPUTS_FOLDER}/{file_stem}_{layers}_layers_shots.npz, see qaoa.hardware_shots).
    3. validate: runs locally on the saved shots, no IBM connection needed (see qaoa.shot_validation):
                 one-hot pre-check of every residue in every shot, back-calculation of the bitstring
                 probabilities from the valid shots, and comparison with the noise-free result to decide
                 whether noise destroyed the signal.

Local backends ("statevector", "aer", "fake_<device>") run synchronously and their shots are saved immediately.
"""

import datetime
import json
import logging
import os
import pathlib
import sys
import time
from dataclasses import dataclass, field

sys.path.append(os.getcwd())  # Ensures import work fine when running from the root directory of the project
import utils.make_paths_absolute  # Important for file paths # noqa

import numpy as np

from qaoa.file_sourcing import find_limit_energy_files
from qaoa.hardware_circuits import bind_parameter_values, build_qaoa_circuit
from qaoa.hardware_shots import load_npz, save_shots, shots_path, shots_per_parameter_set
from qaoa.ibm_backend import (execution_context, get_backend, get_pass_manager, get_service,
                              is_local_backend_name, make_sampler)
from qaoa.problem import Problem, load_problem
from qaoa.shot_validation import (VERDICT_SURVIVED, save_validation, validate_shots, validation_path,
                                  write_summary_csv)
from utils.logging_setup import setup_logging


class Constants:
    _instance = None

    # Input File Vars
    SOURCE_FOLDER: str = "intermediates/energy_mappings/AF-5PTI_moderate_confidence_region"
    START_AT_FILE_IDX: int = 0
    LIMIT_FILES_PER_QUBIT: int = 10
    QUBIT_COUNTS_TO_ANALYSE: list[int] = [5, 10, 14, 18, 22]
    HIGH_TO_LOW_QUBIT_ORDER = True

    # Saved (pre-optimised) QAOA weights produced by the simulator runs
    PARAMS_FOLDER: str = "outputs/npz_files"
    QAOA_LAYERS = [2, 4, 6, 8, 12]
    SEED_SELECTION: str = "all"  # "all", "best" (highest simulated success probability) or e.g. "0,3,7"
    TARGET_EPSILON: float = 1.5  # Same energy window as the simulator runs for the target bitstrings

    # Hardware execution
    SHOTS: int = 4096  # Shots per seed per QAOA depth
    IBM_BACKEND: str = "least_busy"  # "least_busy", an IBM backend name, "statevector", "aer" or "fake_<device>"
    IBM_CHANNEL: str | None = None  # None -> saved default account, else e.g. "ibm_quantum_platform"
    IBM_INSTANCE: str | None = None  # None -> saved default account / any available instance
    EXECUTION_MODE: str = "job"  # "job" (every plan) or "batch"
    OPTIMIZATION_LEVEL: int = 3
    DYNAMICAL_DECOUPLING: bool = False
    TWIRLING: bool = False
    RUN_TAG: str | None = None  # Tag stored with every IBM job; generated from the date if not given
    DRY_RUN: bool = False  # Only build + transpile and report circuit sizes, do not submit

    # Retrieval
    WAIT: bool = False  # Block until jobs finish when retrieving

    # Local validation
    IDEAL_MAX_QUBITS: int = 16  # Simulate the noise-free distribution locally up to this many qubits

    # Output Vars
    JOBS_FOLDER = "outputs/ibm_jobs"
    OUTPUTS_FOLDER = "outputs/ibm_results"
    LOGS_FOLDER = "outputs/logs"
    LOGS_FILE = "qaoa_ibm"

    def __init__(self):
        raise RuntimeError('Call instance() instead')

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls.__new__(cls)
        return cls._instance


constants = Constants.instance()

ARG_TO_CONSTANT_MAP = {
    'source_folder': 'SOURCE_FOLDER',
    'start_at_file_idx': 'START_AT_FILE_IDX',
    'limit_files_per_qubit': 'LIMIT_FILES_PER_QUBIT',
    'qubit_counts_to_analyse': 'QUBIT_COUNTS_TO_ANALYSE',
    'high_to_low_qubit_order': 'HIGH_TO_LOW_QUBIT_ORDER',
    'params_folder': 'PARAMS_FOLDER',
    'qaoa_layers': 'QAOA_LAYERS',
    'seed_selection': 'SEED_SELECTION',
    'target_epsilon': 'TARGET_EPSILON',
    'shots': 'SHOTS',
    'backend': 'IBM_BACKEND',
    'channel': 'IBM_CHANNEL',
    'instance': 'IBM_INSTANCE',
    'execution_mode': 'EXECUTION_MODE',
    'optimization_level': 'OPTIMIZATION_LEVEL',
    'dynamical_decoupling': 'DYNAMICAL_DECOUPLING',
    'twirling': 'TWIRLING',
    'run_tag': 'RUN_TAG',
    'dry_run': 'DRY_RUN',
    'wait': 'WAIT',
    'ideal_max_qubits': 'IDEAL_MAX_QUBITS',
    'jobs_folder': 'JOBS_FOLDER',
    'outputs_folder': 'OUTPUTS_FOLDER',
    'logs_folder': 'LOGS_FOLDER',
    'logs_file': 'LOGS_FILE',
}


def update_constants(**kwargs) -> None:
    """
    Update Constants instance values from keyword arguments (argparse names, e.g. source_folder, shots).
    Values that are None are ignored.
    """
    for arg_name, value in kwargs.items():
        if value is None:
            continue
        constant_name = ARG_TO_CONSTANT_MAP.get(arg_name)
        if constant_name is None:
            raise ValueError(f"Unknown constant argument: {arg_name}")
        setattr(constants, constant_name, value)


# ----------------------------------------------------------------------------------------------------------------------
# Weight loading
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class PubSpec:
    layers: int
    seeds: list[int]
    optimized_params: np.ndarray  # (S, 2, layers)
    simulated_target_probs: np.ndarray | None  # (S, K)
    params_file: str
    circuit_stats: dict = field(default_factory=dict)


def params_path(file_stem: str, layers: int) -> pathlib.Path:
    return pathlib.Path(constants.PARAMS_FOLDER) / f"{file_stem}_{layers}_layers.npz"


def select_seeds(optimized_params: np.ndarray, simulated_target_probs: np.ndarray | None,
                 logger: logging.Logger) -> list[int]:
    num_seeds = optimized_params.shape[0]
    selection = str(constants.SEED_SELECTION).strip().lower()

    if selection == "all":
        return list(range(num_seeds))

    if selection == "best":
        if simulated_target_probs is None:
            logger.warning("No target_probs in the weight file - cannot pick the best seed, using seed 0")
            return [0]
        return [int(np.argmax(np.asarray(simulated_target_probs).sum(axis=1)))]

    seeds = [int(s) for s in selection.replace(" ", "").split(",") if s]
    invalid = [s for s in seeds if not 0 <= s < num_seeds]
    if invalid:
        raise ValueError(f"Seeds {invalid} out of range (weight file has {num_seeds} seeds)")
    return seeds


def load_pub_spec(problem: Problem, layers: int, logger: logging.Logger) -> PubSpec | None:
    path = params_path(problem.file_stem, layers)
    if not path.exists():
        logger.warning(f"No saved weights for {problem.file_stem} at {layers} layers ({path}) - skipping this depth")
        return None

    with np.load(path, allow_pickle=False) as data:
        optimized_params = np.asarray(data["optimized_params"], dtype=np.float64)
        sim_target_probs = np.asarray(data["target_probs"], dtype=np.float64) if "target_probs" in data.files else None

    if optimized_params.ndim == 2:
        optimized_params = optimized_params[np.newaxis]
    if optimized_params.shape[1:] != (2, layers):
        raise ValueError(f"{path}: expected optimized_params of shape (seeds, 2, {layers}), got {optimized_params.shape}")

    seeds = select_seeds(optimized_params, sim_target_probs, logger)
    if sim_target_probs is not None and sim_target_probs.shape[1] != len(problem.target_indices):
        logger.warning(f"{path}: target_probs has {sim_target_probs.shape[1]} targets but {len(problem.target_indices)} "
                       f"were recomputed - not storing the simulated reference values")
        sim_target_probs = None

    return PubSpec(
        layers=layers,
        seeds=seeds,
        optimized_params=optimized_params[seeds],
        simulated_target_probs=None if sim_target_probs is None else sim_target_probs[seeds],
        params_file=path.as_posix(),
    )


# ----------------------------------------------------------------------------------------------------------------------
# Manifest (local record of submitted jobs)
# ----------------------------------------------------------------------------------------------------------------------

def manifest_path(run_tag: str) -> pathlib.Path:
    return pathlib.Path(constants.JOBS_FOLDER) / f"{run_tag}.json"


def load_manifest(run_tag: str) -> dict | None:
    path = manifest_path(run_tag)
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def save_manifest(manifest: dict) -> None:
    path = manifest_path(manifest["run_tag"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    tmp.replace(path)


def _pub_entry(spec: PubSpec) -> dict:
    return {
        "layers": spec.layers,
        "seeds": spec.seeds,
        "params_file": spec.params_file,
        "optimized_params": spec.optimized_params.tolist(),
        "simulated_target_probs": None if spec.simulated_target_probs is None else spec.simulated_target_probs.tolist(),
        "circuit_stats": spec.circuit_stats,
    }


def _job_tags(run_tag: str, problem: Problem, specs: list[PubSpec]) -> list[str]:
    return [
        run_tag,
        f"file:{problem.file_stem}",
        f"qubits:{problem.basic_params.num_qubits}",
        f"layers:{'-'.join(str(s.layers) for s in specs)}",
    ]


# ----------------------------------------------------------------------------------------------------------------------
# Saving shots (shared by local runs and IBM retrieval)
# ----------------------------------------------------------------------------------------------------------------------

def save_job_shots(result, job_entry: dict, run_tag: str, logger: logging.Logger) -> None:
    """Saves every measured bitstring of a finished job, one shots file per QAOA depth. No analysis is done here."""
    for pub_index, pub in enumerate(job_entry["pubs"]):
        shots = shots_per_parameter_set(result[pub_index])
        if shots.shape[0] != len(pub["seeds"]):
            raise ValueError(f"Job {job_entry['job_id']} pub {pub_index}: {shots.shape[0]} parameter sets in the "
                             f"result, {len(pub['seeds'])} seeds expected")

        out_path = shots_path(constants.OUTPUTS_FOLDER, job_entry["file_stem"], pub["layers"])
        save_shots(
            out_path, shots,
            seeds=pub["seeds"],
            optimized_params=pub["optimized_params"],
            simulated_target_probs=pub.get("simulated_target_probs"),
            num_qubits=job_entry["num_qubits"],
            layers=pub["layers"],
            file_stem=job_entry["file_stem"],
            energy_file=job_entry["energy_file"],
            job_id=job_entry["job_id"],
            backend=job_entry["backend"],
            run_tag=run_tag,
        )
        logger.info(f"\t{job_entry['file_stem']} p={pub['layers']}: saved {shots.shape[0]} seeds x "
                    f"{shots.shape[1]} shots -> {out_path}")


# ----------------------------------------------------------------------------------------------------------------------
# Submission
# ----------------------------------------------------------------------------------------------------------------------

def _circuit_stats(circuit) -> dict:
    ops = circuit.count_ops()
    two_qubit = sum(1 for inst in circuit.data if inst.operation.num_qubits == 2)
    return {
        "depth": circuit.depth(),
        "two_qubit_gates": two_qubit,
        "two_qubit_depth": circuit.depth(lambda inst: inst.operation.num_qubits == 2),
        "ops": {k: int(v) for k, v in ops.items()},
    }


def build_pubs(problem: Problem, pass_manager, logger: logging.Logger):
    specs, pubs = [], []
    for layers in constants.QAOA_LAYERS:
        spec = load_pub_spec(problem, layers, logger)
        if spec is None:
            continue

        circuit, gammas, betas = build_qaoa_circuit(
            problem.basic_params, problem.z_terms, problem.zz_terms, layers,
            name=f"{problem.file_stem}_p{layers}",
        )
        circuit.metadata = {"file_stem": problem.file_stem, "layers": layers, "seeds": spec.seeds}

        isa_circuit = pass_manager.run(circuit) if pass_manager is not None else circuit
        values = bind_parameter_values(isa_circuit, gammas, betas, spec.optimized_params)

        spec.circuit_stats = _circuit_stats(isa_circuit)
        logger.info(f"\tp={layers}: {len(spec.seeds)} seeds | transpiled depth {spec.circuit_stats['depth']} | "
                    f"2q gates {spec.circuit_stats['two_qubit_gates']} | 2q depth {spec.circuit_stats['two_qubit_depth']}")

        specs.append(spec)
        pubs.append((isa_circuit, values))
    return specs, pubs


def submit_runs() -> str:
    logger = setup_logging(constants.LOGS_FOLDER, constants.LOGS_FILE)
    run_tag = constants.RUN_TAG or f"qaoa-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"

    energy_files = find_limit_energy_files(
        qubit_counts=constants.QUBIT_COUNTS_TO_ANALYSE,
        source_folder=constants.SOURCE_FOLDER,
        limit_files_per_qubit=constants.LIMIT_FILES_PER_QUBIT,
        start_at_file_idx=constants.START_AT_FILE_IDX)
    qubit_counts_with_files = [q for q, files in energy_files.items() if files]
    if not qubit_counts_with_files:
        logger.error(f"No energy files found in {constants.SOURCE_FOLDER} for {constants.QUBIT_COUNTS_TO_ANALYSE}")
        return run_tag

    local = is_local_backend_name(constants.IBM_BACKEND)
    service = None if local else get_service(constants.IBM_CHANNEL, constants.IBM_INSTANCE)
    handle = get_backend(constants.IBM_BACKEND, max(qubit_counts_with_files), logger, service)
    pass_manager = get_pass_manager(handle, constants.OPTIMIZATION_LEVEL)

    manifest = load_manifest(run_tag) or {
        "run_tag": run_tag,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "jobs": [],
    }
    manifest["settings"] = {
        "backend": handle.name,
        "shots": constants.SHOTS,
        "qaoa_layers": list(constants.QAOA_LAYERS),
        "seed_selection": constants.SEED_SELECTION,
        "optimization_level": constants.OPTIMIZATION_LEVEL,
        "execution_mode": constants.EXECUTION_MODE,
        "dynamical_decoupling": constants.DYNAMICAL_DECOUPLING,
        "twirling": constants.TWIRLING,
        "source_folder": constants.SOURCE_FOLDER,
        "params_folder": constants.PARAMS_FOLDER,
    }
    already_submitted = {job["file_stem"] for job in manifest["jobs"]}

    logger.info(f"Run tag: {run_tag} | backend: {handle.name} | shots per seed: {constants.SHOTS} | "
                f"layers: {constants.QAOA_LAYERS} | seeds: {constants.SEED_SELECTION}"
                f"{' | DRY RUN' if constants.DRY_RUN else ''}")

    analysis_order = sorted(qubit_counts_with_files, reverse=constants.HIGH_TO_LOW_QUBIT_ORDER)

    with execution_context(handle, constants.EXECUTION_MODE) as mode:
        for qubit_count in analysis_order:
            for energy_file in energy_files[qubit_count]:
                if energy_file.stem in already_submitted:
                    logger.info(f"{energy_file.stem} already in run {run_tag} - skipping")
                    continue

                logger.info(f"Preparing {energy_file.name} ({qubit_count} qubits)")
                problem = load_problem(energy_file.as_posix(), constants.TARGET_EPSILON, logger)
                specs, pubs = build_pubs(problem, pass_manager, logger)
                if not pubs:
                    logger.warning(f"No saved weights found for {energy_file.stem} - nothing to submit")
                    continue
                if constants.DRY_RUN:
                    continue

                tags = _job_tags(run_tag, problem, specs)
                sampler = make_sampler(handle, mode, constants.SHOTS, tags,
                                       constants.DYNAMICAL_DECOUPLING, constants.TWIRLING)
                start = time.perf_counter()
                job = sampler.run(pubs, shots=constants.SHOTS)

                job_entry = {
                    "job_id": job.job_id(),
                    "backend": handle.name,
                    "local": handle.is_local,
                    "energy_file": problem.file_path,
                    "file_stem": problem.file_stem,
                    "num_qubits": problem.basic_params.num_qubits,
                    "shots": constants.SHOTS,
                    "tags": tags,
                    "submitted": datetime.datetime.now().isoformat(timespec="seconds"),
                    "status": "SUBMITTED",
                    "pubs": [_pub_entry(s) for s in specs],
                }

                if handle.is_local:
                    save_job_shots(job.result(), job_entry, run_tag, logger)
                    job_entry["status"] = "RETRIEVED"
                    logger.info(f"Local run for {problem.file_stem} finished in {time.perf_counter() - start:.2f}s")
                else:
                    logger.info(f"Submitted job {job_entry['job_id']} for {problem.file_stem} to {handle.name}")

                manifest["jobs"].append(job_entry)
                save_manifest(manifest)  # Save after every job so job ids are never lost

    if not constants.DRY_RUN:
        logger.info(f"Manifest written to {manifest_path(run_tag)}")
        if handle.is_local:
            logger.info(f"Validate the shots with: python qaoa/main.py validate --run-tag {run_tag}")
        else:
            logger.info(f"Retrieve the shots later with: python qaoa/main.py retrieve --run-tag {run_tag}")
    return run_tag


# ----------------------------------------------------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------------------------------------------------

def _pub_inputs(job) -> list:
    inputs = job.inputs
    return list(inputs.get("pubs", [])) if isinstance(inputs, dict) else []


def _job_entry_from_ibm(job, logger: logging.Logger) -> dict | None:
    """Rebuilds a manifest entry purely from what IBM stores with the job (tags + circuit metadata + parameters)."""
    tags = {t.split(":", 1)[0]: t.split(":", 1)[1] for t in (job.tags or []) if ":" in t}
    if "file" not in tags or "qubits" not in tags:
        logger.warning(f"Job {job.job_id()} has no file/qubits tags - skipping")
        return None

    file_stem, num_qubits = tags["file"], int(tags["qubits"])
    energy_file = pathlib.Path(constants.SOURCE_FOLDER) / str(num_qubits) / f"{file_stem}.json"

    pubs = []
    for pub in _pub_inputs(job):
        circuit = pub.circuit if hasattr(pub, "circuit") else pub[0]
        values = pub.parameter_values.as_array() if hasattr(pub, "parameter_values") else np.asarray(pub[1])
        meta = circuit.metadata or {}
        layers = int(meta["layers"])
        seeds = list(meta.get("seeds", range(values.shape[0])))

        # Rebuild (S, 2, layers) weights from the bound values (ordered like circuit.parameters)
        weights = np.zeros((values.shape[0], 2, layers))
        for col, p in enumerate(circuit.parameters):
            row = 0 if p.vector.name == "gamma" else 1
            weights[:, row, p.index] = values[:, col]

        sim = None
        params_file = params_path(file_stem, layers)
        if params_file.exists():
            with np.load(params_file, allow_pickle=False) as data:
                if "target_probs" in data.files and data["target_probs"].shape[0] > max(seeds):
                    sim = data["target_probs"][seeds].tolist()

        pubs.append({"layers": layers, "seeds": seeds, "params_file": params_file.as_posix(),
                     "optimized_params": weights.tolist(), "simulated_target_probs": sim, "circuit_stats": {}})

    if not pubs:
        logger.warning(f"Could not read the inputs of job {job.job_id()} - skipping")
        return None

    return {
        "job_id": job.job_id(),
        "backend": job.backend().name,
        "local": False,
        "energy_file": energy_file.as_posix(),
        "file_stem": file_stem,
        "num_qubits": num_qubits,
        "shots": None,  # Filled in from the result
        "tags": list(job.tags or []),
        "submitted": str(job.creation_date) if getattr(job, "creation_date", None) else None,
        "status": "SUBMITTED",
        "pubs": pubs,
    }


def retrieve_runs(run_tag: str, from_ibm: bool = False, force: bool = False) -> dict:
    """
    Fetches finished IBM jobs for ``run_tag`` and saves their results.
    from_ibm=True ignores the local manifest and finds the jobs on IBM Quantum Platform through their tag.
    """
    logger = setup_logging(constants.LOGS_FOLDER, constants.LOGS_FILE)
    service = get_service(constants.IBM_CHANNEL, constants.IBM_INSTANCE)

    manifest = None if from_ibm else load_manifest(run_tag)
    if manifest is None:
        logger.info(f"Looking up jobs tagged '{run_tag}' on IBM Quantum Platform")
        jobs = service.jobs(job_tags=[run_tag], limit=None)
        existing = load_manifest(run_tag) or {"run_tag": run_tag, "jobs": []}
        known = {j["job_id"]: j for j in existing["jobs"]}
        entries = []
        for job in jobs:
            entry = known.get(job.job_id()) or _job_entry_from_ibm(job, logger)
            if entry is not None:
                entries.append(entry)
        manifest = {**existing, "jobs": entries}
        logger.info(f"Found {len(entries)} jobs for run {run_tag}")

    summary = {}
    for entry in manifest["jobs"]:
        if entry.get("local"):
            continue
        if entry["status"] == "RETRIEVED" and not force:
            summary[entry["job_id"]] = "RETRIEVED"
            continue

        job = service.job(entry["job_id"])
        status = str(job.status())
        if status not in ("DONE",) and not constants.WAIT:
            logger.info(f"Job {entry['job_id']} ({entry['file_stem']}): {status}")
            entry["status"] = status
            summary[entry["job_id"]] = status
            continue

        if status in ("ERROR", "CANCELLED"):
            logger.error(f"Job {entry['job_id']} ({entry['file_stem']}) ended with {status}: {job.error_message()}")
            entry["status"] = status
            summary[entry["job_id"]] = status
            continue

        logger.info(f"Fetching results of job {entry['job_id']} ({entry['file_stem']})")
        result = job.result()  # Blocks until done when --wait is given

        if entry.get("shots") is None:
            entry["shots"] = int(getattr(result[0].data, "meas").num_shots)

        save_job_shots(result, entry, run_tag, logger)
        entry["status"] = "RETRIEVED"
        entry["retrieved"] = datetime.datetime.now().isoformat(timespec="seconds")
        summary[entry["job_id"]] = "RETRIEVED"
        save_manifest(manifest)

    save_manifest(manifest)
    done = sum(1 for s in summary.values() if s == "RETRIEVED")
    logger.info(f"{done}/{len(summary)} jobs of run {run_tag} retrieved. Shots in {constants.OUTPUTS_FOLDER}")
    if done:
        logger.info(f"Validate them locally with: python qaoa/main.py validate --run-tag {run_tag}")
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# Local validation of the saved shots
# ----------------------------------------------------------------------------------------------------------------------

def find_energy_file(shot_data: dict) -> str:
    """The energy file stored with the shots, or the same file name in SOURCE_FOLDER (e.g. on another machine)."""
    stored_path = pathlib.Path(shot_data["energy_file"])
    if stored_path.exists():
        return stored_path.as_posix()

    fallback = pathlib.Path(constants.SOURCE_FOLDER) / str(shot_data["num_qubits"]) / f"{shot_data['file_stem']}.json"
    if fallback.exists():
        return fallback.as_posix()

    raise FileNotFoundError(f"Energy file for {shot_data['file_stem']} not found at {stored_path} or {fallback} "
                            f"(use --source-folder)")


def load_shot_files(run_tag: str | None) -> list[dict]:
    shot_files = pathlib.Path(constants.OUTPUTS_FOLDER).glob("*_layers_shots.npz")

    all_shot_data = []
    for shot_file in shot_files:
        shot_data = load_npz(shot_file)
        if run_tag is None or shot_data["run_tag"] == run_tag:
            all_shot_data.append(shot_data)

    all_shot_data.sort(key=lambda data: (data["num_qubits"], data["file_stem"], data["layers"]))
    return all_shot_data


def format_mean(values: list[float], digits: int) -> str:
    """Mean of the values that are not NaN, or "n/a" if there are none (e.g. nothing simulated, no valid shots)."""
    known_values = [value for value in values if not np.isnan(value)]
    if not known_values:
        return "n/a"
    return f"{np.mean(known_values):.{digits}f}"


def log_validation(summaries: list, logger: logging.Logger) -> None:
    first = summaries[0]
    survived = sum(1 for s in summaries if s.verdict == VERDICT_SURVIVED)
    worst = min(summaries, key=lambda s: s.worst_residue_valid_fraction)

    logger.info(f"\t{first.file_stem} p={first.layers}: one-hot pre-check: "
                f"{format_mean([s.valid_fraction for s in summaries], 3)} of shots valid "
                f"(worst residue {worst.worst_residue}: {worst.worst_residue_valid_fraction:.3f})")
    logger.info(f"\t\tP_success from valid shots {format_mean([s.p_success_valid_shots for s in summaries], 4)} | "
                f"expected {format_mean([s.p_success_expected for s in summaries], 4)} | "
                f"random guess {first.p_success_random_guess:.4f}")
    logger.info(f"\t\tTVD to expected {format_mean([s.tvd_to_expected for s in summaries], 3)} | "
                f"TVD to uniform {format_mean([s.tvd_to_uniform for s in summaries], 3)} | "
                f"signal survived in {survived}/{len(summaries)} seeds")


def validate_results(run_tag: str | None = None) -> list:
    """
    Validates every shots file in OUTPUTS_FOLDER (only those of `run_tag` if given). Runs fully locally.
    Writes one validation NPZ per file and depth, plus a summary CSV with one row per seed.
    """
    logger = setup_logging(constants.LOGS_FOLDER, constants.LOGS_FILE)
    all_shot_data = load_shot_files(run_tag)
    if not all_shot_data:
        logger.error(f"No shots files found in {constants.OUTPUTS_FOLDER}" + (f" for run {run_tag}" if run_tag else ""))
        return []

    problems = {}  # Each energy file is loaded once, not once per depth
    all_summaries = []

    for shot_data in all_shot_data:
        energy_file = find_energy_file(shot_data)
        if energy_file not in problems:
            problems[energy_file] = load_problem(energy_file, constants.TARGET_EPSILON, logger)
        problem = problems[energy_file]

        simulate_expected = problem.basic_params.num_qubits <= constants.IDEAL_MAX_QUBITS
        summaries, arrays = validate_shots(shot_data, problem, simulate_expected)

        save_validation(validation_path(constants.OUTPUTS_FOLDER, problem.file_stem, shot_data["layers"]), arrays)
        log_validation(summaries, logger)
        all_summaries.extend(summaries)

    summary_name = f"validation_summary_{run_tag}.csv" if run_tag else "validation_summary.csv"
    summary_path = pathlib.Path(constants.OUTPUTS_FOLDER) / summary_name
    write_summary_csv(summary_path, all_summaries)

    survived = sum(1 for s in all_summaries if s.verdict == VERDICT_SURVIVED)
    logger.info(f"Validated {len(all_shot_data)} shots files: signal survived in {survived}/{len(all_summaries)} "
                f"seeds. Summary written to {summary_path}")
    return all_summaries
