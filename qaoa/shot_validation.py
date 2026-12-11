"""
Local validation of hardware shots: did noise destroy the QAOA result?

Step 1 - one-hot pre-check
    Every residue is encoded by a bundle of qubits (one per rotamer) and exactly one of them must be 1.
    Each shot is checked residue by residue. A shot that breaks this rule for any residue is not a real
    conformation (noise flipped at least one qubit) and is discarded. For every residue we also record how
    often it had no rotamer selected (all 0s) or several rotamers selected (two or more 1s).

Step 2 - back-calculation of probabilities
    The valid shots are counted per bitstring: probability = count / number of valid shots.

Step 3 - comparison with what we should see
    expected:   the noise-free distribution of the same circuit and weights, simulated locally
                (only up to `ideal_max_qubits` qubits, because the simulation grows as 2^N)
    pure noise: the uniform distribution over all valid conformations, which is what is left after the
                pre-check once noise has completely scrambled the state
    The total variation distance (TVD: 0 = identical, 1 = no overlap) of the measured distribution to both
    is computed. If the measured distribution is not closer to the expected one than to uniform, the signal
    is destroyed. Without a local simulation the same test is done on the target success probability:
    measured vs the training run's value, and vs random guessing (targets / valid conformations).

Outputs:
    {outputs}/{file_stem}_{layers}_layers_validation.npz  per-seed details (S = seeds, R = residues, K = targets)
        residue_ids (R,), residue_valid / residue_no_rotamer / residue_multiple_rotamers (S, R), valid_fraction (S,)
        seed_ptr (S+1,): seed s owns entries seed_ptr[s]:seed_ptr[s+1] of
            bitstrings, counts, probabilities (back-calculated), expected_probabilities (noise-free)
        target_indices (K,), target_probs (S, K) back-calculated, expected_target_probs (S, K)
    {outputs}/validation_summary[_{run_tag}].csv  one row per file, depth and seed (see SeedSummary)
"""

import csv
import pathlib
from dataclasses import asdict, dataclass, fields

import numpy as np
from qiskit.quantum_info import Statevector

from qaoa.hardware_circuits import bind_parameter_values, build_qaoa_circuit
from qaoa.objects import BasicParams
from qaoa.problem import Problem

VERDICT_SURVIVED = "signal survived"
VERDICT_DESTROYED = "signal destroyed"
VERDICT_NO_VALID_SHOTS = "no valid shots"
VERDICT_UNKNOWN = "no reference available"


# ----------------------------------------------------------------------------------------------------------------------
# Step 1: one-hot pre-check
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class OneHotCheck:
    valid_shots: np.ndarray  # (N,) True where every residue has exactly one rotamer selected
    residue_valid: np.ndarray  # (R,) fraction of shots in which the residue has exactly one rotamer
    residue_no_rotamer: np.ndarray  # (R,) fraction of shots in which the residue has no rotamer
    residue_multiple_rotamers: np.ndarray  # (R,) fraction of shots in which the residue has two or more


def shots_to_bits(shots: np.ndarray, num_qubits: int) -> np.ndarray:
    """Turns (N,) integer bitstrings into an (N, num_qubits) array of 0/1 values; column w is wire w."""
    shifts = np.arange(num_qubits - 1, -1, -1)  # wire 0 is the most significant bit
    return (shots[:, np.newaxis] >> shifts) & 1


def one_hot_precheck(shots: np.ndarray, basic_params: BasicParams) -> OneHotCheck:
    bits = shots_to_bits(shots, basic_params.num_qubits)
    valid_shots = np.ones(len(shots), dtype=bool)

    residue_valid = []
    residue_no_rotamer = []
    residue_multiple_rotamers = []

    for seq in basic_params.seq_positions:
        first_wire = basic_params.wire_offsets[seq]
        num_rotamers = basic_params.rotamer_counts[seq]
        rotamers_selected = bits[:, first_wire:first_wire + num_rotamers].sum(axis=1)

        residue_is_valid = rotamers_selected == 1
        valid_shots &= residue_is_valid

        residue_valid.append(np.mean(residue_is_valid))
        residue_no_rotamer.append(np.mean(rotamers_selected == 0))
        residue_multiple_rotamers.append(np.mean(rotamers_selected > 1))

    return OneHotCheck(
        valid_shots=valid_shots,
        residue_valid=np.array(residue_valid),
        residue_no_rotamer=np.array(residue_no_rotamer),
        residue_multiple_rotamers=np.array(residue_multiple_rotamers),
    )


# ----------------------------------------------------------------------------------------------------------------------
# Step 2: back-calculation
# ----------------------------------------------------------------------------------------------------------------------

def back_calculate_probabilities(valid_shots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts every distinct valid bitstring. Returns (bitstrings, counts, probabilities), sorted by bitstring."""
    bitstrings, counts = np.unique(valid_shots, return_counts=True)
    if len(valid_shots) == 0:
        probabilities = np.zeros(0)
    else:
        probabilities = counts / len(valid_shots)
    return bitstrings, counts, probabilities


def conformation_positions(valid_indices: np.ndarray) -> dict[int, int]:
    """Lookup from a valid conformation (integer bitstring) to its position in valid_indices."""
    positions = {}
    for position, index in enumerate(valid_indices):
        positions[int(index)] = position
    return positions


def distribution_over_conformations(bitstrings: np.ndarray, probabilities: np.ndarray,
                                    positions: dict[int, int]) -> np.ndarray:
    """Places measured probabilities into a vector with one entry per valid conformation."""
    distribution = np.zeros(len(positions))
    for bitstring, probability in zip(bitstrings, probabilities):
        distribution[positions[int(bitstring)]] = probability
    return distribution


# ----------------------------------------------------------------------------------------------------------------------
# Step 3: comparison with what we should see
# ----------------------------------------------------------------------------------------------------------------------

def expected_probabilities(problem: Problem, layers: int, weights: np.ndarray) -> np.ndarray:
    """
    Noise-free probability of every valid conformation, per seed: shape (seeds, len(problem.valid_indices)).
    `weights` has the saved optimized_params layout (seeds, 2, layers).
    """
    circuit, gammas, betas = build_qaoa_circuit(problem.basic_params, problem.z_terms, problem.zz_terms,
                                                layers, measure=False)
    values = bind_parameter_values(circuit, gammas, betas, weights)

    rows = []
    for seed_values in values:
        bound_circuit = circuit.assign_parameters(dict(zip(circuit.parameters, seed_values)))
        # Qiskit treats qubit 0 as the least significant bit; reversing gives wire 0 = most significant bit
        all_probabilities = Statevector(bound_circuit.reverse_bits()).probabilities()
        rows.append(all_probabilities[problem.valid_indices])
    return np.array(rows)


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(p - q)))


def decide_verdict(valid_shots: int, tvd_to_expected: float, tvd_to_uniform: float,
                   p_success_valid: float, p_success_expected: float, p_success_random: float) -> str:
    if valid_shots == 0:
        return VERDICT_NO_VALID_SHOTS

    if not np.isnan(tvd_to_expected):
        survived = tvd_to_expected < tvd_to_uniform
    elif not np.isnan(p_success_expected):
        survived = abs(p_success_valid - p_success_expected) < abs(p_success_valid - p_success_random)
    else:
        return VERDICT_UNKNOWN

    return VERDICT_SURVIVED if survived else VERDICT_DESTROYED


# ----------------------------------------------------------------------------------------------------------------------
# Putting it together for one shots file (one energy file at one QAOA depth)
# ----------------------------------------------------------------------------------------------------------------------

@dataclass
class SeedSummary:
    """One row of the validation summary table."""
    file_stem: str
    num_qubits: int
    layers: int
    seed: int
    shots: int
    valid_shots: int
    valid_fraction: float
    worst_residue: int
    worst_residue_valid_fraction: float
    p_success_all_shots: float  # target hits / all shots
    p_success_valid_shots: float  # target hits / valid shots (back-calculated)
    p_success_expected: float  # noise-free value (local simulation, else training run), NaN if unknown
    p_success_random_guess: float  # targets / valid conformations
    tvd_to_expected: float  # NaN without local simulation
    tvd_to_uniform: float
    tvd_expected_to_uniform: float  # How different the ideal result is from noise in the first place
    verdict: str


@dataclass
class SeedDetail:
    """Per-seed arrays that are saved to the validation NPZ."""
    check: OneHotCheck
    bitstrings: np.ndarray  # Distinct valid bitstrings that were measured
    counts: np.ndarray
    probabilities: np.ndarray  # Back-calculated: counts / valid shots
    expected_probabilities: np.ndarray  # Noise-free probability of the same bitstrings (NaN if not simulated)
    target_probs: np.ndarray  # Back-calculated probability of every target bitstring


def validate_seed(shots: np.ndarray, seed: int, layers: int, problem: Problem, positions: dict[int, int],
                  expected: np.ndarray | None, expected_target_probs: np.ndarray) -> tuple[SeedSummary, SeedDetail]:
    """
    Runs the three validation steps for the shots of one seed.
    expected: noise-free probability of every valid conformation for this seed, or None if not simulated.
    """
    num_conformations = len(positions)
    target_indices = problem.target_indices

    # Step 1: one-hot pre-check - only shots that are valid for every residue are kept
    check = one_hot_precheck(shots, problem.basic_params)
    valid_shots = shots[check.valid_shots]
    has_valid_shots = len(valid_shots) > 0

    # Step 2: back-calculate the probabilities from the valid shots
    bitstrings, counts, probabilities = back_calculate_probabilities(valid_shots)
    target_probs = np.zeros(len(target_indices))
    if has_valid_shots:
        for i, target in enumerate(target_indices):
            target_probs[i] = np.sum(valid_shots == target) / len(valid_shots)

    # Step 3: compare with the expected (noise-free) and the uniform (pure noise) distribution
    measured = distribution_over_conformations(bitstrings, probabilities, positions)
    uniform = np.full(num_conformations, 1.0 / num_conformations)

    tvd_to_uniform = total_variation_distance(measured, uniform) if has_valid_shots else np.nan
    if expected is None:
        tvd_to_expected = np.nan
        tvd_expected_to_uniform = np.nan
        expected_probabilities = np.full(len(bitstrings), np.nan)
    else:
        tvd_to_expected = total_variation_distance(measured, expected) if has_valid_shots else np.nan
        tvd_expected_to_uniform = total_variation_distance(expected, uniform)
        expected_probabilities = np.array([expected[positions[int(b)]] for b in bitstrings])

    p_success_valid = float(np.sum(target_probs)) if has_valid_shots else np.nan
    p_success_expected = float(np.sum(expected_target_probs))
    p_success_random = len(target_indices) / num_conformations
    target_hits_all_shots = np.sum(np.isin(valid_shots, target_indices))
    worst = int(np.argmin(check.residue_valid))

    summary = SeedSummary(
        file_stem=problem.file_stem,
        num_qubits=problem.basic_params.num_qubits,
        layers=layers,
        seed=int(seed),
        shots=len(shots),
        valid_shots=len(valid_shots),
        valid_fraction=len(valid_shots) / len(shots),
        worst_residue=int(problem.basic_params.seq_positions[worst]),
        worst_residue_valid_fraction=float(check.residue_valid[worst]),
        p_success_all_shots=float(target_hits_all_shots / len(shots)),
        p_success_valid_shots=p_success_valid,
        p_success_expected=p_success_expected,
        p_success_random_guess=p_success_random,
        tvd_to_expected=tvd_to_expected,
        tvd_to_uniform=tvd_to_uniform,
        tvd_expected_to_uniform=tvd_expected_to_uniform,
        verdict=decide_verdict(len(valid_shots), tvd_to_expected, tvd_to_uniform,
                               p_success_valid, p_success_expected, p_success_random),
    )
    detail = SeedDetail(check, bitstrings, counts, probabilities, expected_probabilities, target_probs)
    return summary, detail


def validate_shots(shot_data: dict, problem: Problem, simulate_expected: bool) -> tuple[list[SeedSummary], dict]:
    """
    Validates every seed of a shots file (see qaoa.hardware_shots).
    Returns the summary rows and the arrays to save with save_validation.
    """
    layers = int(shot_data["layers"])
    seeds = shot_data["seeds"]
    target_indices = problem.target_indices
    positions = conformation_positions(problem.valid_indices)

    if simulate_expected:
        expected = expected_probabilities(problem, layers, shot_data["optimized_params"])
        target_positions = [positions[int(target)] for target in target_indices]
        expected_target_probs = expected[:, target_positions]
    else:
        expected = None
        expected_target_probs = shot_data["simulated_target_probs"]  # From the training run
        if expected_target_probs.shape != (len(seeds), len(target_indices)):
            expected_target_probs = np.full((len(seeds), len(target_indices)), np.nan)

    summaries = []
    details = []
    for row, seed in enumerate(seeds):
        expected_for_seed = None if expected is None else expected[row]
        summary, detail = validate_seed(shot_data["shots"][row], seed, layers, problem, positions,
                                        expected_for_seed, expected_target_probs[row])
        summaries.append(summary)
        details.append(detail)

    seed_ptr = [0]
    for detail in details:
        seed_ptr.append(seed_ptr[-1] + len(detail.bitstrings))

    arrays = {
        "seeds": np.asarray(seeds, dtype=np.int64),
        "num_qubits": np.int64(problem.basic_params.num_qubits),
        "layers": np.int64(layers),
        "file_stem": np.str_(problem.file_stem),
        "residue_ids": np.asarray(problem.basic_params.seq_positions, dtype=np.int64),
        "residue_valid": np.array([d.check.residue_valid for d in details]),
        "residue_no_rotamer": np.array([d.check.residue_no_rotamer for d in details]),
        "residue_multiple_rotamers": np.array([d.check.residue_multiple_rotamers for d in details]),
        "valid_fraction": np.array([s.valid_fraction for s in summaries]),
        "seed_ptr": np.asarray(seed_ptr, dtype=np.int64),
        "bitstrings": np.concatenate([d.bitstrings for d in details]).astype(np.int64),
        "counts": np.concatenate([d.counts for d in details]).astype(np.int64),
        "probabilities": np.concatenate([d.probabilities for d in details]).astype(np.float64),
        "expected_probabilities": np.concatenate([d.expected_probabilities for d in details]).astype(np.float64),
        "target_indices": np.asarray(target_indices, dtype=np.int64),
        "target_probs": np.array([d.target_probs for d in details]),
        "expected_target_probs": np.asarray(expected_target_probs, dtype=np.float64),
    }
    return summaries, arrays


# ----------------------------------------------------------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------------------------------------------------------

def validation_path(outputs_folder: str, file_stem: str, layers: int) -> pathlib.Path:
    return pathlib.Path(outputs_folder) / f"{file_stem}_{layers}_layers_validation.npz"


def save_validation(path: pathlib.Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, allow_pickle=False, **arrays)


def write_summary_csv(path: pathlib.Path, summaries: list[SeedSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    column_names = [field.name for field in fields(SeedSummary)]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=column_names)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(asdict(summary))
