"""
Turn sampler shot counts into bitstring probabilities and save / load them.

For every (energy file, QAOA depth) one NPZ file is written:
    {outputs}/{file_stem}_{layers}_layers_ibm.npz

The full distribution is stored sparsely (only bitstrings that were actually measured), since a dense
2^N vector per seed is far too large at 18-22 qubits. Bitstrings are stored as integers using the same
convention as PennyLane's qml.probs / qaoa.scoring target_indices (wire 0 = most significant bit).

NPZ contents (S = number of seeds run, K = number of target conformations):
    seeds                       (S,)   seed indices (rows of the original optimized_params)
    optimized_params            (S, 2, layers) weights that were run
    shots                       ()     shots per seed
    num_qubits                  ()
    seed_ptr                    (S+1,) CSR pointer: seed s owns entries seed_ptr[s]:seed_ptr[s+1] of the arrays below
    bitstring_indices           (M,)   measured bitstrings (integers)
    counts                      (M,)   how often each bitstring was measured
    probabilities               (M,)   counts / shots
    feasible                    (M,)   whether the bitstring is a valid one-hot conformation
    target_indices              (K,)   low-energy target bitstrings (as in the simulator runs)
    target_probs                (S, K) measured probability of every target bitstring
    p_success                   (S,)   sum of target_probs
    feasible_fraction           (S,)   fraction of shots that were valid one-hot conformations
    postselected_target_probs   (S, K) target_probs after discarding infeasible shots
    postselected_p_success      (S,)
    simulated_target_probs      (S, K) ideal target_probs from the training run (if available, else NaN)
    job_id, backend, run_tag    ()     strings
"""

import pathlib

import numpy as np

from qaoa.hardware_circuits import MEASUREMENT_REGISTER
from qaoa.objects import BasicParams


def result_path(outputs_folder: str, file_stem: str, layers: int) -> pathlib.Path:
    return pathlib.Path(outputs_folder) / f"{file_stem}_{layers}_layers_ibm.npz"


def counts_per_parameter_set(pub_result) -> list[dict[int, int]]:
    """Extracts integer-keyed counts for every bound parameter set (seed) of a SamplerV2 pub result."""
    bit_array = getattr(pub_result.data, MEASUREMENT_REGISTER)
    if bit_array.ndim == 0:
        return [bit_array.get_int_counts()]
    return [bit_array[i].get_int_counts() for i in range(bit_array.shape[0])]


def one_hot_feasibility(indices: np.ndarray, basic_params: BasicParams) -> np.ndarray:
    """True where the bitstring has exactly one active rotamer in every residue bundle."""
    n = basic_params.num_qubits
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return np.zeros(0, dtype=bool)

    shifts = (n - 1 - np.arange(n)).astype(np.int64)
    bits = (indices[:, None] >> shifts[None, :]) & 1  # (M, n), column w = wire w

    feasible = np.ones(indices.shape[0], dtype=bool)
    for seq in basic_params.seq_positions:
        start = basic_params.wire_offsets[seq]
        k = basic_params.rotamer_counts[seq]
        feasible &= bits[:, start:start + k].sum(axis=1) == 1
    return feasible


def build_result_arrays(counts_list: list[dict[int, int]], shots: int, target_indices: np.ndarray,
                        basic_params: BasicParams) -> dict[str, np.ndarray]:
    target_indices = np.asarray(target_indices, dtype=np.int64)
    num_seeds = len(counts_list)

    seed_ptr = [0]
    all_indices, all_counts = [], []
    target_counts = np.zeros((num_seeds, len(target_indices)), dtype=np.int64)

    for s, counts in enumerate(counts_list):
        idx = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
        cnt = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
        order = np.argsort(idx)
        idx, cnt = idx[order], cnt[order]

        all_indices.append(idx)
        all_counts.append(cnt)
        seed_ptr.append(seed_ptr[-1] + len(idx))
        target_counts[s] = [counts.get(int(t), 0) for t in target_indices]

    bitstring_indices = np.concatenate(all_indices) if all_indices else np.zeros(0, dtype=np.int64)
    counts_arr = np.concatenate(all_counts) if all_counts else np.zeros(0, dtype=np.int64)
    seed_ptr = np.asarray(seed_ptr, dtype=np.int64)
    feasible = one_hot_feasibility(bitstring_indices, basic_params)

    total_shots = np.array([counts_arr[seed_ptr[s]:seed_ptr[s + 1]].sum() for s in range(num_seeds)], dtype=np.int64)
    total_shots = np.where(total_shots > 0, total_shots, shots)
    feasible_shots = np.array(
        [counts_arr[seed_ptr[s]:seed_ptr[s + 1]][feasible[seed_ptr[s]:seed_ptr[s + 1]]].sum() for s in range(num_seeds)],
        dtype=np.int64,
    )

    target_probs = target_counts / total_shots[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        postselected = np.where(feasible_shots[:, None] > 0, target_counts / feasible_shots[:, None], 0.0)

    return dict(
        shots=np.int64(shots),
        num_qubits=np.int64(basic_params.num_qubits),
        seed_ptr=seed_ptr,
        bitstring_indices=bitstring_indices,
        counts=counts_arr,
        probabilities=counts_arr / np.repeat(total_shots, np.diff(seed_ptr)),
        feasible=feasible,
        target_indices=target_indices,
        target_probs=target_probs,
        p_success=target_probs.sum(axis=1),
        feasible_fraction=feasible_shots / total_shots,
        postselected_target_probs=postselected,
        postselected_p_success=postselected.sum(axis=1),
    )


def save_hardware_result(path: pathlib.Path, arrays: dict, seeds, optimized_params, simulated_target_probs,
                         job_id: str, backend: str, run_tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seeds = np.asarray(seeds, dtype=np.int64)
    num_targets = len(arrays["target_indices"])
    if simulated_target_probs is None or np.shape(simulated_target_probs) != (len(seeds), num_targets):
        simulated_target_probs = np.full((len(seeds), num_targets), np.nan)

    np.savez(
        path,
        allow_pickle=False,
        seeds=seeds,
        optimized_params=np.asarray(optimized_params, dtype=np.float64),
        simulated_target_probs=np.asarray(simulated_target_probs, dtype=np.float64),
        job_id=np.str_(job_id),
        backend=np.str_(backend),
        run_tag=np.str_(run_tag),
        **arrays,
    )


def load_hardware_result(path) -> dict:
    """Loads a result NPZ into a plain dict (strings and scalars unwrapped)."""
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    for k, v in out.items():
        if isinstance(v, np.ndarray) and v.ndim == 0:
            out[k] = v.item()
    return out


def bitstring_probabilities(result: dict, seed_position: int | None = None, feasible_only: bool = False,
                            as_strings: bool = True) -> dict:
    """
    Returns {bitstring: probability} for one seed (seed_position = row in result["seeds"]), or the
    distribution pooled over all seeds when seed_position is None.
    feasible_only=True renormalises over valid one-hot conformations only (post-selection).
    """
    ptr = result["seed_ptr"]
    if seed_position is None:
        sl = slice(0, ptr[-1])
    else:
        sl = slice(ptr[seed_position], ptr[seed_position + 1])

    idx = result["bitstring_indices"][sl]
    cnt = result["counts"][sl].astype(np.float64)
    if feasible_only:
        mask = result["feasible"][sl]
        idx, cnt = idx[mask], cnt[mask]

    if seed_position is None:  # pool identical bitstrings across seeds
        idx, inverse = np.unique(idx, return_inverse=True)
        cnt = np.bincount(inverse, weights=cnt, minlength=len(idx))

    total = cnt.sum()
    probs = cnt / total if total > 0 else cnt
    n = int(result["num_qubits"])
    if as_strings:
        return {format(int(i), f"0{n}b"): float(p) for i, p in zip(idx, probs)}
    return {int(i): float(p) for i, p in zip(idx, probs)}
