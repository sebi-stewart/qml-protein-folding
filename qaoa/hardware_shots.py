"""
Save and load the raw shots measured on IBM hardware (or on a local test backend).

Nothing is analysed here: every measured bitstring is stored exactly as it came back, so that all
validation (one-hot pre-check, probability back-calculation, comparison with the ideal result) can be
done locally and repeated at any time with `qaoa/main.py validate`.

One NPZ file per energy file and QAOA depth:
    {outputs}/{file_stem}_{layers}_layers_shots.npz

Bitstrings are stored as integers with wire 0 as the most significant bit, which is the same convention as
PennyLane's qml.probs index and the target_indices of qaoa.scoring. format(value, f"0{num_qubits}b") turns
one back into a bitstring.

Contents (S = number of seeds, N = shots per seed):
    shots                    (S, N)          every measured bitstring, in measurement order
    seeds                    (S,)            rows of the original optimized_params that were run
    optimized_params         (S, 2, layers)  the weights that were run
    simulated_target_probs   (S, K)          target probabilities from the training run ((0, 0) if unknown)
    num_qubits, layers       ()
    file_stem, energy_file, job_id, backend, run_tag   () strings
"""

import pathlib

import numpy as np

from qaoa.hardware_circuits import MEASUREMENT_REGISTER


def shots_path(outputs_folder: str, file_stem: str, layers: int) -> pathlib.Path:
    return pathlib.Path(outputs_folder) / f"{file_stem}_{layers}_layers_shots.npz"


def shots_per_parameter_set(pub_result) -> np.ndarray:
    """
    Returns every measured bitstring of a Sampler pub result as integers, shape (seeds, shots).
    Each row belongs to one bound parameter set (one seed).
    """
    bit_array = getattr(pub_result.data, MEASUREMENT_REGISTER)

    if bit_array.ndim == 0:
        per_seed_bits = [bit_array]
    else:
        per_seed_bits = [bit_array[i] for i in range(bit_array.shape[0])]

    rows = []
    for seed_bits in per_seed_bits:
        rows.append([int(bitstring, 2) for bitstring in seed_bits.get_bitstrings()])
    return np.array(rows, dtype=np.int64)


def save_shots(path: pathlib.Path, shots: np.ndarray, seeds, optimized_params, simulated_target_probs,
               num_qubits: int, layers: int, file_stem: str, energy_file: str,
               job_id: str, backend: str, run_tag: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if simulated_target_probs is None:
        simulated_target_probs = np.zeros((0, 0))

    np.savez(
        path,
        allow_pickle=False,
        shots=np.asarray(shots, dtype=np.int64),
        seeds=np.asarray(seeds, dtype=np.int64),
        optimized_params=np.asarray(optimized_params, dtype=np.float64),
        simulated_target_probs=np.asarray(simulated_target_probs, dtype=np.float64),
        num_qubits=np.int64(num_qubits),
        layers=np.int64(layers),
        file_stem=np.str_(file_stem),
        energy_file=np.str_(energy_file),
        job_id=np.str_(job_id),
        backend=np.str_(backend),
        run_tag=np.str_(run_tag),
    )


def load_npz(path) -> dict:
    """Loads an NPZ file into a plain dict; single values (strings, numbers) are unwrapped."""
    with np.load(path, allow_pickle=False) as data:
        contents = {key: data[key] for key in data.files}

    for key, value in contents.items():
        if value.ndim == 0:
            contents[key] = value.item()
    return contents
