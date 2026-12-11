"""
Everything about one energy-mapping file that the hardware run and the local validation both need:
the qubit layout of the residues, the Ising terms of the cost Hamiltonian, the low-energy target
bitstrings and the list of all valid (one-hot) conformations.
"""

import logging
import pathlib
from dataclasses import dataclass

import numpy as np

from qaoa.hamiltonians import compute_ising_terms
from qaoa.objects import BasicParams, init_basic_params
from qaoa.scoring import extract_lowest_energy_bitstrings, get_valid_bitstrings_matrix
from utils.loading_energy_mappings import load_energy_mappings


@dataclass
class Problem:
    file_path: str
    file_stem: str
    basic_params: BasicParams
    z_terms: dict
    zz_terms: dict
    target_indices: np.ndarray  # Low-energy bitstrings (as integers) within the epsilon window
    valid_indices: np.ndarray  # Every valid one-hot conformation (as integers)


def load_problem(file_path: str, target_epsilon: float, logger: logging.Logger) -> Problem:
    one_body, two_body = load_energy_mappings(file_path)
    basic_params = init_basic_params(one_body)

    _, z_terms, zz_terms, num_qubits = compute_ising_terms(one_body, two_body)
    logger.info(f"Reduced Hamiltonian built: {num_qubits} Qubits, {len(z_terms)} Z and {len(zz_terms)} ZZ terms.")

    target_indices, _ = extract_lowest_energy_bitstrings(one_body, two_body, logger, target_epsilon, basic_params)
    _, valid_indices = get_valid_bitstrings_matrix(basic_params, logger)

    return Problem(
        file_path=str(file_path),
        file_stem=pathlib.Path(file_path).stem,
        basic_params=basic_params,
        z_terms=z_terms,
        zz_terms=zz_terms,
        target_indices=np.asarray(target_indices, dtype=np.int64),
        valid_indices=np.asarray(valid_indices, dtype=np.int64),
    )
