"""
Qiskit circuit construction for running pre-optimised QAOA circuits on IBM quantum hardware.

The circuits reproduce the PennyLane simulator circuits used during training exactly
(same initial state, cost layer and ring-XY mixer), but only use gates that can be
compiled for real hardware:

* Initial state: ``qml.StatePrep`` is replaced by a gate-based W-state preparation per
  rotamer bundle (X + controlled-RY + CNOT cascade). It prepares exactly the same real,
  uniform superposition over the one-hot states of each bundle.
* Cost layer:  exp(-i * gamma * H_ising) -> RZ(2*gamma*C_k) and RZZ(2*gamma*C_kl).
  The identity offset only contributes a global phase and is dropped.
* Mixer layer: ``qml.IsingXY(beta)`` == Qiskit ``XXPlusYYGate(-beta)`` on every ring edge.

Bit ordering: qubit ``w`` is measured into classical bit ``num_qubits - 1 - w``, so the
measured bitstring reads wire 0 first and the integer value of a bitstring is identical to
the PennyLane ``qml.probs`` index (and to the ``target_indices`` from qaoa.scoring).
"""

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import XXPlusYYGate

from qaoa.objects import BasicParams

MEASUREMENT_REGISTER = "meas"


def append_one_hot_superposition(circuit: QuantumCircuit, wires: list[int]) -> None:
    """
    Prepares (1/sqrt(k)) * sum_i |e_i> on ``wires`` (a W state), where |e_i> has only wire i set.
    This is the gate-based equivalent of the StatePrep vector used in qaoa.generators.

    Construction: start in |10...0>, then at step i move a fraction (k-1-i)/(k-i) of the
    amplitude from wire i to wire i+1 with a controlled-RY followed by a CNOT.
    """
    k = len(wires)
    if k == 0:
        return

    circuit.x(wires[0])
    for i in range(k - 1):
        # Keep amplitude sqrt(1/(k-i)) (relative) on wire i, move the rest to wire i+1
        theta = 2.0 * np.arccos(np.sqrt(1.0 / (k - i)))
        circuit.cry(theta, wires[i], wires[i + 1])
        circuit.cx(wires[i + 1], wires[i])


def append_initial_state(circuit: QuantumCircuit, basic_params: BasicParams) -> None:
    for seq in basic_params.seq_positions:
        base_wire = basic_params.wire_offsets[seq]
        k = basic_params.rotamer_counts[seq]
        append_one_hot_superposition(circuit, list(range(base_wire, base_wire + k)))


def append_cost_layer(circuit: QuantumCircuit, gamma, z_terms: dict, zz_terms: dict) -> None:
    for k, C_k in z_terms.items():
        circuit.rz(2.0 * C_k * gamma, k)
    for (k, l), C_kl in zz_terms.items():
        circuit.rzz(2.0 * C_kl * gamma, k, l)


def append_ring_xy_mixer_layer(circuit: QuantumCircuit, beta, basic_params: BasicParams) -> None:
    """Qiskit equivalent of qaoa.h_mixer.ring_xy_mixer_layer."""
    for seq in basic_params.seq_positions:
        base_wire = basic_params.wire_offsets[seq]
        num_rots = basic_params.rotamer_counts[seq]

        if num_rots == 1:
            continue
        if num_rots == 2:
            circuit.append(XXPlusYYGate(-beta), [base_wire, base_wire + 1])
            continue

        for i in range(num_rots):
            wire_a = base_wire + i
            wire_b = base_wire + ((i + 1) % num_rots)
            circuit.append(XXPlusYYGate(-beta), [wire_a, wire_b])


def build_qaoa_circuit(basic_params: BasicParams, z_terms: dict, zz_terms: dict, layers: int,
                       measure: bool = True, name: str | None = None):
    """
    Builds a parametrised QAOA circuit with ``layers`` layers.

    Returns:
        circuit: QuantumCircuit with free parameters gamma[0..layers-1] and beta[0..layers-1]
        gammas, betas: the ParameterVectors (needed to bind the saved weights)
    """
    num_qubits = basic_params.num_qubits
    gammas = ParameterVector("gamma", layers)
    betas = ParameterVector("beta", layers)

    qreg = QuantumRegister(num_qubits, "q")
    circuit = QuantumCircuit(qreg, name=name or f"qaoa_p{layers}")

    append_initial_state(circuit, basic_params)
    for layer in range(layers):
        append_cost_layer(circuit, gammas[layer], z_terms, zz_terms)
        append_ring_xy_mixer_layer(circuit, betas[layer], basic_params)

    if measure:
        creg = ClassicalRegister(num_qubits, MEASUREMENT_REGISTER)
        circuit.add_register(creg)
        circuit.barrier()
        for wire in range(num_qubits):
            # Wire 0 -> most significant (left-most) bit, matching PennyLane's index convention
            circuit.measure(qreg[wire], creg[num_qubits - 1 - wire])

    return circuit, gammas, betas


def bind_parameter_values(circuit: QuantumCircuit, gammas: ParameterVector, betas: ParameterVector,
                          params: np.ndarray) -> np.ndarray:
    """
    Converts saved QAOA weights of shape (num_seeds, 2, layers) - [:, 0] = gammas, [:, 1] = betas,
    exactly as stored in ``optimized_params`` - into a (num_seeds, num_circuit_parameters) array
    ordered like ``circuit.parameters`` (works for the transpiled ISA circuit too).
    """
    params = np.asarray(params, dtype=np.float64)
    if params.ndim == 2:
        params = params[np.newaxis]

    lookup = {}
    for layer, p in enumerate(gammas):
        lookup[p] = (0, layer)
    for layer, p in enumerate(betas):
        lookup[p] = (1, layer)

    columns = []
    for p in circuit.parameters:
        if p not in lookup:
            raise ValueError(f"Unexpected circuit parameter {p}")
        row, layer = lookup[p]
        columns.append(params[:, row, layer])

    return np.stack(columns, axis=1)
