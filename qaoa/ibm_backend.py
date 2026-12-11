"""
IBM Quantum (Qiskit Runtime) connection helpers: account handling, backend selection,
transpilation to the backend's ISA and SamplerV2 construction.

Supported backend names:
    "least_busy"          - least busy operational IBM backend with enough qubits (real hardware)
    "ibm_<name>"          - a specific IBM backend, e.g. "ibm_torino" (real hardware)
    "statevector"         - local ideal shot sampling (qiskit StatevectorSampler), for testing
    "aer"                 - local ideal shot sampling with qiskit-aer, for testing
    "fake_<name>"         - local noisy simulation of an IBM device, e.g. "fake_torino" (needs qiskit-aer)

Only real IBM backends store jobs (and their results) on the IBM Quantum Platform;
all local options run synchronously and their results are saved straight away.
"""

import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass

LOCAL_BACKENDS = ("statevector", "aer")
TOKEN_ENV_VAR = "IBM_QUANTUM_TOKEN"


@dataclass
class BackendHandle:
    name: str
    backend: object | None  # None for the statevector sampler (no transpilation needed)
    is_local: bool
    service: object | None = None


def is_local_backend_name(name: str) -> bool:
    return name in LOCAL_BACKENDS or name.startswith("fake_")


def get_service(channel: str | None = None, instance: str | None = None, token: str | None = None):
    """Creates a QiskitRuntimeService. Falls back to the saved default account for any value not given."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = token or os.environ.get(TOKEN_ENV_VAR)
    kwargs = {k: v for k, v in {"channel": channel, "instance": instance, "token": token}.items() if v}
    return QiskitRuntimeService(**kwargs)


def save_account(token: str | None, channel: str, instance: str | None, name: str | None = None) -> None:
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = token or os.environ.get(TOKEN_ENV_VAR)
    if not token:
        raise ValueError(f"No IBM Quantum API token given (use --token or the {TOKEN_ENV_VAR} environment variable)")

    kwargs = {"channel": channel, "token": token, "overwrite": True, "set_as_default": True}
    if instance:
        kwargs["instance"] = instance
    if name:
        kwargs["name"] = name
    QiskitRuntimeService.save_account(**kwargs)


def _load_fake_backend(name: str):
    from qiskit_ibm_runtime import fake_provider

    class_name = "Fake" + "".join(part.capitalize() for part in name.split("_")[1:])
    backend_cls = getattr(fake_provider, class_name, None)
    if backend_cls is None:
        available = sorted(n for n in dir(fake_provider) if n.startswith("Fake") and not n.endswith("Provider"))
        raise ValueError(f"Unknown fake backend '{name}' (looked for {class_name}). Available: {available}")
    return backend_cls()


def get_backend(name: str, min_num_qubits: int, logger: logging.Logger, service=None) -> BackendHandle:
    if name == "statevector":
        return BackendHandle(name=name, backend=None, is_local=True)

    if name == "aer":
        from qiskit_aer import AerSimulator
        return BackendHandle(name=name, backend=AerSimulator(), is_local=True)

    if name.startswith("fake_"):
        backend = _load_fake_backend(name)
        if backend.num_qubits < min_num_qubits:
            raise ValueError(f"{name} only has {backend.num_qubits} qubits, {min_num_qubits} required")
        return BackendHandle(name=backend.name, backend=backend, is_local=True)

    if service is None:
        raise ValueError("A QiskitRuntimeService is required for real IBM backends")

    if name == "least_busy":
        backend = service.least_busy(min_num_qubits=min_num_qubits, operational=True, simulator=False)
    else:
        backend = service.backend(name)

    if backend.num_qubits < min_num_qubits:
        raise ValueError(f"{backend.name} only has {backend.num_qubits} qubits, {min_num_qubits} required")

    logger.info(f"Using IBM backend {backend.name} ({backend.num_qubits} qubits)")
    return BackendHandle(name=backend.name, backend=backend, is_local=False, service=service)


def get_pass_manager(handle: BackendHandle, optimization_level: int):
    if handle.backend is None:
        return None
    from qiskit.transpiler import generate_preset_pass_manager
    return generate_preset_pass_manager(optimization_level=optimization_level, backend=handle.backend)


def execution_context(handle: BackendHandle, execution_mode: str):
    """
    "job":   every job is submitted on its own (works on every plan, including the Open plan)
    "batch": jobs are grouped into a Qiskit Runtime Batch (lets the scheduler run them back to back)
    """
    if handle.is_local or execution_mode == "job":
        return nullcontext(handle.backend)
    if execution_mode == "batch":
        from qiskit_ibm_runtime import Batch
        return Batch(backend=handle.backend)
    raise ValueError(f"Unknown execution mode '{execution_mode}' (expected 'job' or 'batch')")


def make_sampler(handle: BackendHandle, mode, shots: int, job_tags: list[str],
                 dynamical_decoupling: bool = False, twirling: bool = False):
    if handle.backend is None:
        from qiskit.primitives import StatevectorSampler
        return StatevectorSampler(default_shots=shots)

    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=mode)
    sampler.options.default_shots = shots

    if not handle.is_local:
        # Tags are stored with the job on IBM Quantum Platform and let `retrieve --run-tag` find it again
        sampler.options.environment.job_tags = job_tags
        if dynamical_decoupling:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XpXm"
        if twirling:
            sampler.options.twirling.enable_gates = True
            sampler.options.twirling.enable_measure = True
            sampler.options.twirling.num_randomizations = "auto"

    return sampler
