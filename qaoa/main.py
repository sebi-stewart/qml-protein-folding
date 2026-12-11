"""
CLI for running pre-optimised QAOA circuits on IBM quantum hardware.

    python qaoa/main.py save-account --token <API key> [--instance <CRN>]
    python qaoa/main.py submit   --backend least_busy --shots 4096 --run-tag bpti-hw-1
    python qaoa/main.py retrieve --run-tag bpti-hw-1 [--wait] [--from-ibm]
    python qaoa/main.py validate --run-tag bpti-hw-1          (local, no IBM connection needed)
"""

import argparse
import os, sys
sys.path.append(os.getcwd())  # Ensures import work fine when running from the root directory of the project
import utils.make_paths_absolute  # Important for file paths # noqa

from qaoa.run import constants, update_constants, submit_runs, retrieve_runs, validate_results


def str_to_bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    if value.lower() in ("true", "1", "yes", "y"):
        return True
    if value.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got '{value}'")


def add_account_args(parser):
    parser.add_argument('--channel', type=str, default=constants.IBM_CHANNEL,
                        help='Qiskit Runtime channel, e.g. ibm_quantum_platform (default: saved account)')
    parser.add_argument('--instance', type=str, default=constants.IBM_INSTANCE,
                        help='IBM Quantum instance (CRN or name) to use (default: saved account)')


def add_output_args(parser):
    parser.add_argument('--jobs-folder', type=str, default=constants.JOBS_FOLDER, help=f'Folder for job manifests (default: {constants.JOBS_FOLDER})')
    parser.add_argument('--outputs-folder', type=str, default=constants.OUTPUTS_FOLDER, help=f'Folder for shots and validation files (default: {constants.OUTPUTS_FOLDER})')
    parser.add_argument('--logs-folder', type=str, default=constants.LOGS_FOLDER, help=f'Output folder for logs (default: {constants.LOGS_FOLDER})')
    parser.add_argument('--logs-file', type=str, default=constants.LOGS_FILE, help=f'Name for log file (default: {constants.LOGS_FILE})')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run pre-optimised QAOA circuits on IBM quantum hardware")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ---- save-account ----
    p_account = subparsers.add_parser('save-account', help='Store IBM Quantum credentials locally (once per machine)')
    p_account.add_argument('--token', type=str, default=None, help='IBM Quantum API key (or set IBM_QUANTUM_TOKEN)')
    p_account.add_argument('--channel', type=str, default='ibm_quantum_platform', help='Qiskit Runtime channel (default: ibm_quantum_platform)')
    p_account.add_argument('--instance', type=str, default=None, help='IBM Quantum instance CRN or name (optional)')

    # ---- submit ----
    p_submit = subparsers.add_parser('submit', help='Load saved weights, build circuits and submit sampling jobs')
    p_submit.add_argument('--source-folder', type=str, default=constants.SOURCE_FOLDER, help=f'Folder containing energy mapping files (default: {constants.SOURCE_FOLDER})')
    p_submit.add_argument('--start-at-file-idx', type=int, default=constants.START_AT_FILE_IDX, help=f'Starting file index (default: {constants.START_AT_FILE_IDX})')
    p_submit.add_argument('--limit-files-per-qubit', type=int, default=constants.LIMIT_FILES_PER_QUBIT, help=f'Limit files per qubit count (default: {constants.LIMIT_FILES_PER_QUBIT})')
    p_submit.add_argument('--qubit-counts-to-analyse', type=int, nargs='+', default=constants.QUBIT_COUNTS_TO_ANALYSE, help=f'Qubit counts to analyse (default: {constants.QUBIT_COUNTS_TO_ANALYSE})')
    p_submit.add_argument('--high-to-low-qubit-order', type=str_to_bool, default=constants.HIGH_TO_LOW_QUBIT_ORDER, help=f'Process qubits from high to low (default: {constants.HIGH_TO_LOW_QUBIT_ORDER})')
    p_submit.add_argument('--params-folder', type=str, default=constants.PARAMS_FOLDER, help=f'Folder with the saved *_{{layers}}_layers.npz weights (default: {constants.PARAMS_FOLDER})')
    p_submit.add_argument('--qaoa-layers', type=int, nargs='+', default=constants.QAOA_LAYERS, help=f'QAOA depths to run (default: {constants.QAOA_LAYERS})')
    p_submit.add_argument('--seed-selection', type=str, default=constants.SEED_SELECTION, help='"all", "best" or a comma separated list of seed indices (default: all)')
    p_submit.add_argument('--target-epsilon', type=float, default=constants.TARGET_EPSILON, help=f'Energy window for target bitstrings (default: {constants.TARGET_EPSILON})')
    p_submit.add_argument('--shots', type=int, default=constants.SHOTS, help=f'Shots per seed per QAOA depth (default: {constants.SHOTS})')
    p_submit.add_argument('--backend', type=str, default=constants.IBM_BACKEND, help='least_busy, an IBM backend name (e.g. ibm_torino), or for local testing: statevector, aer, fake_<device> (default: least_busy)')
    p_submit.add_argument('--execution-mode', type=str, choices=['job', 'batch'], default=constants.EXECUTION_MODE, help=f'Submit jobs individually or in a Runtime Batch (default: {constants.EXECUTION_MODE})')
    p_submit.add_argument('--optimization-level', type=int, choices=[0, 1, 2, 3], default=constants.OPTIMIZATION_LEVEL, help=f'Transpiler optimisation level (default: {constants.OPTIMIZATION_LEVEL})')
    p_submit.add_argument('--dynamical-decoupling', type=str_to_bool, default=constants.DYNAMICAL_DECOUPLING, help='Enable dynamical decoupling (default: False)')
    p_submit.add_argument('--twirling', type=str_to_bool, default=constants.TWIRLING, help='Enable gate and measurement twirling (default: False)')
    p_submit.add_argument('--run-tag', type=str, default=constants.RUN_TAG, help='Tag attached to every IBM job of this run (default: qaoa-<timestamp>)')
    p_submit.add_argument('--dry-run', action='store_true', default=None, help='Only build and transpile the circuits and report their size')
    add_account_args(p_submit)
    add_output_args(p_submit)

    # ---- retrieve ----
    p_retrieve = subparsers.add_parser('retrieve', help='Fetch finished jobs from IBM and save the measured bitstrings')
    p_retrieve.add_argument('--run-tag', type=str, required=True, help='Run tag used at submission')
    p_retrieve.add_argument('--wait', action='store_true', default=None, help='Block until all jobs have finished')
    p_retrieve.add_argument('--from-ibm', action='store_true', help='Ignore the local manifest and find the jobs on IBM by their tag')
    p_retrieve.add_argument('--force', action='store_true', help='Re-download jobs that were already retrieved')
    p_retrieve.add_argument('--source-folder', type=str, default=constants.SOURCE_FOLDER, help='Energy mapping folder (used with --from-ibm)')
    p_retrieve.add_argument('--params-folder', type=str, default=constants.PARAMS_FOLDER, help='Weights folder (used with --from-ibm for the simulated reference values)')
    add_account_args(p_retrieve)
    add_output_args(p_retrieve)

    # ---- validate ----
    p_validate = subparsers.add_parser('validate', help='Locally validate saved shots: one-hot pre-check, back-calculated '
                                                        'probabilities and comparison with the noise-free result')
    p_validate.add_argument('--run-tag', type=str, default=None, help='Only validate shots of this run (default: every shots file)')
    p_validate.add_argument('--source-folder', type=str, default=constants.SOURCE_FOLDER, help='Energy mapping folder, used if the path stored with the shots does not exist')
    p_validate.add_argument('--target-epsilon', type=float, default=constants.TARGET_EPSILON, help=f'Energy window for target bitstrings (default: {constants.TARGET_EPSILON})')
    p_validate.add_argument('--ideal-max-qubits', type=int, default=constants.IDEAL_MAX_QUBITS, help=f'Simulate the noise-free distribution locally up to this many qubits; above it the training run\'s target probabilities are used (default: {constants.IDEAL_MAX_QUBITS})')
    p_validate.add_argument('--outputs-folder', type=str, default=constants.OUTPUTS_FOLDER, help=f'Folder with the shots files; validation files are written here too (default: {constants.OUTPUTS_FOLDER})')
    p_validate.add_argument('--logs-folder', type=str, default=constants.LOGS_FOLDER, help=f'Output folder for logs (default: {constants.LOGS_FOLDER})')
    p_validate.add_argument('--logs-file', type=str, default=constants.LOGS_FILE, help=f'Name for log file (default: {constants.LOGS_FILE})')

    args = vars(parser.parse_args())
    command = args.pop("command")

    if command == "save-account":
        from qaoa.ibm_backend import save_account
        save_account(args["token"], args["channel"], args["instance"])
        print("IBM Quantum account saved as the default account.")
    elif command == "submit":
        update_constants(**args)
        submit_runs()
    elif command == "retrieve":
        from_ibm = args.pop("from_ibm")
        force = args.pop("force")
        update_constants(**args)
        retrieve_runs(constants.RUN_TAG, from_ibm=from_ibm, force=force)
    elif command == "validate":
        run_tag = args.pop("run_tag")
        update_constants(**args)
        validate_results(run_tag)
