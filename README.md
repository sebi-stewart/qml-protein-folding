# QML Protein Folding

Quantum approximate optimisation (QAOA) applied to protein rotamer selection. Given a protein structure, the pipeline extracts pairwise interaction energies between sidechain rotamers, encodes them as an Ising Hamiltonian, runs QAOA to find low-energy rotamer assignments, then validates those assignments against PyRosetta's biological scoring function.

The target protein in the current dataset is BPTI (PDB: 5PTI), with energy mappings pre-extracted across residue segments of 5–22 qubits.

---

## Repository Structure

```
qml_protein_folding/
├── extraction/          # Phase 1a: rotamer extraction and energy tensor generation
├── qaoa/               # Phase 1b: QAOA on IBM quantum hardware (pre-optimised weights)
├── phase2/             # Phase 2: biological validation and rescoring
├── utils/              # Shared utilities (logging, path handling, plotting)
├── inputs/             # Input PDB files
├── intermediates/      # JSON energy mappings (extraction outputs)
├── outputs/            # NPZ results, Parquet dataframes, logs, PDB poses
├── jupyter_notebooks_data_analysis/
├── publication_plots/
└── qaoa_colab.ipynb    # Colab notebook for QAOA *training* (uses the training code on the main branch)
```

---

## Modules

### 1. Extraction

Extracts one- and two-body interaction energies from a protein structure and serialises them as JSON tensors ready for the QAOA solver.

**Inputs:**
- A `.pdb` structure file (e.g. `inputs/structural_files/AF-P00974-F1-model_v6.pdb`)
- Residue range and rotamer count parameters (see CLI args below)

**Processing:**
1. Loads the structure via PyRosetta and creates a packing task restricted to the specified residue window.
2. Enumerates the top-N rotamers per residue using PyRosetta's rotamer set, filtering near-duplicates by chi angle difference (threshold: 40°).
3. Builds a two-body interaction graph via `InteractionGraphFactory` and extracts one-body (self-energy) and two-body (pairwise interaction) tensors.
4. Reduces the Hamiltonian by absorbing fixed-residue energies into a global offset, retaining only flexible–flexible interactions.
5. Saves sparse tensors as nested JSON dicts, organised into subdirectories by total qubit count.

**Outputs:**
```
intermediates/energy_mappings/{dataset_name}/{num_qubits}/{protein}_{res_start}_{res_end}_{rot_count}.json
```

JSON structure:
```json
{
  "one_body":  { "<residue_seq>": { "<rotamer_idx>": <energy>, ... }, ... },
  "two_body":  { "<seq_i>,<seq_j>": { "<rot_i>,<rot_j>": <energy>, ... }, ... }
}
```

Keys are serialised as strings (JSON requirement) and cast back to integers on load.

---

### 2. QAOA on IBM quantum hardware

> **This branch runs pre-optimised QAOA circuits on IBM quantum computers. It does not train.**
> The QAOA weights are optimised on a simulator first (the training code, including the `batched` and
> `sequential` execution modes, is on the `main` branch). This branch loads the saved weights for every
> QAOA depth, samples the circuits on IBM hardware and turns the shot counts into bitstring probabilities.

**Encoding:**
Each residue gets a bundle of qubits in a one-hot arrangement: one qubit per retained rotamer, with exactly one active per residue. A segment with rotamer counts `[4, 3, 2]` uses 9 qubits with wire offsets `{res_A: 0, res_B: 4, res_C: 7}`.

**Circuit** (`qaoa/hardware_circuits.py`, Qiskit). It is gate-for-gate equivalent to the PennyLane training circuit:
- Initial state: uniform superposition over the one-hot states of every bundle (a W state per residue). `StatePrep` cannot run on hardware, so it is prepared with gates instead: `X` on the first qubit of the bundle, then a controlled-RY + CNOT cascade. It produces exactly the same state as the `StatePrep` vector.
- Cost layer: `exp(-iγH)` is built as `RZ(2γC_k)` and `RZZ(2γC_kl)` from the same Ising terms (`qaoa.hamiltonians.compute_ising_terms`). The identity offset is a global phase and is dropped.
- Mixer layer: ring-XY within each bundle. PennyLane's `IsingXY(β)` equals Qiskit's `XXPlusYYGate(-β)`.
- Bit ordering: qubit `w` is measured into classical bit `N-1-w`, so an integer bitstring index matches PennyLane's `qml.probs` index and the `target_indices` from `qaoa/scoring.py`.

The circuit was checked against the PennyLane circuit (statevectors agree to float precision, and the transpiled ISA circuits match the exact distributions).

**Workflow:**
1. `submit`: for every energy file and every depth in `QAOA_LAYERS` (default `[2, 4, 6, 8, 12]`):
   - load `optimized_params` (shape `(seeds, 2, layers)`) from `{params_folder}/{file}_{layers}_layers.npz`;
   - build the parametrised circuit, transpile it once for the backend, and bind every selected seed's weights to it as a parameter array;
   - submit **one Sampler job per energy file** containing one PUB per depth.

   Each job is tagged on IBM Quantum Platform with the run tag, `file:<stem>`, `qubits:<N>` and `layers:2-4-6-8-12`, and the circuit metadata holds the depth and seeds. Job ids and everything needed for post-processing go to a local manifest, `outputs/ibm_jobs/{run_tag}.json`, which is saved after every submission.
2. `retrieve`: checks the status of the run's jobs, downloads those that have finished and saves **every measured bitstring, unprocessed** (one NPZ per file and depth). Run it again later to pick up jobs that were still queued, or use `--wait` to block. If the manifest is lost, `--from-ibm` finds the jobs on IBM by their tag and rebuilds everything (including the weights) from what IBM stores with each job.
3. `validate`: runs **locally on the saved shots**, with no IBM connection, and checks whether noise destroyed the result (`qaoa/shot_validation.py`):
   1. **One-hot pre-check.** Each residue is a bundle of qubits, one per rotamer, and exactly one must be 1. Every shot is checked residue by residue. A shot that fails for any residue is not a real conformation (noise flipped a qubit), so it is discarded. For each residue the check records how often it was valid, had no rotamer selected, or had several selected.
   2. **Back-calculation.** The valid shots are counted per bitstring: probability = count / number of valid shots.
   3. **Comparison with what we should see.** The measured distribution is compared with the noise-free distribution of the same circuit and weights (simulated locally, up to `--ideal-max-qubits`, default 16), and with the uniform distribution over all valid conformations. Uniform is what is left after the pre-check once noise has scrambled the state completely. Distances are total variation distances (TVD: 0 = identical, 1 = no overlap). The verdict per seed is **signal survived** if the measured distribution is closer to the expected one than to uniform, and **signal destroyed** otherwise. Above `--ideal-max-qubits` the same test uses the target success probability: the training run's value against random guessing (targets / valid conformations).

**Shots files** (from `submit` with a local backend, or `retrieve`): `outputs/ibm_results/{file}_{layers}_layers_shots.npz`. Bitstrings are integers with wire 0 as the most significant bit (PennyLane's `qml.probs` index); `format(value, f"0{num_qubits}b")` gives the bitstring.

| Key | Shape | Description |
|---|---|---|
| `shots` | `(S, N)` | Every measured bitstring, per seed, in measurement order |
| `seeds`, `optimized_params` | `(S,)`, `(S, 2, layers)` | Seeds and weights that were run |
| `simulated_target_probs` | `(S, K)` | Target probabilities from the training run (`(0, 0)` if unknown) |
| `num_qubits`, `layers` | scalar | |
| `file_stem`, `energy_file`, `job_id`, `backend`, `run_tag` | string | |

**Validation files** (from `validate`): `outputs/ibm_results/{file}_{layers}_layers_validation.npz`, plus `validation_summary[_{run_tag}].csv` with one row per file, depth and seed. The CSV has the valid fraction, the worst residue, success probability from all shots and from valid shots, the expected success probability, random guessing, the TVDs and the verdict.

| Key | Shape | Description |
|---|---|---|
| `residue_ids` | `(R,)` | Residue sequence positions, in qubit order |
| `residue_valid`, `residue_no_rotamer`, `residue_multiple_rotamers` | `(S, R)` | One-hot pre-check per residue: fraction of shots with exactly one, no, or several rotamers |
| `valid_fraction` | `(S,)` | Fraction of shots that passed the pre-check for every residue |
| `seed_ptr` | `(S+1,)` | Seed `s` owns entries `seed_ptr[s]:seed_ptr[s+1]` of the four arrays below |
| `bitstrings`, `counts`, `probabilities`, `expected_probabilities` | `(M,)` | Distinct valid bitstrings, their counts, back-calculated probabilities, and noise-free probabilities (NaN if not simulated) |
| `target_indices` | `(K,)` | Low-energy target bitstrings (ε = 1.5 window, as in the simulator runs) |
| `target_probs`, `expected_target_probs` | `(S, K)` | Back-calculated and expected probability of each target |

**Key configuration (CLI flags of `submit`):**

| Flag | Default | Description |
|---|---|---|
| `--params-folder` | `outputs/npz_files` | Where the saved `*_{layers}_layers.npz` weights are |
| `--qaoa-layers` | `2 4 6 8 12` | Depths to run (a depth with no weight file is skipped with a warning) |
| `--seed-selection` | `all` | `all`, `best` (highest simulated success probability per depth) or e.g. `0,3,7` |
| `--shots` | `4096` | Shots per seed per depth |
| `--backend` | `least_busy` | `least_busy`, an IBM backend name (e.g. `ibm_torino`), or for local tests `statevector`, `aer`, `fake_<device>` |
| `--execution-mode` | `job` | `job` (works on every plan, including Open) or `batch` |
| `--optimization-level` | `3` | Transpiler optimisation level |
| `--dynamical-decoupling`, `--twirling` | `False` | Qiskit Runtime error suppression options |
| `--run-tag` | `qaoa-<timestamp>` | Tag for all jobs of the run (reusing a tag skips files already submitted) |
| `--dry-run` | off | Build and transpile only, and report depth and two-qubit gate counts |

Shot cost per energy file: `len(qaoa_layers) × seeds × shots` (for example 5 × 30 × 4096 ≈ 614k shots). Use `--seed-selection best` or fewer seeds to reduce QPU time.

---

### 3. Phase 2

Validates QAOA solutions against PyRosetta's biological scoring function.

**Workflow:**
1. Loads a QAOA result NPZ (default pattern: `*_12_layers.npz`) and re-runs the QAOA sampler with the stored optimised parameters to collect bitstring samples across all seeds.
2. Deduplicates bitstrings, maps each to a rotamer assignment using the original residue library, constructs a cloned PyRosetta `Pose`, and scores it with the biological energy function.
3. Compares each score against the original pose baseline and classifies the result:
   - `win`: energy difference ≤ −1.5 REU
   - `tie`: within ±1.5 REU
   - `loss`: energy difference > +1.5 REU
4. Optionally, exhaustively evaluates all valid one-hot bitstrings (feasible for small qubit counts).

**Outputs:**
```
outputs/dataframes/{name}.parquet          # per-bitstring results
outputs/structural_files/best_pose_{name}.pdb
outputs/structural_files/worst_conformation_{name}.pdb
```

Parquet columns: `seed`, `bitstring`, `biological_energy`, `energy_diff`, `protein`, `residues`, `residue_count`, `rotamers`, `num_qubits`, `classification`.

---

## Installation

```bash
git clone <repository-url>
cd <repository-root>
```

```bash
pip install -r requirements.txt
```

**PyRosetta:**

PyRosetta installations can be quite tricky compared to standard Python packages, in particular for 
systems which aren't Linux. The `requirements.txt` file includes a placeholder for PyRosetta, but it is not automatically installed. You must download the appropriate PyRosetta wheel for your platform and Python version from the [PyRosetta website](https://www.pyrosetta.org/downloads) and install it manually using pip:

**GPU support (Linux only):**

`pennylane-lightning[gpu]` and the CUDA dependencies in `requirements.txt` are Linux-only and install automatically on that platform. On macOS, GPU execution is not available; set `USE_GPU=False`.

---

## Usage

All three stages are run from the **project root**.

### Extraction

```bash
python extraction/main.py \
  --test_name AF-5PTI_moderate_confidence_region \
  --input_pdb inputs/structural_files/AF-P00974-F1-model_v6.pdb \
  --output_dir intermediates/energy_mappings \
  --min_residue_length 3 --max_residue_length 6 \
  --min_start_pos 1 --max_start_pos 58 \
  --min_rot_count 2 --max_rot_count 4
```

### QAOA on IBM hardware

Store your IBM Quantum API key once (or set `IBM_QUANTUM_TOKEN`):

```bash
python qaoa/main.py save-account --token <IBM_QUANTUM_API_KEY> --instance <INSTANCE_CRN>
```

Check circuit sizes, then test the full pipeline locally on a noisy fake device (requires `qiskit-aer`):

```bash
python qaoa/main.py submit --backend ibm_torino --qubit-counts-to-analyse 5 10 --dry-run
```

```bash
python qaoa/main.py submit --backend fake_torino --qubit-counts-to-analyse 5 --run-tag local-test
```

Submit to real hardware (results are stored on IBM Quantum Platform under the run tag):

```bash
python qaoa/main.py submit \
  --source-folder intermediates/energy_mappings/AF-5PTI_moderate_confidence_region \
  --params-folder outputs/npz_files \
  --qubit-counts-to-analyse 5 10 \
  --qaoa-layers 2 4 6 8 12 \
  --shots 4096 --seed-selection all \
  --backend least_busy \
  --run-tag bpti-hw-1
```

Fetch the shots (run it again later for jobs that were still queued, or add `--wait`):

```bash
python qaoa/main.py retrieve --run-tag bpti-hw-1
```

If the local manifest is lost (or you are on another machine), recover everything from IBM:

```bash
python qaoa/main.py retrieve --run-tag bpti-hw-1 --from-ibm
```

Validate the shots locally (one-hot pre-check, back-calculated probabilities, comparison with the noise-free result). This needs no IBM connection and can be rerun at any time:

```bash
python qaoa/main.py validate --run-tag bpti-hw-1
```

### Phase 2

```bash
python phase2/main.py \
  --input_pdb inputs/structural_files/AF-P00974-F1-model_v6.pdb \
  --qaoa_results_folder outputs/npz_files/AF-5PTI_moderate_confidence_region \
  --file_search_pattern "*_12_layers.npz"
```

Add `--exhaustive_evaluation` to enumerate all valid conformations in addition to QAOA-sampled bitstrings.

### Note
The above run commands do not represent an exhaustive list of all available CLI arguments. Use `--help` on any stage to see the full set of options.

---

## Output Files

| Path                                                        | Description                                                  |
|-------------------------------------------------------------|--------------------------------------------------------------|
| `intermediates/energy_mappings/{dataset}/{n_qubits}/*.json` | Sparse Ising tensors, one file per residue segment           |
| `outputs/npz_files/{dataset}/*_{layers}_layers.npz`         | QAOA optimised parameters (input, from simulator training)   |
| `outputs/ibm_jobs/{run_tag}.json`                           | Manifest of submitted IBM jobs                               |
| `outputs/ibm_results/*_{layers}_layers_shots.npz`           | Every bitstring measured on IBM hardware, per seed           |
| `outputs/ibm_results/*_{layers}_layers_validation.npz`      | Local validation: one-hot pre-check and back-calculated probabilities |
| `outputs/ibm_results/validation_summary*.csv`               | Validation summary, one row per file, depth and seed         |
| `outputs/dataframes/*.parquet`                              | Phase 2 results with biological energies and classifications |
| `outputs/structural_files/best_pose_*.pdb`                  | Lowest-energy conformation found by QAOA                     |
| `outputs/structural_files/worst_conformation_*.pdb`         | Highest-energy conformation sampled                          |
| `outputs/logs/*.log`                                        | Per-run logs with timing and per-file metrics                |

---

## Notes

- The QAOA stage processes qubit counts in descending order by default (`HIGH_TO_LOW_QUBIT_ORDER=True`). This is useful when running multiple parallel instances, as the most expensive problems are started first.
- `START_AT_FILE_IDX` can be used to divide a file list across multiple concurrent runs without overlap.
- Hardware noise grows quickly with circuit size. The cost Hamiltonian couples every pair of residues, so on IBM's heavy-hex layout the routed circuits are large: for the AF-5PTI high-confidence region on IBM Torino, about 45 two-qubit gates at 5 qubits and about 1,400 at 22 qubits for p = 2, and about 265 and 9,500 for p = 12. Run `--dry-run` to see the transpiled sizes, and `validate` to see how much signal survives.
- `outputs/ibm_jobs/*.json` manifests are matched by the `*.json` rule in `.gitignore`. They are not needed to recover results (`retrieve --from-ibm`), but keep them for a fast lookup.
- Phase 2 shot counts scale with problem size: 10 shots for 5–6 qubits up to 400 shots for 22 qubits.
- PyRosetta is only required for the extraction and phase 2 stages. The QAOA stage has no PyRosetta (or PennyLane) dependency and can run on systems where PyRosetta is unavailable, provided the energy mapping JSON files are already present.
- Energy units throughout are Rosetta Energy Units (REU). The ±1.5 REU classification threshold in phase 2 is hardcoded in `phase2/biological_rescoring.py`.
