# Parallel Longest Common Subsequence

![C](https://img.shields.io/badge/C-00599C?style=flat-square&logo=c&logoColor=white) ![MPI](https://img.shields.io/badge/MPI-2764A5?style=flat-square) ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)

A comparative implementation of the Longest Common Subsequence algorithm, exploring CPU execution, distributed-memory parallelism and GPU acceleration through tiled wavefront computation.

## Benchmark highlights

Recorded means for two sequences of length 30,000, using the included benchmark dataset:

| Implementation | DP time | End-to-end time | DP speedup vs. sequential |
|---|---:|---:|---:|
| Sequential | 3,005.83 ms | 3,006.63 ms | 1.00× |
| MPI (12 processes) | 1,203.69 ms | 1,214.00 ms | 2.50× |
| CUDA | 96.03 ms | 358.73 ms | 31.30× |

CUDA achieved approximately **8.38× end-to-end speedup** in this recorded run. The included correctness reports record 220 passing MPI cases and 27 passing CUDA cases. These are archived results, not a guarantee of performance on other hardware.

![Recorded dynamic-programming performance comparison](results/LCS_Performance_Graphs/04_global_best_dp_comparison.png)

[Benchmark summary](results/LCS_Performance_Graphs/benchmark_summary.csv) · [MPI correctness results](results/mpi_correctness.csv) · [CUDA correctness results](results/cuda_correctness.csv)

## Implementation overview

This project contains three implementations of the Longest Common Subsequence dynamic-programming algorithm:

- **Sequential C** — `src/lcs_sequential.c`
- **MPI C** — `src/lcs_mpi.c`, `src/lcs_mpi_tiles.c`, `src/lcs_mpi_utils.c`
- **CUDA C++** — `src/lcs_cuda.cu` and its headers

The MPI and CUDA versions use tiled wavefront processing. The project also includes correctness-test and benchmark scripts under `tests/`.

## 1. Requirements

Use a Linux environment. The project does not pin specific compiler or runtime versions; the following tools must be installed and available in `PATH`:

| Component | Required tool |
|---|---|
| Sequential | GCC C compiler (`gcc`) with POSIX `getline` and `clock_gettime` support |
| MPI | MPI C compiler wrapper (`mpicc`) and launcher (`mpirun`) |
| CUDA | NVIDIA CUDA Toolkit (`nvcc`), compatible NVIDIA driver, and a CUDA-capable NVIDIA GPU |
| Test and benchmark scripts | Python 3 (standard library only; no third-party Python packages are imported by these scripts) |

On Ubuntu, the usual package names for the CPU-side tools are `build-essential`, `openmpi-bin`, `libopenmpi-dev`, and `python3`. Install the CUDA Toolkit and NVIDIA driver using the installation method appropriate for your GPU and Ubuntu release. Package availability and compatible versions depend on the system.

Check that the tools are visible:

```bash
gcc --version
mpicc --version
mpirun --version
nvcc --version
python3 --version
nvidia-smi
```

`nvcc` and `nvidia-smi` are required only for building/running the CUDA implementation. `mpicc` and `mpirun` are required only for MPI.

## 2. Project structure

```text
project-LCS/
├── README.md
├── src/
│   ├── lcs_sequential.c
│   ├── lcs_mpi.c
│   ├── lcs_mpi.h
│   ├── lcs_mpi_tiles.c
│   ├── lcs_mpi_utils.c
│   ├── lcs_cuda.cu
│   ├── lcs_cuda.h
│   └── lcs_cuda_kernel.cuh
├── tests/
│   ├── test_sequential.py
│   ├── test_mpi.py
│   ├── mpi_correctness.py
│   ├── cuda_correctness.py
│   ├── benchmark_sequential.py
│   ├── benchmark_mpi.py
│   └── benchmark_cuda.py
└── results/
    ├── sequential.csv
    ├── sequential_correctness.csv
    ├── mpi.csv
    ├── mpi_correctness.csv
    ├── cuda.csv
    ├── cuda_correctness.csv
    └── LCS_Performance_Graphs/
```

The compiled executables are expected in the project root and are named `lcs_sequential`, `lcs_mpi`, and `lcs_cuda`. The source tree does not include a Makefile or CMake configuration; compile the programs with the commands below.

## 3. Build the implementations

Run the commands from the project root (`project-LCS/`). Create the results directory first because the programs append benchmark measurements to CSV files in it.

```bash
mkdir -p results
```

### 3.1 Sequential

```bash
gcc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L \
    src/lcs_sequential.c \
    -o lcs_sequential
```

### 3.2 MPI

Compile all three MPI source files and link them through the MPI compiler wrapper:

```bash
mpicc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L \
    src/lcs_mpi.c \
    src/lcs_mpi_tiles.c \
    src/lcs_mpi_utils.c \
    -o lcs_mpi
```

### 3.3 CUDA

```bash
nvcc -O3 -std=c++14 \
    src/lcs_cuda.cu \
    -o lcs_cuda
```

The CUDA source is compiled as a `.cu` translation unit by `nvcc`; its local headers are included from the same source directory. If compilation fails because the installed toolkit does not support the GPU architecture, install a compatible toolkit or pass an architecture flag supported by that toolkit and GPU. No architecture flag is hard-coded here because the project does not target a universal architecture.

## 4. Run the programs

Each executable reads **two lines from standard input**: the first sequence is X and the second is Y. Run from the project root so the relative `results/` output path resolves correctly.

### 4.1 Sequential

```bash
./lcs_sequential
```

Example input:

```text
AGGTAB
GXTXAYB
```

### 4.2 MPI

```bash
mpirun -np 4 ./lcs_mpi
```

Replace `4` with the desired number of MPI processes. The program reads the two sequences on rank 0 and distributes the work across the MPI ranks.

### 4.3 CUDA

```bash
./lcs_cuda
```

The program requires a working NVIDIA driver and CUDA-capable GPU. It prints the LCS string for results of length up to 256; for longer results it prints the LCS length instead.

### Output

The programs print the input lengths, LCS length, DP execution time, and total execution time. The MPI output also reports process count and tile size; CUDA output reports tile size and threads per block. Successful executions append measurements to:

- `results/sequential.csv`
- `results/mpi.csv`
- `results/cuda.csv`

The programs expect the `results/` directory to exist before they are run. Create it with `mkdir -p results` if needed.

## 5. Correctness tests

Run tests from the project root, after compiling the corresponding executable(s). The Python test scripts use only Python's standard library.

### 5.1 Sequential correctness

```bash
python3 tests/test_sequential.py
```

Runs the fixed sequential test cases, including empty inputs, identical sequences, repeated characters, and sequences with no common characters. The report is printed to the terminal. This script does not create a CSV correctness report.

### 5.2 MPI correctness

```bash
python3 tests/mpi_correctness.py
```

This suite compares MPI results with the sequential implementation and checks reconstructed subsequences. It exercises multiple process counts, tile-boundary sizes, rectangular inputs, and empty inputs. It writes/overwrites:

```text
results/mpi_correctness.csv
```

A smaller MPI test script is also included:

```bash
python3 tests/test_mpi.py
```

It checks its predefined cases with process counts 1, 2, and 4. Use `mpi_correctness.py` for the broader correctness suite.

### 5.3 CUDA correctness

```bash
python3 tests/cuda_correctness.py
```

The suite checks known examples, empty inputs, tile boundaries, rectangular inputs, and a large 30,000 × 30,000 identical-sequence case. It writes/overwrites:

```text
results/cuda_correctness.csv
```

An alternate executable path can be supplied if necessary:

```bash
python3 tests/cuda_correctness.py ./path/to/lcs_cuda
```

Correctness scripts use temporary working directories for program runs where needed, keeping correctness executions separate from the performance CSV files.

## 6. Performance benchmarks

Benchmarks generate reproducible DNA sequences using the alphabet `ACGT` and random seed `42`. The configured input sizes are `256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 30000`.

### 6.1 Sequential benchmark

```bash
python3 tests/benchmark_sequential.py
```

Runs one warm-up and four measured executions per input size. Measurements are appended to `results/sequential.csv`.

### 6.2 MPI benchmark

```bash
python3 tests/benchmark_mpi.py
```

Runs one warm-up and four measured executions for each configured input size and process count (`2, 4, 6, 8, 10, 12, 14, 16, 18, 20`). The script passes `--use-hwthread-cpus` to `mpirun`. Measurements are appended to `results/mpi.csv`.

### 6.3 CUDA benchmark

```bash
python3 tests/benchmark_cuda.py
```

Runs one warm-up and four measured executions per input size. Measurements are appended to `results/cuda.csv`.

To start a fresh CUDA dataset, preserving a timestamped backup of an existing CUDA CSV:

```bash
python3 tests/benchmark_cuda.py --clean
```

The CUDA benchmark also accepts a per-execution timeout in seconds (default: 600):

```bash
python3 tests/benchmark_cuda.py --timeout 900
```

### Important: CSV accumulation

The sequential and MPI benchmark scripts append new rows to their existing CSV files. Re-running them therefore adds another batch of measurements. Back up or move the relevant CSV before starting a new independent dataset. For example:

```bash
cp results/sequential.csv results/sequential.csv.backup
cp results/mpi.csv results/mpi.csv.backup
```

Then remove or move the old CSV only if a clean dataset is intended. The CUDA benchmark's `--clean` option performs its own timestamped backup before starting a fresh dataset.

## 7. Results and generated files

| File | Description |
|---|---|
| `results/sequential.csv` | Sequential performance measurements |
| `results/mpi.csv` | MPI performance measurements for the tested process counts |
| `results/cuda.csv` | CUDA performance measurements |
| `results/mpi_correctness.csv` | MPI correctness-test report |
| `results/cuda_correctness.csv` | CUDA correctness-test report |
| `results/sequential_correctness.csv` | Existing sequential correctness results included in the archive; `test_sequential.py` prints results but does not write this file |
| `results/LCS_Performance_Graphs/` | Graphs and summary CSV already included in the repository |

The benchmark scripts record individual runs; aggregation and graph generation are not performed by these three benchmark scripts.

## 8. Troubleshooting

### `results/...: No such file or directory`

Create the expected directory and rerun from the project root:

```bash
mkdir -p results
```

### `mpicc` or `mpirun` not found

Install an MPI implementation (the commands in this README use the Open MPI-style `mpirun` launcher) and ensure both commands are on `PATH`.

### Open MPI refuses to launch because of process slots

The benchmark script explicitly uses `--use-hwthread-cpus`. For a manual run, use a process count appropriate for the machine. Do not assume that increasing the process count will improve performance.

### `nvcc` not found

Install the CUDA Toolkit and ensure its `bin` directory is on `PATH`. Confirm that the NVIDIA driver is operational with `nvidia-smi`.

### CUDA runtime or device errors

Check that the installed NVIDIA driver supports the installed CUDA Toolkit, that the GPU is visible, and that no other process is exhausting GPU memory. The project requires an NVIDIA CUDA device; CPU-only systems cannot execute the CUDA implementation.

### A correctness or benchmark script reports that an executable is missing

Compile the relevant implementation using Section 3. The scripts expect the executables in the project root with the exact names `lcs_sequential`, `lcs_mpi`, and `lcs_cuda`.

## 9. Recommended run order

For a clean demonstration from a fresh extraction:

1. Install the required compilers/runtimes from Section 1.
2. Open a terminal in the `project-LCS/` directory.
3. Compile all three implementations using Section 3.
4. Run the sequential correctness test.
5. Run MPI correctness tests.
6. Run CUDA correctness tests.
7. Run the three benchmarks if fresh performance measurements are required.
8. Inspect the generated CSV files under `results/`.

```bash
# From the project root
mkdir -p results

gcc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L src/lcs_sequential.c -o lcs_sequential
mpicc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L src/lcs_mpi.c src/lcs_mpi_tiles.c src/lcs_mpi_utils.c -o lcs_mpi
nvcc -O3 -std=c++14 src/lcs_cuda.cu -o lcs_cuda

python3 tests/test_sequential.py
python3 tests/mpi_correctness.py
python3 tests/cuda_correctness.py
```

Run the benchmarks separately when ready; they can take considerably longer, especially the MPI benchmark because it tests multiple process counts at every input size.

## License

The original project code is licensed under the [MIT License](LICENSE). Third-party materials retain their respective licenses and rights.
