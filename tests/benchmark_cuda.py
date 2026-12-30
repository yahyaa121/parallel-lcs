#!/usr/bin/env python3
"""Performance benchmark driver for the tiled-wavefront CUDA LCS program.

Run from the project root:
    python3 tests/benchmark_cuda.py

Start a fresh CUDA performance dataset (the existing file is backed up first):
    python3 tests/benchmark_cuda.py --clean

WHAT THIS SCRIPT DOES
---------------------
1. Generates the same pair of DNA sequences for each input size using a fixed
   random seed. A pair is reused for the warm-up and all measured repetitions.
2. Runs one warm-up execution for each size in a temporary directory. The warm-
   up therefore cannot add a row to the project's real results/cuda.csv file.
3. Runs four measured executions for each size from the project directory.
   The CUDA executable appends each successful measurement to results/cuda.csv.
4. Reads the result table printed by the CUDA executable and reports the DP and
   total times for each run, followed by per-size averages.

The performance CSV is written by lcs_cuda.cu, not by this Python script. This
keeps the CSV schema and timing values controlled by the CUDA implementation.
"""

import argparse
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path


# The script lives in tests/, so its parent directory is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = PROJECT_ROOT / "lcs_cuda"
RESULTS_DIRECTORY = PROJECT_ROOT / "results"
CUDA_RESULTS_FILE = RESULTS_DIRECTORY / "cuda.csv"

# These values follow the agreed MPI benchmark configuration.
SIZES = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 30000]
REPETITIONS = 4
RANDOM_SEED = 42
ALPHABET = "ACGT"
DEFAULT_TIMEOUT_SECONDS = 600

# The CUDA program prints one numeric data row inside its ASCII result table.
# [ \t]* is used instead of \s* so the expression cannot consume newlines.
RESULT_ROW_PATTERN = re.compile(
    r"(?m)^\|[ \t]*(\d+)[ \t]*"
    r"\|[ \t]*(\d+)[ \t]*"
    r"\|[ \t]*(\d+)[ \t]*"
    r"\|[ \t]*(\d+)[ \t]*"
    r"\|[ \t]*(\d+)[ \t]*"
    r"\|[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]*"
    r"\|[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t]*\|[ \t]*$"
)

EXPECTED_CSV_HEADER = (
    "sequence_x_length,sequence_y_length,lcs_length,"
    "tile_size,threads_per_block,dp_time_ms,total_time_ms"
)


def generate_sequence(length, generator):
    """Generate exactly 'length' DNA characters using the supplied RNG.

    The generator is passed into this function so all input sequences are
    produced from one random.Random(42) stream. This makes input generation
    reproducible across benchmark runs and avoids reseeding for every string.
    """
    return "".join(generator.choice(ALPHABET) for _ in range(length))


def generate_input_pairs():
    """Generate one X/Y pair for each size, in the agreed size order.

    Each pair is generated once and then reused for its warm-up and four
    measured runs. Reusing the same inputs prevents random input differences
    from affecting comparisons between repetitions.
    """
    generator = random.Random(RANDOM_SEED)
    pairs = []

    for size in SIZES:
        # Generate X first and then Y from the same seeded random stream.
        sequence_x = generate_sequence(size, generator)
        sequence_y = generate_sequence(size, generator)
        pairs.append((size, sequence_x, sequence_y))

    return pairs


def parse_cuda_result(output):
    """Read lengths, configuration and timings from the CUDA result table.

    The executable prints seven values in its data row:
      X length, Y length, LCS length, tile size, threads per block,
      DP time in milliseconds, and total time in milliseconds.

    Parsing the displayed row lets this script verify that each run completed
    and reported the expected input dimensions. The authoritative measurements
    are also appended by the C/CUDA program to results/cuda.csv.
    """
    match = RESULT_ROW_PATTERN.search(output)
    if match is None:
        raise ValueError("Could not find the numeric result row in CUDA output.")

    values = match.groups()
    return {
        "x_length": int(values[0]),
        "y_length": int(values[1]),
        "lcs_length": int(values[2]),
        "tile_size": int(values[3]),
        "threads_per_block": int(values[4]),
        "dp_time_ms": float(values[5]),
        "total_time_ms": float(values[6]),
    }


def prepare_csv_file(clean_existing):
    """Check the CUDA CSV and optionally back up an earlier benchmark dataset.

    By default, the CUDA program appends new rows to an existing file. When
    --clean is supplied, this function first creates a timestamped backup and
    then removes the old file, so the next CUDA run creates a fresh CSV header.
    The script never silently deletes previous benchmark measurements.
    """
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if clean_existing and CUDA_RESULTS_FILE.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = RESULTS_DIRECTORY / f"cuda_backup_{timestamp}.csv"
        shutil.copy2(CUDA_RESULTS_FILE, backup_file)
        CUDA_RESULTS_FILE.unlink()
        print(f"Previous CUDA results backed up to: {backup_file}")

    # If a file already exists, verify that it belongs to this CUDA program.
    # This prevents accidentally appending data to a CSV with another schema.
    if CUDA_RESULTS_FILE.exists() and CUDA_RESULTS_FILE.stat().st_size > 0:
        with CUDA_RESULTS_FILE.open("r", encoding="utf-8", newline="") as csv_file:
            existing_header = csv_file.readline().strip()

        if existing_header != EXPECTED_CSV_HEADER:
            raise RuntimeError(
                "Existing results/cuda.csv has an unexpected header. "
                "Back it up and rerun with --clean before benchmarking."
            )


def run_cuda_program(executable, sequence_x, sequence_y, working_directory,
                     timeout_seconds, quiet=False):
    """Run one CUDA process with the two sequences supplied through stdin.

    The CUDA program reads two lines from standard input. subprocess is called
    with an argument list (not a shell command), so the sequence content is
    passed as data and is never interpreted as an operating-system command.
    """
    input_text = f"{sequence_x}\n{sequence_y}\n"

    try:
        completed = subprocess.run(
            [str(executable)],
            input=input_text,
            text=True,
            capture_output=True,
            cwd=working_directory,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"CUDA execution exceeded the {timeout_seconds}-second timeout."
        ) from error

    if completed.returncode != 0:
        error_text = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"CUDA executable returned {completed.returncode}.\n{error_text}"
        )

    try:
        result = parse_cuda_result(completed.stdout)
    except ValueError as error:
        details = completed.stderr.strip()
        if details:
            raise RuntimeError(f"{error}\nCUDA stderr:\n{details}") from error
        raise RuntimeError(str(error)) from error

    # Reject output from a stale or mismatched executable/input invocation.
    if result["x_length"] != len(sequence_x) or result["y_length"] != len(sequence_y):
        raise RuntimeError(
            "CUDA output dimensions do not match the supplied input sequences."
        )

    if not quiet and completed.stderr.strip():
        print(completed.stderr.strip(), file=sys.stderr)

    return result


def run_warmup(executable, sequence_x, sequence_y, timeout_seconds):
    """Run one unrecorded warm-up in an isolated temporary project directory.

    lcs_cuda.cu writes to the relative path results/cuda.csv. The temporary
    directory contains its own results/ folder, so the warm-up cannot pollute
    the real benchmark CSV in the user's project.
    """
    with tempfile.TemporaryDirectory(prefix="lcs_cuda_warmup_") as temporary_path:
        temporary_directory = Path(temporary_path)
        (temporary_directory / "results").mkdir()

        run_cuda_program(
            executable,
            sequence_x,
            sequence_y,
            temporary_directory,
            timeout_seconds,
            quiet=True,
        )


def print_run_result(size, repetition, result, wall_time_ms):
    """Print one measured run in a compact form for progress monitoring."""
    print(
        f"  Run {repetition}/{REPETITIONS}: "
        f"LCS={result['lcs_length']:5d} | "
        f"DP={result['dp_time_ms']:12.6f} ms | "
        f"Total={result['total_time_ms']:12.6f} ms | "
        f"Process={wall_time_ms:10.3f} ms"
    )


def main():
    """Run warm-ups and measured repetitions for all configured input sizes."""
    parser = argparse.ArgumentParser(
        description="Benchmark the tiled-wavefront CUDA LCS implementation."
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Back up an existing results/cuda.csv and start a fresh dataset.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Maximum seconds for one CUDA execution (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    args = parser.parse_args()

    if args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds.")

    if not EXECUTABLE.is_file():
        print(f"CUDA executable not found: {EXECUTABLE}", file=sys.stderr)
        print("Compile src/lcs_cuda.cu before running this benchmark.", file=sys.stderr)
        return 1

    if not EXECUTABLE.stat().st_mode & 0o111:
        print(f"CUDA executable is not marked executable: {EXECUTABLE}", file=sys.stderr)
        return 1

    try:
        prepare_csv_file(args.clean)
        input_pairs = generate_input_pairs()

        print("CUDA LCS performance benchmark")
        print(f"Executable: {EXECUTABLE}")
        print(f"Input sizes: {SIZES}")
        print(f"Repetitions per size: {REPETITIONS}")
        print(f"Warm-up: 1 per size (not recorded)")
        print(f"Random seed: {RANDOM_SEED} | Alphabet: {ALPHABET}")
        print(f"Performance CSV: {CUDA_RESULTS_FILE}")
        print("-" * 88)

        all_results = []

        for size, sequence_x, sequence_y in input_pairs:
            print(f"\nInput size: {size:,} × {size:,}")
            print("  Warm-up...", end=" ", flush=True)
            run_warmup(
                EXECUTABLE,
                sequence_x,
                sequence_y,
                args.timeout,
            )
            print("done")

            size_results = []

            for repetition in range(1, REPETITIONS + 1):
                # Process wall time is for progress information only. The CUDA
                # CSV separately records event-based DP time and program total.
                start_time = time.perf_counter()
                result = run_cuda_program(
                    EXECUTABLE,
                    sequence_x,
                    sequence_y,
                    PROJECT_ROOT,
                    args.timeout,
                )
                wall_time_ms = (time.perf_counter() - start_time) * 1000.0

                # The LCS length must be a valid value for both input lengths.
                if result["lcs_length"] > min(size, size):
                    raise RuntimeError("CUDA reported an impossible LCS length.")

                size_results.append(result)
                all_results.append(result)
                print_run_result(size, repetition, result, wall_time_ms)

            average_dp = sum(row["dp_time_ms"] for row in size_results) / REPETITIONS
            average_total = sum(row["total_time_ms"] for row in size_results) / REPETITIONS
            print(
                f"  Average: DP={average_dp:.6f} ms | "
                f"Total={average_total:.6f} ms"
            )

        print("\n" + "-" * 88)
        print(f"Completed: {len(all_results)} measured CUDA runs.")
        print(f"Expected rows: {len(SIZES)} sizes × {REPETITIONS} repetitions "
              f"= {len(SIZES) * REPETITIONS}.")
        print(f"Results saved to: {CUDA_RESULTS_FILE}")
        print("Warm-up runs were isolated and were not added to the performance CSV.")
        return 0

    except (OSError, RuntimeError, ValueError) as error:
        print(f"\nBenchmark stopped: {error}", file=sys.stderr)
        print(
            "Any completed measured runs remain in results/cuda.csv; "
            "inspect the file before restarting.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
