
from pathlib import Path
import random
import subprocess
import tempfile
import sys

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = PROJECT_ROOT / "lcs_sequential"
CSV_FILE = PROJECT_ROOT / "results" / "sequential.csv"

# Benchmark configuration
SIZES = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 30000]
REPETITIONS = 4

RANDOM_SEED = 42
ALPHABET = "ACGT"


def generate_sequence(length, rng):
    """Generate a reproducible DNA sequence."""
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def run_program(X, Y, working_directory):
    """Execute the sequential C implementation."""

    try:
        result = subprocess.run(
            [str(EXECUTABLE)],
            input=f"{X}\n{Y}\n",
            capture_output=True,
            text=True,
            cwd=working_directory,
            timeout=600
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError("Sequential execution timed out.")

    if result.returncode != 0:
        raise RuntimeError(
            f"Sequential execution failed:\n"
            f"{result.stderr}\n{result.stdout}"
        )


def run_warmup(X, Y):
    """Execute one warm-up without modifying the real CSV."""

    with tempfile.TemporaryDirectory() as temp_directory:

        # The C program expects the results directory to exist.
        (Path(temp_directory) / "results").mkdir()

        run_program(X, Y, temp_directory)


def count_csv_results():
    """Count recorded measurements, excluding the header."""

    if not CSV_FILE.exists():
        return 0

    with CSV_FILE.open("r") as file:
        return max(0, sum(1 for _ in file) - 1)


def main():

    if not EXECUTABLE.is_file():
        print("Error: lcs_sequential executable not found.")
        print("Compile the C program first.")
        sys.exit(1)

    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(RANDOM_SEED)

    total_runs = len(SIZES) * REPETITIONS
    completed_runs = 0
    previous_results = count_csv_results()

    print("\n========== SEQUENTIAL BENCHMARK ==========\n")
    print(f"Input sizes    : {SIZES}")
    print(f"Repetitions    : {REPETITIONS}")
    print(f"Warm-ups       : {len(SIZES)}")
    print(f"Measurements   : {total_runs}")

    try:
        for size in SIZES:

            # Generate one pair and reuse it for all repetitions.
            X = generate_sequence(size, rng)
            Y = generate_sequence(size, rng)

            print(f"\nInput size: {size} x {size}")

            # Warm-up execution (not recorded).
            run_warmup(X, Y)

            # Collect measured executions.
            for run in range(1, REPETITIONS + 1):

                run_program(X, Y, PROJECT_ROOT)

                completed_runs += 1

                print(
                    f"  Run {run}/{REPETITIONS} completed "
                    f"({completed_runs}/{total_runs})"
                )

    except RuntimeError as error:
        print(f"\nBenchmark stopped: {error}")
        sys.exit(1)

    new_results = count_csv_results() - previous_results

    print("\n==========================================")
    print(f"Input sizes       : {len(SIZES)}")
    print(f"Measured runs     : {completed_runs}")
    print(f"CSV rows added    : {new_results}")
    print(f"Results           : {CSV_FILE}")

    if new_results != completed_runs:
        print("WARNING: CSV row count does not match executions.")
        sys.exit(1)

    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()

