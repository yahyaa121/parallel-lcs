
from pathlib import Path
import random
import subprocess
import tempfile
import shutil
import sys

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPI_PROGRAM = PROJECT_ROOT / "lcs_mpi"
CSV_FILE = PROJECT_ROOT / "results" / "mpi.csv"

# Benchmark configuration
SIZES = [256, 512, 1024, 2048, 4096, 8192, 12288, 16384, 30000]

PROCESS_COUNTS = [
     2, 4, 6, 8, 10, 12, 14, 16, 18, 20
]

REPETITIONS = 4
RANDOM_SEED = 42
ALPHABET = "ACGT"

# Allow OpenMPI to use logical hardware threads.
MPI_OPTIONS = ["--use-hwthread-cpus"]


def generate_sequence(length, rng):
    """Generate a reproducible DNA sequence."""
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def run_mpi(X, Y, process_count, working_directory):
    """Execute the MPI program with the specified process count."""

    command = [
        "mpirun",
        *MPI_OPTIONS,
        "-np", str(process_count),
        str(MPI_PROGRAM)
    ]

    try:
        result = subprocess.run(
            command,
            input=f"{X}\n{Y}\n",
            capture_output=True,
            text=True,
            cwd=working_directory,
            timeout=600
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"MPI execution timed out with {process_count} processes."
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"MPI execution failed with {process_count} processes:\n"
            f"{result.stderr}\n{result.stdout}"
        )


def run_warmup(X, Y, process_count):
    """Perform one warm-up without modifying the real CSV."""

    with tempfile.TemporaryDirectory() as temp_directory:

        # Isolate warm-up CSV output.
        (Path(temp_directory) / "results").mkdir()

        run_mpi(X, Y, process_count, temp_directory)


def count_csv_results():
    """Count recorded measurements, excluding the header."""

    if not CSV_FILE.exists():
        return 0

    with CSV_FILE.open("r") as file:
        return max(0, sum(1 for _ in file) - 1)


def main():

    if not MPI_PROGRAM.is_file():
        print("Error: lcs_mpi executable not found.")
        print("Compile the MPI program first.")
        sys.exit(1)

    if shutil.which("mpirun") is None:
        print("Error: mpirun was not found.")
        sys.exit(1)

    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(RANDOM_SEED)

    total_runs = (
        len(SIZES) * len(PROCESS_COUNTS) * REPETITIONS
    )

    completed_runs = 0
    previous_results = count_csv_results()

    print("\n========== MPI PERFORMANCE BENCHMARK ==========\n")
    print(f"Input sizes       : {SIZES}")
    print(f"MPI processes     : {PROCESS_COUNTS}")
    print("CPU configuration : Hardware threads")
    print(f"Repetitions       : {REPETITIONS}")
    print("Tile size         : 32 x 32")
    print(f"Total measurements: {total_runs}")

    try:
        for size in SIZES:

            # Generate one input pair for all MPI configurations.
            X = generate_sequence(size, rng)
            Y = generate_sequence(size, rng)

            print(f"\nInput size: {size} x {size}")

            for process_count in PROCESS_COUNTS:

                print(f"\nProcesses: {process_count}")

                # Warm-up execution (not recorded in the real CSV).
                run_warmup(X, Y, process_count)

                # Collect measured executions.
                for run in range(1, REPETITIONS + 1):

                    run_mpi(
                        X,
                        Y,
                        process_count,
                        PROJECT_ROOT
                    )

                    completed_runs += 1

                    print(
                        f"  Run {run}/{REPETITIONS} completed "
                        f"({completed_runs}/{total_runs})"
                    )

    except RuntimeError as error:
        print(f"\nBenchmark stopped: {error}")
        sys.exit(1)

    new_results = count_csv_results() - previous_results

    print("\n================================================")
    print(f"Input sizes       : {len(SIZES)}")
    print(f"Process counts    : {len(PROCESS_COUNTS)}")
    print(f"Repetitions       : {REPETITIONS}")
    print(f"Measured runs     : {completed_runs}")
    print(f"CSV rows added    : {new_results}")
    print(f"Results           : {CSV_FILE}")

    if new_results != completed_runs:
        print("WARNING: CSV row count does not match executions.")
        sys.exit(1)

    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()

