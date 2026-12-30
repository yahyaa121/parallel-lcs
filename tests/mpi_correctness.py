
from pathlib import Path
import subprocess
import tempfile
import csv
import re
import shutil
import sys

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL = PROJECT_ROOT / "lcs_sequential"
MPI_PROGRAM = PROJECT_ROOT / "lcs_mpi"
CSV_FILE = PROJECT_ROOT / "results" / "mpi_correctness.csv"

# MPI configurations: physical-core and hardware-thread operating points.
PROCESS_COUNTS = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
MPI_OPTIONS = ["--use-hwthread-cpus"]

# Correctness cases, including tile boundaries (tile size = 32).
TEST_CASES = [
    ("T01_standard", "AGGTAB", "GXTXAYB"),
    ("T02_subsequence", "ABCDE", "ACE"),
    ("T03_identical", "ABC", "ABC"),
    ("T04_no_common", "ABC", "XYZ"),
    ("T05_repeated", "AAAAA", "AAA"),

    ("T06_boundary_31", "A" * 31, "A" * 31),
    ("T07_boundary_32", "A" * 32, "A" * 32),
    ("T08_boundary_33", "A" * 33, "A" * 33),

    ("T09_boundary_63", "A" * 63, "A" * 63),
    ("T10_boundary_64", "A" * 64, "A" * 64),
    ("T11_boundary_65", "A" * 65, "A" * 65),

    ("T12_boundary_127", "A" * 127, "A" * 127),
    ("T13_boundary_128", "A" * 128, "A" * 128),
    ("T14_boundary_129", "A" * 129, "A" * 129),

    # Exercises dependencies between neighboring tiles.
    (
        "T15_cross_tile",
        "A" * 40 + "B" * 40,
        "A" * 20 + "C" * 20 + "B" * 40
    ),

    # Tests non-square matrices.
    (
        "T16_rectangular",
        "A" * 30 + "B" * 35,
        "A" * 15 + "C" * 5 + "B" * 15
    ),

    ("T17_empty_x", "", "ABC"),
    ("T18_empty_y", "ABC", ""),
    ("T19_both_empty", "", ""),
    ("T20_dna_mix", "ACGT" * 20, "AGCT" * 20),
]


def run_program(command, X, Y, working_directory):
    """Execute a program with the two input sequences."""

    try:
        result = subprocess.run(
            command,
            input=f"{X}\n{Y}\n",
            capture_output=True,
            text=True,
            cwd=working_directory,
            timeout=90
        )

    except subprocess.TimeoutExpired:
        raise RuntimeError("Execution timed out.")

    if result.returncode != 0:
        raise RuntimeError(
            f"Execution failed:\n{result.stderr}"
        )

    return result.stdout


def extract_lcs_length(output):
    """Extract the LCS length from the horizontal results table."""

    match = re.search(
        r"(?m)^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
        output
    )

    if match is None:
        raise ValueError("LCS length not found in results table.")

    return int(match.group(3))



def extract_mpi_result(output):
    """Extract the reconstructed LCS and its length from MPI output."""

    # The horizontal table contains the numerical LCS length.
    table_match = re.search(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*"
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
        output
    )

    if table_match is None:
        raise ValueError("LCS length not found in MPI results table.")

    lcs_length = int(table_match.group(3))

    # Use spaces and tabs only; do not consume newline characters.
    lcs_match = re.search(
        r"(?m)^LCS:[ \t]*(.*)$",
        output
    )

    if lcs_match is not None:
        return lcs_match.group(1).strip(), lcs_length

    # Support the summary output used for longer LCS sequences.
    summary_match = re.search(
        r"(?m)^LCS length:[ \t]*(\d+)"
        r"[ \t]*\(sequence not printed\)[ \t]*$",
        output
    )

    if summary_match is not None:
        printed_length = int(summary_match.group(1))

        if printed_length != lcs_length:
            raise ValueError("Inconsistent LCS lengths in MPI output.")

        return None, lcs_length

    raise ValueError("Reconstructed LCS not found in MPI output.")



def is_subsequence(candidate, sequence):
    """Verify that candidate appears in sequence in the correct order."""

    index = 0

    for char in sequence:
        if index < len(candidate) and char == candidate[index]:
            index += 1

    return index == len(candidate)


def main():

    # Verify that required programs are available.
    if not SEQUENTIAL.is_file() or not MPI_PROGRAM.is_file():
        print("Error: Sequential or MPI executable not found.")
        print("Compile both implementations first.")
        sys.exit(1)

    if shutil.which("mpirun") is None:
        print("Error: mpirun was not found.")
        sys.exit(1)

    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)

    passed = 0
    failed = 0
    total = len(TEST_CASES) * len(PROCESS_COUNTS)

    # Temporary working directory prevents correctness tests from
    # modifying the sequential and MPI performance CSV files.
    with tempfile.TemporaryDirectory() as temp_directory:

        work_directory = Path(temp_directory)
        (work_directory / "results").mkdir()

        # Start a fresh correctness report.
        with CSV_FILE.open("w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "test_id",
                "processes",
                "sequence_x_length",
                "sequence_y_length",
                "sequential_lcs_length",
                "mpi_lcs_length",
                "reconstructed_lcs",
                "status"
            ])

            print("\n========== MPI CORRECTNESS TESTS ==========\n")

            for test_id, X, Y in TEST_CASES:

                print(f"\nTest: {test_id}")

                # Obtain the reference result from sequential C.
                try:
                    sequential_output = run_program(
                        [str(SEQUENTIAL)],
                        X,
                        Y,
                        work_directory
                    )

                    expected_length = extract_lcs_length(
                        sequential_output
                    )

                except (RuntimeError, ValueError) as error:

                    print(f"[FAIL] Sequential reference: {error}")

                    for process_count in PROCESS_COUNTS:
                        writer.writerow([
                            test_id, process_count,
                            len(X), len(Y),
                            "", "", "", "FAIL"
                        ])

                        failed += 1

                    file.flush()
                    continue

                for process_count in PROCESS_COUNTS:

                    try:
                        # Run MPI using the same input sequences.
                        output = run_program(
                            [
                                "mpirun",
                                *MPI_OPTIONS,
                                "-np", str(process_count),
                                str(MPI_PROGRAM)
                            ],
                            X,
                            Y,
                            work_directory
                        )

                        lcs, mpi_length = extract_mpi_result(output)

                        # Compare MPI against the sequential reference.
                        valid = (
                            mpi_length == expected_length
                            and len(lcs) == mpi_length
                            and is_subsequence(lcs, X)
                            and is_subsequence(lcs, Y)
                        )

                        status = "PASS" if valid else "FAIL"

                    except (RuntimeError, ValueError) as error:

                        status = "FAIL"
                        lcs = ""
                        mpi_length = ""
                        print(
                            f"  [ERROR] P={process_count}: {error}"
                        )

                    writer.writerow([
                        test_id,
                        process_count,
                        len(X),
                        len(Y),
                        expected_length,
                        mpi_length,
                        lcs,
                        status
                    ])

                    file.flush()

                    if status == "PASS":
                        passed += 1

                        print(
                            f"  [PASS] Processes={process_count}"
                            f" | LCS length={mpi_length}"
                        )
                    else:
                        failed += 1

                        print(
                            f"  [FAIL] Processes={process_count}"
                        )

    # Display the final test summary.
    print("\n============================================")
    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print("============================================")

    print(f"\nCorrectness report: {CSV_FILE}")

    if failed == 0:
        print("\nAll MPI correctness tests passed.")
        sys.exit(0)

    print("\nSome MPI correctness tests failed.")
    sys.exit(1)


if __name__ == "__main__":
    main()
