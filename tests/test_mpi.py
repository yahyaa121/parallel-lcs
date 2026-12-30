from pathlib import Path
import re
import subprocess
import tempfile
import sys

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENTIAL = PROJECT_ROOT / "lcs_sequential"
MPI_PROGRAM = PROJECT_ROOT / "lcs_mpi"

PROCESS_COUNTS = [1, 2, 4]

# Inputs are designed to exercise different tile boundaries.
TEST_CASES = [
    ("Standard", "AGGTAB", "GXTXAYB"),

    ("Boundary 31", "A" * 31, "A" * 31),
    ("Boundary 32", "A" * 32, "A" * 32),
    ("Boundary 33", "A" * 33, "A" * 33),

    ("Boundary 63", "A" * 63, "A" * 63),
    ("Boundary 64", "A" * 64, "A" * 64),
    ("Boundary 65", "A" * 65, "A" * 65),

    ("Cross-tile", "A" * 40 + "B" * 40,
     "A" * 20 + "C" * 20 + "B" * 40),

    ("Rectangular", "A" * 30 + "B" * 35,
     "A" * 15 + "C" * 5 + "B" * 15),

    ("Empty X", "", "ABC"),
    ("Empty Y", "ABC", ""),
    ("No common characters", "ABC", "XYZ"),
]


def run_program(command, X, Y, working_directory):
    """Execute a program with the two sequences as input."""

    result = subprocess.run(
        command,
        input=f"{X}\n{Y}\n",
        capture_output=True,
        text=True,
        cwd=working_directory,
        timeout=60
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Program execution failed:\n{result.stderr}"
        )

    return result.stdout


def is_subsequence(candidate, sequence):
    """Check whether candidate appears in sequence in the same order."""

    index = 0

    for char in sequence:
        if index < len(candidate) and char == candidate[index]:
            index += 1

    return index == len(candidate)


def get_sequential_length(output):
    """Extract the LCS length from the sequential result table."""

    match = re.search(
        r"(?m)^\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)\s*\|",
        output
    )

    if match is None:
        raise ValueError(
            f"Sequential LCS length not found.\nOutput:\n{output}"
        )

    return int(match.group(1))


def get_mpi_result(output):
    """Extract the LCS and its length from the MPI output."""

    lcs_match = re.search(r"(?m)^LCS:[ \t]*(.*)$", output)

    # Extract the numerical row from the horizontal result table.
    table_match = re.search(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*"
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
        output
    )

    if lcs_match is None or table_match is None:
        raise ValueError("MPI results could not be extracted.")

    lcs = lcs_match.group(1).strip()
    lcs_length = int(table_match.group(3))

    return lcs, lcs_length


def main():

    if not SEQUENTIAL.is_file() or not MPI_PROGRAM.is_file():
        print("Error: Compile both programs first.")
        sys.exit(1)

    passed = 0
    failed = 0
    total = len(TEST_CASES) * len(PROCESS_COUNTS)

    print("\n========== MPI CORRECTNESS TESTS ==========\n")

    # Use a temporary directory so correctness tests do not pollute CSV files.
    with tempfile.TemporaryDirectory() as temp_directory:

        work_directory = Path(temp_directory)
        (work_directory / "results").mkdir()

        for name, X, Y in TEST_CASES:

            try:
                # Obtain the reference LCS length from the sequential program.
                sequential_output = run_program(
                    [str(SEQUENTIAL)], X, Y, work_directory
                )

                expected_length = get_sequential_length(
                    sequential_output
                )

                for process_count in PROCESS_COUNTS:

                    output = run_program(
                        ["mpirun", "-np", str(process_count),
                         str(MPI_PROGRAM)],
                        X, Y, work_directory
                    )

                    lcs, mpi_length = get_mpi_result(output)

                    # Validate optimal length and subsequence correctness.
                    valid = (
                        mpi_length == expected_length
                        and len(lcs) == mpi_length
                        and is_subsequence(lcs, X)
                        and is_subsequence(lcs, Y)
                    )

                    if valid:
                        passed += 1
                        print(
                            f"[PASS] {name:<24} "
                            f"Processes={process_count}"
                        )
                    else:
                        failed += 1
                        print(
                            f"[FAIL] {name:<24} "
                            f"Processes={process_count} "
                            f"(MPI={mpi_length}, "
                            f"Sequential={expected_length})"
                        )

            except (RuntimeError, ValueError,
                    subprocess.TimeoutExpired) as error:

                failed += len(PROCESS_COUNTS)
                print(f"[FAIL] {name}: {error}")

    print("\n============================================")
    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print("============================================")

    if failed == 0:
        print("\nAll MPI correctness tests passed.")
        sys.exit(0)

    print("\nSome MPI correctness tests failed.")
    sys.exit(1)


if __name__ == "__main__":
    main()
