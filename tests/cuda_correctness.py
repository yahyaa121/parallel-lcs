#!/usr/bin/env python3
"""Correctness tests for the tiled-wavefront CUDA LCS implementation.

Run from the project root:
    python3 tests/cuda_correctness.py

You can also provide a different executable path:
    python3 tests/cuda_correctness.py ./lcs_cuda

WHAT THIS SCRIPT DOES
---------------------
1. Builds short, boundary, rectangular, multi-tile and 30,000-character inputs.
2. Calculates expected lengths with an independent Python DP reference where
   practical; the identical 30,000-character case has a known expected length.
3. Runs the CUDA program once for each input pair.
4. Checks reported lengths and validates printed LCS strings. For the large
   identical-input case, the CUDA program's own subsequence validation plus a
   full-length result proves that the reconstructed LCS equals the input.
5. Writes a correctness report to results/cuda_correctness.csv.

The CUDA executable normally appends measurements to results/cuda.csv.
Each test is therefore run in a temporary working directory with its own
results/ folder. Correctness tests cannot contaminate the performance CSV.
"""

import csv
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# Find the project root from this script's location. This works even if the
# user starts the script while their current directory is not the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Correctness results are kept separate from CUDA performance measurements.
REPORT_FILE = PROJECT_ROOT / "results" / "cuda_correctness.csv"

# The benchmark and correctness tests use the same DNA alphabet and seed.
ALPHABET = "ACGT"
RANDOM_SEED = 42

# The large 30,000 x 30,000 test performs 900 million DP cell updates.
# The current GPU implementation completes it comfortably within this limit.
TEST_TIMEOUT_SECONDS = 60

# Large identical inputs let us check the full matrix without running a second
# 30,000 x 30,000 reference DP calculation in Python.
LARGE_TEST_SIZE = 30000


def make_sequence(length, generator):
    """Generate a reproducible DNA sequence containing exactly length chars.

    The random generator is passed in instead of creating a new one here.
    This allows build_test_cases() to use one seeded sequence of random
    choices, making the complete test dataset reproducible between runs.
    """
    return "".join(generator.choice(ALPHABET) for _ in range(length))


def build_test_cases():
    """Build functional tests that exercise different LCS conditions.

    The suite includes:
      - known examples and special input relationships;
      - empty inputs;
      - sizes immediately below, at and above tile boundaries;
      - rectangular matrices, where the number of tile rows and columns
        differs;
      - a 33 x 33 example that requires a 2 x 2 arrangement of 32 x 32 tiles;
      - one 30,000 x 30,000 identical-input test for large-scale validation.

    The generated sequences are deterministic because the random seed is fixed.
    Each returned item contains (name, X, Y, known_expected_length). The final
    field is None when the independent Python reference should calculate it.
    """
    generator = random.Random(RANDOM_SEED)

    # Small named examples make common algorithm cases easy to identify
    # when reading the terminal output or the CSV report.
    cases = [
        ("standard_example", "AGGTAB", "GXTXAYB"),
        ("x_is_subsequence", "ACE", "ABCDE"),
        ("y_is_subsequence", "ABCDE", "ACE"),
        ("identical_sequences", "GATTACA", "GATTACA"),
        ("no_common_characters", "AAAAAA", "CCCCCC"),
        ("repeated_characters", "AAAAAA", "AA"),
        ("tie_breaking_case", "ABCBDAB", "BDCABA"),
        ("different_short_lengths", "ACGTACGT", "GTA"),
        ("empty_x", "", "ACGT"),
        ("empty_y", "ACGT", ""),
        ("both_empty", "", ""),
    ]

    # With a tile size of 32, these lengths check partial and full tile edges.
    # For example, 31 is a partial tile, 32 fills one tile, and 33 requires
    # another tile. The same idea is tested around the 64-character boundary.
    for size in (31, 32, 33, 63, 64, 65):
        x = make_sequence(size, generator)
        y = make_sequence(size, generator)
        cases.append((f"square_{size}x{size}", x, y))

    # Rectangular inputs are important because tile-row and tile-column counts
    # are different. They can expose incorrect boundary offsets or indexing.
    rectangular_sizes = (
        (33, 65),
        (65, 33),
        (31, 65),
        (65, 31),
        (96, 33),
        (33, 96),
        (127, 129),
        (129, 97),
    )

    for x_length, y_length in rectangular_sizes:
        x = make_sequence(x_length, generator)
        y = make_sequence(y_length, generator)
        cases.append((f"rectangular_{x_length}x{y_length}", x, y))

    # Identical 33-character strings have an LCS of length 33. With 32 x 32
    # tiles, the DP matrix must cross both a horizontal and vertical tile edge.
    multi_tile_sequence = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFG"
    cases.append(("manual_multitile_33", multi_tile_sequence,
                  multi_tile_sequence))

    # Convert the existing test cases to a common four-field format. None
    # means that reference_lcs_length() should calculate the expected result.
    cases_with_expected_lengths = [
        (name, x, y, None) for name, x, y in cases
    ]

    # Large-scale test: use the same deterministic 30,000-character sequence
    # for X and Y. A sequence is always a subsequence of itself, so its LCS
    # with itself must have exactly 30,000 characters.
    #
    # We intentionally do not run reference_lcs_length() for this case: that
    # Python function would perform 900 million interpreted cell updates and
    # would measure the CPU reference implementation rather than test CUDA.
    large_sequence = make_sequence(LARGE_TEST_SIZE, generator)
    cases_with_expected_lengths.append((
        "identical_30000_large_scale",
        large_sequence,
        large_sequence,
        LARGE_TEST_SIZE,
    ))

    return cases_with_expected_lengths


def reference_lcs_length(x, y):
    """Calculate the expected LCS length using an independent CPU DP method.

    This is the reference result against which the CUDA program is checked.
    The function uses the standard LCS recurrence:

      - If the current characters match: diagonal score + 1.
      - Otherwise: maximum of the score above and the score to the left.

    Only the previous and current DP rows are stored. This is sufficient when
    we need the final length only, and it avoids allocating the full matrix.
    This implementation is intentionally separate from the CUDA executable.
    """
    # DP column zero represents comparison with an empty sequence, so it is 0.
    previous = [0] * (len(y) + 1)

    # Each character of X creates one new DP row.
    for x_character in x:
        current = [0] * (len(y) + 1)

        # column starts at 1 because column 0 is the empty-prefix base case.
        for column, y_character in enumerate(y, start=1):
            if x_character == y_character:
                # Matching characters extend the best diagonal subsequence.
                current[column] = previous[column - 1] + 1
            else:
                # Without a match, choose the better result from above or left.
                current[column] = max(previous[column], current[column - 1])

        # The new row becomes the previous row for the next X character.
        previous = current

    # The final column of the last row contains the LCS length for X and Y.
    return previous[-1]


def is_subsequence(candidate, sequence):
    """Return True if candidate appears in sequence in the same character order.

    Characters do not need to be adjacent. This verifies that the CUDA output
    is a valid subsequence of each input, not merely a string of the right size.
    The empty string is correctly treated as a subsequence of every string.
    """
    candidate_position = 0

    # Scan the input from left to right. Advance the candidate index only when
    # the next required candidate character is found.
    for character in sequence:
        if (candidate_position < len(candidate) and
                candidate[candidate_position] == character):
            candidate_position += 1

    # Every candidate character must have been matched in order.
    return candidate_position == len(candidate)


def parse_program_output(output):
    """Read the LCS result and the first three numeric table columns.

    For LCS strings of at most 256 characters, the CUDA program prints the
    complete string, for example "LCS: GTAB". For longer results, it prints
    only "LCS length: N (sequence not printed)" to avoid flooding the terminal.

    The table always contains X length, Y length and LCS length. The returned
    LCS string is None when the CUDA program intentionally suppresses it.
    """
    # First look for the complete LCS string. [ \t]* is used instead of \s*
    # so the expression cannot consume a newline when the LCS is empty.
    lcs_match = re.search(r"(?m)^LCS:[ \t]*(.*)$", output)

    if lcs_match is not None:
        lcs = lcs_match.group(1)
        printed_lcs_length = len(lcs)
    else:
        # Large results are not printed as strings by the CUDA program.
        # Read the explicit length summary instead.
        summary_match = re.search(
            r"(?m)^LCS length:[ \t]*(\d+)[ \t]+\(sequence not printed\)$",
            output,
        )
        if summary_match is None:
            raise ValueError("The program did not print a recognizable LCS result.")

        lcs = None
        printed_lcs_length = int(summary_match.group(1))

    # The table header contains words, but its data row begins with three
    # numeric columns: X length, Y length and LCS length.
    table_match = re.search(
        r"(?m)^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
        output,
    )
    if table_match is None:
        raise ValueError("The program's result table could not be parsed.")

    table_values = tuple(int(value) for value in table_match.groups())
    return lcs, printed_lcs_length, table_values


def run_one_test(executable, case_name, x, y, known_expected_length=None):
    """Run one CUDA test and compare its output with the expected LCS result.

    Each process execution is isolated in a temporary directory. The CUDA
    program writes results/cuda.csv relative to its current working directory;
    the temporary directory prevents that write from changing the real
    performance dataset in the project.
    """
    # Most cases use the independent Python DP reference. The 30,000-character
    # identical-input case supplies its mathematically known LCS length instead.
    # This avoids doing a second 900-million-cell calculation in Python.
    if known_expected_length is None:
        expected_length = reference_lcs_length(x, y)
    else:
        expected_length = known_expected_length

    # The program reads X and Y from two separate input lines. Empty sequences
    # are represented by blank lines, so this format also tests empty inputs.
    input_text = f"{x}\n{y}\n"

    with tempfile.TemporaryDirectory(prefix="lcs_cuda_test_") as temporary_dir:
        temporary_root = Path(temporary_dir)

        # The C/CUDA program expects the results directory to exist before it
        # opens results/cuda.csv. Create it inside this isolated test folder.
        (temporary_root / "results").mkdir()

        # Measure the complete test-process duration for the report. This is
        # diagnostic information only; it is NOT the CUDA DP benchmark time.
        start_time = time.perf_counter()

        try:
            completed = subprocess.run(
                [str(executable)],       # No shell: execute the program directly.
                input=input_text,        # Send both sequences through stdin.
                text=True,               # Use normal Python strings, not bytes.
                capture_output=True,     # Save stdout/stderr for validation.
                cwd=temporary_root,      # Isolate the CUDA program's CSV output.
                timeout=TEST_TIMEOUT_SECONDS,
                check=False,             # Inspect the return code ourselves.
            )
        except subprocess.TimeoutExpired:
            # A timeout means the executable did not finish within the limit.
            elapsed_time_ms = (time.perf_counter() - start_time) * 1000.0
            return {
                "test_case": case_name,
                "x_length": len(x),
                "y_length": len(y),
                "expected_lcs_length": expected_length,
                "actual_lcs_length": "",
                "status": "TIMEOUT",
                "execution_time_ms": f"{elapsed_time_ms:.3f}",
                "return_code": "",
                "details": f"Execution exceeded {TEST_TIMEOUT_SECONDS} seconds.",
            }

        elapsed_time_ms = (time.perf_counter() - start_time) * 1000.0
        actual_length = ""
        details = ""
        status = "PASS"

        # A non-zero return code means the CUDA program reported failure or
        # exited unexpectedly. Do not try to validate missing output in that case.
        if completed.returncode != 0:
            status = "FAIL"
            details = f"Program returned {completed.returncode}."
        else:
            try:
                actual_lcs, printed_lcs_length, table_values = parse_program_output(
                    completed.stdout
                )
                table_x_length, table_y_length, table_lcs_length = table_values
                actual_length = printed_lcs_length

                # First check that the lengths displayed by the CUDA program
                # correspond to the inputs supplied by this test case.
                if table_x_length != len(x) or table_y_length != len(y):
                    status = "FAIL"
                    details = (
                        "The displayed input lengths do not match the test inputs."
                    )

                # Compare the reported LCS length with the independent Python DP.
                elif table_lcs_length != expected_length:
                    status = "FAIL"
                    details = (
                        f"Displayed LCS length {table_lcs_length}; "
                        f"expected {expected_length}."
                    )

                # The program's printed LCS length must match the expected value.
                elif printed_lcs_length != expected_length:
                    status = "FAIL"
                    details = (
                        f"Printed LCS length {printed_lcs_length}; "
                        f"expected {expected_length}."
                    )

                # For small cases, the complete LCS string is printed. Check
                # its length and independently verify it is a subsequence of X
                # and Y, rather than trusting the reported number alone.
                elif actual_lcs is not None and len(actual_lcs) != expected_length:
                    status = "FAIL"
                    details = (
                        f"Printed LCS string length {len(actual_lcs)}; "
                        f"expected {expected_length}."
                    )
                elif actual_lcs is not None and not is_subsequence(actual_lcs, x):
                    status = "FAIL"
                    details = "Printed LCS is not a subsequence of X."
                elif actual_lcs is not None and not is_subsequence(actual_lcs, y):
                    status = "FAIL"
                    details = "Printed LCS is not a subsequence of Y."

                # The CUDA program suppresses strings longer than 256 characters.
                # For the large test, X and Y are identical and the expected LCS
                # length equals the full input length. The CUDA host code also
                # checks that its reconstructed string is a subsequence of both
                # inputs before returning success. A subsequence with the same
                # length as an input must be the input itself, so these checks
                # establish that the reconstructed 30,000-character LCS is X.
                elif actual_lcs is None:
                    if x != y or expected_length != len(x):
                        status = "FAIL"
                        details = (
                            "The LCS string was not printed, so this large case "
                            "cannot be independently checked from program output."
                        )
                    else:
                        details = (
                            "Large identical-input check: CUDA reconstruction "
                            "passed its subsequence checks; an LCS of full input "
                            "length must equal the original sequence."
                        )

            except ValueError as error:
                # The expected output format was missing or could not be parsed.
                status = "FAIL"
                details = str(error)

        # Include a short output excerpt for failed tests. This helps diagnose
        # errors without flooding the terminal or CSV with very long logs.
        if status != "PASS":
            program_output = completed.stdout.strip()
            program_error = completed.stderr.strip()
            if program_output:
                details += f" stdout: {program_output[:1000]}"
            if program_error:
                details += f" stderr: {program_error[:1000]}"

        return {
            "test_case": case_name,
            "x_length": len(x),
            "y_length": len(y),
            "expected_lcs_length": expected_length,
            "actual_lcs_length": actual_length,
            "status": status,
            "execution_time_ms": f"{elapsed_time_ms:.3f}",
            "return_code": completed.returncode,
            "details": details,
        }


def main():
    """Run all test cases, display a summary and write the CSV report."""
    # Accept zero or one optional argument: the CUDA executable path.
    if len(sys.argv) > 2:
        print("Usage: python3 tests/cuda_correctness.py [path/to/lcs_cuda]")
        return 2

    if len(sys.argv) == 2:
        # Convert a user-supplied relative path into an absolute path before
        # changing the program's working directory for isolated test execution.
        executable = Path(sys.argv[1]).expanduser()
        if not executable.is_absolute():
            executable = (Path.cwd() / executable).resolve()
    else:
        # Default location of the compiled executable in the project root.
        executable = PROJECT_ROOT / "lcs_cuda"

    # Check this once before starting the suite so every test does not fail with
    # the same missing-executable error.
    if not executable.is_file():
        print(f"CUDA executable not found: {executable}")
        print("Compile src/lcs_cuda.cu first, or provide the executable path.")
        return 2

    cases = build_test_cases()
    results = []

    print(f"CUDA LCS correctness tests: {len(cases)} cases")
    print(f"Executable: {executable}")
    print("-" * 76)

    # Execute cases one by one. Sequential execution avoids running many CUDA
    # processes against the same GPU at the same time, which would distort tests.
    for case_name, x, y, known_expected_length in cases:
        result = run_one_test(
            executable, case_name, x, y, known_expected_length
        )
        results.append(result)

        # Print a compact line for each case. N/A is used when no LCS was parsed.
        actual = result["actual_lcs_length"]
        actual_text = actual if actual != "" else "N/A"
        print(
            f"[{result['status']:<7}] {case_name:<27} "
            f"({len(x):>3} x {len(y):>3})  "
            f"LCS={actual_text:>3}  "
            f"{result['execution_time_ms']:>9} ms"
        )

        if result["details"]:
            print(f"          {result['details']}")

    # Ensure the report directory exists, then create a fresh correctness report.
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    field_names = [
        "test_case",
        "x_length",
        "y_length",
        "expected_lcs_length",
        "actual_lcs_length",
        "status",
        "execution_time_ms",
        "return_code",
        "details",
    ]

    # Use mode "w" because this is a report for the current test run. It does
    # not append to or overwrite results/cuda.csv, which is performance data.
    with REPORT_FILE.open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(results)

    # Count successful tests. TIMEOUT is treated as not passed, just like FAIL.
    passed = sum(result["status"] == "PASS" for result in results)
    failed = len(results) - passed

    print("-" * 76)
    print(f"Results: {passed}/{len(results)} PASS, {failed} FAIL")
    print(f"Correctness report: {REPORT_FILE.relative_to(PROJECT_ROOT)}")

    # Return 0 only if every test passed. This also makes the script suitable
    # for later automation or CI checks.
    return 0 if failed == 0 else 1


# This condition runs main() only when the file is executed directly. It allows
# individual functions to be imported elsewhere without starting the test suite.
if __name__ == "__main__":
    raise SystemExit(main())
