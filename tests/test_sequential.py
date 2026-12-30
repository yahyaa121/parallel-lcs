
from pathlib import Path
import subprocess
import re
import sys

# Locate the project directory and compiled C executable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = PROJECT_ROOT / "lcs_sequential"

# Test cases: (name, sequence X, sequence Y, expected LCS length)
TEST_CASES = [
    ("T1 - Standard", "AGGTAB", "GXTXAYB", 4),
    ("T2 - Subsequence", "ABCDE", "ACE", 3),
    ("T3 - Identical", "ABC", "ABC", 3),
    ("T4 - No common characters", "ABC", "XYZ", 0),
    ("T5 - Repeated characters", "AAAAA", "AAA", 3),
    ("T6 - Different sequences", "ABCDEF", "FBDAMN", 2),
    ("T7 - Empty X", "", "ABC", 0),
    ("T8 - Empty Y", "ABC", "", 0),
    ("T9 - Both empty", "", "", 0),
]


def is_subsequence(candidate, sequence):
    """Check whether candidate appears in sequence in the same order."""

    index = 0

    for char in sequence:
        if index < len(candidate) and char == candidate[index]:
            index += 1

    return index == len(candidate)


def run_test(name, X, Y, expected_length):
    """Execute the C program and validate its reconstructed LCS."""

    try:
        result = subprocess.run(
            [str(EXECUTABLE)],
            input=f"{X}\n{Y}\n",
            text=True,
            capture_output=True,
            cwd=PROJECT_ROOT,
            timeout=30
        )

    except subprocess.TimeoutExpired:
        print(f"[FAIL] {name}: execution timed out")
        return False

    if result.returncode != 0:
        print(f"[FAIL] {name}: program returned an error")
        print(result.stderr)
        return False

    # Extract the reconstructed LCS from terminal output.
    match = re.search(
        r"(?m)^LCS[ \t]*:[ \t]*(.*)$",
        result.stdout
    )

    if match is None:
        print(f"[FAIL] {name}: LCS result not found in output")
        return False

    lcs = match.group(1).strip()

    # Validate the reconstructed subsequence.
    valid = (
        len(lcs) == expected_length
        and is_subsequence(lcs, X)
        and is_subsequence(lcs, Y)
    )

    if valid:
        print(
            f"[PASS] {name:<25} "
            f"LCS='{lcs}' | Length={len(lcs)}"
        )
        return True

    print(
        f"[FAIL] {name}: "
        f"LCS='{lcs}', expected length={expected_length}"
    )

    return False


def main():
    if not EXECUTABLE.is_file():
        print("Error: lcs_sequential executable not found.")
        print("Compile the C program before running the tests.")
        sys.exit(1)

    print("\n========== SEQUENTIAL LCS TESTS ==========\n")

    passed = 0

    for test in TEST_CASES:
        if run_test(*test):
            passed += 1

    total = len(TEST_CASES)
    failed = total - passed

    print("\n==========================================")
    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")
    print("==========================================")

    if failed == 0:
        print("\nAll sequential LCS tests passed.")
        sys.exit(0)

    print("\nSome tests failed.")
    sys.exit(1)


if __name__ == "__main__":
    main()
