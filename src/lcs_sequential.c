#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#define CSV_FILE "results/sequential.csv"

/*
 * Reads a sequence dynamically from standard input.
 * Returns NULL if reading fails.
 */
static char *read_sequence(const char *prompt)
{
    char *sequence = NULL;
    size_t capacity = 0;

    printf("%s", prompt);
    fflush(stdout);

    if (getline(&sequence, &capacity, stdin) == -1) {
        free(sequence);
        return NULL;
    }

    // Remove trailing newline characters.
    sequence[strcspn(sequence, "\r\n")] = '\0';

    return sequence;
}

/*
 * Builds the LCS score matrix using bottom-up dynamic programming.
 * Returns the allocated matrix on success, or NULL on failure.
 *
 * The matrix is stored in a 1D array to use contiguous memory.
 */
static size_t *build_score_matrix(
    const char *X,
    const char *Y,
    size_t m,
    size_t n,
    size_t *cols_out,
    double *dp_time_ms
)
{
    // Calculate dimensions: (m + 1) x (n + 1).
    if (m == SIZE_MAX || n == SIZE_MAX) {
        fprintf(stderr, "Sequence too large.\n");
        return NULL;
    }

    size_t rows = m + 1;
    size_t cols = n + 1;

    // Check for integer overflow before allocating memory.
    if (rows > SIZE_MAX / cols) {
        fprintf(stderr, "Matrix size overflow.\n");
        return NULL;
    }

    size_t cell_count = rows * cols;

    if (cell_count > SIZE_MAX / sizeof(size_t)) {
        fprintf(stderr, "Matrix allocation too large.\n");
        return NULL;
    }

    size_t *matrix = calloc(cell_count, sizeof(size_t));

    if (matrix == NULL) {
        perror("Matrix allocation");
        return NULL;
    }

    struct timespec start, end;

    // DP timing starts immediately before score matrix construction.
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        perror("clock_gettime");
        free(matrix);
        return NULL;
    }

    // Phase 1: Construct the score matrix.
    // The first row and column are initialized to zero by calloc().
    for (size_t i = 1; i <= m; i++) {

        // Cache row pointers to simplify matrix access.
        size_t *current_row = matrix + i * cols;
        const size_t *previous_row = matrix + (i - 1) * cols;

        for (size_t j = 1; j <= n; j++) {

            if (X[i - 1] == Y[j - 1]) {
                current_row[j] = previous_row[j - 1] + 1;
            }
            else {
                size_t top = previous_row[j];
                size_t left = current_row[j - 1];

                current_row[j] = (top >= left) ? top : left;
            }
        }
    }

    // DP timing ends after the last matrix cell has been computed.
    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
        perror("clock_gettime");
        free(matrix);
        return NULL;
    }

    // Convert elapsed time to milliseconds.
    *dp_time_ms =
        (double)(end.tv_sec - start.tv_sec) * 1000.0 +
        (double)(end.tv_nsec - start.tv_nsec) / 1e6;

    *cols_out = cols;

    return matrix;
}

/*
 * Reconstructs the LCS by backtracking through the score matrix.
 * Characters are inserted from right to left to preserve their order.
 */
static char *reconstruct_lcs(
    const char *X,
    const char *Y,
    size_t m,
    size_t n,
    const size_t *matrix,
    size_t cols
)
{
    size_t length = matrix[m * cols + n];

    if (length == SIZE_MAX) {
        fprintf(stderr, "LCS too large.\n");
        return NULL;
    }

    char *lcs = malloc(length + 1);

    if (lcs == NULL) {
        perror("LCS allocation");
        return NULL;
    }

    size_t i = m;
    size_t j = n;
    size_t k = length;

    // Phase 2: Trace the optimal path backwards.
    while (i > 0 && j > 0 && k > 0) {

        if (X[i - 1] == Y[j - 1]) {

            lcs[--k] = X[i - 1];

            i--;
            j--;
        }
        else if (matrix[(i - 1) * cols + j] >=
                 matrix[i * cols + (j - 1)]) {

            i--;
        }
        else {
            j--;
        }
    }

    // Ensure that all expected LCS characters were reconstructed.
    if (k != 0) {
        fprintf(stderr, "LCS reconstruction failed.\n");
        free(lcs);
        return NULL;
    }

    lcs[length] = '\0';

    return lcs;
}

/*
 * Appends one benchmark result to the CSV file.
 * Writes the header only when the file is new or empty.
 */
static int append_benchmark_result(
    size_t m,
    size_t n,
    size_t lcs_length,
    double dp_time_ms,
    double total_time_ms
)
{
    FILE *file = fopen(CSV_FILE, "a+");

    if (file == NULL) {
        perror("Opening benchmark CSV");
        return -1;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        perror("Positioning benchmark CSV");
        fclose(file);
        return -1;
    }

    long file_size = ftell(file);

    if (file_size < 0) {
        perror("Checking benchmark CSV");
        fclose(file);
        return -1;
    }

    if (file_size == 0) {
        if (fprintf(file,
                    "sequence_x_length,sequence_y_length,lcs_length,"
                    "dp_time_ms,total_time_ms\n") < 0) {
            perror("Writing CSV header");
            fclose(file);
            return -1;
        }
    }

    if (fprintf(file, "%zu,%zu,%zu,%.6f,%.6f\n",
                m, n, lcs_length, dp_time_ms, total_time_ms) < 0) {
        perror("Writing CSV result");
        fclose(file);
        return -1;
    }

    if (fclose(file) != 0) {
        perror("Closing benchmark CSV");
        return -1;
    }

    return 0;
}

/*
 * Main program: coordinates input, computation and output.
 */
int main(void)
{
    // Read the two input sequences.
    char *X = read_sequence("Enter sequence X: ");

    if (X == NULL) {
        fprintf(stderr, "Error reading sequence X.\n");
        return EXIT_FAILURE;
    }

    char *Y = read_sequence("Enter sequence Y: ");

    if (Y == NULL) {
        fprintf(stderr, "Error reading sequence Y.\n");
        free(X);
        return EXIT_FAILURE;
    }

    size_t m = strlen(X);
    size_t n = strlen(Y);

    size_t cols = 0;
    double dp_time_ms = 0.0;
    struct timespec total_start, total_end;

    // Total timing includes matrix allocation, construction and reconstruction.
    if (clock_gettime(CLOCK_MONOTONIC, &total_start) != 0) {
        perror("clock_gettime");
        free(X);
        free(Y);
        return EXIT_FAILURE;
    }

    // Phase 1: Build the score matrix (allocation is inside this function).
    size_t *matrix = build_score_matrix(
        X, Y, m, n, &cols, &dp_time_ms
    );

    if (matrix == NULL) {
        free(X);
        free(Y);
        return EXIT_FAILURE;
    }

    // Phase 2: Reconstruct the longest common subsequence.
    char *lcs = reconstruct_lcs(X, Y, m, n, matrix, cols);

    if (lcs == NULL) {
        free(matrix);
        free(X);
        free(Y);
        return EXIT_FAILURE;
    }

    // Stop total timing immediately after reconstruction.
    if (clock_gettime(CLOCK_MONOTONIC, &total_end) != 0) {
        perror("clock_gettime");
        free(lcs);
        free(matrix);
        free(X);
        free(Y);
        return EXIT_FAILURE;
    }

    double total_time_ms =
        (double)(total_end.tv_sec - total_start.tv_sec) * 1000.0 +
        (double)(total_end.tv_nsec - total_start.tv_nsec) / 1e6;

    size_t lcs_length = matrix[m * cols + n];

    // Save the measurements before displaying the results.
    if (append_benchmark_result(
            m, n, lcs_length, dp_time_ms, total_time_ms) != 0) {
        free(lcs);
        free(matrix);
        free(X);
        free(Y);
        return EXIT_FAILURE;
    }

    // Display the results in a horizontal table.
    printf("\nLCS: %s\n\n", lcs);
    printf("+----------------------+----------------------+------------+----------------+-----------------+\n");
    printf("| Sequence X length    | Sequence Y length    | LCS length | DP time (ms)   | Total time (ms) |\n");
    printf("+----------------------+----------------------+------------+----------------+-----------------+\n");
    printf("| %20zu | %20zu | %10zu | %14.6f | %15.6f |\n",
           m, n, lcs_length, dp_time_ms, total_time_ms);
    printf("+----------------------+----------------------+------------+----------------+-----------------+\n");
    printf("Results saved to: %s\n", CSV_FILE);

    // Release all dynamically allocated memory.
    free(lcs);
    free(matrix);
    free(X);
    free(Y);

    return EXIT_SUCCESS;
}
