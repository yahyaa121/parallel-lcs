#include <cuda_runtime.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>

#include "lcs_cuda.h"
#include "lcs_cuda_kernel.cuh"

/* ---------------------------- Host helpers ---------------------------- */

/* Print a CUDA error and identify the operation that failed. */
static int check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error during %s: %s\n",
                operation, cudaGetErrorString(status));
        return 0;
    }
    return 1;
}

static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec) * 1000.0 +
           (double)(end.tv_nsec - start.tv_nsec) / 1000000.0;
}

/* Read a complete line. The caller is responsible for freeing the result. */
static char *read_sequence(const char *prompt)
{
    char *sequence = NULL;
    size_t capacity = 0;
    ssize_t length;

    printf("%s\n", prompt);
    fflush(stdout);

    length = getline(&sequence, &capacity, stdin);
    if (length == -1) {
        free(sequence);
        return NULL;
    }

    /* Remove the newline characters added by the terminal. */
    while (length > 0 &&
           (sequence[length - 1] == '\n' || sequence[length - 1] == '\r')) {
        sequence[--length] = '\0';
    }
    return sequence;
}

/* ------------------------ LCS reconstruction ------------------------- */

/* Rebuild the LCS on the CPU using the directions produced by the GPU. */
static char *reconstruct_lcs(const char *X, size_t m, size_t n,
                             const unsigned char *trace,
                             unsigned int lcs_length)
{
    char *lcs = (char *)malloc((size_t)lcs_length + 1);
    size_t i = m, j = n, output_index = lcs_length;

    if (lcs == NULL) {
        perror("LCS allocation");
        return NULL;
    }

    /* Start at the bottom-right cell and follow the recorded directions. */
    while (i > 0 && j > 0) {
        const unsigned char direction = trace[(i - 1) * n + (j - 1)];

        if (direction == TRACE_DIAGONAL) {
            if (output_index == 0) {
                fprintf(stderr, "Invalid traceback: too many diagonal moves.\n");
                free(lcs);
                return NULL;
            }
            lcs[--output_index] = X[i - 1];
            --i;
            --j;
        }
        else if (direction == TRACE_UP) --i;
        else if (direction == TRACE_LEFT) --j;
        else {
            fprintf(stderr, "Invalid or missing traceback direction.\n");
            free(lcs);
            return NULL;
        }
    }

    if (output_index != 0) {
        fprintf(stderr, "Traceback did not produce the expected LCS length.\n");
        free(lcs);
        return NULL;
    }

    lcs[lcs_length] = '\0';
    return lcs;
}

/* Confirm that candidate appears in sequence without changing its order. */
static int is_subsequence(const char *candidate, const char *sequence)
{
    size_t candidate_index = 0;
    for (size_t i = 0; sequence[i] != '\0'; ++i) {
        if (candidate[candidate_index] == sequence[i]) ++candidate_index;
        if (candidate[candidate_index] == '\0') return 1;
    }
    return candidate[candidate_index] == '\0';
}

/* Append one successful execution to the separate CUDA results file. */
static int append_benchmark_result(size_t m, size_t n,
                                  unsigned int lcs_length,
                                  double dp_time_ms, double total_time_ms)
{
    FILE *file = fopen(CSV_FILE, "a+");
    long file_size;

    if (file == NULL) {
        perror("Opening CUDA benchmark CSV");
        return 0;
    }

    if (fseek(file, 0, SEEK_END) != 0 || (file_size = ftell(file)) < 0) {
        perror("Checking CUDA benchmark CSV");
        fclose(file);
        return 0;
    }

    if (file_size == 0) {
        fprintf(file, "sequence_x_length,sequence_y_length,lcs_length,"
                      "tile_size,threads_per_block,dp_time_ms,total_time_ms\n");
    }

    fprintf(file, "%zu,%zu,%u,%d,%d,%.6f,%.6f\n",
            m, n, lcs_length, TILE_SIZE, THREADS_PER_BLOCK,
            dp_time_ms, total_time_ms);

    if (fclose(file) != 0) {
        perror("Closing CUDA benchmark CSV");
        return 0;
    }
    return 1;
}

/* ------------------------- Main CUDA workflow ------------------------- */

/*
 * Run the GPU computation and rebuild the result on the CPU.
 * Input, terminal output, and CSV writing are outside the measured interval.
 */
static int run_lcs_cuda(const char *X, const char *Y, char **lcs_result,
                        unsigned int *lcs_length_result,
                        double *dp_time_ms_result, double *total_time_ms_result)
{
    const size_t m = strlen(X);
    const size_t n = strlen(Y);
    size_t tile_rows, tile_cols, diagonal_count, max_diagonal_tiles, trace_cells;

    char *device_X = NULL, *device_Y = NULL;
    unsigned char *device_trace = NULL, *host_trace = NULL;
    TileBoundary *boundary_a = NULL, *boundary_b = NULL;
    TileBoundary *previous, *current;
    cudaEvent_t dp_start = NULL, dp_stop = NULL;
    cudaDeviceProp properties;
    int device_id;
    unsigned int lcs_length = 0;
    char *lcs = NULL;
    int success = 0;
    struct timespec total_start, total_end;

    *lcs_result = NULL;
    *lcs_length_result = 0;
    *dp_time_ms_result = 0.0;
    *total_time_ms_result = 0.0;

    /* The score type is unsigned int, so the LCS length must fit in it. */
    if ((m < n ? m : n) > UINT_MAX || m == SIZE_MAX || n == SIZE_MAX) {
        fprintf(stderr, "Input is too large for this implementation.\n");
        return 0;
    }

    /* Initialize the CUDA context before measuring the algorithm. */
    if (!check_cuda(cudaFree(NULL), "initializing CUDA") ||
        !check_cuda(cudaGetDevice(&device_id), "getting CUDA device") ||
        !check_cuda(cudaGetDeviceProperties(&properties, device_id),
                    "getting CUDA device properties")) {
        return 0;
    }

    if (properties.warpSize != THREADS_PER_BLOCK ||
        THREADS_PER_BLOCK > properties.maxThreadsPerBlock) {
        fprintf(stderr, "This implementation requires a 32-thread warp.\n");
        return 0;
    }

    /* Check that the shared-memory score tile fits on the selected GPU. */
    if ((size_t)(TILE_SIZE + 1) * (size_t)(TILE_SIZE + 1) *
        sizeof(unsigned int) > properties.sharedMemPerBlock) {
        fprintf(stderr, "TILE_SIZE exceeds the available shared memory.\n");
        return 0;
    }

    if (clock_gettime(CLOCK_MONOTONIC, &total_start) != 0) {
        perror("Starting total timer");
        return 0;
    }

    /* An empty input has an empty LCS and needs no GPU matrix computation. */
    if (m == 0 || n == 0) {
        lcs = (char *)malloc(1);
        if (lcs == NULL) {
            perror("Empty LCS allocation");
            return 0;
        }
        lcs[0] = '\0';
        if (clock_gettime(CLOCK_MONOTONIC, &total_end) != 0) {
            perror("Stopping total timer");
            free(lcs);
            return 0;
        }
        *lcs_result = lcs;
        *total_time_ms_result = elapsed_ms(total_start, total_end);
        return 1;
    }

    /* Check the size of the m*n traceback array before allocating it. */
    if (m > SIZE_MAX / n) {
        fprintf(stderr, "Traceback array size overflow.\n");
        return 0;
    }
    trace_cells = m * n;

    tile_rows = m / TILE_SIZE + (m % TILE_SIZE != 0);
    tile_cols = n / TILE_SIZE + (n % TILE_SIZE != 0);
    if (tile_rows > SIZE_MAX - tile_cols + 1) {
        fprintf(stderr, "Tile anti-diagonal count overflow.\n");
        return 0;
    }
    diagonal_count = tile_rows + tile_cols - 1;
    max_diagonal_tiles = (tile_rows < tile_cols) ? tile_rows : tile_cols;

    if (max_diagonal_tiles > SIZE_MAX / sizeof(TileBoundary) ||
        max_diagonal_tiles > (size_t)properties.maxGridSize[0]) {
        fprintf(stderr, "Tile-boundary allocation or CUDA grid is too large.\n");
        return 0;
    }

    /* Host copy of the directions is needed for CPU traceback. */
    host_trace = (unsigned char *)malloc(trace_cells);
    if (host_trace == NULL) {
        perror("Host traceback allocation");
        goto cleanup;
    }

    /* Allocate input, traceback, and two alternating boundary buffers on GPU. */
    if (!check_cuda(cudaMalloc((void **)&device_X, m + 1), "allocating X") ||
        !check_cuda(cudaMalloc((void **)&device_Y, n + 1), "allocating Y") ||
        !check_cuda(cudaMalloc((void **)&device_trace, trace_cells),
                    "allocating traceback") ||
        !check_cuda(cudaMalloc((void **)&boundary_a,
                               max_diagonal_tiles * sizeof(TileBoundary)),
                    "allocating boundary buffer A") ||
        !check_cuda(cudaMalloc((void **)&boundary_b,
                               max_diagonal_tiles * sizeof(TileBoundary)),
                    "allocating boundary buffer B")) {
        goto cleanup;
    }

    if (!check_cuda(cudaMemcpy(device_X, X, m + 1, cudaMemcpyHostToDevice),
                    "copying X to GPU") ||
        !check_cuda(cudaMemcpy(device_Y, Y, n + 1, cudaMemcpyHostToDevice),
                    "copying Y to GPU")) {
        goto cleanup;
    }

    if (!check_cuda(cudaEventCreate(&dp_start), "creating DP start event") ||
        !check_cuda(cudaEventCreate(&dp_stop), "creating DP stop event") ||
        !check_cuda(cudaEventRecord(dp_start), "starting DP timer")) {
        goto cleanup;
    }

    previous = boundary_a;
    current = boundary_b;

    /* Process global tile anti-diagonals from top-left to bottom-right. */
    for (size_t d = 0; d < diagonal_count; ++d) {
        const size_t first_row = (d >= tile_cols) ? d - tile_cols + 1 : 0;
        const size_t last_row = (d < tile_rows) ? d : tile_rows - 1;
        const size_t tile_count = last_row - first_row + 1;

        /* Each block computes one tile on this anti-diagonal. */
        compute_tile_diagonal_kernel<<<(unsigned int)tile_count,
                                       THREADS_PER_BLOCK>>>(
            device_X, device_Y, m, n, tile_cols, d, first_row, tile_count,
            previous, current, device_trace);

        if (!check_cuda(cudaGetLastError(), "launching tile kernel")) goto cleanup;

        /* The next kernel launch reads the boundaries written by this launch. */
        TileBoundary *temporary = previous;
        previous = current;
        current = temporary;
    }

    /* Wait for all kernels and get the GPU time for score computation. */
    if (!check_cuda(cudaEventRecord(dp_stop), "stopping DP timer") ||
        !check_cuda(cudaEventSynchronize(dp_stop), "waiting for DP kernels")) {
        goto cleanup;
    }

    {
        float gpu_time_ms = 0.0f;
        if (!check_cuda(cudaEventElapsedTime(&gpu_time_ms, dp_start, dp_stop),
                        "measuring DP time")) {
            goto cleanup;
        }
        *dp_time_ms_result = (double)gpu_time_ms;
    }

    /* The last wavefront has one tile: its bottom-right value is the LCS length. */
    {
        const size_t last_tile_width = n - (tile_cols - 1) * TILE_SIZE;
        if (!check_cuda(cudaMemcpy(&lcs_length,
                                   &previous[0].bottom[last_tile_width],
                                   sizeof(unsigned int), cudaMemcpyDeviceToHost),
                        "copying LCS length to CPU")) {
            goto cleanup;
        }
    }

    if (!check_cuda(cudaMemcpy(host_trace, device_trace, trace_cells,
                               cudaMemcpyDeviceToHost),
                    "copying traceback to CPU")) {
        goto cleanup;
    }

    lcs = reconstruct_lcs(X, m, n, host_trace, lcs_length);
    if (lcs == NULL) goto cleanup;

    if (clock_gettime(CLOCK_MONOTONIC, &total_end) != 0) {
        perror("Stopping total timer");
        goto cleanup;
    }
    *total_time_ms_result = elapsed_ms(total_start, total_end);

    if (!is_subsequence(lcs, X) || !is_subsequence(lcs, Y)) {
        fprintf(stderr, "Reconstructed LCS is not a subsequence of both inputs.\n");
        goto cleanup;
    }

    *lcs_result = lcs;       /* The caller now owns this allocated string. */
    *lcs_length_result = lcs_length;
    lcs = NULL;
    success = 1;

cleanup:
    /* Free all temporary host and GPU memory, including after an error. */
    free(lcs);
    free(host_trace);
    if (device_X != NULL) cudaFree(device_X);
    if (device_Y != NULL) cudaFree(device_Y);
    if (device_trace != NULL) cudaFree(device_trace);
    if (boundary_a != NULL) cudaFree(boundary_a);
    if (boundary_b != NULL) cudaFree(boundary_b);
    if (dp_start != NULL) cudaEventDestroy(dp_start);
    if (dp_stop != NULL) cudaEventDestroy(dp_stop);

    return success;
}

/* -------------------------------- main -------------------------------- */

int main(void)
{
    char *X = NULL, *Y = NULL, *lcs = NULL;
    unsigned int lcs_length = 0;
    double dp_time_ms = 0.0, total_time_ms = 0.0;
    int exit_status = EXIT_FAILURE;

    X = read_sequence("Enter sequence X:");
    if (X == NULL) {
        fprintf(stderr, "Error reading sequence X.\n");
        goto cleanup;
    }

    Y = read_sequence("Enter sequence Y:");
    if (Y == NULL) {
        fprintf(stderr, "Error reading sequence Y.\n");
        goto cleanup;
    }

    if (!run_lcs_cuda(X, Y, &lcs, &lcs_length, &dp_time_ms, &total_time_ms)) {
        goto cleanup;
    }

    if (lcs_length <= 256) {
        printf("\nLCS: %s\n\n", lcs);
    }
    else {
        printf("\nLCS length: %u (sequence not printed)\n\n", lcs_length);
    }

    /* Display CUDA results using the same horizontal table style as MPI. */
    printf("+----------------------+----------------------+------------------+------------+---------------+----------------+-----------------+\n");
    printf("| Sequence X length    | Sequence Y length    | LCS length       | Tile size  | Threads/block | DP time (ms)   | Total time (ms) |\n");
    printf("+----------------------+----------------------+------------------+------------+---------------+----------------+-----------------+\n");
    printf("| %20zu | %20zu | %16u | %10d | %13d | %14.6f | %15.6f |\n",
           strlen(X), strlen(Y), lcs_length, TILE_SIZE, THREADS_PER_BLOCK,
           dp_time_ms, total_time_ms);
    printf("+----------------------+----------------------+------------------+------------+---------------+----------------+-----------------+\n");

    if (!append_benchmark_result(strlen(X), strlen(Y), lcs_length,
                                 dp_time_ms, total_time_ms)) {
        goto cleanup;
    }

    printf("Results saved to: %s\n", CSV_FILE);
    exit_status = EXIT_SUCCESS;

cleanup:
    free(X);
    free(Y);
    free(lcs);
    return exit_status;
}
