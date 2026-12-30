#define _POSIX_C_SOURCE 200809L

#include "lcs_mpi.h"

#include <mpi.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Read a sequence dynamically. Only rank 0 calls this function. */
char *read_sequence(const char *prompt)
{
    char *sequence = NULL;
    size_t capacity = 0;

    /* stderr keeps the prompt visible before getline waits for user input. */
    fprintf(stderr, "%s\n", prompt);
    fflush(stderr);

    if (getline(&sequence, &capacity, stdin) == -1) {
        free(sequence);
        return NULL;
    }

    sequence[strcspn(sequence, "\r\n")] = '\0';
    return sequence;
}

/* Stop every process if one rank cannot continue safely. */
void abort_mpi(int rank, const char *message)
{
    fprintf(stderr, "Rank %d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}

/* Check an MPI call and report which operation failed. */
void check_mpi(int result, int rank, const char *operation)
{
    if (result != MPI_SUCCESS) {
        fprintf(stderr, "Rank %d: MPI operation failed: %s\n",
                rank, operation);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        exit(EXIT_FAILURE);
    }
}

/* Allocate zero-initialized memory after checking for size overflow. */
void *checked_calloc(size_t count, size_t element_size,
                    int rank, const char *description)
{
    /* Keep a valid pointer even when a logical array has zero elements. */
    if (count == 0) {
        count = 1;
    }

    if (element_size == 0 || count > SIZE_MAX / element_size) {
        abort_mpi(rank, "Allocation size overflow.");
    }

    void *memory = calloc(count, element_size);
    if (memory == NULL) {
        fprintf(stderr, "Rank %d: cannot allocate %s.\n",
                rank, description);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        exit(EXIT_FAILURE);
    }

    return memory;
}

/* Convert an MPI_Wtime() interval from seconds into milliseconds. */
double elapsed_ms(double start, double end)
{
    return (end - start) * 1000.0;
}

/*
 * Prepare MPI_Allgatherv and MPI_Gatherv counts/displacements for one
 * tile anti-diagonal. Each process owns positions rank, rank+P, rank+2P, ...
 * MPI counts and displacements are int values, so their limits are checked.
 */
void build_collective_layout(size_t diagonal_tile_count,
                             int process_count,
                             int *boundary_counts,
                             int *boundary_displacements,
                             int *trace_counts,
                             int *trace_displacements,
                             int rank)
{
    size_t boundary_offset = 0;
    size_t trace_offset = 0;

    for (int process = 0; process < process_count; process++) {
        size_t owned_tiles = 0;

        if ((size_t)process < diagonal_tile_count) {
            owned_tiles = 1 +
                (diagonal_tile_count - 1 - (size_t)process) /
                (size_t)process_count;
        }

        if (owned_tiles > SIZE_MAX / sizeof(TileBoundary) ||
            owned_tiles > SIZE_MAX / TILE_AREA) {
            abort_mpi(rank, "MPI communication size overflow.");
        }

        size_t boundary_bytes = owned_tiles * sizeof(TileBoundary);
        size_t trace_bytes = owned_tiles * TILE_AREA;

        if (boundary_bytes > (size_t)INT_MAX ||
            trace_bytes > (size_t)INT_MAX ||
            boundary_offset > (size_t)INT_MAX - boundary_bytes ||
            trace_offset > (size_t)INT_MAX - trace_bytes) {
            abort_mpi(rank, "MPI message exceeds the supported count range.");
        }

        boundary_counts[process] = (int)boundary_bytes;
        boundary_displacements[process] = (int)boundary_offset;
        trace_counts[process] = (int)trace_bytes;
        trace_displacements[process] = (int)trace_offset;

        boundary_offset += boundary_bytes;
        trace_offset += trace_bytes;
    }
}

/* Append one completed MPI execution to results/mpi.csv. Rank 0 calls this. */
int append_benchmark_result(size_t m, size_t n,
                            size_t lcs_length, int process_count,
                            double dp_time_ms, double total_time_ms)
{
    FILE *file = fopen(CSV_FILE, "a+");
    if (file == NULL) {
        perror("Opening MPI benchmark CSV");
        return -1;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        perror("Positioning MPI benchmark CSV");
        fclose(file);
        return -1;
    }

    long file_size = ftell(file);
    if (file_size < 0) {
        perror("Reading MPI benchmark CSV size");
        fclose(file);
        return -1;
    }

    /* Write the header only when the CSV is new or empty. */
    if (file_size == 0) {
        if (fprintf(file,
                    "sequence_x_length,sequence_y_length,lcs_length,"
                    "processes,tile_size,dp_time_ms,total_time_ms\n") < 0) {
            perror("Writing MPI CSV header");
            fclose(file);
            return -1;
        }
    }

    if (fprintf(file, "%zu,%zu,%zu,%d,%d,%.6f,%.6f\n",
                m, n, lcs_length, process_count, TILE_SIZE,
                dp_time_ms, total_time_ms) < 0) {
        perror("Writing MPI CSV result");
        fclose(file);
        return -1;
    }

    if (fclose(file) != 0) {
        perror("Closing MPI benchmark CSV");
        return -1;
    }

    return 0;
}
