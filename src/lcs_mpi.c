#include "lcs_mpi.h"

#include <mpi.h>

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char *argv[])
{
    int rank;
    int process_count;

    /* Every process joins the same MPI communicator. */
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI initialization failed.\n");
        return EXIT_FAILURE;
    }

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &process_count);

    char *X = NULL;
    char *Y = NULL;
    unsigned long long lengths[2] = {0, 0};

    /* Rank 0 reads the sequences. Other ranks receive them later. */
    if (rank == 0) {
        X = read_sequence("Enter sequence X:");
        Y = read_sequence("Enter sequence Y:");

        if (X == NULL || Y == NULL) {
            free(X);
            free(Y);
            abort_mpi(rank, "Error reading input sequences.");
        }

        size_t m_input = strlen(X);
        size_t n_input = strlen(Y);

        /* MPI_Bcast uses int counts in this implementation. */
        if (m_input >= (size_t)INT_MAX || n_input >= (size_t)INT_MAX) {
            free(X);
            free(Y);
            abort_mpi(rank, "Input sequence is too long for this MPI version.");
        }

        lengths[0] = (unsigned long long)m_input;
        lengths[1] = (unsigned long long)n_input;
    }

    /* First distribute the input lengths so all ranks know buffer sizes. */
    check_mpi(MPI_Bcast(lengths, 2, MPI_UNSIGNED_LONG_LONG, 0,
                        MPI_COMM_WORLD), rank, "MPI_Bcast(lengths)");

    if (lengths[0] > (unsigned long long)SIZE_MAX ||
        lengths[1] > (unsigned long long)SIZE_MAX) {
        abort_mpi(rank, "Input length exceeds the local address space.");
    }

    size_t m = (size_t)lengths[0];
    size_t n = (size_t)lengths[1];

    /*
     * TOTAL TIMING START
     *
     * Input reading is excluded. The timer starts after rank 0 has read the
     * input and all processes know the lengths. It includes input-buffer
     * allocation on non-root ranks, sequence broadcasts, working-memory
     * allocation, tiled DP and communication, and rank 0 reconstruction.
     */
    check_mpi(MPI_Barrier(MPI_COMM_WORLD), rank,
              "MPI_Barrier(before total timing)");
    double total_start = MPI_Wtime();

    /* Non-root processes allocate buffers before receiving the sequences. */
    if (rank != 0) {
        X = malloc(m + 1);
        Y = malloc(n + 1);
    }

    if (X == NULL || Y == NULL) {
        abort_mpi(rank, "Cannot allocate input sequences.");
    }

    /* Broadcast the actual sequence characters to all processes. */
    check_mpi(MPI_Bcast(X, (int)m + 1, MPI_CHAR, 0, MPI_COMM_WORLD),
              rank, "MPI_Bcast(X)");
    check_mpi(MPI_Bcast(Y, (int)n + 1, MPI_CHAR, 0, MPI_COMM_WORLD),
              rank, "MPI_Bcast(Y)");

    /* Determine the number of tiles in each matrix dimension. */
    size_t tile_rows = m / TILE_SIZE + (m % TILE_SIZE != 0);
    size_t tile_cols = n / TILE_SIZE + (n % TILE_SIZE != 0);

    /* A tile anti-diagonal cannot contain more than min(tile_rows, tile_cols). */
    size_t max_diagonal_tiles =
        tile_rows < tile_cols ? tile_rows : tile_cols;
    size_t buffer_tiles = max_diagonal_tiles == 0 ? 1 : max_diagonal_tiles;

    if (buffer_tiles > SIZE_MAX / sizeof(TileBoundary) ||
        buffer_tiles > SIZE_MAX / TILE_AREA) {
        abort_mpi(rank, "Tile buffer size overflow.");
    }

    /* Rank 0 needs one traceback direction for every input cell. */
    if (m != 0 && n > SIZE_MAX / m) {
        abort_mpi(rank, "Traceback array size overflow.");
    }
    size_t trace_cells = m * n;

    /* Allocate count/displacement arrays used by variable-size collectives. */
    int *boundary_counts = checked_calloc(
        (size_t)process_count, sizeof(int), rank, "boundary counts");
    int *boundary_displacements = checked_calloc(
        (size_t)process_count, sizeof(int), rank, "boundary displacements");
    int *trace_counts = checked_calloc(
        (size_t)process_count, sizeof(int), rank, "trace counts");
    int *trace_displacements = checked_calloc(
        (size_t)process_count, sizeof(int), rank, "trace displacements");

    /*
     * Each process keeps only the boundary data for the previous/current
     * tile anti-diagonals. Rank 0 additionally gathers traceback directions.
     */
    TileBoundary *previous_diagonal = checked_calloc(
        buffer_tiles, sizeof(TileBoundary), rank, "previous tile diagonal");
    TileBoundary *current_diagonal = checked_calloc(
        buffer_tiles, sizeof(TileBoundary), rank, "current tile diagonal");
    TileBoundary *send_boundaries = checked_calloc(
        buffer_tiles, sizeof(TileBoundary), rank, "tile boundary send buffer");
    TileBoundary *received_boundaries = checked_calloc(
        buffer_tiles, sizeof(TileBoundary), rank, "tile boundary receive buffer");

    /* Each local tile contributes TILE_SIZE*TILE_SIZE direction bytes. */
    uint8_t *send_trace = checked_calloc(
        buffer_tiles * TILE_AREA, sizeof(uint8_t), rank, "trace send buffer");
    uint8_t *received_trace = NULL;
    uint8_t *global_trace = NULL;

    if (rank == 0) {
        received_trace = checked_calloc(
            buffer_tiles * TILE_AREA, sizeof(uint8_t),
            rank, "trace receive buffer");
        global_trace = checked_calloc(
            trace_cells, sizeof(uint8_t), rank, "global traceback directions");
    }

    /* Align all ranks before measuring the tiled DP work. */
    check_mpi(MPI_Barrier(MPI_COMM_WORLD), rank,
              "MPI_Barrier(before DP timing)");

    /* Sum only tile computation and the boundary exchange it depends on. */
    double local_dp_ms = 0.0;
    size_t lcs_length = 0;

    /* If either input is empty, there are no tiles and the LCS is empty. */
    if (tile_rows > 0 && tile_cols > 0) {
        size_t diagonal_count = tile_rows + tile_cols - 1;

        /* Process tile anti-diagonals in dependency order. */
        for (size_t diagonal = 0; diagonal < diagonal_count; diagonal++) {
            double diagonal_dp_start = MPI_Wtime();

            size_t first_tile_row = diagonal >= tile_cols
                ? diagonal - tile_cols + 1 : 0;
            size_t last_tile_row = diagonal < tile_rows
                ? diagonal : tile_rows - 1;
            size_t diagonal_tile_count =
                last_tile_row - first_tile_row + 1;

            /* Find the first row index of the previous tile anti-diagonal. */
            size_t previous_diagonal_number = diagonal == 0 ? 0 : diagonal - 1;
            size_t previous_first_row = previous_diagonal_number >= tile_cols
                ? previous_diagonal_number - tile_cols + 1 : 0;

            /* Prepare each process's message sizes for this diagonal. */
            build_collective_layout(
                diagonal_tile_count, process_count,
                boundary_counts, boundary_displacements,
                trace_counts, trace_displacements, rank);

            /* Round-robin assignment: rank, rank+P, rank+2P, ... */
            size_t local_tile_count = 0;
            if ((size_t)rank < diagonal_tile_count) {
                local_tile_count = 1 +
                    (diagonal_tile_count - 1 - (size_t)rank) /
                    (size_t)process_count;
            }

            memset(send_boundaries, 0,
                   local_tile_count * sizeof(TileBoundary));
            memset(send_trace, 0, local_tile_count * TILE_AREA);

            /* Compute every tile assigned to this process on this diagonal. */
            size_t local_index = 0;

            for (size_t position = (size_t)rank;
                 position < diagonal_tile_count;
                 position += (size_t)process_count) {

                size_t tile_row = first_tile_row + position;
                size_t tile_col = diagonal - tile_row;
                size_t row_start = tile_row * TILE_SIZE;
                size_t col_start = tile_col * TILE_SIZE;

                /* Edge tiles may be smaller than TILE_SIZE. */
                size_t height = m - row_start < TILE_SIZE
                    ? m - row_start : TILE_SIZE;
                size_t width = n - col_start < TILE_SIZE
                    ? n - col_start : TILE_SIZE;

                /* Extra row and column hold the incoming tile boundaries. */
                size_t tile[TILE_SIZE + 1][TILE_SIZE + 1] = {{0}};

                /* Copy the bottom edge of the tile directly above, if present. */
                if (tile_row > 0) {
                    size_t top_position = tile_row - 1 - previous_first_row;
                    for (size_t j = 0; j <= width; j++) {
                        tile[0][j] = previous_diagonal[top_position].bottom[j];
                    }
                }

                /* Copy the right edge of the tile directly to the left, if present. */
                if (tile_col > 0) {
                    size_t left_position = tile_row - previous_first_row;
                    for (size_t i = 0; i <= height; i++) {
                        tile[i][0] = previous_diagonal[left_position].right[i];
                    }
                }

                /* Compute scores and record the local traceback directions. */
                uint8_t *tile_trace = send_trace + local_index * TILE_AREA;
                compute_tile(X, Y, tile, row_start, col_start,
                             height, width, tile_trace);

                /* Save outgoing bottom and right edges for dependent tiles. */
                for (size_t j = 0; j <= width; j++) {
                    send_boundaries[local_index].bottom[j] = tile[height][j];
                }
                for (size_t i = 0; i <= height; i++) {
                    send_boundaries[local_index].right[i] = tile[i][width];
                }

                local_index++;
            }

            /* Exchange score boundaries required by the next tile diagonal. */
            check_mpi(
                MPI_Allgatherv(send_boundaries, boundary_counts[rank], MPI_BYTE,
                               received_boundaries, boundary_counts,
                               boundary_displacements, MPI_BYTE,
                               MPI_COMM_WORLD),
                rank, "MPI_Allgatherv(tile boundaries)");

            /* Reorder gathered boundaries into tile-position order. */
            for (size_t position = 0;
                 position < diagonal_tile_count; position++) {

                size_t owner = position % (size_t)process_count;
                size_t owner_index = position / (size_t)process_count;
                size_t boundary_offset =
                    (size_t)boundary_displacements[owner] /
                    sizeof(TileBoundary);

                current_diagonal[position] =
                    received_boundaries[boundary_offset + owner_index];

                /* The bottom-right score of the final tile is the LCS length. */
                size_t tile_row = first_tile_row + position;
                size_t tile_col = diagonal - tile_row;

                if (tile_row == tile_rows - 1 &&
                    tile_col == tile_cols - 1) {
                    size_t col_start = tile_col * TILE_SIZE;
                    size_t width = n - col_start < TILE_SIZE
                        ? n - col_start : TILE_SIZE;
                    lcs_length = current_diagonal[position].bottom[width];
                }
            }

            /*
             * DP time ends here for this diagonal. It includes tile computation,
             * scheduling and score-boundary exchange, but excludes collecting
             * traceback directions on rank 0.
             */
            local_dp_ms += elapsed_ms(diagonal_dp_start, MPI_Wtime());

            /* Gather traceback directions separately for Phase 2. */
            check_mpi(
                MPI_Gatherv(send_trace, trace_counts[rank], MPI_BYTE,
                            rank == 0 ? received_trace : send_trace,
                            trace_counts, trace_displacements,
                            MPI_BYTE, 0, MPI_COMM_WORLD),
                rank, "MPI_Gatherv(trace directions)");

            /* Rank 0 places each gathered tile's directions in the global array. */
            if (rank == 0) {
                for (size_t position = 0;
                     position < diagonal_tile_count; position++) {

                    size_t owner = position % (size_t)process_count;
                    size_t owner_index = position / (size_t)process_count;
                    size_t tile_row = first_tile_row + position;
                    size_t tile_col = diagonal - tile_row;
                    size_t row_start = tile_row * TILE_SIZE;
                    size_t col_start = tile_col * TILE_SIZE;

                    size_t height = m - row_start < TILE_SIZE
                        ? m - row_start : TILE_SIZE;
                    size_t width = n - col_start < TILE_SIZE
                        ? n - col_start : TILE_SIZE;

                    const uint8_t *tile_trace = received_trace +
                        trace_displacements[owner] + owner_index * TILE_AREA;

                    store_tile_trace(global_trace, tile_trace, n,
                                     tile_row, tile_col, height, width);
                }
            }

            /* The completed boundaries become inputs for the next diagonal. */
            TileBoundary *temporary = previous_diagonal;
            previous_diagonal = current_diagonal;
            current_diagonal = temporary;
        }
    }

    /* The slowest process determines the distributed DP elapsed time. */
    double dp_time_ms = 0.0;

    check_mpi(MPI_Reduce(&local_dp_ms, &dp_time_ms, 1, MPI_DOUBLE,
                         MPI_MAX, 0, MPI_COMM_WORLD),
              rank, "MPI_Reduce(DP time)");

    /* Only rank 0 has the full traceback array and reconstructs the LCS. */
    char *lcs = NULL;
    if (rank == 0) {
        lcs = reconstruct_lcs(X, m, n, global_trace, lcs_length);
        if (lcs == NULL) {
            abort_mpi(rank, "LCS reconstruction failed.");
        }
    }

    /* Stop total timing only after rank 0 finishes reconstruction. */
    check_mpi(MPI_Barrier(MPI_COMM_WORLD), rank,
              "MPI_Barrier(after reconstruction)");

    double local_total_ms = elapsed_ms(total_start, MPI_Wtime());
    double total_time_ms = 0.0;

    check_mpi(MPI_Reduce(&local_total_ms, &total_time_ms, 1, MPI_DOUBLE,
                         MPI_MAX, 0, MPI_COMM_WORLD),
              rank, "MPI_Reduce(total time)");

    int exit_status = 0;

    /* Display and record the result once, from rank 0. */
    if (rank == 0) {
        if (lcs_length <= 256) {
            printf("\nLCS: %s\n\n", lcs);
        }
        else {
            printf("\nLCS length: %zu (sequence not printed)\n\n", lcs_length);
        }

        printf("+----------------------+----------------------+------------------+-----------+------------+----------------+-----------------+\n");
        printf("| Sequence X length    | Sequence Y length    | LCS length       | Processes | Tile size  | DP time (ms)   | Total time (ms) |\n");
        printf("+----------------------+----------------------+------------------+-----------+------------+----------------+-----------------+\n");
        printf("| %20zu | %20zu | %16zu | %9d | %10d | %14.6f | %15.6f |\n",
               m, n, lcs_length, process_count, TILE_SIZE,
               dp_time_ms, total_time_ms);
        printf("+----------------------+----------------------+------------------+-----------+------------+----------------+-----------------+\n");

        if (append_benchmark_result(m, n, lcs_length, process_count,
                                    dp_time_ms, total_time_ms) != 0) {
            exit_status = 1;
        }
        else {
            printf("Results saved to: %s\n", CSV_FILE);
        }
    }

    /* All processes return the same success/failure status. */
    check_mpi(MPI_Bcast(&exit_status, 1, MPI_INT, 0, MPI_COMM_WORLD),
              rank, "MPI_Bcast(exit status)");

    /* Release resources allocated by every process. */
    free(X);
    free(Y);
    free(previous_diagonal);
    free(current_diagonal);
    free(send_boundaries);
    free(received_boundaries);
    free(send_trace);
    free(boundary_counts);
    free(boundary_displacements);
    free(trace_counts);
    free(trace_displacements);

    /* These buffers exist only on rank 0. */
    if (rank == 0) {
        free(received_trace);
        free(global_trace);
        free(lcs);
    }

    MPI_Finalize();
    return exit_status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
