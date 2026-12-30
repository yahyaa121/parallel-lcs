#ifndef LCS_MPI_H
#define LCS_MPI_H

#include <stddef.h>
#include <stdint.h>

#ifndef TILE_SIZE
#define TILE_SIZE 32
#endif

#if TILE_SIZE <= 0
#error "TILE_SIZE must be a positive integer."
#endif

#define TILE_AREA ((size_t)TILE_SIZE * (size_t)TILE_SIZE)
#define EDGE_LENGTH ((size_t)TILE_SIZE + 1)
#define CSV_FILE "results/mpi.csv"

/* Traceback direction selected for each cell during score computation. */
#define TRACE_DIAGONAL 1
#define TRACE_UP       2
#define TRACE_LEFT     3

/* Bottom and right edges are the inputs needed by dependent tiles. */
typedef struct {
    size_t bottom[EDGE_LENGTH];
    size_t right[EDGE_LENGTH];
} TileBoundary;

/* Input, MPI error handling, allocation, timing and result recording. */
char *read_sequence(const char *prompt);
void abort_mpi(int rank, const char *message);
void check_mpi(int result, int rank, const char *operation);
void *checked_calloc(size_t count, size_t element_size,
                     int rank, const char *description);
double elapsed_ms(double start, double end);
void build_collective_layout(size_t diagonal_tile_count,
                             int process_count,
                             int *boundary_counts,
                             int *boundary_displacements,
                             int *trace_counts,
                             int *trace_displacements,
                             int rank);
int append_benchmark_result(size_t m, size_t n,
                            size_t lcs_length, int process_count,
                            double dp_time_ms, double total_time_ms);

/* Tile computation and LCS reconstruction. */
void compute_tile(const char *X, const char *Y,
                  size_t tile[TILE_SIZE + 1][TILE_SIZE + 1],
                  size_t row_start, size_t col_start,
                  size_t height, size_t width,
                  uint8_t *trace);
void store_tile_trace(uint8_t *global_trace,
                      const uint8_t *tile_trace,
                      size_t n, size_t tile_row, size_t tile_col,
                      size_t height, size_t width);
char *reconstruct_lcs(const char *X, size_t m, size_t n,
                      const uint8_t *trace, size_t lcs_length);

#endif
