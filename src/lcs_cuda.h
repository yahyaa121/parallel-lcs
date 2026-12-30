#ifndef LCS_CUDA_H
#define LCS_CUDA_H

#include <stddef.h>

/* --------------------------- Configuration ---------------------------- */

#ifndef TILE_SIZE
#define TILE_SIZE 32
#endif

#if TILE_SIZE <= 0
#error "TILE_SIZE must be positive."
#endif

#define THREADS_PER_BLOCK 32
#define CSV_FILE "results/cuda.csv"

/* Traceback direction stored for each input cell. */
#define TRACE_DIAGONAL 1
#define TRACE_UP       2
#define TRACE_LEFT     3

/* A tile sends its bottom row and right column to dependent tiles. */
typedef struct {
    unsigned int bottom[TILE_SIZE + 1];
    unsigned int right[TILE_SIZE + 1];
} TileBoundary;

#endif /* LCS_CUDA_H */
