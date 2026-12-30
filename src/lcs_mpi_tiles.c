#include "lcs_mpi.h"

#include <stdlib.h>

/*
 * Compute one tile in row-major order.
 *
 * Before this function is called:
 *   - tile[0][j] contains the values from the tile above.
 *   - tile[i][0] contains the values from the tile to the left.
 *   - tile[0][0] contains the shared top-left corner value.
 *
 * The function fills the interior cells and records the chosen traceback
 * direction for each cell. The direction array uses a fixed TILE_SIZE stride.
 */
void compute_tile(const char *X, const char *Y,
                  size_t tile[TILE_SIZE + 1][TILE_SIZE + 1],
                  size_t row_start, size_t col_start,
                  size_t height, size_t width,
                  uint8_t *trace)
{
    for (size_t i = 1; i <= height; i++) {
        for (size_t j = 1; j <= width; j++) {
            size_t trace_index = (i - 1) * TILE_SIZE + (j - 1);

            if (X[row_start + i - 1] == Y[col_start + j - 1]) {
                tile[i][j] = tile[i - 1][j - 1] + 1;
                trace[trace_index] = TRACE_DIAGONAL;
            }
            else if (tile[i - 1][j] >= tile[i][j - 1]) {
                /* On a tie, move upward; any optimal tie-breaking is valid. */
                tile[i][j] = tile[i - 1][j];
                trace[trace_index] = TRACE_UP;
            }
            else {
                tile[i][j] = tile[i][j - 1];
                trace[trace_index] = TRACE_LEFT;
            }
        }
    }
}

/*
 * Copy valid traceback directions from one tile into the global array.
 * The global array has m*n entries, with row-major indexing.
 */
void store_tile_trace(uint8_t *global_trace,
                      const uint8_t *tile_trace,
                      size_t n, size_t tile_row, size_t tile_col,
                      size_t height, size_t width)
{
    size_t row_start = tile_row * TILE_SIZE;
    size_t col_start = tile_col * TILE_SIZE;

    for (size_t i = 0; i < height; i++) {
        for (size_t j = 0; j < width; j++) {
            size_t local_index = i * TILE_SIZE + j;
            size_t global_index = (row_start + i) * n + col_start + j;
            global_trace[global_index] = tile_trace[local_index];
        }
    }
}

/* Reconstruct the LCS on rank 0 using the stored traceback directions. */
char *reconstruct_lcs(const char *X, size_t m, size_t n,
                      const uint8_t *trace, size_t lcs_length)
{
    char *lcs = malloc(lcs_length + 1);
    if (lcs == NULL) {
        return NULL;
    }

    /* Start at the bottom-right cell and fill the output from right to left. */
    size_t i = m;
    size_t j = n;
    size_t k = lcs_length;

    while (i > 0 && j > 0) {
        uint8_t direction = trace[(i - 1) * n + (j - 1)];

        if (direction == TRACE_DIAGONAL) {
            if (k == 0) {
                free(lcs);
                return NULL;
            }

            lcs[--k] = X[i - 1];
            i--;
            j--;
        }
        else if (direction == TRACE_UP) {
            i--;
        }
        else if (direction == TRACE_LEFT) {
            j--;
        }
        else {
            /* An unset or invalid direction indicates a traceback error. */
            free(lcs);
            return NULL;
        }
    }

    if (k != 0) {
        free(lcs);
        return NULL;
    }

    lcs[lcs_length] = '\0';
    return lcs;
}
