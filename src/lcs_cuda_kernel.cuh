#ifndef LCS_CUDA_KERNEL_CUH
#define LCS_CUDA_KERNEL_CUH

#include "lcs_cuda.h"
#include <cuda_runtime.h>

/* ----------------------------- CUDA kernel ---------------------------- */

/*
 * Compute every tile that belongs to ONE global tile anti-diagonal.
 *
 * CUDA launch model used by this function:
 *   - The host launches one block for each tile on the current anti-diagonal.
 *   - Each block contains exactly 32 threads (one CUDA warp).
 *   - One block computes one tile. Its 32 threads cooperate on that tile.
 *   - Blocks in the same anti-diagonal do not depend on one another, so they
 *     can execute independently on the GPU.
 *
 * Why do we process anti-diagonals?
 *   An LCS cell C[i][j] depends on C[i-1][j-1], C[i-1][j], and C[i][j-1].
 *   Those cells are on the previous anti-diagonal (their index sums are
 *   smaller). Therefore, we must finish one anti-diagonal before calculating
 *   the next one. The host launches the next kernel only after this launch in
 *   the same CUDA stream, which provides the required global ordering.
 *
 * Shared-memory layout for one tile:
 *
 *       0       1       ...   width
 *    +-------+-------+-------+-------+
 *  0 | corner| top boundary values  |
 *    +-------+-------+-------+-------+
 *  1 | left  | score cells to compute|
 *    | edge  |                       |
 *  ...       |                       |
 * height     |                       |
 *    +-------+-------+-------+-------+
 *
 * The extra row and column (index 0) hold scores produced by the tiles above
 * and to the left. The tile's own cells are stored at indices [1..height]
 * and [1..width]. A 32 x 32 tile therefore needs a 33 x 33 score array.
 *
 * Parameters:
 *   X, Y              Input sequences stored in GPU global memory.
 *   m, n              Lengths of X and Y (the terminating '\0' is not counted).
 *   tile_cols         Number of tiles across the matrix.
 *   diagonal          Current global tile anti-diagonal number.
 *   first_tile_row    First tile-row coordinate on this anti-diagonal.
 *   tiles_on_diagonal Number of tiles that this launch must compute.
 *   previous          Boundaries produced by the previous tile anti-diagonal.
 *   current           Output boundaries produced by this tile anti-diagonal.
 *   trace             One traceback direction byte for every input cell.
 */
__global__ void compute_tile_diagonal_kernel(
    const char *X, const char *Y, size_t m, size_t n,
    size_t tile_cols, size_t diagonal, size_t first_tile_row,
    size_t tiles_on_diagonal,
    const TileBoundary *previous, TileBoundary *current,
    unsigned char *trace)
{
    /*
     * Shared memory is on-chip and is visible to all threads in this block.
     * Threads repeatedly read and update this small tile instead of reading
     * every DP dependency from slower device global memory.
     */
    __shared__ unsigned int score[TILE_SIZE + 1][TILE_SIZE + 1];

    /*
     * threadIdx.x identifies a thread inside this block: 0 through 31.
     * Because the block has one warp, lane is also the thread's warp lane.
     * blockIdx.x identifies which tile this block computes on this diagonal.
     */
    const int lane = (int)threadIdx.x;
    const size_t position = (size_t)blockIdx.x;

    /*
     * The launch grid normally contains exactly tiles_on_diagonal blocks.
     * Keep this guard so an accidentally oversized grid cannot access a tile
     * position that is outside the boundary buffers.
     * All threads in a block have the same blockIdx.x, so they take the same
     * branch and no thread is left behind at a later warp synchronization.
     */
    if (position >= tiles_on_diagonal) return;

    /*
     * Convert this block's position on the current anti-diagonal into the
     * tile's matrix coordinates. Every tile on this anti-diagonal satisfies:
     *
     *                 tile_row + tile_col == diagonal
     *
     * position 0 is first_tile_row; position 1 is the next tile row, etc.
     */
    const size_t tile_row = first_tile_row + position;
    const size_t tile_col = diagonal - tile_row;

    /*
     * Convert tile coordinates into the first sequence indexes covered by
     * the tile. For example, tile_row 1 starts at sequence index TILE_SIZE.
     */
    const size_t row_start = tile_row * TILE_SIZE;
    const size_t col_start = tile_col * TILE_SIZE;

    /*
     * The final tile row or column may contain fewer than TILE_SIZE cells.
     * height is the number of valid X characters in this tile; width is the
     * number of valid Y characters. These values prevent out-of-range reads.
     */
    const size_t height = (m - row_start < TILE_SIZE)
        ? m - row_start : TILE_SIZE;
    const size_t width = (n - col_start < TILE_SIZE)
        ? n - col_start : TILE_SIZE;

    /*
     * Find the first tile row on the PREVIOUS global anti-diagonal.
     * The previous diagonal number is diagonal - 1. Its first valid row is
     * max(0, (diagonal - 1) - tile_cols + 1), which simplifies to the formula
     * below. This lets us translate a tile coordinate into a buffer position.
     */
    const size_t previous_first_row = (diagonal > tile_cols)
        ? diagonal - tile_cols : 0;

    /*
     * A tile needs two incoming edges:
     *   - top_position: the tile directly above (same tile column);
     *   - left_position: the tile directly to the left (same tile row).
     *
     * Both predecessor tiles belong to the previous global anti-diagonal.
     * The corresponding position is its tile-row coordinate minus the first
     * tile-row coordinate stored in the previous boundary buffer.
     */
    size_t top_position = 0;
    size_t left_position = 0;
    if (tile_row > 0) top_position = tile_row - 1 - previous_first_row;
    if (tile_col > 0) left_position = tile_row - previous_first_row;

    /*
     * Load the incoming top row and left column into shared memory.
     *
     * Each thread copies one boundary index:
     *   lane 0 copies index 1, lane 1 copies index 2, ..., lane 31 copies 32.
     * The loop stride is 32 so the same code also works if TILE_SIZE is later
     * increased; a thread can then copy more than one index.
     *
     * If this tile is on the top or left edge of the whole matrix, the missing
     * boundary is the DP base case and must contain zero. Entries beyond the
     * valid height/width of a partial edge tile are also set to zero.
     */
    for (int k = lane + 1; k <= TILE_SIZE; k += THREADS_PER_BLOCK) {
        score[0][k] = (tile_row > 0 && (size_t)k <= width)
            ? previous[top_position].bottom[k] : 0;
        score[k][0] = (tile_col > 0 && (size_t)k <= height)
            ? previous[left_position].right[k] : 0;
    }

    /*
     * The top-left corner is shared by both incoming boundaries. Only lane 0
     * writes it, avoiding two threads writing the same shared-memory location.
     * For the first tile, both input boundaries are the DP zero base case.
     */
    if (lane == 0) {
        if (tile_row > 0) score[0][0] = previous[top_position].bottom[0];
        else if (tile_col > 0) score[0][0] = previous[left_position].right[0];
        else score[0][0] = 0;
    }

    /*
     * Wait until every thread has finished loading its part of the boundary.
     * __syncwarp() is sufficient here because this block contains exactly one
     * warp (32 threads). It also makes the shared-memory writes visible to the
     * other lanes before any lane reads those values.
     */
    __syncwarp();

    /*
     * Compute the tile's interior by local anti-diagonals.
     *
     * A local cell (i, j) depends on cells (i-1, j-1), (i-1, j), and
     * (i, j-1). Each predecessor is on an earlier local anti-diagonal because
     * its row-plus-column index is smaller. The first interior cell is (1,1),
     * so the local anti-diagonal number d starts at 2.
     *
     * For a given d = i + j:
     *   first_i is the smallest valid row index in this anti-diagonal;
     *   last_i  is the largest valid row index;
     *   j       is calculated as d - i.
     * These bounds skip positions that would fall outside this tile.
     */
    for (size_t d = 2; d <= height + width; ++d) {
        const size_t first_i = (d > width) ? d - width : 1;
        const size_t last_i = (d - 1 < height) ? d - 1 : height;

        /*
         * Distribute cells of this local anti-diagonal across the 32 lanes.
         * lane 0 starts at first_i, lane 1 at first_i+1, and so on. The stride
         * of 32 means a lane can process another cell if the tile dimensions
         * or configuration are changed later. With 32 x 32 tiles, an
         * anti-diagonal has at most 32 cells, so normally each lane handles
         * at most one cell in this loop iteration.
         */
        for (size_t i = first_i + (size_t)lane;
             i <= last_i; i += THREADS_PER_BLOCK) {
            const size_t j = d - i;

            /*
             * Translate local tile coordinates to sequence coordinates.
             * The -1 is required because DP row/column zero represent the
             * empty-prefix base cases, while X and Y are indexed from zero.
             */
            const size_t global_i = row_start + i - 1;
            const size_t global_j = col_start + j - 1;

            /*
             * Traceback is stored as one byte per real input cell, not for the
             * extra DP base row/column. Flatten the (global_i, global_j) cell
             * into a row-major array with n columns.
             */
            const size_t trace_index = global_i * n + global_j;

            /*
             * Apply the same LCS recurrence as the Sequential and MPI code:
             *
             * 1. If the characters match, extend the diagonal predecessor.
             * 2. Otherwise, take the larger of the score above and the score
             *    to the left. On a tie, choose UP to keep traceback behavior
             *    consistent with the other two implementations.
             *
             * Store the chosen direction at the same time as the score. The
             * CPU can later follow these directions without copying the full
             * score matrix back from the GPU.
             */
            if (X[global_i] == Y[global_j]) {
                score[i][j] = score[i - 1][j - 1] + 1;
                trace[trace_index] = TRACE_DIAGONAL;
            }
            else if (score[i - 1][j] >= score[i][j - 1]) {
                /* UP wins ties, matching the Sequential and MPI versions. */
                score[i][j] = score[i - 1][j];
                trace[trace_index] = TRACE_UP;
            }
            else {
                score[i][j] = score[i][j - 1];
                trace[trace_index] = TRACE_LEFT;
            }
        }

        /*
         * All cells on this local anti-diagonal must be complete before the
         * next one starts. Otherwise, a lane could read a predecessor score
         * that another lane has not written yet. One warp is the whole block,
         * so __syncwarp() synchronizes every thread participating in this tile.
         */
        __syncwarp();
    }

    /*
     * Export the two edges needed by dependent tiles on the NEXT global
     * anti-diagonal. The host alternates the previous/current buffers after
     * each kernel launch, so we do not need to keep every tile's full score
     * matrix in GPU memory.
     *
     * Each lane writes one boundary index (0..32). Values outside a partial
     * edge tile's valid width or height are set to zero. The tile's boundary
     * record is stored at current[position], matching this tile's position
     * on the current global anti-diagonal.
     */
    for (int k = lane; k <= TILE_SIZE; k += THREADS_PER_BLOCK) {
        current[position].bottom[k] =
            ((size_t)k <= width) ? score[height][k] : 0;
        current[position].right[k] =
            ((size_t)k <= height) ? score[k][width] : 0;
    }
}


#endif /* LCS_CUDA_KERNEL_CUH */
