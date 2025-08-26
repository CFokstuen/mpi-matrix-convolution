/**
 * @file    convolution.c
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assignment 3 - Distributed Matrix Convolution
 * @date    August, 2025
 * @version 1.0
 *
 * @brief   Convolution filter implementation for matrix processing.
 *
 * @details This module implements the core convolution algorithm used in the
 *          distributed matrix convolution program. The convolution operation
 *          applies a weighted averaging to matrix cells based on their
 *          neighbourhood values, with weights determined by distance from
 *          the centre cell.
 *
 * @see     a3.c - The main MPI coordination and matrix
 * @see     matrix_utils.c - Matrix memory management utilities
 * @see     matrix.h - Matrix library interface definitions
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifndef CONVOLUTION_H
#define CONVOLUTION_H

// =====================================================================
// FUNCTION DECLARATIONS
// =====================================================================

/**
 * @brief   Applies convolution operations to the specified cell of the matrix.
 *
 * @details This function performs a weighted neighbourhood averaging on a
 *          single matrix cell using all neighbouring cells within the specified
 *          depth. While, the convolution uses a distance-based weighting
 *          where closer cells have a higher influence upon the final result.
 *
 * @param   row Row coordinates of the target cell
 * @param   col Column coordinates of the target cell
 * @param   matrix Pointer to the matrix data
 * @param   matrix_rows Total number of rows within the matrix
 * @param   matrix_cols Total number of columns within the matrix
 * @param   depth Convolution depth
 *
 * @return  Weighted sum after applying a convolution filter.
 *          It returns -1 if the parameters are invalid or out of bounds.
 *
 */
int apply_convolution_filter(int row, int col, int *matrix,
                            int matrix_rows, int matrix_cols, int depth);

#endif /* CONVOLUTION_H */

// =====================================================================
// UTILITY FUNCTIONS
// =====================================================================

/**
 * @brief   Determines if the coordinates are within matrix boundaries.
 *
 * @details Performs a boundary check to ensure for safe matrix access.
 *          This function validates that the specified row and column
 *          coordinates fall within the valid range of the dimensions.
 *
 * @param   row Row coordinate to validate
 * @param   col Column coordinate to validate
 * @param   matrix_rows Total numbers of rows in the matrix
 * @param   matrix_cols Total numbers of columns in the matrix
 *
 * @return  true if coordinates are within bounds, false otherwise
 *
 * @note    Uses 0-based indexing for consistency with array access.
 *          Both row and column must be non-negative and less than dimensions.
 */
bool is_cell_within_bounds(int row, int col, int matrix_rows, int matrix_cols)
{
    return  row >= 0 &&
            col >= 0 &&
            row < matrix_rows &&
            col < matrix_cols;
}

/**
 * @brief Validates the input parameters for convolution operations.
 *
 * @param row Row coordinates
 * @param col Column coordinates
 * @param matrix Pointer to the matrix data
 * @param matrix_rows Numbers of rows within the matrix
 * @param matrix_cols Numbers of columns within the matrix
 * @param depth Convolution depth
 * @return true if all parameters are valid, false otherwise
 */
bool validate_convolution_parameters(int row, int col, int *matrix,
                                    int matrix_rows, int matrix_cols, int depth)
{
    return  matrix != NULL &&
            matrix_rows > 0 &&
            matrix_cols > 0 &&
            depth >= 0 &&
            is_cell_within_bounds(row, col, matrix_rows, matrix_cols);
}

/**
 * @brief Applies convolution operations on the specific cell of the matrix.
 *
 * This function takes in the coordinates of a matrix cell, the matrix itself,
 * its dimensions, and a depth value to perform a convolution. The function
 * then computes the weighted sum of the cell's neighbours up to the
 * a provided depth.
 *
 * @param row Row coordinates of the cell.
 * @param col Column coordinates of the cell.
 * @param matrix Pointer to the matrix.
 * @param matrix_rows Numbers of rows in the matrix.
 * @param matrix_cols Numbers of columns in the matrix.
 * @param depth Depth for convolution operation.
 * @return The sum after applying a convolution.
 *         It returns -1 if the parameters are invalid.
 */
int apply_convolution_filter(int row, int col, int *matrix,
                             int matrix_rows, int matrix_cols, int depth)
{
    if (!validate_convolution_parameters(row, col, matrix, matrix_rows,
        matrix_cols, depth)) {
        fprintf(stderr, "Invalid input parameters for apply_convolution "
                "(row:%d, col:%d, matrix:%p, "
                "matrix_rows:%d, matrix_cols:%d, depth:%d)\n",
                row, col, (void*)matrix, matrix_rows, matrix_cols, depth);
        return -1;
    }

    if (depth == 0) {
        return matrix[row * matrix_cols + col];
    }

    double weighted_sum = 0.0;
    double total_weight = 0.0;
    
    // Iterates through all cells in the neighbourhood
    for (int row_offset = -depth; row_offset <= depth; row_offset++) {
        for (int col_offset = -depth; col_offset <= depth; col_offset++) {
            int neighbour_row = row + row_offset;
            int neighbour_col = col + col_offset;

            // Skip cells outside matrix boundaries
            if (!is_cell_within_bounds(neighbour_row, neighbour_col,
                matrix_rows, matrix_cols)) {
                continue;
            }

            // Calculates the neighbourhood depth for this cell
            // `n_depth` is the maximum of the row and column offset
            int n_depth = (int)fmax(abs(row_offset), abs(col_offset));
            if (n_depth == 0) n_depth = 1; // The centre cell has a depth of 1
            
            // The `weight` = `max_depth` / `n_depth`
            double weight = (double)depth / (double)n_depth;
            
            // Add the weighted value to sum
            int cell_value = matrix[neighbour_row * matrix_cols +
                neighbour_col];
            weighted_sum += cell_value * weight;
            total_weight += weight;
        }
    }
    
    // Returns the rounded weighted average
    if (total_weight > 0) {
        return (int)round(weighted_sum / total_weight);
    } else {
        return matrix[row * matrix_cols + col]; // Fallbacks to original value
    }
}