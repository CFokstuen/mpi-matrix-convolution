/**
 * @file    matrix_utils.c
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assignment 3 - Distributed Matrix Convolution
 * @date    August, 2025
 * @version 1.0
 *
 * @brief   A matrix program for distributed processing operations.
 *
 * @details This module provides functions for matrix operations in a
 *          distributed convolution system. It handles memory management,
 *          coordinate transformations, padding calculations, and work
 *          distribution algorithms for parallel matrix processing.
 *
 * @note    All functions use a 0-based index, while memory allocation includes
 *          bounds checks and error handling.
 *
 * @see     a3.c - The main MPI coordination and process management
 * @see     convolution.c - A convolution filter implementation
 * @see     matrix.h - The matrix library interface definitions
 */

#include <stdint.h>
#include <fcntl.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include "matrix.h"

#ifndef MATRIX_UTILS_H
#define MATRIX_UTILS_H

#define MASTER_RANK 0   /* A master rank identifier in an MPI context */
#define EMPTY_VALUE 0   /* Represents the empty value within matrix */
#define BOOLEAN_TRUE 1  /* Represents a boolean TRUE value */
#define BOOLEAN_FALSE 0 /* Represents a boolean FALSE value */
#define PADDING_UP -1   /* Represents an upward direction for padding calcs. */
#define PADDING_DOWN 1  /* Represents a downward direction for padding calcs. */
#define VERBOSE_MODE 1  /* If set, enables logging to stderr */

/**
 * @brief The macro to log formatted messages.
 *
 * @param fmt Formatting string
 * @param ... Argument to fit the formated string
 */
#define LOG(fmt, ...) do { if (VERBOSE_MODE) \
    fprintf(stderr, fmt, ##__VA_ARGS__); } while (0)

// =====================================================================
// FUNCTION DECLARATIONS
// =====================================================================

/**
 * @brief   Converts 2D matrix indices to a 1D index for flat arrays.
 *
 * @details Transforms the 2D matrix coordinates into a single index for
 *          accessing the elements within a flattened 1D array.
 *
 * @param   row The row number in the matrix.
 * @param   col The column number in the matrix.
 * @param   matrix_cols Total numbers of columns within the matrix.
 *
 * @return  The corresponding index in a 1D array.
 *
 */
int convert_2d_to_1d_index(int row, int col, int matrix_cols);

/**
 * @brief   Safely deallocates matrix memory and sets the pointer to NULL.
 *
 * @details Performs a safe memory deallocation with null pointer checking.
 *
 * @param   int_array Pointer to the integer array pointer to be freed.
 *
 * @note    Sets the pointer to NULL after deallocation to prevent reuse.
 *          Is safe to call with NULL pointers.
 */
void deallocate_matrix_safely(int **int_array);

/**
 * @brief Allocates space for a matrix.
 *
 * @param rows Numbers of rows
 * @param cols Numbers of columns
 * @return int* Pointer to the allocated matrix. NULL if allocation has failed.
 */
int* allocate_matrix_memory(int rows, int cols);

/**
 * @brief Calculates the amount of padding required for a process.
 *
 * @param proc_rank Rank of the process
 * @param matrix_size Size of the matrix
 * @param depth Depth of the convolution
 * @param rows_per_node Rows assigned to each process
 * @param direction Direction to check padding (UP = -1, DOWN = 1)
 * @return Numbers of padding rows required
 */
int calculate_padding_size(int proc_rank, int matrix_size, int depth,
                          int rows_per_node, int direction);

/**
 * @brief Calculates the number of rows within a process that are needed to
 *        handle after padding is considered.
 *
 * @param proc_rank Rank of the process.
 * @param matrix_size Size of the matrix.
 * @param depth Depth of the convolution.
 * @param rows_per_node Rows assigned to each process.
 * @return Total numbers of rows for the process after adding some padding.
 */
int get_padded_rows(int proc_rank, int matrix_size, int depth,
                    int rows_per_node);

/**
 * @brief Reads a matrix from a file.
 *
 * @param filename Name of the file to read from.
 * @param matrix_size Pointer to an int where the matrix's size will be stored.
 * @return Pointer to the read matrix. or NULL if reading fails.
 */
int* read_matrix_from_file(const char *filename, int *matrix_size);

/**
 * @brief Writes a matrix to a file.
 *
 * @param filename Name of the file to write to.
 * @param matrix Pointer to the matrix to write.
 * @param matrix_size Size of the matrix to write.
 * @return 0 if the write operation succeeds,
 *        -1 if it has failed to write,
 *        -2 if it has failed to close the file.
 */
int write_matrix_to_file(const char *filename, int *matrix, int matrix_size);

/**
 * @brief Converts a matrix to a string for display purpose.
 *
 * @param matrix Pointer to the matrix.
 * @param rows Numbers of rows in the matrix.
 * @param cols Numbers of columns in the matrix.
 * @return char* Is the pointer to the string representation of the matrix.
 */
char* matrix_to_string(int* matrix, int rows, int cols);

#endif /* MATRIX_UTILS_H */

/**
 * @brief Converts 2D matrix indices to a 1D index for arrays.
 * 
 * @param row The row number in the matrix.
 * @param col The column number in the matrix.
 * @param matrix_cols Total columns in the matrix.
 * @return int The corresponding index in a 1D array representation.
 */
int convert_2d_to_1d_index(int row, int col, int matrix_cols)
{
    return row * matrix_cols + col;
}

/**
 * @brief Safely deallocates memory and sets the pointer to NULL.
 * 
 * @param int_array Pointer to the int array to be freed
 */
void deallocate_matrix_safely(int **int_array)
{
    if (*int_array) {
        free(*int_array);
        *int_array = NULL;
    }
}

/**
 * @brief Allocates space for a matrix.
 * 
 * @param rows Numbers of rows
 * @param cols Numbers of columns
 * @return int* Pointer to the allocated matrix. or NULL if allocation failed
 */
int* allocate_matrix_memory(int rows, int cols)
{
    // Add comprehensive bounds checking
    if (rows <= 0 || cols <= 0) {
        fprintf(stderr, "ERROR: Invalid matrix dimensions %d x %d\n",
            rows, cols);
        return NULL;
    }

    if (rows > 10000 || cols > 10000) {
        fprintf(stderr, "ERROR: Matrix dimensions too large %d x %d\n",
            rows, cols);
        return NULL;
    }

    // Check for any potential integer overflows
    size_t total_elements = (size_t)rows * cols;
    if (total_elements > SIZE_MAX / sizeof(int)) {
        fprintf(stderr, "ERROR: Matrix size would overflow: %d x %d\n",
            rows, cols);
        return NULL;
    }

    fprintf(stderr, "DEBUG: Allocating %d x %d matrix (%zu bytes)\n",
            rows, cols, total_elements * sizeof(int));

    int *int_array = (int*) calloc(total_elements, sizeof(int));
    if (!int_array) {
        fprintf(stderr, \
            "ERROR: Failed to allocate %zu bytes for %d x %d matrix\n",
                total_elements * sizeof(int), rows, cols);
        return NULL;
    }
    return int_array;
}

/**
 * @brief Gets the amount of padding required for a process.
 * 
 * @param proc_rank Rank of the process.
 * @param `matrix_size` is the size of the matrix
 * @param depth The depth of the convolution.
 * @param rows_per_node Rows assigned to each process.
 * @param direction Direction to check padding (UP = -1, DOWN = 1).
 * @return Number of rows of required padding.
 */

int calculate_padding_size(int proc_rank, int matrix_rows, int depth,
    int rows_per_node, int direction)
{
    if (depth == 0)
        return 0;

    int start_row = proc_rank * rows_per_node;
    int end_row = start_row + rows_per_node - 1;

    if (direction == PADDING_UP) {
        int available_above = start_row;
        return (available_above >= depth) ? depth : available_above;
    }
    else if (direction == PADDING_DOWN) {
        int available_below = (matrix_rows - 1) - end_row;
        return (available_below >= depth) ? depth : available_below;
    }

    return -1;
}

/**
 * @brief Calculates the total number of rows a process needs to handle
 *        after thinking about padding.
 * 
 * @param proc_rank Rank of the process.
 * @param matrix_size The size of the matrix.
 * @param depth Depth of the convolution.
 * @param rows_per_node Rows assigned to each process.
 * @return The total number of rows needed for the process after adding padding.
 */
int get_padded_rows(int proc_rank, int matrix_size, int depth,
                    int rows_per_node)
{
    int top_padding = calculate_padding_size(proc_rank, matrix_size, depth,
        rows_per_node, -1);
    int bottom_padding = calculate_padding_size(proc_rank, matrix_size, depth,
        rows_per_node, 1);
    return top_padding + rows_per_node + bottom_padding;
}

/**
 * @brief Gets the size of a matrix from a file.
 *
 * @param filename Name of the file to read from.
 * @return Size of the matrix if successful, or
 *         -1 if there is an error reading the file.
 */
int get_matrix_size_from_file(const char *filename)
{
    struct stat st;

    // Gets the file size
    if (stat(filename, &st) != 0) {
        perror("Failed to get file stats");
        return -1;
    }

    // Calculates the number of integers within the file
    int total_elements = st.st_size / sizeof(int);

    // Finds the dimension of the matrix, if it is a matrix
    int matrix_size = (int) round(sqrt(total_elements));

    return matrix_size;
}

/**
 * @brief Reads a matrix from a file.
 * 
 * @param filename The name of the file to read from.
 * @param matrix_size Is the pointer to an int where the stored matrix's size.
 * @return Pointer to the read matrix. or NULL if reading fails.
 */
int* load_matrix_from_file(const char *filename, int *size) {
    int fd = open(filename, O_RDONLY);
    if (fd == -1) {
        LOG("Failed to open file.\n");
        return NULL;
    }

    *size = get_matrix_size_from_file(filename);
    if (*size <= 0) {
        LOG("Failed get matrix size.\n");
        close(fd);
        return NULL;
    }

    int* matrix = allocate_matrix_memory(*size, *size);
    if (!matrix) {
        LOG("Failed to allocate space for main matrix.\n");
        close(fd);
        return NULL;
    }

    for (int row = 0; row < *size; row++) {
        for (int col = 0; col < *size; col++) {
            int cell_value;
            if (get_slot(fd, *size, row+1, col+1, &cell_value) == -1) {
                LOG("Failed to get slot %d,%d.\n", row, col);
                free(matrix);
                close(fd);
                return NULL;
            }
            matrix[row * *size + col] = cell_value;
        }
    }

    close(fd);
    return matrix;
}

/**
 * @brief Writes a matrix to a file.
 * 
 * @param filename Is the name of the file to write to.
 * @param matrix Pointer to the matrix to write.
 * @param matrix_size Is the size of the matrix to write.
 * @return 0 if the write operation succeeds,
 *        -1 if failed to write, or
 *        -2 if failed to close the file.
 */
int save_matrix_to_file(const char *filename, int *matrix, int size) {
    int fd = open(filename, O_WRONLY | O_CREAT, S_IRUSR | S_IWUSR);
    if (fd == -1) {
        LOG("Failed to open/create file.\n");
        return -1;
    }

    for (int row = 0; row < size; row++) {
        for (int col = 0; col < size; col++) {
            int cell_value = matrix[row * size + col];
            if (set_slot(fd, size, row+1, col+1, cell_value) == -1) {
                LOG("Failed to set slot %d,%d.\n", row, col);
                free(matrix);
                close(fd);
                return -1;
            }
        }
    }

    if (close(fd) == -1) {
        LOG("Failed to close file");
        return -2;
    }
    return 0;
}

/**
 * @brief Converts a matrix to a string for display purpose.
 * 
 * @param matrix Pointer to the matrix.
 * @param rows Numbers of rows in the matrix.
 * @param cols Numbers of columns in the matrix.
 * @return char* Pointer to the matrix.
 */
char* convert_matrix_to_string(int* matrix, int rows, int cols) {
    // Calculates the needed buffer size.
    int buffer_size = rows * (cols * 12 + 2) + 1;
    if (buffer_size < 0) return NULL;
    char* buffer = (char*)malloc(buffer_size);

    if (buffer == NULL) {
        return NULL;  // The memory allocation has failed
    }

    int offset = 0;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            offset += sprintf(buffer + offset, "%5d ",
                matrix[i * cols + j]);
        }
        buffer[offset - 1] = '\n';
    }
    buffer[offset] = '\0';

    return buffer;
}