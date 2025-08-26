/**
 * @file    a3.c
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assignment 3 - Distributed Matrix Convolution
 * @date    August, 2025
 * @version 1.0
 *
 * @brief   Distributed matrix convolution using Message Passing Interface.
 *
 * @details This program implements a parallel matrix convolution algorithm
 *          using Message Passing Interface for distributed computing. The
 *          program divides matrix convolution work across multiple processes,
 *          with each process handling a part of the matrix rows plus any
 *          necessary padding for boundary calculations.
 *
 *          Key features include:
 *          - MPI-based distributed matrix processing across multiple processes
 *          - Intelligent distribution with padding calculations for boundaries
 *          - File-based matrix I/O using custom binary matrix format
 *          - Configurable convolution depth with weighted neighbourhood avg.
 *          - Error handling and resource management
 *          - Logging for debugging and monitoring execution
 *          - Memory-efficient submatrix allocation and processing
 *
 * @usage   run-param SIZE=[int] PROCS=[int] DEPTH=[int]
 *
 *          Examples:
 *          make run-param SIZE=4 PROCS=4 DEPTH=2       # 4 processes, depth 2
 *          make run-param SIZE=16 PROCS=8 DEPTH=1      # 8 processes, depth 1
 *          make run-param SIZE=100 PROCS=4 DEPTH=3     # 4 processes, depth 1
 *
 * @algorithm
 *          1. Initialises an MPI environment and parse command line arguments
 *          2. Master process reads a matrix from the file and broadcasts size
 *          3. Calculates work distribution: rows per process plus padding
 *          4. Distributes matrix portions using `MPI_Scatterv` with overlap
 *          5. Each process applies a convolution filter to assigned rows
 *          6. Gathers processed results using `MPI_Gather` at master
 *          7. A master process writes a final matrix to terminal
 *          8. Cleans up resources and finalises the MPI environment.
 *
 * @note    Matrix size must be evenly divisible by the number of processes.
 *          The convolution uses weighted averaging based on distance from
 *          the centre while padding ensures that boundary cells have sufficient
 *          neighbours for processing.
 *
 * @see     convolution.c - Convolution filter implementation
 * @see     matrix_utils.c - Matrix I/O and utility functions
 * @see     matrix.h - Matrix library interface
 * @see     Assignment specification for detailed requirements
 */

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <unistd.h>
#include "matrix.h"

// =====================================================================
// PREPROCESSOR DEFINITIONS
// =====================================================================

#define MASTER_RANK 0   /* Master rank identifier in an MPI context */
#define PADDING_UP -1   /* Represents an upward direction for padding cals. */
#define PADDING_DOWN 1  /* Represents a downward direction for padding cals. */
#define VERBOSE_MODE 1  /* If set, enables logging to stderr */

/**
 * @brief Macro to log any formatted messages conditionally.
 *
 * This macro allows for conditional logging based on the `VERBOSE_MODE`
 * definition. If `VERBOSE_MODE` is set to 1, it will print the formatted
 * message to stderr; This provides a clean way to include any debug information
 * without any cluttering of the final executable when verbose mode is disabled.
 *
 * @param fmt Formatting string (similar to printf)
 * @param ... Variadic arguments to fit the formatting string
 */
#define LOG(fmt, ...) do \
    { if (VERBOSE_MODE) \
        fprintf(stderr, fmt,##__VA_ARGS__); } \
    while (0)

// =====================================================================
// FUNCTION DECLARATIONS
// =====================================================================

int apply_convolution_filter(int row, int col, int *matrix, int matrix_rows,
    int matrix_cols, int depth);
int* allocate_matrix_memory(int rows, int cols);
void deallocate_matrix_safely(int **int_array);
int calculate_padding_size(int proc_rank, int matrix_size, int depth,
    int rows_per_node, int direction);
int* load_matrix_from_file(const char *filename, int *matrix_size);
int save_matrix_to_file(const char *filename, int *matrix, int matrix_size);
char* convert_matrix_to_string(int* matrix, int rows, int cols);

/**
 * @brief   Initialises the MPI environment and gets the process information.
 *
 * @details This function sets up the MPI execution environment, configures
 *          error handling to return error codes rather than terminating, and
 *          gets the current process rank and total number of processes. This is
 *          important for establishing the distributed context priorr to
 *          any MPI operations.
 *
 * @param   [in,out] argc Pointer to argument count from the main function
 * @param   [in,out] argv Pointer to argument vector from the main function
 * @param   [out] rank Pointer to store rank of current process
 * @param   [out] nproc Pointer to store the total number of processes
 */
void initialise_mpi_environment(int *argc, char ***argv, int *rank, int *nproc)
{
    int mpi_err;        /* Variable to store MPI function return codes */

    /* =====================================================================
     * MPI INITIALISATION
     * =====================================================================
     *
     * Initialises MPI execution environment
     */
    mpi_err = MPI_Init(argc, argv);
    if (mpi_err != MPI_SUCCESS) {
        fprintf(stderr, "Error initialising MPI.\n");
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* Configures MPI to return errors, rather than directly terminating the
     * application. */
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    /* =====================================================================
     * PROCESS RANK RETRIEVAL
     * =====================================================================
     *
     * Gets the rank (ID) of this process within the communicator
     */
    mpi_err = MPI_Comm_rank(MPI_COMM_WORLD, rank);
    if (mpi_err != MPI_SUCCESS) {
        fprintf(stderr, "Error retrieving process rank.\n");
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* =====================================================================
     * PROCESS COUNT RETRIEVAL
     * =====================================================================
     *
     * Gets the total number of processes within the communicator.
     */
    mpi_err = MPI_Comm_size(MPI_COMM_WORLD, nproc);
    if (mpi_err != MPI_SUCCESS) {
        fprintf(stderr, "An error retrieving number of processes.\n");
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }
}

/**
 * @brief   Parses and validates command line arguments.
 *
 * @details Validates that exactly 3 arguments are provided (input file,
 *          output file, depth), ensures depth is non-negative, and assigns the
 *          arguments to the output parameters. Also provides usage information
 *          if the arguments are invalid.
 *
 * @param   argc Argument count from the main function
 * @param   argv Argument vector from the main function
 * @param   input_filename Pointer to store the input's filename string
 * @param   output_filename Pointer to store output's filename string
 * @param   depth Pointer to store convolution depth integer
 * @return  0 on successful parsing, with -1 on failure
 */
int parse_command_line_args(int argc, char **argv, char **input_filename,
                           char **output_filename, int *depth)
{
    /* Validate argument count */
    if (argc != 4) {
        LOG("Usage: %s [input] [output] [depth]\n", argv[0]);
        return -1;
    }

    /* Parse and validate the depth parameter */
    *depth = atoi(argv[3]);
    if (*depth < 0) {
        LOG("Error: depth must be non-negative\n");
        return -1;
    }

    /* Assign filename parameters */
    *input_filename = argv[1];
    *output_filename = argv[2];

    LOG("Arguments: %s, %s, %d\n", *input_filename, *output_filename, *depth);
    return 0;
}

/**
 * @brief   Calculates work distribution parameters.
 *
 * @details Determines how the matrix rows are distributed across the processes,
 *          calculates necessary padding for boundary convolution operations,
 *          and validates all computed values.
 *
 * @param   my_rank The current process rank identifier
 * @param   matrix_size Size of the square matrix
 * @param   depth Convolution depth
 * @param   nproc Total number of processes within the computation
 * @param   rows_per_node Pointer to store rows assigned per process
 * @param   my_top_padding Pointer to store top padding rows required
 * @param   my_bottom_padding Pointer to store bottom padding rows required
 * @param   my_padded_rows Pointer to store the total rows including padding
 */
void calculate_workload_distribution(int my_rank, int matrix_size, int depth,
                                    int nproc, int *rows_per_node,
                                    int *my_top_padding, int *my_bottom_padding,
                                    int *my_padded_rows)
{
    /* =====================================================================
     * WORK DISTRIBUTION CALCULATIONS
     * =====================================================================
     *
     * Calculates the base work assignment and padding requirements
     */
    *rows_per_node = matrix_size / nproc;
    *my_top_padding = calculate_padding_size(my_rank, matrix_size, depth,
        *rows_per_node, PADDING_UP);
    *my_bottom_padding = calculate_padding_size(my_rank, matrix_size, depth,
        *rows_per_node, PADDING_DOWN);
    *my_padded_rows = *my_top_padding + *rows_per_node + *my_bottom_padding;

    /* =====================================================================
     * VALIDATION AND ERROR CHECKING
     * =====================================================================
     *
     * Ensures all calculated values are within valid ranges
     */
    if (*my_top_padding < 0 || *my_bottom_padding < 0) {
        LOG("P%d ERROR: Invalid padding values!\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (*my_padded_rows <= 0 || *my_padded_rows > matrix_size + 2*depth) {
        LOG("P%d ERROR: Invalid padded_rows: %d\n", my_rank, *my_padded_rows);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (*rows_per_node <= 0 || *rows_per_node > matrix_size) {
        LOG("P%d ERROR: Invalid rows_per_node: %d\n", my_rank, *rows_per_node);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    LOG("P%d will handle %d padded rows \
        (%d upper padding, %d working rows, %d lower padding)\n",
        my_rank, *my_padded_rows, *my_top_padding, *rows_per_node,
        *my_bottom_padding);
}

/**
 * @brief   Executes convolution processing on the assigned matrix portion.
 *
 * @details Applys the convolution filter to each cell in the processes assigned
 *          row range, excluding the padding regions.
 *
 * @param   my_rank The current process rank for error reporting
 * @param   my_padded_submatrix Input submatrix including padding regions
 * @param   my_processed_submatrix Output submatrix for convolution results
 * @param   my_padded_rows Total rows in the padded submatrix
 * @param   rows_per_node Number of rows to actually process
 * @param   matrix_size Width of the matrix
 * @param   depth Convolution depth parameter
 * @param   my_top_padding Number of padding rows at top of submatrix
 */
void execute_convolution_processing(int my_rank, int *my_padded_submatrix,
                                   int *my_processed_submatrix,
                                   int my_padded_rows, int rows_per_node,
                                   int matrix_size, int depth,
                                   int my_top_padding)
{
    LOG("P%d applying convolution on %d rows (%d upper padding, \
        %d working rows)\n",
        my_rank, my_padded_rows, my_top_padding, rows_per_node);

    /* =====================================================================
     * CONVOLUTION PROCESSING LOOP
     * =====================================================================
     *
     * Processes each cell in the assigned work region
     */
    for (int row = my_top_padding; row < (rows_per_node + my_top_padding);
        row++) {
        for (int col = 0; col < matrix_size; col++) {
            int result = apply_convolution_filter(row, col, my_padded_submatrix,
                                                my_padded_rows,
                                                matrix_size, depth);
            if (result < 0) {
                LOG("P%d ERROR: Convolution failed at (%d,%d)\n", my_rank, row,
                    col);
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }

            /* Transforms the row coordinate from padded to output */
            int processed_row = row - my_top_padding;
            if (processed_row < 0 || processed_row >= rows_per_node) {
                LOG("P%d ERROR: Invalid processed_row %d (should be 0-%d)\n",
                    my_rank, processed_row, rows_per_node-1);
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }

            /* Stores convolution result in the output's submatrix */
            my_processed_submatrix[processed_row * matrix_size + col] = result;
        }
    }

    LOG("P%d finished processing their submatrix\n", my_rank);
}

/**
 * @brief   Main program's entry point and execution coordinator.
 *
 * @details Coordinates the complete distributed matrix convolution process from
 *          initialisation through to clean-up. It manages the MPI environment,
 *          coordinates work distribution, handles matrix I/O, and ensures for
 *          correct resource clean-up.
 *
 * @param   argc The number of command line arguments
 * @param   argv An array of command line argument strings
 * @return  `EXIT_SUCCESS` on successful completion,`EXIT_FAILURE` on error
 */
int main(int argc, char **argv)
{
    /* =====================================================================
     * VARIABLE DECLARATIONS
     * =====================================================================
     *
     * The processes and MPI's communication variables
     */
    int my_rank, nproc, depth, mpi_err, matrix_size = -1;
    int my_padded_rows, rows_per_node, my_top_padding, my_bottom_padding;
    int *cells_per_process = NULL, *starts_per_process = NULL;
    int *matrix = NULL, *my_padded_submatrix = NULL,
        *my_processed_submatrix = NULL;
    char *input_filename, *output_filename;

    /* =====================================================================
     * MPI ENVIRONMENT INITIALISATION
     * =====================================================================
     *
     * Initialises MPI and gets the process information
     */
    initialise_mpi_environment(&argc, &argv, &my_rank, &nproc);
    LOG("Initialised P%d of %d\n", my_rank, nproc);

    /* =====================================================================
     * COMMAND LINE ARGUMENT PROCESSING
     * =====================================================================
     *
     * Parses and validates program arguments
     */
    if (parse_command_line_args(argc, argv, &input_filename, &output_filename,
        &depth) != 0) {
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* =====================================================================
     * MASTER PROCESS: MATRIX'S FILE I/O
     * =====================================================================
     *
     * Master process reads input matrix and handles any special cases
     */
    if (my_rank == MASTER_RANK) {
        matrix = load_matrix_from_file(input_filename, &matrix_size);
        printf("Master process reads a %dx%d matrix from file\n",
            matrix_size, matrix_size);

        if (matrix_size <= 0 || !matrix) {
            LOG("Failed to read matrix from file: %s\n", input_filename);
            deallocate_matrix_safely(&matrix);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        /* Handles for zero depth cases */
        if (depth == 0) {
            LOG("Zero depth set. No work to do\n");
            int result = save_matrix_to_file(output_filename, matrix,
                matrix_size);
            if (result != 0) {
                LOG("Failed to write matrix to output file %s (error %d)\n",
                    output_filename, result);
            }
            deallocate_matrix_safely(&matrix);
            MPI_Finalize();
            return EXIT_SUCCESS;
        }
    }

    /* =====================================================================
     * MATRIX SIZE BROADCAST
     * =====================================================================
     *
     * Shares the matrix dimensions with all processes
     */
    mpi_err = MPI_Bcast(&matrix_size, 1, MPI_INT,
        MASTER_RANK, MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d error during broadcast of matrix size\n", my_rank);
        if (my_rank == MASTER_RANK) deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* =====================================================================
     * WORK DISTRIBUTION CALCULATION
     * =====================================================================
     *
     * Calculates how the work is divided among processes
     */
    calculate_workload_distribution(my_rank, matrix_size, depth, nproc,
                                  &rows_per_node, &my_top_padding,
                                  &my_bottom_padding, &my_padded_rows);

    /* =====================================================================
     * MEMORY ALLOCATION PHASE
     * =====================================================================
     *
     * Allocates memory for the local submatrix and communication arrays
     */
    my_padded_submatrix = allocate_matrix_memory(my_padded_rows,
        matrix_size);
    if (!my_padded_submatrix) {
        LOG("P%d failed to allocate padded submatrix\n", my_rank);
        if (my_rank == MASTER_RANK) deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Allocates arrays for `MPI_Scatterv` communication parameters */
    cells_per_process = (int *) malloc(nproc * sizeof(int));
    starts_per_process = (int *) malloc(nproc * sizeof(int));
    if (!cells_per_process || !starts_per_process) {
        LOG("P%d failed to allocate communication arrays\n", my_rank);
        if (my_rank == MASTER_RANK) deallocate_matrix_safely(&matrix);
        deallocate_matrix_safely(&my_padded_submatrix);
        deallocate_matrix_safely(&cells_per_process);
        deallocate_matrix_safely(&starts_per_process);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* =====================================================================
     * MASTER PROCESS: `SCATTERV` PARAMETERS CALCULATION
     * =====================================================================
     *
     * Determines data distribution parameters for all processes
     */
    if (my_rank == MASTER_RANK) {
        for(int proc = 0; proc < nproc; proc++) {
            int top_padding   =  calculate_padding_size(proc, matrix_size,
                                                       depth, rows_per_node,
                                                       PADDING_UP);
            int bottom_padding = calculate_padding_size(proc, matrix_size,
                                                       depth, rows_per_node,
                                                       PADDING_DOWN);
            int padded_portion = top_padding + rows_per_node + bottom_padding;

            cells_per_process[proc] = padded_portion * matrix_size;
            starts_per_process[proc] = (
                (proc * rows_per_node) - top_padding) * matrix_size;
            LOG("P%d will be given %d cells (%d rows) "
                "at starting position %d (in row %d)\n",
                proc, cells_per_process[proc], padded_portion,
                starts_per_process[proc],
                starts_per_process[proc] / matrix_size);
        }
        LOG("Master process has computed "
            "cells_per_process and starts_per_process\n");
    }

    /* =====================================================================
     * `SCATTERV` PARAMETERS COMMUNICATIONS
     * =====================================================================
     *
     * Shares the distribution parameters with all processes
     */
    mpi_err = MPI_Bcast(cells_per_process, nproc,
                        MPI_INT, MASTER_RANK, MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during broadcast of cells_per_process\n",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }
    mpi_err = MPI_Bcast(starts_per_process, nproc,
                        MPI_INT, MASTER_RANK, MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during communication of \
             starts_per_process\n",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }
    LOG("P%d has received cells_per_process[me]=%d "
        "and starts_per_process[me]=%d\n",
        my_rank, cells_per_process[my_rank], starts_per_process[my_rank]);

    /* =====================================================================
     * DEBUGGING OUTPUT FOR THE`SCATTERV` OPERATION
     * =====================================================================
     *
     * Logs all parameters before matrix distribution
     */

    LOG("Before Scatterv, P%d's data is:\n"
        " - sndbuf  = %p\n"
        " - sndcnts = %p (me=%d)\n"
        " - displs  = %p (me=%d)\n"
        " - recvbuf = %p\n"
        " - recvcnt = %d\n"
        " - root    = %d\n",
        my_rank,                       /* Process rank */
        (void*)matrix,                 /* Sends buffer address */
        (void*)cells_per_process,      /* Array of cells per process */
        cells_per_process[my_rank],    /* Cells for this process */
        (void*)starts_per_process,     /* Array of starting positions */
        starts_per_process[my_rank],   /* Beginning position for this process */
        (void*)my_padded_submatrix,    /* Received buffer address */
        my_padded_rows * matrix_size,  /* Elements within the receive buffer */
        MASTER_RANK                    /* Rank of a process */
    );

    /* Synchronisation before the matrix distribution */
    mpi_err = MPI_Barrier(MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during MPI barrier.\n",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* =====================================================================
     * MATRIX DISTRIBUTION PHASE
     * =====================================================================
     *
     * Distribute matrix portions to all processes using MPI_Scatterv
     */
    if (my_rank == MASTER_RANK) {
        LOG("\n");
        LOG("# ==============================================================="\
                "==============\n");
        LOG("# MPI GATHER AND RESULT COLLECTION\n");
        LOG("# ==============================================================="\
                "==============\n");
    }
    mpi_err = MPI_Scatterv(
        matrix,                         /* Sends buffer */
        cells_per_process,    /* Array of elements to each process */
        starts_per_process,       /* Array of start positions process */
        MPI_INT,               /* Sends data type */
        my_padded_submatrix,            /* Receives buffer */
        my_padded_rows * matrix_size,   /* Element in receive buffer */
        MPI_INT,                /* Receivea the data type */
        MASTER_RANK,               /* Rank of source's process */
        MPI_COMM_WORLD                  /* Communicator */
    );
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during Scatterv operation.\n",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        deallocate_matrix_safely(&my_padded_submatrix);
        free(cells_per_process);
        free(starts_per_process);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    LOG("P%d received data:\n%s",
        my_rank,
        convert_matrix_to_string(my_padded_submatrix, my_padded_rows,
            matrix_size));

    /* Cleans up the communication parameter arrays */
    free(cells_per_process);
    free(starts_per_process);
    LOG("P%d has freed their cells_per_process and starts_per_process\n",
        my_rank);

    /* =====================================================================
     * OUTPUT MATRIX ALLOCATION
     * =====================================================================
     *
     * Allocates the memory for processed results
     */
    my_processed_submatrix = allocate_matrix_memory(rows_per_node,
        matrix_size);
    if (!my_processed_submatrix) {
        LOG("P%d experienced an error allocating memory for processed matrix",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        deallocate_matrix_safely(&my_padded_submatrix);
        deallocate_matrix_safely(&my_processed_submatrix);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    LOG("P%d has allocated their %d-row by %d-col processed submatrix=%p\n",
        my_rank, rows_per_node, matrix_size, (void*)my_processed_submatrix);

    /* Synchronisation barrier before any processing */
    mpi_err = MPI_Barrier(MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during MPI barrier.\n",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* =====================================================================
     * CONVOLUTION PROCESSING PHASE
     * =====================================================================
     *
     * Applies a convolution filter to the assigned matrix part
     */
    execute_convolution_processing(my_rank, my_padded_submatrix,
                                    my_processed_submatrix, my_padded_rows,
                                    rows_per_node, matrix_size, depth,
                                    my_top_padding);

    /* Free padded submatrix when no longer needed */
    deallocate_matrix_safely(&my_padded_submatrix);
    LOG("P%d has freed their padded submatrix. Waiting for gather call\n",
        my_rank);

    /* =====================================================================
     * DEBUGGING OUTPUT FOR THE GATHER OPERATION
     * =====================================================================
     *
     * Logs all parameters before the result collection
     */
    LOG("Before Gather, P%d's data is:\n"
        " - sndbuf  = %p\n"
        " - sndcnt  = %d\n"
        " - recvbuf = %p\n"
        " - recvcnt = %d\n"
        " - root    = %d\n",
        my_rank,                        /* Processes rank */
        (void*)my_processed_submatrix,  /* Sends the buffer address */
        rows_per_node * matrix_size,    /* Elements within the send buffer */
        (void*)matrix,                  /* Receives the buffer address */
        matrix_size * matrix_size,      /* Elements within the receive buffer */
        MASTER_RANK                     /* Rank of the destination process */
    );

    /* The synchronisation barrier before the result collection */
    mpi_err = MPI_Barrier(MPI_COMM_WORLD);
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during MPI barrier.\n",
                my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* =====================================================================
     * RESULT COLLECTION PHASE
     * =====================================================================
     *
     * Gathers processed results at the master using `MPI_Gather`
     */
    mpi_err = MPI_Gather(
        my_processed_submatrix,                /* Sends buffer */
        rows_per_node * matrix_size, /* Number elements in buffer */
        MPI_INT,                      /* Sends data type */
        matrix,                                /* Receives buffer */
        rows_per_node * matrix_size,  /* Number of elements */
        MPI_INT,                       /* Receives data type */
        MASTER_RANK,                      /* Rank of destination process */
        MPI_COMM_WORLD                         /* Communicator */
    );
    if (mpi_err != MPI_SUCCESS) {
        LOG("P%d experienced an error during Gather operation.\n", my_rank);
        if (my_rank == MASTER_RANK)
            deallocate_matrix_safely(&matrix);
        deallocate_matrix_safely(&my_processed_submatrix);
        MPI_Abort(MPI_COMM_WORLD, mpi_err);
    }

    /* Frees the processed submatrix when no longer required */
    deallocate_matrix_safely(&my_processed_submatrix);
    LOG("P%d has freed their processed submatrix\n", my_rank);

    /* =====================================================================
     * MASTER PROCESS: OUTPUT FILE WRITING
     * =====================================================================
     *
     * Master writes the final results to the output file
     */
    if (my_rank == MASTER_RANK) {
        printf("Master process gathered final matrix \
                    (printing disabled)\n");
        printf("Master process has gathered the final matrix\n");
        int result = save_matrix_to_file(output_filename, matrix, matrix_size);
        if (result == -1) {
            LOG("Failed to write matrix to output file %s.\n", output_filename);
        } else if (result == -2) {
            LOG("Failed to close the file after "
            "writing matrix to output file %s.\n",
            output_filename);
        }
        LOG("Master process wrote matrix to file\n");
        deallocate_matrix_safely(&matrix);
    }

    /* =====================================================================
     * PROGRAM CLEANUP AND FINALISATION
     * =====================================================================
     *
     * Cleans up the MPI environment and exits cleanly
     */
    LOG("P%d has finished\n", my_rank);
    MPI_Finalize();
    return EXIT_SUCCESS;
}