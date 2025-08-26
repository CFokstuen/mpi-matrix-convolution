/**
 * @file    getMatrix.c
 * @author  Ian A. Mason (original), Carl Fokstuen (220124191) (adapted)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assignment 3 - Distributed Matrix Convolution
 * @date    August, 2025 (adapted from the March 1999 original)
 * @version 1.0
 *
 * @brief   Matrix display program for reading and printing matrix files.
 *
 * @details This program reads binary matrix files and displays their
 *          contents in a human-readable format. It serves as a verification
 *          tool for the distributed matrix convolution program, allowing users
 *          to inspect their input matrices and validate any output results.
 *
 * @note    Uses 1-based indexing for display consistency with notation.
 *
 * @see     matrix.c - A matrix library for file I/O operations
 * @see     mkRandomMatrix.c - The utility for generating test matrices
 * @see     a3.c - The main program that creates matrices to that are displayed
 */

#include <stdlib.h>
#include <stdio.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "matrix.h"

/**
 * @brief   Main entry point for the matrix display utility.
 *
 * @details Reads a binary matrix file and displays its contents to a
 *          formatted, and human-readable format. Each matrix element is
 *          displayed with its coordinates for verification and
 *          any required debugging of the matrix's operations.
 *
 * @param   argc Numbers of command line arguments
 * @param   argv Array of command line argument strings
 *
 * @return  0 on successful completion, 1 on error
 *
 * @note    Requires exactly two arguments: matrix filename and dimension.
 *          Opens the file in read-only mode for inspection, and
 *          uses a 1-based indexing for consistency.
 */
int main(int argc, char *argv[]){
    int fd, matrix_size, row, col, slot;
    
    /* Validates the command line arguments and opens the matrix's file */
    if((argc != 3) ||
       ((fd = open(argv[1], O_RDONLY)) == -1) ||
       ((matrix_size = atoi(argv[2])) <= 0)){
        fprintf(stderr,"Usage: %s matrix_file dimension\n", argv[0]);
        exit(1); }
    
    /* Reads and displays each matrix element with its coordinates */
    for(row = 1; row <= matrix_size; row++)
        for(col = 1; col <= matrix_size; col++){
            if(get_slot(fd,matrix_size,row,col,&slot) == -1){
                fprintf(stderr,"get_slot failed at [%d][%d]\n",
                    row, col);
                exit(-1);
            }
            fprintf(stdout, "%s[%d][%d] = %d\n", argv[1], row,  col,
                slot);
        }
    
    /* Reports upon successful completion */
    fprintf (stdout, "Finished reading  %s\n", argv[1]);
    return 0;
}