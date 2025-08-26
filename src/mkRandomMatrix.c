/**
 * @file    mkRandomMatrix.c
 * @author  Ian A. Mason (original), Carl Fokstuen (220124191) (adapted)
 * @course  COSC530 — Parallel and Distributed Computing
 * @assign  Assignment 3 — Distributed Matrix Convolution
 * @date    August, 2025
 * @version 1.0
 *
 * @brief   A random matrix generator for testing the convolution algorithm.
 *
 * @details This program generates square matrices filled with random
 *          integer values for testing the matrix convolution.
 *
 *
 * @note    Uses time-based seeding for different random sequences per run.
 *
 * @see     matrix.c - The matrix library for a file I/O operation
 * @see     a3.c - Main program that processes generated matrices
 */

#include <stdlib.h>
#include <stdio.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include "matrix.h"


/**
 * @brief   The Main entry point for random matrix generation utility.
 *
 * @details Generates a square matrix of specified dimensions filled with
 *          pseudo-random integer values.
 *
 * @param   argc Numbers of command line arguments
 * @param   argv Array of command line argument strings
 *
 * @return  0 on successful completion, 1 on error
 *
 * @note    Requires exactly two arguments: output filename and matrix dimension
 *          and uses time-based seeding for a pseudo-random number generation.
 */
int main(int argc, char *argv[]){
    int fd, matrix_size, row, col;
    
    /* Initialises a random number generator with the current time */
    srandom(time(NULL));
    
    /* Validates the command line arguments and creates an output file */
    if((argc != 3) ||
       ((fd = creat(argv[1], S_IRWXU)) == -1) ||
       ((matrix_size = atoi(argv[2])) <= 0)){
        fprintf (stderr, "Usage: %s matrix_file dimension\n", argv[0]);
        exit(1);
       }
    
    /* Generates random values for each matrix's position */
    for(row = 1; row <= matrix_size; row++)
        for(col = 1; col <= matrix_size; col++)
            if(set_slot(fd,matrix_size,row,col, random()/1000000) == -1){
                fprintf(stderr,"set_slot failed at [%d][%d]\n", row, col);
                exit(1);
            }

    fprintf (stderr, "Finished writing %s\n", argv[1]);
    return 0;
}