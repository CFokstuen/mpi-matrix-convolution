/**
 * @file    matrix.c
 * @author  Ian A. Mason (original), Carl Fokstuen (220124191) (adapted)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assignment 3 - Distributed Matrix Convolution
 * @date    August, 2025 (adapted from March 1999 original)
 * @version 1.0
 *
 * @brief   A basic matrix library for a file-based matrix operation.
 *
 * @details This module provides the matrix I/O operations utilising
 *          file-based storage. Provided by the unit's coordinator, this library
 *          has been adapted for this task.
 *
 * @see     matrix_utils.c - High-level matrix utility functions
 * @see     a3.c - The main program using this matrix library
 */

#include <stdio.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

/**
 * @brief   Reads a single matrix element from the file storage.
 *
 * @details Retrieves the value of a matrix element from a binary matrix file
 *          using an efficient seek-based positioning. The function
 *          calculates the file's offset and then reads the integer value
 *          at the matrix's coordinates.
 *
 * @param   fd A file descriptor for the open matrix file
 * @param   matrix_size The dimension of the square matrix
 * @param   row Rows coordinate
 * @param   col Columns coordinate
 * @param   slot Pointers to store the retrieved values
 *
 * @return  0 on success, and -1 on error
 *
 * @note    Uses a 1-based indexing for mathematical consistency.
 *          Performs bounds checking before file operations.
 */
int get_slot(int fd, int matrix_size, int row, int col, int *slot){
  if((row <= 0) ||
     (col <= 0) ||
     (row > matrix_size) ||
     (col > matrix_size)){
    fprintf(stderr,"indices out of range");
    return -1;
  } else {
    off_t offset = (((row - 1)*matrix_size) + (col - 1))*sizeof(int);
    if(offset < 0){
      fprintf(stderr,"offset overflow");
      return -1; }
    else if(lseek(fd, offset, 0) < 0){
      perror("lseek failed");
      return -1; }
    else if(read(fd, slot, sizeof(int)) < 0){
      perror("read failed");
      return -1; };
    return 0;
  }
}

/**
 * @brief   Writes a single matrix element to the file's storage.
 *
 * @details Stores the value of a specific matrix element to a binary
 *          matrix file using efficient seek-based positioning. The function
 *          calculates the appropriate file offset and writes the integer value
 *          at the specified matrix coordinates.
 *
 * @param   fd File descriptor for the open matrix file
 * @param   matrix_size Dimension of the square matrix
 * @param   row Row coordinate (1-based indexing)
 * @param   col Column coordinate (1-based indexing)
 * @param   value Integer value to store at the specified position
 *
 * @return  0 on success, and -1 on error
 *
 * @note    Uses a 1-based indexing for consistency.
 *          Performs a bounds check before any file operations.
 */

int set_slot(int fd, int matrix_size, int row, int col, int value){
  if((row <= 0) ||
     (col <= 0) ||
     (row > matrix_size) ||
     (col > matrix_size)){
    fprintf(stderr,"indices out of range");
    return -1;
  } else {
    off_t offset = (((row - 1)*matrix_size) + (col - 1))*sizeof(int);
    if(offset < 0){
      fprintf(stderr,"offset overflow");
      return -1; }
    else if(lseek(fd, offset, 0) < 0){
      perror("lseek failed");
      return -1; }
    else if(write(fd, &value, sizeof(int)) < 0){
      perror("write failed");
      return -1; };
    return 0;
  }
}

int get_row(int fd, int matrix_size, int row, int matrix_row[]){
  int column;
  if(row > matrix_size){
    fprintf(stderr,"index out of range");
    return -1;
  } else {
    off_t offset =  ((row - 1) * matrix_size)*sizeof(int);
    if(offset < 0){
      fprintf(stderr,"offset overflow");
      return -1; }
    else if(lseek(fd, offset, 0) < 0){
      perror("lseek failed");
      return -1; }
    else for(column = 0; column < matrix_size; column++)
      if(read(fd, &matrix_row[column], sizeof(int)) < 0){
        fprintf(stderr,"read failed column = %d\n",column);
        perror("read failed");
        return -1; };
    return 0;
  }
}

int set_row(int fd, int matrix_size, int row, int matrix_row[]){
  if(row > matrix_size){
    fprintf(stderr,"indexes out of range");
  return -1;
  } else {
    int column;
    off_t offset = ((row - 1) * matrix_size)*sizeof(int);
    if(offset < 0){
      fprintf(stderr,"offset overflow");
      return -1; }
    else if(lseek(fd, offset, 0) < 0){
      perror("lseek failed");
      return -1; }
    else for(column = 0; column < matrix_size; column++)
      if(write(fd, &matrix_row[column], sizeof(int)) < 0){
        perror("write failed");
        return -1; };
    return 0;
  }
}

int get_column(int fd, int matrix_size, int col, int matrix_col[]){
  int row;
  if(col > matrix_size){
    fprintf(stderr,"index out of range");
    return -1;
  } else {
    off_t offset;
    for(row = 1; row <= matrix_size; row++){
      offset =  ((row - 1) * matrix_size + (col - 1)) * sizeof(int);
      if(offset < 0){
        fprintf(stderr,"offset overflow");
        return -1; }
      else if(lseek(fd, offset, 0) < 0){
        perror("lseek failed");
        return -1; }
      else if(read(fd, &matrix_col[row - 1], sizeof(int)) < 0){
        fprintf(stderr,"read failed row = %d\n", row);
        perror("read failed");
        return -1; };
    }
    return 0;
  }
}