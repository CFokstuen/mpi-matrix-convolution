# MPI Matrix Convolution

## Overview

This C program uses the Message Passing Interface (MPI) to smooth a square matrix of integers. Each process handles a block of rows and receives enough neighbouring rows to calculate values across process boundaries. Rank 0 collects the results and writes the filtered matrix to a binary file.

## Author

- **Carl Fokstuen**

## Features

- Parallel processing across one or more MPI processes
- Adjustable neighbourhood size and distance-based weighting
- Utilities to generate random matrices and inspect individual cell values
- A single Make target to generate, process and display a matrix

## Requirements

- A Unix-like environment with Make and a C11 compiler
- An MPI implementation such as MPICH or Open MPI with `mpicc` and `mpirun`
- The C maths library (`libm`)

## Compilation

From the repository root, run

```sh
cd src
make
```

Run the remaining commands from `src/`. Make places all three executables in `build/`.

## Usage

For a quick demonstration, generate an 8 × 8 matrix and filter it with four processes.

```sh
make run-param SIZE=8 PROCS=4 DEPTH=2
```

The target prints the result and removes its temporary input and output files. To keep both files, run the tools separately.

```sh
./build/mkRandomMatrix <input_file> <size>
mpirun -np <processes> ./build/mpi_convolution <input_file> <output_file> <depth>
./build/getMatrix <output_file> <size>
```

### Parameters

| Parameter | Meaning |
| --- | --- |
| `size` | Number of rows and columns in the square matrix. |
| `processes` | Positive number of MPI processes. It must divide the matrix size evenly. |
| `input_file` | Binary matrix to read. |
| `output_file` | Destination for the filtered matrix. |
| `depth` | Radius of the square neighbourhood. Use a positive integer for parallel runs. |

### Examples

```sh
# Generate and inspect a 4 × 4 matrix
./build/mkRandomMatrix input.matrix 4
./build/getMatrix input.matrix 4

# Filter it using two processes and a 3 × 3 neighbourhood
mpirun -np 2 ./build/mpi_convolution input.matrix output.matrix 1
./build/getMatrix output.matrix 4
```

## File Structure

```text
.
├── CMakeLists.txt
├── README.md
└── src/
    ├── mpi_convolution.c   # MPI coordination and work distribution
    ├── convolution.c       # Neighbourhood weights and filtering
    ├── matrix_utils.c      # Memory allocation, padding and file I/O
    ├── matrix.c            # Binary matrix access
    ├── matrix.h            # Matrix interface
    ├── mkRandomMatrix.c    # Random matrix generator
    ├── getMatrix.c         # Matrix viewer
    └── makefile            # Build, demonstration and cleanup targets
```

## Algorithm

1. Rank 0 reads the input matrix and broadcasts its size with `MPI_Bcast`.
2. Each process calculates its share of rows and the extra rows it needs above and below that block.
3. Rank 0 distributes the overlapping blocks with `MPI_Scatterv`.
4. Each process calculates a rounded weighted average for every cell in its assigned rows. It skips neighbours outside the matrix.
5. `MPI_Gather` returns the processed rows to rank 0 in order, excluding the extra rows.
6. Rank 0 writes the assembled matrix to the output file.

## Example Output

For a 2 × 2 input with rows `[1, 2]` and `[3, 4]`, depth 1 includes all four cells in every neighbourhood. Their average is 2.5, which rounds to 3. Running `./build/getMatrix output.matrix 2` would display

```text
output.matrix[1][1] = 3
output.matrix[1][2] = 3
output.matrix[2][1] = 3
output.matrix[2][2] = 3
Finished reading  output.matrix
```

## Implementation Details

Depth controls the radius of a single pass. At depth 1, the centre and its eight immediate neighbours have equal weight. At depth 2, the filter covers up to 5 × 5 cells, and each cell in the outer ring has half the weight of the centre. At the edges, the filter divides by the sum of the weights of the available cells.

## Technical Notes

- Matrix files store native C `int` values in row-major order without a header. The MPI program infers the dimension from the file size. Supply that dimension to `getMatrix`, which labels rows and columns starting at 1.
- Use depth 0 only with one process. Rank 0 copies the input and exits early, which can leave other processes waiting for a broadcast.
- Diagnostic messages go to standard error. Use `getMatrix` to read the saved result.

## Cleaning Up

```sh
make clean       # Remove the build directory
make clean-all   # Also remove all *.matrix and *.out files in src/
```

## Testing

Compare a single-process run with a four-process run on the same input. This checks that splitting the rows preserves the result across process boundaries.

```sh
./build/mkRandomMatrix input.matrix 8
mpirun -np 1 ./build/mpi_convolution input.matrix one.matrix 2
mpirun -np 4 ./build/mpi_convolution input.matrix four.matrix 2
cmp one.matrix four.matrix
```

If the files are identical, `cmp` produces no output and exits successfully.
