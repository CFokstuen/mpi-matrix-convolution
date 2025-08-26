# @file    makefile
# @author  Carl Fokstuen (220124191)
# @course  COSC530 - Parallel and Distributed Computing
# @assign  Assignment 3 - Distributed Matrix Convolution
# @date    August, 2025

CC = mpicc
CFLAGS = -Wall -pedantic -O2 -g
LDFLAGS = -lm
BUILDDIR = build

# Source files
SOURCES = a3.c convolution.c matrix_utils.c matrix.c
OBJECTS = $(SOURCES:%.c=$(BUILDDIR)/%.o)

# Executables
MAIN = $(BUILDDIR)/a3
MKMATRIX = $(BUILDDIR)/mkRandomMatrix
GETMATRIX = $(BUILDDIR)/getMatrix

.PHONY: all clean run-param clean-all

all: $(BUILDDIR) $(MAIN) $(MKMATRIX) $(GETMATRIX)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# Main executable
$(MAIN): $(OBJECTS) $(BUILDDIR)/matrix.o
	$(CC) -o $@ $^ $(CFLAGS) $(LDFLAGS)

# Utilities
$(MKMATRIX): $(BUILDDIR)/mkRandomMatrix.o $(BUILDDIR)/matrix.o
	$(CC) -o $@ $^ $(CFLAGS) $(LDFLAGS)

$(GETMATRIX): $(BUILDDIR)/getMatrix.o $(BUILDDIR)/matrix.o
	$(CC) -o $@ $^ $(CFLAGS) $(LDFLAGS)

# Object files
$(BUILDDIR)/%.o: %.c
	$(CC) -c -o $@ $< $(CFLAGS)

# =============================================================================
# EXECUTION - Change SIZE, PROCS, DEPTH to any positive integer values
# =============================================================================

# Usage: make run-param SIZE=4 PROCS=1 DEPTH=1
#        make run-param SIZE=16 PROCS=8 DEPTH=3
#        make run-param SIZE=100 PROCS=12 DEPTH=5
run-param: all
	@echo ""
	@echo ""
	@echo "# ========================================================"
	@echo "# MATRIX GENERATION AND SETUP"
	@echo "# ========================================================"
	@echo "Running: $(SIZE)x$(SIZE) matrix, $(PROCS) processes, depth $(DEPTH)"
	./$(MKMATRIX) input_$(SIZE) $(SIZE)
	@echo "Generated $(SIZE)x$(SIZE) random matrix"
	@echo ""
	@echo "# ========================================================"
	@echo "# MPI INITIALISATION AND ARGUMENT PARSING"
	@echo "# ========================================================"
	mpirun -np $(PROCS) $(MAIN) input_$(SIZE) \
	       output_$(SIZE)_p$(PROCS)_d$(DEPTH) $(DEPTH)
	@echo ""
	@echo "# ========================================================"
	@echo "# OUTPUT FILE WRITING AND RESULTS DISPLAY"
	@echo "# ========================================================"
	@echo "Processing complete"
	@echo "Result:"
	./$(GETMATRIX) output_$(SIZE)_p$(PROCS)_d$(DEPTH) $(SIZE)
	@rm -f input_$(SIZE) output_$(SIZE)_p$(PROCS)_d$(DEPTH)

# Clean up
clean:
	rm -rf $(BUILDDIR)/

clean-all: clean
	rm -f *.matrix *.out

# =============================================================================
# EXAMPLES:
# make clean
# make run-param SIZE=4 PROCS=1 DEPTH=1       # 4x4, 1 process, depth 1
# make run-param SIZE=8 PROCS=2 DEPTH=2       # 8x8, 2 processes, depth 2
# make run-param SIZE=50 PROCS=10 DEPTH=3     # 50x50, 10 processes, depth 3
# =============================================================================