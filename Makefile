# Makefile - Builds the N-body programs and runs the test suite.
#
# Targets: all (default, builds nbody_seq and nbody_hybrid in the project root),
#          test, clean.
# Object files are placed in build/. Warnings are treated as errors.
# test runs tests/run_tests.sh against ./nbody_seq.

CC      := gcc
MPICC   := mpicc
CFLAGS  := -std=c17 -O3 -Wall -Wextra -Wpedantic -Werror
OMPFLAG := -fopenmp
LDLIBS  := -lm

all: nbody_seq nbody_hybrid

# --- Sequencial Version ---
nbody_seq: build/nbody_seq.o build/nbody.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

build/nbody_seq.o: src/nbody_seq.c src/nbody.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/nbody.o: src/nbody.c src/nbody.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

# --- Hybrid Version (MPI + OpenMP) ---
nbody_hybrid: build/nbody_mpi_omp.o build/nbody_hybrid_core.o
	$(MPICC) $(CFLAGS) $(OMPFLAG) -o $@ $^ $(LDLIBS)

build/nbody_mpi_omp.o: src/nbody_mpi_omp.c src/nbody.h | build
	$(MPICC) $(CFLAGS) $(OMPFLAG) -c -o $@ $<

build/nbody_hybrid_core.o: src/nbody.c src/nbody.h | build
	$(MPICC) $(CFLAGS) $(OMPFLAG) -c -o $@ $<

build:
	mkdir -p build

test: nbody_seq
	BIN=./nbody_seq ./tests/run_tests.sh

clean:
	rm -rf build nbody_seq nbody_hybrid gmon.out

.PHONY: all test clean
