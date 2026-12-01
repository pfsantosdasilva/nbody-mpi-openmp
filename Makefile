# Makefile - Builds the N-body programs and runs the test suite.
#
# Targets: all (default, builds nbody_seq and nbody_hybrid in the project root),
#          test, profile, clean.
# profile builds nbody_seq_pg (-pg -fno-inline), runs it on a generated input
# (PROFILE_N bodies, PROFILE_STEPS steps) and writes the gprof flat profile and
# call graph to results/gprof_seq.txt.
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

PROFILE_N     ?= 5000
PROFILE_STEPS ?= 50

nbody_seq_pg: src/nbody_seq.c src/nbody.c src/nbody.h
	$(CC) $(CFLAGS) -pg -fno-inline -o $@ src/nbody_seq.c src/nbody.c $(LDLIBS)

profile: nbody_seq_pg
	mkdir -p results build
	python3 tools/gen_input.py $(PROFILE_N) $(PROFILE_STEPS) 10 1 -o build/profile_input.txt
	rm -f gmon.out
	./nbody_seq_pg build/profile_input.txt > build/profile_output.txt
	gprof ./nbody_seq_pg gmon.out > results/gprof_seq.txt
	rm -f gmon.out

clean:
	rm -rf build nbody_seq nbody_hybrid nbody_seq_pg gmon.out

.PHONY: all test profile clean
