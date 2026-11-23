# Makefile - Builds the N-body programs and runs the test suite.
#
# Targets: all (default, builds nbody_seq in the project root), test, clean.
# Object files are placed in build/. Warnings are treated as errors.
# test runs tests/run_tests.sh against ./nbody_seq.

CC      := gcc
CFLAGS  := -std=c17 -O3 -Wall -Wextra -Wpedantic -Werror
LDLIBS  := -lm

all: nbody_seq

nbody_seq: build/nbody_seq.o build/nbody.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

build/%.o: src/%.c src/nbody.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build:
	mkdir -p build

test: nbody_seq
	BIN=./nbody_seq ./tests/run_tests.sh

clean:
	rm -rf build nbody_seq gmon.out

.PHONY: all test clean
