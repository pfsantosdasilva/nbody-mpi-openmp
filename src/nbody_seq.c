/*
 * nbody_seq.c - Sequential N-body program.
 *
 * Usage: nbody_seq input.txt
 * Reads and validates the input file (format in nbody.h) and writes the state
 * to stdout in the same format. Exit status: 0 on success, 1 on an input or
 * output error (message on stderr), 2 on a wrong number of arguments.
 */
#include <stdio.h>

#include "nbody.h"

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s input.txt\n", argc > 0 ? argv[0] : "nbody_seq");
        return 2;
    }
    nbody_t b;
    if (nbody_read(argv[1], &b) != 0) {
        return 1;
    }
    int rc = 0;
    if (nbody_write(&b, stdout) != 0 || fflush(stdout) != 0) {
        fprintf(stderr, "error writing output\n");
        rc = 1;
    }
    nbody_free(&b);
    return rc;
}
