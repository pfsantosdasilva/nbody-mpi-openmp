# Makefile - Builds the N-body programs and runs the test suites.
#
# Targets:
#   all (default)  builds nbody_seq and nbody_hybrid in the project root; object
#                  files are placed in build/. Warnings are treated as errors.
#   test           runs tests/run_tests.sh against ./nbody_seq, then
#                  tests/run_hybrid_tests.sh against ./nbody_hybrid (mpirun
#                  --oversubscribe, P x OMP_NUM_THREADS matrix compared with
#                  the sequential output).
#   asan           builds nbody_hybrid_asan with AddressSanitizer and
#                  UndefinedBehaviorSanitizer and runs the hybrid tests against
#                  it. Leak detection is off because Open MPI itself reports
#                  leaks at exit; a small quarantine keeps each process near
#                  75 MB instead of 550 MB.
#   allgather-bench  builds allgather_bench (tools/allgather_bench.c) and runs
#                  it for every P in ALLGATHER_PROCS, writing one CSV with the
#                  MPI_Allgatherv time per step versus message size to
#                  ALLGATHER_OUT (default results/allgather.csv).
#   bench          runs the benchmark kit tools/run_bench.sh (build, tests,
#                  Allgatherv benchmark, tools/run_bench.py); results go to
#                  results/<name>/ and results_<name>.tar.gz, where the name
#                  is BENCH_NAME (environment label) or the host name.
#   bench-quick    the same with --quick (a few minutes, to check the kit).
#   plots          charts of results/$(BENCH_NAME)/ with tools/plot.py, in
#                  English and Portuguese, into results/$(BENCH_NAME)/plots/.
#                  BENCH_NAME (bench, bench-quick, plots) is the environment
#                  label, for example A; it defaults to the host name.
#   profile        builds nbody_seq_pg (-pg -fno-inline), runs it on a generated
#                  input (PROFILE_N bodies, PROFILE_STEPS steps) and writes the
#                  gprof flat profile and call graph to results/gprof_seq.txt.
#   view           opens the viewer (viewer/nbody_view.py) on a cold collapse of
#                  VIEW_N bodies (gen_input.py, dt VIEW_DT, seed VIEW_SEED) computed
#                  by nbody_hybrid with VIEW_P processes x VIEW_T threads and
#                  merging on collision (radius factor VIEW_RADIUS), VIEW_STEPS
#                  steps per frame; the input is build/view_input.txt.
#   report-data    runs tools/report_data.py: LaTeX macros, tables and Portuguese
#                  charts of the environments in report/environments.txt into
#                  report/generated/ and report/figures/.
#   report         report-data, then pdflatex twice on report/relatorio-nbody.tex;
#                  the PDF is Simulação-Paralela-de-N-Corpos-com-MPI-e-OpenMP.pdf
#                  in report/.
#   physics-figures  runs tools/physics_figures.py (needs nbody_seq): charts of the
#                  initial conditions (random disk, ring, virial ratio, collapse,
#                  merging) as report/figures/fis_*.pdf; rebuilt only when the
#                  script, the generator or nbody_seq change (about one minute).
#   slides         report-data and physics-figures, then pdflatex twice on
#                  slides/apresentacao.tex (Beamer, same macros and charts as the
#                  report); the PDF is
#                  Apresentação-N-Corpos-MPI-OpenMP.pdf in slides/.
#   dist           packs every file tracked by git into nbody-mpi-openmp.tar.gz
#                  (top directory nbody-mpi-openmp/), which builds and tests
#                  from scratch with make and make test.
#   clean          removes build outputs and binaries.

CC      := gcc
MPICC   := mpicc
CFLAGS  := -std=c17 -O3 -Wall -Wextra -Wpedantic -Werror
OMPFLAG := -fopenmp
LDLIBS  := -lm

all: nbody_seq nbody_hybrid

nbody_seq: build/nbody_seq.o build/nbody.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

build/nbody_seq.o: src/nbody_seq.c src/nbody.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

build/nbody.o: src/nbody.c src/nbody.h | build
	$(CC) $(CFLAGS) -c -o $@ $<

nbody_hybrid: build/nbody_mpi_omp.o build/nbody_hybrid_core.o
	$(MPICC) $(CFLAGS) $(OMPFLAG) -o $@ $^ $(LDLIBS)

build/nbody_mpi_omp.o: src/nbody_mpi_omp.c src/nbody.h | build
	$(MPICC) $(CFLAGS) $(OMPFLAG) -c -o $@ $<

build/nbody_hybrid_core.o: src/nbody.c src/nbody.h | build
	$(MPICC) $(CFLAGS) $(OMPFLAG) -c -o $@ $<

build:
	mkdir -p build

test: nbody_seq nbody_hybrid
	BIN=./nbody_seq ./tests/run_tests.sh
	BIN=./nbody_hybrid SEQ=./nbody_seq ./tests/run_hybrid_tests.sh

nbody_hybrid_asan: src/nbody_mpi_omp.c src/nbody.c src/nbody.h
	$(MPICC) $(CFLAGS) $(OMPFLAG) -g -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ src/nbody_mpi_omp.c src/nbody.c $(LDLIBS)

ASAN_OPTS := detect_leaks=0:quarantine_size_mb=4:thread_local_quarantine_size_kb=64:malloc_context_size=4

asan: nbody_seq nbody_hybrid_asan
	ASAN_OPTIONS=$(ASAN_OPTS) BIN=./nbody_hybrid_asan SEQ=./nbody_seq ./tests/run_hybrid_tests.sh

allgather_bench: tools/allgather_bench.c
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

ALLGATHER_PROCS ?= 1 2
ALLGATHER_OUT   ?= results/allgather.csv

allgather-bench: allgather_bench
	mkdir -p $(dir $(ALLGATHER_OUT))
	OMPI_MCA_rmaps_base_oversubscribe=1 sh -c 'h=1; for p in $(ALLGATHER_PROCS); do mpirun -np $$p ./allgather_bench | if [ $$h = 1 ]; then cat; else tail -n +2; fi || exit 1; h=0; done' >$(ALLGATHER_OUT).tmp
	mv $(ALLGATHER_OUT).tmp $(ALLGATHER_OUT)

BENCH_NAME ?= $(shell hostname)

bench:
	BENCH_NAME=$(BENCH_NAME) ./tools/run_bench.sh

bench-quick:
	BENCH_NAME=$(BENCH_NAME) ./tools/run_bench.sh --quick

plots:
	python3 tools/plot.py results/$(BENCH_NAME) --lang en --prefix $(BENCH_NAME)_
	python3 tools/plot.py results/$(BENCH_NAME) --lang pt --prefix $(BENCH_NAME)_pt_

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

VIEW_N      ?= 1000
VIEW_DT     ?= 20
VIEW_SEED   ?= 42
VIEW_P      ?= 2
VIEW_T      ?= 1
VIEW_RADIUS ?= 0.05
VIEW_STEPS  ?= 50

view: nbody_seq nbody_hybrid | build
	python3 tools/gen_input.py $(VIEW_N) $(VIEW_STEPS) $(VIEW_DT) $(VIEW_SEED) -o build/view_input.txt
	python3 viewer/nbody_view.py --hybrid $(VIEW_P) $(VIEW_T) --merge $(VIEW_RADIUS) --steps $(VIEW_STEPS) build/view_input.txt

REPORT_PDF := Simulação-Paralela-de-N-Corpos-com-MPI-e-OpenMP.pdf

report-data:
	python3 tools/report_data.py

report: report-data
	cd report && for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error relatorio-nbody.tex > /dev/null || { tail -20 relatorio-nbody.log; exit 1; }; done
	mv report/relatorio-nbody.pdf "report/$(REPORT_PDF)"

SLIDES_PDF := Apresentação-N-Corpos-MPI-OpenMP.pdf

PHYSICS_FIG := report/figures/fis_fusao.pdf

$(PHYSICS_FIG): tools/physics_figures.py tools/gen_input.py nbody_seq
	python3 tools/physics_figures.py --out report/figures

physics-figures: $(PHYSICS_FIG)

slides: report-data physics-figures
	cd slides && for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error apresentacao.tex > /dev/null || { tail -20 apresentacao.log; exit 1; }; done
	mv slides/apresentacao.pdf "slides/$(SLIDES_PDF)"

dist:
	git ls-files -z | tar --null -T - --transform 's,^,nbody-mpi-openmp/,' -czf nbody-mpi-openmp.tar.gz

clean:
	rm -rf build nbody_seq nbody_hybrid nbody_hybrid_asan nbody_seq_pg allgather_bench gmon.out

.PHONY: all test asan allgather-bench bench bench-quick plots view report-data report physics-figures slides dist profile clean
