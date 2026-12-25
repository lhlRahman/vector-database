# Development

Use the **Makefile**. The CMake build is incomplete on macOS (see
[known-issues.md](known-issues.md)). You need a C++20 compiler and nothing else.

## Everyday commands

```sh
make -j8 test          # all three suites, 123 tests
make unit-test         # 73 tests
make e2e-test          # 30 tests
make tcp-test          # 20 tests, uses port 19090
make tcp-server        # build/tcp_server
make simd-tail-test && ./build/simd_tail_test    # SIMD vs scalar; not in `make test`
```

- The three suites are independent and can run at the same time. Do not run two
  copies of `tcp-test` at once, because they share a port.
- There is no filter for running a single test. Comment out `run_test` lines in
  the suite's `main` if you need that.
- There is no CI configuration in the repo. Run the tests yourself.

## Use a separate build directory for sanitizers and fuzzing

Make does not notice when compiler flags change, and the fuzz targets write
sanitizer-built objects over the normal ones. Setting `BUILD_DIR` avoids mixing
them, and avoids `make clean`, which deletes everything under `build/`:

```sh
# AddressSanitizer + UBSan
make -j4 BUILD_DIR=build/asan \
  CXX="clang++ -fsanitize=address,undefined -fno-omit-frame-pointer -g" test

# ThreadSanitizer
make -j4 BUILD_DIR=build/tsan CXX="clang++ -fsanitize=thread -O1 -g" test

# Fuzzing on macOS
make BUILD_DIR=build/fuzz FUZZ_CC=c++ fuzz-wal FUZZ_RUN_FLAGS="-max_total_time=60"
```

Keep `BUILD_DIR` relative, since the Makefile runs binaries as `./$(BUILD_DIR)/...`.

## Fuzzing

Eight harnesses: `fuzz-protocol`, `fuzz-wal`, `fuzz-logentry`, `fuzz-mmap-file`,
`fuzz-distance`, `fuzz-sealed-segment`, `fuzz-db-ops`, and `fuzz-db-ops-mmap`.
`make fuzz` runs all of them, 60 seconds each by default. Do not combine it with
`-j`, because the targets write the same object files.

Apple's command-line tools do not include libFuzzer, so the default fails to
link on macOS. `FUZZ_CC=c++` switches to `test/fuzz_main_fallback.cpp`, which
mutates input at random without coverage guidance. Use LLVM clang for real
coverage-guided runs.

The fallback only checks its time limit every 65,536 runs. `fuzz-db-ops` manages
about 130 runs per second, so there `-max_total_time` has no useful effect and
`make fuzz` would take hours. Pass `FUZZ_RUN_FLAGS="-runs=1500"` instead.

## Benchmarks

| Target | Measures | Arguments |
| --- | --- | --- |
| `perf-test` | Insert, search, update, delete throughput | none |
| `bench-tcp` | Direct calls vs TCP | none |
| `bench-segmented-persistence` | Segmented vs MMap, including recovery | `TMPDIR` |
| `bench-hnsw-allocator` | Standard vs arena allocation | none |
| `bench-ann` | Recall vs QPS against exact results | `ANN_ARGS` |
| `bench-hnswlib` | The same, for hnswlib | `HNSWLIB_ARGS` |
| `bench-durability` | fsync cost, group commit, recovery | `DURABILITY_ARGS` |
| `bench-recall-staleness` | Recall at risk from un-synced writes | `ANN_ARGS` |
| `benchmark-gpu` | Metal vs CPU (builds only; run it yourself) | none |

- `bench-ann` uses synthetic data unless given `--data datasets/sift`.
  `datasets/fetch_sift.sh` downloads SIFT1M and clones hnswlib.
- For honest write numbers, point `TMPDIR` or `--dir` at a real disk. On macOS
  also pass `--full-fsync`.
- Run durability benchmarks one at a time. Disk contention distorts the timings.
- Results are written under `build/`, so `make clean` removes them.

## Conventions in this code

- Tests use a small hand-written harness. Add a `test_*` function and register
  it with `run_test` (or `RUN_TEST` in `test_tcp.cpp`) in `main`.
- Crash tests `fork()` and `_exit()` without shutting down
  (`test_db_group_commit_crash_recovery` is a good template). This simulates a
  process crash, not power loss.
- Comments explain *why*, often by describing the bug that led to the code. Keep
  that style.
- Mutating calls are `[[nodiscard]]`.
- A new source file must be added to `LIB_OBJS` in the Makefile, and to the
  object lists of any fuzz or benchmark target that needs it.
- Header dependencies are tracked for `src/`. Test files are rebuilt every time.
- Recovery tests should seal, then reopen **without** compacting. Compaction
  hides bugs in the sealed-segment load path.

## Environment variables

| Variable | Effect |
| --- | --- |
| `TMPDIR` | Where databases without an explicit path are created |
| `VDB_SHADER_PATH` | Path to `vector_ops.metal`, if not running from the repo root |
