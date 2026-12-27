# Known issues

Checked on 2026-12-24, on macOS 15 (arm64) with Apple clang. "Reproduced" means a
small program triggered it against the built library. Line numbers are from
`342cac1`.

## Fixed: recovery bugs in the segmented store

The `[Segmented Recovery]` tests in `test/unit_tests.cpp` cover all five. They
were written first and failed on `342cac1`.

| Bug | Fix |
| --- | --- |
| An updated or re-inserted key vanished after its segment was sealed and reopened | A tombstone only applies if it is newer than the live record |
| Writes made after a torn WAL record were lost on the next open | Recovery cuts the bad tail off, saving it as `wal.discarded` |
| Deletes made after a torn `tombstones.bin` entry were undone | Recovery rewrites the file |
| A crash between sealing and the manifest update blocked all inserts | Recovery moves that segment to the sealed list and starts a new mutable one |
| A segment directory abandoned by a crash was reused, and its old records hid new writes | New segments skip directories that already exist |

Opening a database damaged by the old code:

- **Vanished keys come back**, unless a compaction already dropped them.
- **Writes stuck behind a torn record are not restored.** They are kept in
  `wal.discarded` in the segment directory, in WAL record format, but nothing
  reads that file. Compaction deletes it with the segment.

Recovery now refuses to open a store, instead of guessing, when a WAL record has
a valid checksum but an unknown version, or `tombstones.bin` has a bad header.
`origin/fix/audit-findings` writes version 2 WAL records, so `main` will not open
a database that branch has written to.

## Open: a failed write can hide later ones (reproduced)

- **Trigger:** an append fails partway, for example because the disk is full. The
  process keeps running and later writes succeed.
- **Result:** those later writes are acknowledged, then lost on the next open.
- **Cause:** the `appendWal*` functions leave the partial record in place and the
  next append goes after it. It is the torn-WAL bug without a crash, so the fix
  above does not help: recovery cuts off (and saves) everything from that point.
- **Fix:** cut the file back to its previous length when an append fails. Handle
  issue 10 below at the same time.

## Surprising behavior

| # | Issue | Status |
| --- | --- | --- |
| 4 | The distance metric is not saved. A cosine database reopens as Euclidean and ranks differently. | Reproduced |
| 5 | The TCP server cannot be given a storage path, so its data does not survive a restart. | Reproduced |
| 6 | Temp databases are never cleaned up on macOS. `temp_directory_path()` ends in `/` there, so the comparison at `src/core/vector_database.cpp:118` always fails. | Reproduced |
| 7 | `enable_atomic_persistence` writes a log that is never replayed, and is ignored on Segmented even though the stats report it as enabled. | Reproduced on MMap |
| 8 | `setDistanceMetric` on Segmented leaves the old segment directories on disk for good. | Reproduced |
| 9 | `SearchMode::Exact` is ignored on Segmented. Do not use it as ground truth. | From code; also in `docs/benchmarks.md` |
| 10 | If `insertBatch` throws partway, that segment stops fsyncing later single writes until the next successful batch. | From code only |
| 11 | Segment directories abandoned by a crash stay on disk. They are skipped, never deleted. | From code; harmless apart from the space |

## Build and workspace

- **`make clean` deletes all of `build/`.** In the original checkout that
  includes `build/arxiv-wt`, a git worktree with uncommitted edits to the paper.
- **The CMake build is incomplete on macOS.** It skips the `.mm` file, so
  `libvector_database.a` has undefined `gpu_ops` symbols. It also includes
  `main` from `tcp_main.cpp`. Use the Makefile.
- **`make benchmark-gpu` fails on a fresh checkout.** Its rule uses `LIB_OBJS`
  before the Makefile defines it, so nothing builds the library first. Run
  `make test` before it.
- **`scripts/queue_*.sh` hardcode another machine's path** and will not run as
  they are.
- **The paper scripts need `docs/paper/`**, which exists only on
  `origin/fix/audit-findings`.

## Documentation that no longer matches the code

| Where | Says | Actually |
| --- | --- | --- |
| README | 100 tests | 123 (73 unit, 30 e2e, 20 TCP) |
| README | Three fuzz harnesses | Eight |
| README | Compaction runs in the background | Runs inside the write call, holding the lock |
| README, `docs/benchmarks.md` | Group commit is not implemented | `batchInsert` uses it |
| README | Quantization filters search candidates | No search path uses it |
| README | Temp directories are auto-cleaned | Not on macOS (issue 6) |
| README | Arena is a `monotonic_buffer_resource` | `unsynchronized_pool_resource` |
| README | `Statistics getStatistics()` | Returns `DatabaseStatistics` |
| `docs/benchmarks.md` | HNSW defaults 10/8/8 and 16/80/50 | 16/200/64 on both engines |
| `docs/benchmarks.md` | Arena is the segmented default | `VectorDatabase` passes `Standard` |
| `src/core/vector_database.cpp:1069` | The SIMD toggle does not affect search | It does; every kernel checks it |
| `src/storage/mmap_storage.hpp:87` | Callers hold an RCU guard | `RWLock` replaced RCU |

The performance tables in the README and `docs/benchmarks.md` were measured on
2026-05-04, before HNSW, the SIMD kernels, and the defaults changed in July.
Re-measure before quoting them.
