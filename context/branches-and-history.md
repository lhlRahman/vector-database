# Branches and history

State as of 2026-12-24.

## Branches

| Branch | State |
| --- | --- |
| `main` | `342cac1`, 2026-07-22 |
| `origin/code-audit-benchmarks` | Fully merged through PR #1 |
| `origin/fix/audit-findings` | **Not merged**, last commit 2026-07-25 |

### What is on `origin/fix/audit-findings`

About 157k added lines, mostly paper data and figures. It split from `main` at
`0b17c59`, and merging it now conflicts in at least the Makefile,
`vector_database.cpp`, `segment.cpp`, and the SIMD code. It contains:

- **Its own fixes for three of the recovery bugs** now fixed on `main` (see
  [known-issues.md](known-issues.md)). They work differently and use a version 2
  WAL format, so expect conflicts in `segment.cpp` and `segmented_vector_store.cpp`.
- **A paper**, `docs/paper/honest-durability.tex`, on the cost of making
  graph-based vector search crash-safe: the "durability tax", group commit, and
  snapshot versus WAL-replay recovery.
- **A recall-aware committer** (`src/features/recall_commit_policy.*`). Writes
  may be acknowledged before fsync, within a limit on how much search recall a
  crash could cost.
- **Its test suites** (`test/committer_*.cpp`) and power-loss tooling built on
  `dm-log-writes`.
- **`docs/AUDIT_FIXES.md`**, a log of the 58 audit findings and their fixes. It
  explains many of the comments in `main`.

`build/arxiv-wt` in the original checkout is a worktree of this branch's last
commit, with uncommitted edits to the paper and `scripts/make_arxiv.sh`.

## Why the code looks this way

| Change | Reason |
| --- | --- |
| Epoch RCU became `RWLock` | ThreadSanitizer showed readers racing with writers |
| KD-tree, LSH, and random-projection indexes removed | Unused experiments; HNSW and flat search remain |
| Segmented became the default engine | MMap is not durable per write and opens slowly |
| The segmented "Buffered" WAL mode removed | It could silently lose recent writes on power failure |
| HNSW neighbor selection rewritten | "Closest M" left the graph hard to navigate; recall stuck near 0.4 |
| Arena moved to a pool allocator | The monotonic buffer never freed; about 2 GB peak at 30k nodes |
| WAL checksum became CRC-32 over header and payload | The old one was FNV over the payload, so a bad header could pass |
| `fsync` helpers throw on failure | Errors used to be swallowed and reported as success |
| SIMD chosen at runtime | Build-time AVX flags risked crashes on older CPUs |
| HTTP/JSON API replaced by binary TCP | Smaller frames and no text parsing |
