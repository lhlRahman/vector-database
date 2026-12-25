# Project context

Orientation for anyone (human or AI) picking up this codebase. Written from a
full read of `src/` at commit `342cac1` on 2026-12-24. Where these notes and the
code disagree, trust the code and fix the note.

## What this is

A from-scratch C++20 vector similarity-search engine with no external
dependencies: HNSW and flat search, a write-ahead-logged segmented store, SIMD
distance kernels, and a binary TCP protocol. It is a learning/portfolio project,
not a production database.

About 10k lines in `src/` and 7k in `test/`. The main class is `VectorDatabase`
(`src/core/vector_database.hpp`).

## Files here

| File | Read it when |
| --- | --- |
| [architecture.md](architecture.md) | You need the component map, or the path of an insert or search |
| [storage.md](storage.md) | You are touching durability, recovery, or on-disk formats |
| [api.md](api.md) | You are calling the C++ API or the TCP protocol |
| [development.md](development.md) | You are building, testing, fuzzing, or benchmarking |
| [known-issues.md](known-issues.md) | **Before trusting recovery, or the claims in the main README** |
| [branches-and-history.md](branches-and-history.md) | You want to know why something is the way it is, or what is unmerged |

## Five things to know first

1. **There are two storage engines, and most features apply to only one.**
   `Segmented` is the default. Exact search, GPU search, and the
   `AtomicPersistence` layer only do anything on the legacy `MMap` engine.
2. **One data-loss bug is still open.** After a failed write, such as a full disk,
   later writes can be lost. Five recovery bugs were fixed in December 2026. See
   [known-issues.md](known-issues.md).
3. **Do not run `make clean` without checking `build/` first.** In the original
   checkout, `build/arxiv-wt` is a git worktree with uncommitted paper edits.
4. **The README's numbers are old.** They date from May 2026, before the July
   HNSW rewrite, and several of its statements no longer match the code.
5. **One lock guards everything.** Only `VectorDatabase` locks. The classes
   underneath it are not thread-safe on their own.
