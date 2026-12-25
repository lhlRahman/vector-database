# Architecture

## Component map

```
TCPServer / TCPClient          src/api/            binary protocol, thread pool
        |
VectorDatabase                 src/core/           facade: RWLock, cache, stats
        |
        +-- Segmented engine (default)             src/storage/
        |     SegmentedVectorStore                 manifest, key -> segment map
        |       +-- VectorSegment (1 mutable)      WAL + in-memory records + HNSW
        |       +-- VectorSegment (N sealed)       vectors.bin + HNSW snapshot
        |
        +-- MMap engine (legacy, opt-in)
              MMapStorage                          fixed-size slots in one file
              FlatIndex | HNSWIndex | Metal GPU    chosen per query
              AtomicPersistence -> CommitLog       optional second WAL
```

Shared pieces: `HNSWIndex` and `FlatIndex` (`src/algorithms/`), `simd_ops`
(`src/optimizations/`), distance metrics (`src/utils/`), and `QueryCache`
(`src/features/`).

## Which features work on which engine

| Feature | Segmented (default) | MMap |
| --- | --- | --- |
| HNSW search | Always, one graph per segment | When `SearchMode::HNSW` |
| Exact search | No, `SearchMode::Exact` is ignored | When `SearchMode::Exact` |
| Metal GPU search | No, `enableGPU` has no effect | Euclidean only, above `gpu_threshold` (1000) |
| fsync per write | Yes | No, only on `flush`/`checkpoint`/close |
| `enable_atomic_persistence` | Ignored | Writes a log that is never replayed |
| `batchInsert` failure | Commits the valid rows | Rolls back the whole batch |
| Key / metadata length | Unlimited in-process | 120 / 248 bytes, throws beyond |

`storage_path` is a **directory** for Segmented and a **file** for MMap.

## Insert on the default engine

1. `VectorDatabase::insert` takes the write lock and checks dimensions and NaN.
2. `SegmentedVectorStore::insert` rejects duplicate keys and assigns a global
   sequence number.
3. `VectorSegment::insert` appends a CRC'd WAL record and fsyncs, then applies
   it to memory and the HNSW graph.
4. `maybeSealMutableSegment` seals at 100,000 records; `maybeCompact` merges
   sealed segments. Both run **synchronously, holding the write lock**.
5. The query cache is invalidated by bumping a generation counter.

An update appends the new version to the mutable segment. If the old version is
in a sealed segment it stays there, and `key_locations_` decides which is live.

## Search on the default engine

1. Take the read lock and check the query cache.
2. Ask each segment for `2k` candidates from its own HNSW graph.
3. Drop hits whose key now lives in a different segment, then sort, dedupe, and
   return the top `k`.

Deleted and superseded records are filtered *after* the graph walk, so a search
can return fewer than `k` results when many of them sit near the query.

`similaritySearchWithMetadata` and `batchSimilaritySearch` skip the cache on
this engine.

## HNSW

`src/algorithms/hnsw_index.cpp`. A standard Malkov-Yashunin implementation:

- Neighbors are chosen by the diversifying heuristic (Algorithm 4) with backfill,
  not by "closest M". The older rule capped recall at about 0.4.
- `getDistance` switches on a metric resolved at construction, avoiding a
  virtual call in the graph walk. Custom metrics fall back to the virtual path.
- The visited set is a `thread_local` versioned array, so concurrent readers do
  not share state.
- Deletes are tombstones. Nodes are only reclaimed when a segment is compacted
  or an index is rebuilt.
- Vectors are never copied in. They are read through a `VectorAccessor`
  callback that maps a slot ID to a float pointer.

Defaults on both engines: `M=16`, `ef_construction=200`, `ef_search=64`. Search
uses `max(ef_search, k)`.

## SIMD

`src/optimizations/simd_operations.cpp` picks kernels once at first use: NEON on
ARM; on x86, AVX2+FMA if the CPU has it, otherwise SSE2. No `-mavx` flags are
needed. `enableSIMD(false)` switches the whole **process** to scalar kernels.

## Concurrency

- `RWLock` wraps `std::shared_mutex`: shared for reads, exclusive for writes. It
  replaced an epoch-RCU design that ThreadSanitizer showed was unsound.
- `QueryCache`, `AtomicPersistence`, and the GPU buffer have their own mutexes,
  because searches modify them while holding only the read lock.
- `MMapStorage::grow` remaps the file, so pointers from `vector_ptr` must not
  outlive the lock.

## Code nothing calls

| Code | State |
| --- | --- |
| `ScalarQuantizer` in `VectorDatabase` | Trained when an MMap database opens; no search reads it |
| `VectorDatabase::loadExistingData` | Never called, so the `AtomicPersistence` log is never replayed |
| `AtomicPersistence::saveDatabase`, `shouldCheckpoint` | Never called |
| `AtomicBatchInsert::executeBatch*` | Never called; only its types and stats are used |
| `parallel_ops`, `RandomGenerator` | No callers in `src/` or `test/` |
