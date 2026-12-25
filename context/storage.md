# Storage and durability

Read [known-issues.md](known-issues.md) alongside this. It lists the cases where
recovery does not do what this page describes.

## Segmented engine: files on disk

```
<storage_path>/
  manifest.txt                  source of truth: which segments exist
  segments/seg_00000001/
    segment.meta                state=mutable|sealed, counts, max_sequence
    wal.log                     mutable segments only; removed on seal
    wal.discarded               only after damage: bytes recovery cut off wal.log
    vectors.bin                 sealed: every record, including inactive ones
    tombstones.bin              sealed: (sequence, key) pairs
    hnsw.snapshot               sealed: serialized graph
```

`manifest.txt` is `key=value` text: `version`, `dimensions`, `next_segment_id`,
`latest_sequence`, `mutable`, `sealed` (comma-separated). A dimension mismatch
throws on open. **The distance metric is not stored.**

Integers are native little-endian. Every binary file starts with a magic number
and a version (currently 1).

### WAL record

`WalRecordHeader` in `src/storage/segment.cpp`, followed by key, metadata, and
raw floats:

| Field | Type |
| --- | --- |
| magic `VWL1` | u32 |
| version, op (1 insert, 2 delete, 3 update) | u16, u16 |
| sequence | u64 |
| key_bytes, metadata_bytes, dimensions, vector_bytes | u32 each |
| crc32 | u32 |

The struct is written whole, so it takes 40 bytes on disk, including 4 bytes of
padding. The CRC-32 covers every header field before it plus the payload. The
sealed files have no checksum.

## Segment lifecycle

- **Seal:** write `vectors.bin`, `tombstones.bin`, `hnsw.snapshot`, then
  `segment.meta` as sealed, delete the WAL, create a new mutable segment, and
  write the manifest.
- **Compact:** copy live records from *all* sealed segments into one new sealed
  segment, write the manifest, then delete the old directories.
- **Open:** read the manifest. Sealed segments load the vectors and graph,
  rebuilding the graph if the snapshot is missing or unreadable. The mutable
  segment replays its WAL up to the first bad record, then moves everything from
  there on into `wal.discarded`, so new writes follow the last good record. A
  torn `tombstones.bin` is rewritten for the same reason.

When a key appears in several segments, the highest sequence number wins
(`rebuildKeyLocations`). Within a sealed segment, `tombstones.bin` also lists
versions that were replaced before sealing, so a tombstone counts only if its
sequence is higher than the live record's.

| Trigger | Default | Setting |
| --- | --- | --- |
| Seal mutable segment | 100,000 records | `max_mutable_segment_records` |
| Compact | more than 16 sealed segments | `max_sealed_segments` |
| Compact | any sealed segment at 25% tombstones | `max_tombstone_ratio` |

A clean shutdown flushes but does not seal, so the mutable segment always
replays its WAL on the next open.

## What is durable, and when

| Operation | fsyncs |
| --- | --- |
| `insert`, `update`, `remove` | One per call, before returning |
| `batchInsert` | One for the whole batch (group commit) |
| `batchUpdate`, `batchDelete` | One per row |

A crash during `batchInsert` can keep a prefix of the batch.

**macOS:** `fsync` does not flush the drive's own cache, so these guarantees do
not cover power loss by default. `vdb::io::set_full_fsync(true)` switches to
`F_FULLFSYNC`, which is much slower. Only `bench_durability --full-fsync` turns
it on today.

**tmpfs:** `fsync` does nothing there, so write benchmarks under a RAM-backed
`/tmp` measure CPU cost only.

`src/utils/atomic_write.hpp` holds the shared helpers. `atomic_write` writes a
uniquely named temp file, fsyncs it, renames it, then fsyncs the directory. The
helpers throw when something cannot be made durable; keep it that way.

## MMap engine

One file: a 4096-byte header (magic `VDBS`) followed by fixed-size slots. Each
slot is a 384-byte header plus the vector, rounded up to 64 bytes. The file
starts at 4096 slots and doubles when full.

Inserts write the payload first and set the `ACTIVE` flag last. There is no
fsync per write, so a crash can lose recent data. Opening rescans the slots and
rebuilds the HNSW graph from scratch.

## AtomicPersistence and CommitLog

An older WAL (`logs/`) and checkpoint (`data/main.db`) layer, used only by the
MMap engine with `enable_atomic_persistence=true`. Each operation is logged and
fsynced, but nothing replays the log on startup. Do not rely on it for recovery.
Its paths are relative to the working directory by default.
