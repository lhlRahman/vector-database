# API and protocol

## C++

```cpp
VectorDatabase db(
    /*dimensions=*/128,
    VectorDatabase::SearchMode::HNSW,
    /*enable_atomic_persistence=*/false,
    /*enable_batch_operations=*/true,
    PersistenceConfig{},
    /*enable_query_cache=*/true,
    /*cache_capacity=*/1000,
    /*storage_path=*/"/path/to/db",      // empty = throwaway temp directory
    VectorDatabase::StorageEngine::Segmented);
db.initialize();                          // required before any other call
```

### Behavior that is easy to miss

- `insert` returns `false` for a duplicate key **or** a NaN vector. `update` and
  `remove` return `false` when the key is missing.
- A dimension mismatch throws `std::invalid_argument`; using the database before
  `initialize()` throws `std::runtime_error`.
- Batch methods throw unless `enable_batch_operations` is true. It is **off** by
  default.
- On Segmented, `batchInsert` skips duplicate keys and still reports success.
  Compare `operations_committed` with the number of keys you sent.
- `configureHNSW` on Segmented affects only segments created afterwards. Call it
  before `initialize()` to cover all of them.
- `setDistanceMetric` on Segmented rewrites every vector into a new mutable
  segment with one fsync per record. It is slow on a large database.
- The metric is not saved. Call `setDistanceMetric` again, before
  `initialize()`, each time you open a non-Euclidean database.
- Every metric returns a distance (lower is closer). `CosineSimilarity` returns
  `1 - cosine`, and `1.0` if either vector is all zeros.

## TCP server

```sh
make tcp-server
./build/tcp_server --dims 128 --host 127.0.0.1 --port 9090 --threads 4
```

- **No storage option.** Every start uses a new temp directory, so data does not
  survive a restart.
- **No authentication or TLS**, and the default host is `0.0.0.0`. Pass
  `--host 127.0.0.1` unless you mean to expose it.
- Each connection holds one worker thread until it closes. With the default of
  4 threads, a fifth client waits.
- A complete request must arrive within 30 seconds, so idle keep-alive
  connections are dropped after that.

### Wire format

Little-endian, defined in `src/api/protocol.hpp`:

```
request:   magic u16 (0x5644) | command u8 | payload_len u32 | payload
response:  magic u16 (0x5644) | status  u8 | payload_len u32 | payload
str = u16 length + bytes        payload limit = 64 MiB
```

Status: `0` OK, `1` ERROR (payload is a `str` message), `2` NOT_FOUND.

| Code | Command | Request payload | OK payload |
| --- | --- | --- | --- |
| 0x00 | PING | none | none |
| 0x01 | INSERT | key str, dims u32, floats, metadata str | none |
| 0x02 | SEARCH | dims u32, floats, k u32 | count u32, then (key str, distance f32) each |
| 0x03 | DELETE | key str | none |
| 0x04 | UPDATE | same as INSERT | none |
| 0x05 | GET | key str | dims u32, floats, metadata str |
| 0x06 | BATCH_INSERT | count u32, then INSERT payloads | committed u32, failed u32 |
| 0x07 | BATCH_DELETE | count u32, then key str each | committed u32, failed u32 |
| 0x08 | SET_ALGORITHM | `exact` or `hnsw` as str | none |
| 0x09 | SET_METRIC | `euclidean`, `manhattan`, or `cosine` as str | none |
| 0x0A | STATS | none | vectors, searches, inserts, deletes (u32 each) |

`SET_ALGORITHM` changes nothing in practice, because the server always uses the
Segmented engine. STATS values stop at the u32 maximum instead of wrapping.

`TCPClient` (`src/api/tcp_client.hpp`) wraps all of these. It is blocking, and
one instance should not be shared between threads.
