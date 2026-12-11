# Sparse matrix intake

Read integer-coordinate sparse matrix streams in two wire formats and compute
exact integer matrix/vector products. Duplicate contributions add with
arbitrary-precision integers, zero sums disappear from storage, and only
sequential `read(n)` / `readline(limit)` access is ever required.

## Formats

* **ASCII Matrix Market** — the `coordinate integer` profile, `general` or
  `symmetric` (lower triangle). A single ASCII stream is capped at 100000
  records, 65536 rows/columns and 512-byte lines. Optional comment lines are
  accepted before the dimension line and no data may follow the declared
  records.
* **MMB1 binary frames** — streams beginning with the `MMB1` magic are a
  concatenation of frames. Each frame is a 21-byte big-endian header
  (`magic, flags, rows, cols, record_count, payload_len`), a varint payload
  and a 4-byte CRC32 trailer over the header and payload.
  - flag `0x01` marks a symmetric (square, lower-triangle) frame; flag `0x02`
    selects cursor-delta coordinates instead of absolute ones; all other flag
    bits must be zero;
  - payloads use 7-bit-continuation `uvarint` (minimal encoding, up to 10
    bytes) and ZigZag `svarint`; absolute records are
    `(row: uvarint, col: uvarint, value: svarint)`, delta records are three
    `svarint`s applied to a per-frame cursor starting at `(1, 1)`;
  - frame bounds: dimensions in `[1, 65536]`, at most 250000 records and a
    payload of at most 4194304 bytes; the declared records must consume the
    payload exactly, coordinates must stay in range and symmetric frames must
    stay in the lower triangle;
  - `matrix.read` accepts one or more frames with identical dimensions; any
    malformed frame, CRC mismatch, dimension change or trailing byte raises
    `MatrixError`.

## API

* `matrix.read(source)` — parse an ASCII stream or an MMB1 frame stream and
  return a `Matrix(rows, cols, entries)` with zero-sum coordinates removed.
* `Matrix.multiply(vector)` — exact integer product; the vector must be a
  list of strict `int`s of length `cols`.
* `MatrixSession(rows, cols, *, symmetric=False)` — a long-running accumulator.
  - `ingest(source)` atomically merges one ASCII stream (returns `1`) or a
    sequence of MMB1 frames (returns the number of frames applied). A rejected
    stream or frame raises `MatrixError` with no side effect; previously
    applied frames survive and ingestion can continue. There is no 100000
    record cap across calls, and stored values are arbitrary-precision.
  - `solve(vector, *, max_stored_terms=None)` validates the vector like
    `multiply`; when a quota is given it is checked against the minimal
    canonical term count (lower-triangle nonzero terms while the effective
    square matrix is exactly symmetric, otherwise every nonzero coordinate).
  - `export(max_bytes, *, allow_binary=True)` builds the canonical candidates
    for every legal profile (`general`, plus lower-triangle `symmetric` when
    the effective matrix is symmetric). Records are ordered by 1-based
    `(row, col)`; values outside the signed 64-bit range are split into
    same-sign extreme records plus at most one remainder. ASCII candidates
    exist only when the record count is at most 100000; binary candidates use
    absolute or delta MMB1 frames sealed before exceeding 250000 records or
    4194304 payload bytes. The shortest candidate fitting `max_bytes` is
    returned and always round-trips through `matrix.read`; otherwise
    `MatrixError` is raised.
* `MatrixStore.open(directory, rows=None, cols=None, *, symmetric=False)` — a
  durable accumulator rooted at one directory (`str` or `os.PathLike`). The
  first open of an absent or empty directory requires `rows`/`cols` in
  `[1, 65536]` as strict `int`s and validates `symmetric`; the configuration
  is then persisted. Reopening an initialised directory with `rows`/`cols`
  omitted loads the saved configuration; supplying one requires both and they
  must match the saved configuration exactly (including `symmetric`).
  - Every successful `ingest`, `set_entry`, `set_entries`, `snapshot(name)`,
    `drop_snapshot` and `compact` call is a durable commit: a process that
    dies without calling `close()` still leaves all committed matrix data and
    named snapshots recoverable, and the directory stays writable.
  - `ingest(source)` follows `MatrixSession.ingest`'s stream contract. An
    ASCII stream commits atomically and returns `1`; an `MMB1` stream commits
    frame by frame, so a bad or CRC-mismatched frame `k` raises `MatrixError`
    while frames `1..k-1` are already durable and frame `k` leaves no trace.
    Recovery discards a torn journal tail (an interrupted commit) and repairs
    the log so writing can continue.
  - `snapshot(name=None)` returns an anonymous `MatrixSnapshot` valid only for
    the current process when `name` is `None`. Otherwise `name` must be an
    unused `str` of 1..64 `[A-Za-z0-9_-]` characters: the state is registered
    durably under that name and a handle is returned.
    `open_snapshot(name)` reopens a registered name (also after a restart),
    `list_snapshots()` returns live names in registration order and
    `drop_snapshot(name)` unregisters one durably. A `MatrixSnapshot` exposes
    `rows`, `cols`, `entries()`, `solve(...)` and `export(...)`, is read-only,
    and keeps its exact snapshot-time coordinates, symmetry quota and export
    output after later writes, drops, compaction or `store.close()`. Handles
    hold an open file descriptor, so many snapshots of a large matrix stay
    cheap: 32 snapshots of a 200000-entry store grow traced heap memory by far
    less than 8 MiB. Closing a handle is idempotent; later access raises
    `MatrixError`.
  - `compact(*, max_bytes=None)` folds duplicate and cancelled coordinates,
    releases journal segments no longer needed by the current state or any
    live named snapshot, and returns the total byte size of all regular files
    under `directory`. `max_bytes` must be a strict `int >= 0`; if the
    directory cannot be reduced to it, `MatrixError` is raised and the matrix,
    snapshots, open handles and reopenability are left untouched.
  - `close()` is idempotent; afterwards every other method raises
    `MatrixError`.

Python 3.11 standard library. The original synthetic example contains
duplicate coordinates and returns `[6, 2, 12]`; an incorrect triangular entry
is rejected.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```
