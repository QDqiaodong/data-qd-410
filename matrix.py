"""Read bounded integer Matrix Market coordinate streams and multiply them.

Two wire formats are supported:

* the classic ASCII Matrix Market ``coordinate integer`` profile (general or
  symmetric, lower triangle);
* the binary ``MMB1`` framed format, with absolute or cursor-delta
  coordinates, uvarint/svarint payloads and a per-frame CRC32 trailer.

Only sequential ``read(n)`` / ``readline(limit)`` access is ever required on
the underlying source object.
"""
import json
import os
import re
import stat
import struct
import zlib
from dataclasses import dataclass

_MAGIC = b'MMB1'
_HEADER = struct.Struct('>4sBIIII')
_TRAILER = struct.Struct('>I')
_FRAME_HEADER = 21
_FRAME_TRAILER = 4
_MAX_DIM = 65536
_MAX_RECORDS = 250000
_MAX_PAYLOAD = 1 << 22
_ASCII_RECORD_LIMIT = 100000
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1
_FLAG_SYMMETRIC = 0x01
_FLAG_DELTA = 0x02
_PROFILE_GENERAL = b'general'
_PROFILE_SYMMETRIC = b'symmetric'


class MatrixError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Stream adapter: every source is consumed through sequential read/readline.
# ---------------------------------------------------------------------------

class _Stream:
    """Buffer a sequential source so bytes can be peeked without ``seek()``."""

    def __init__(self, source):
        self._source = source
        self._buf = bytearray()

    def _fill(self, size):
        while len(self._buf) < size:
            chunk = self._source.read(size - len(self._buf))
            if not chunk:
                break
            self._buf.extend(chunk)

    def peek(self, size):
        self._fill(size)
        return bytes(self._buf[:size])

    def read(self, size):
        if size is None or size < 0:
            parts = [bytes(self._buf)]
            self._buf.clear()
            while True:
                chunk = self._source.read()
                if not chunk:
                    break
                parts.append(chunk)
            return b''.join(parts)
        self._fill(size)
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def readline(self, limit):
        while len(self._buf) < limit and b'\n' not in self._buf:
            chunk = self._source.read(limit - len(self._buf))
            if not chunk:
                break
            self._buf.extend(chunk)
        newline = self._buf.find(b'\n')
        if newline >= 0:
            end = min(newline + 1, limit)
        else:
            end = min(len(self._buf), limit)
        out = bytes(self._buf[:end])
        del self._buf[:end]
        return out


# ---------------------------------------------------------------------------
# ASCII Matrix Market parsing (original bounded behaviour).
# ---------------------------------------------------------------------------

def line(source):
    raw = source.readline(513)
    if len(raw) > 512:
        raise MatrixError('line exceeds budget')
    try:
        return raw.decode('ascii').strip()
    except UnicodeError as error:
        raise MatrixError('non-ASCII matrix') from error


def numbers(text, n):
    parts = text.split()
    if len(parts) != n or any(len(p) > 20 for p in parts):
        raise MatrixError('invalid coordinate line')
    try:
        return tuple(map(int, parts))
    except ValueError as error:
        raise MatrixError('expected integers') from error


def _read_ascii_header(stream):
    header = line(stream).lower().split()
    if (header[:4] != ['%%matrixmarket', 'matrix', 'coordinate', 'integer']
            or len(header) != 5
            or header[4] not in ('general', 'symmetric')):
        raise MatrixError('unsupported Matrix Market profile')
    symmetric = header[4] == 'symmetric'
    text = line(stream)
    for _ in range(1024):
        if not text.startswith('%'):
            break
        text = line(stream)
    rows, cols, count = numbers(text, 3)
    if not (1 <= rows <= _MAX_DIM and 1 <= cols <= _MAX_DIM
            and 0 <= count <= _ASCII_RECORD_LIMIT) or (symmetric and rows != cols):
        raise MatrixError('invalid matrix dimensions or entry count')
    return rows, cols, symmetric, count


def _iter_ascii_records(stream, rows, cols, count, symmetric):
    """Yield validated ``(row, col, value)`` ASCII records without storing."""
    for _ in range(count):
        row, col, value = numbers(line(stream), 3)
        if not (1 <= row <= rows and 1 <= col <= cols
                and _INT64_MIN <= value <= _INT64_MAX) or (symmetric and row < col):
            raise MatrixError('coordinate outside declared triangle or range')
        yield row, col, value


def _read_ascii(stream):
    rows, cols, symmetric, count = _read_ascii_header(stream)
    entries = {}
    for row, col, value in _iter_ascii_records(stream, rows, cols, count, symmetric):
        key = row - 1, col - 1
        new_value = entries.pop(key, 0) + value
        if new_value:
            entries[key] = new_value
        if symmetric and row != col:
            mirror = col - 1, row - 1
            new_value = entries.pop(mirror, 0) + value
            if new_value:
                entries[mirror] = new_value
    if stream.read(1):
        raise MatrixError('data after declared coordinates')
    return rows, cols, symmetric, entries


# ---------------------------------------------------------------------------
# Varint codec.
# ---------------------------------------------------------------------------

def _uvarint_decode(buf, pos):
    value = 0
    for index in range(10):
        if pos >= len(buf):
            raise MatrixError('truncated uvarint')
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << (7 * index)
        if not (byte & 0x80):
            if index == 9 and byte > 1:
                raise MatrixError('uvarint exceeds 64-bit range')
            if index and byte == 0:
                raise MatrixError('non-minimal uvarint encoding')
            return value, pos
    raise MatrixError('uvarint longer than 10 bytes')


def _svarint_decode(buf, pos):
    unsigned, pos = _uvarint_decode(buf, pos)
    return (unsigned >> 1) ^ -(unsigned & 1), pos


def _uvarint_encode(value):
    if type(value) is not int or not (0 <= value <= _UINT64_MAX):
        raise MatrixError('uvarint value out of range')
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _svarint_encode(value):
    if type(value) is not int or not (_INT64_MIN <= value <= _INT64_MAX):
        raise MatrixError('svarint value out of range')
    return _uvarint_encode((value << 1) ^ (value >> 63))


# ---------------------------------------------------------------------------
# MMB1 framing.
# ---------------------------------------------------------------------------

def _read_frame(stream):
    """Read one complete frame, validating header bounds and CRC32.

    Returns ``(flags, rows, cols, record_count, payload bytearray)`` or
    ``None`` at clean EOF.  The payload is retained in memory (at most
    4 MiB) so the frame can be validated before it takes any effect.
    """
    header = stream.read(_FRAME_HEADER)
    if not header:
        return None
    if len(header) < _FRAME_HEADER:
        raise MatrixError('truncated MMB1 frame header')
    try:
        magic, flags, rows, cols, record_count, payload_len = _HEADER.unpack(header)
    except struct.error as error:
        raise MatrixError('malformed MMB1 frame header') from error
    if magic != _MAGIC:
        raise MatrixError('bad MMB1 magic')
    if flags & ~(_FLAG_SYMMETRIC | _FLAG_DELTA):
        raise MatrixError('reserved MMB1 flag bits are set')
    if not (1 <= rows <= _MAX_DIM and 1 <= cols <= _MAX_DIM):
        raise MatrixError('MMB1 dimensions out of range')
    if not (0 <= record_count <= _MAX_RECORDS and 0 <= payload_len <= _MAX_PAYLOAD):
        raise MatrixError('MMB1 frame counts out of range')
    symmetric = bool(flags & _FLAG_SYMMETRIC)
    if symmetric and rows != cols:
        raise MatrixError('symmetric MMB1 frame must be square')

    payload = bytearray()
    crc = zlib.crc32(header)
    remaining = payload_len
    while remaining:
        chunk = stream.read(min(remaining, 1 << 16))
        if not chunk:
            raise MatrixError('truncated MMB1 payload')
        payload.extend(chunk)
        crc = zlib.crc32(chunk, crc)
        remaining -= len(chunk)
    trailer = stream.read(_FRAME_TRAILER)
    if len(trailer) < _FRAME_TRAILER:
        raise MatrixError('truncated MMB1 trailer')
    (stored_crc,) = _TRAILER.unpack(trailer)
    if stored_crc != crc:
        raise MatrixError('MMB1 CRC32 mismatch')
    return flags, rows, cols, record_count, payload


def _iter_records(payload, rows, cols, count, delta, symmetric):
    """Yield ``(row, col, value)`` records, performing all payload checks.

    The generator is pure: re-running it over the same buffered payload
    reproduces the same records, which gives frame-level atomicity with a
    validation pass followed by an application pass and O(1) extra memory.
    """
    pos = 0
    end = len(payload)
    row = col = 1
    for _ in range(count):
        if delta:
            d_row, pos = _svarint_decode(payload, pos)
            d_col, pos = _svarint_decode(payload, pos)
            value, pos = _svarint_decode(payload, pos)
            row += d_row
            col += d_col
        else:
            row, pos = _uvarint_decode(payload, pos)
            col, pos = _uvarint_decode(payload, pos)
            value, pos = _svarint_decode(payload, pos)
        if not (1 <= row <= rows and 1 <= col <= cols):
            raise MatrixError('MMB1 coordinate out of range')
        if symmetric and row < col:
            raise MatrixError('symmetric MMB1 coordinate outside lower triangle')
        yield row, col, value
    if pos != end:
        raise MatrixError('MMB1 payload not exhausted by declared records')


def _apply_records(entries, payload, rows, cols, count, delta, symmetric):
    for row, col, value in _iter_records(payload, rows, cols, count, delta, symmetric):
        key = row - 1, col - 1
        new_value = entries.pop(key, 0) + value
        if new_value:
            entries[key] = new_value
        if symmetric and row != col:
            mirror = col - 1, row - 1
            new_value = entries.pop(mirror, 0) + value
            if new_value:
                entries[mirror] = new_value


def _read_binary(stream):
    entries = {}
    rows = cols = None
    frame_count = 0
    while True:
        frame = _read_frame(stream)
        if frame is None:
            break
        flags, frame_rows, frame_cols, count, payload = frame
        if rows is None:
            rows, cols = frame_rows, frame_cols
        elif (frame_rows, frame_cols) != (rows, cols):
            raise MatrixError('MMB1 frames disagree on dimensions')
        delta = bool(flags & _FLAG_DELTA)
        symmetric = bool(flags & _FLAG_SYMMETRIC)
        # Validation pass first so a malformed payload never partially lands.
        for _ in _iter_records(payload, frame_rows, frame_cols, count, delta, symmetric):
            pass
        _apply_records(entries, payload, frame_rows, frame_cols, count, delta, symmetric)
        frame_count += 1
    if frame_count == 0:
        raise MatrixError('MMB1 stream contains no frames')
    return Matrix(rows, cols, entries)


# ---------------------------------------------------------------------------
# Public matrix value.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Matrix:
    rows: int
    cols: int
    entries: dict

    def multiply(self, vector):
        if len(vector) != self.cols or any(type(v) is not int for v in vector):
            raise MatrixError('wrong vector size or type')
        result = [0] * self.rows
        for (row, col), value in self.entries.items():
            result[row] += value * vector[col]
        return result


def read(source):
    stream = _Stream(source)
    if stream.peek(4) == _MAGIC:
        return _read_binary(stream)
    rows, cols, _symmetric, entries = _read_ascii(stream)
    return Matrix(rows, cols, entries)


# ---------------------------------------------------------------------------
# MMB1 / ASCII canonical builders used by MatrixSession.export.
# ---------------------------------------------------------------------------

def _split_value(value):
    """Split an arbitrary-precision value into int64-range same-sign pieces."""
    if _INT64_MIN <= value <= _INT64_MAX:
        return [value]
    pieces = []
    if value > 0:
        while value > _INT64_MAX:
            pieces.append(_INT64_MAX)
            value -= _INT64_MAX
    else:
        while value < _INT64_MIN:
            pieces.append(_INT64_MIN)
            value -= _INT64_MIN
    if value:
        pieces.append(value)
    return pieces


def _build_ascii(records, rows, cols, profile):
    lines = [b'%%MatrixMarket matrix coordinate integer ' + profile + b'\n',
             ('%d %d %d\n' % (rows, cols, len(records))).encode('ascii')]
    lines.extend(('%d %d %d\n' % record).encode('ascii') for record in records)
    return b''.join(lines)


def _pack_frame(flags, rows, cols, batch, payload):
    body = _HEADER.pack(_MAGIC, flags, rows, cols, len(batch), len(payload)) + bytes(payload)
    return body + _TRAILER.pack(zlib.crc32(body))


def _build_mmb1(records, rows, cols, symmetric, delta):
    flags = (_FLAG_SYMMETRIC if symmetric else 0) | (_FLAG_DELTA if delta else 0)
    if not records:
        return _pack_frame(flags, rows, cols, [], b'')
    parts = []
    batch = []
    payload = bytearray()
    cursor_row = cursor_col = 1
    for row, col, value in records:
        while True:
            if delta:
                chunk = (_svarint_encode(row - cursor_row)
                         + _svarint_encode(col - cursor_col)
                         + _svarint_encode(value))
            else:
                chunk = (_uvarint_encode(row) + _uvarint_encode(col)
                         + _svarint_encode(value))
            if batch and (len(batch) >= _MAX_RECORDS
                          or len(payload) + len(chunk) > _MAX_PAYLOAD):
                parts.append(_pack_frame(flags, rows, cols, batch, payload))
                batch = []
                payload = bytearray()
                cursor_row = cursor_col = 1
                continue
            break
        payload.extend(chunk)
        batch.append((row, col, value))
        cursor_row, cursor_col = row, col
    parts.append(_pack_frame(flags, rows, cols, batch, payload))
    return b''.join(parts)


# ---------------------------------------------------------------------------
# Long-running session.
# ---------------------------------------------------------------------------

def _strict_int(name, value):
    if type(value) is not int:  # bool is intentionally rejected
        raise MatrixError('%s must be a strict int' % name)
    return value


def _entries_effective_symmetric(entries, rows, cols):
    if rows != cols:
        return False
    for (row, col), value in entries.items():
        if row != col and entries.get((col, row)) != value:
            return False
    return True


def _entries_term_count(entries, effective_symmetric):
    if effective_symmetric:
        return sum(1 for (row, col) in entries if row >= col)
    return len(entries)


def _entries_canonical_records(entries, lower_triangle):
    records = []
    for row, col in sorted(entries):
        if lower_triangle and row < col:
            continue
        for piece in _split_value(entries[(row, col)]):
            records.append((row + 1, col + 1, piece))
    return records


def _solve_entries(entries, rows, cols, vector, max_stored_terms):
    if len(vector) != cols or any(type(v) is not int for v in vector):
        raise MatrixError('wrong vector size or type')
    if max_stored_terms is not None:
        _strict_int('max_stored_terms', max_stored_terms)
        if max_stored_terms < 0:
            raise MatrixError('max_stored_terms must be >= 0')
        effective = _entries_effective_symmetric(entries, rows, cols)
        if _entries_term_count(entries, effective) > max_stored_terms:
            raise MatrixError('stored term quota exceeded')
    result = [0] * rows
    for (row, col), value in entries.items():
        result[row] += value * vector[col]
    return result


def _export_entries(entries, rows, cols, max_bytes, allow_binary):
    _strict_int('max_bytes', max_bytes)
    if max_bytes < 0:
        raise MatrixError('max_bytes must be >= 0')
    if type(allow_binary) is not bool:
        raise MatrixError('allow_binary must be a bool')

    effective = _entries_effective_symmetric(entries, rows, cols)
    profiles = [_PROFILE_GENERAL]
    if effective:
        profiles.append(_PROFILE_SYMMETRIC)

    candidates = []
    for profile in profiles:
        symmetric = profile == _PROFILE_SYMMETRIC
        records = _entries_canonical_records(entries, symmetric)
        if len(records) <= _ASCII_RECORD_LIMIT:
            candidates.append(_build_ascii(records, rows, cols, profile))
        if allow_binary:
            candidates.append(_build_mmb1(records, rows, cols, symmetric, False))
            candidates.append(_build_mmb1(records, rows, cols, symmetric, True))
    if not candidates:
        raise MatrixError('no export candidate is available')
    best = min(candidates, key=len)
    if len(best) > max_bytes:
        raise MatrixError('all export candidates exceed the byte budget')
    return best


class MatrixSession:
    """Accumulate bounded ASCII/MMB1 streams into one sparse integer matrix."""

    def __init__(self, rows, cols, *, symmetric=False):
        _strict_int('rows', rows)
        _strict_int('cols', cols)
        if type(symmetric) is not bool:
            raise MatrixError('symmetric must be a bool')
        if not (1 <= rows <= _MAX_DIM and 1 <= cols <= _MAX_DIM):
            raise MatrixError('session dimensions out of range')
        if symmetric and rows != cols:
            raise MatrixError('symmetric session must be square')
        self.rows = rows
        self.cols = cols
        self.symmetric = symmetric
        self._entries = {}

    # -- intake -------------------------------------------------------------

    def ingest(self, source):
        stream = _Stream(source)
        if stream.peek(4) == _MAGIC:
            return self._ingest_binary(stream)
        return self._ingest_ascii(stream)

    def _merge(self, entries):
        for key, value in entries.items():
            new_value = self._entries.pop(key, 0) + value
            if new_value:
                self._entries[key] = new_value

    def _ingest_ascii(self, stream):
        rows, cols, symmetric, entries = _read_ascii(stream)
        if (rows, cols) != (self.rows, self.cols):
            raise MatrixError('stream dimensions do not match session')
        if self.symmetric and not symmetric:
            raise MatrixError('symmetric session rejects a general profile')
        # Parsing and validation finished before any state changes: atomic.
        self._merge(entries)
        return 1

    def _ingest_binary(self, stream):
        applied = 0
        while True:
            frame = _read_frame(stream)
            if frame is None:
                break
            flags, rows, cols, count, payload = frame
            if (rows, cols) != (self.rows, self.cols):
                raise MatrixError('frame dimensions do not match session')
            frame_symmetric = bool(flags & _FLAG_SYMMETRIC)
            if self.symmetric and not frame_symmetric:
                raise MatrixError('symmetric session rejects a general frame')
            delta = bool(flags & _FLAG_DELTA)
            # Pass 1: full validation over the buffered payload, no side effect.
            for _ in _iter_records(payload, rows, cols, count, delta, frame_symmetric):
                pass
            # Pass 2: application cannot fail, so the frame is atomic.
            _apply_records(self._entries, payload, rows, cols, count, delta,
                           frame_symmetric)
            applied += 1
        if applied == 0:
            raise MatrixError('MMB1 stream contains no frames')
        return applied

    # -- inspection ---------------------------------------------------------

    def entries(self):
        """Return a shallow copy of the current nonzero coordinate values."""
        return dict(self._entries)

    def set_entry(self, key, value):
        """Set one coordinate directly (useful for tests and seeding)."""
        if type(value) is not int:
            raise MatrixError('entry value must be a strict int')
        row, col = key
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise MatrixError('entry coordinate out of range')
        if value:
            self._entries[(row, col)] = value
        else:
            self._entries.pop((row, col), None)

    def set_entries(self, mapping):
        """Replace all coordinates with the supplied nonzero mapping."""
        entries = {}
        for (row, col), value in mapping.items():
            if type(value) is not int or not value:
                raise MatrixError('entries must be nonzero strict ints')
            if not (0 <= row < self.rows and 0 <= col < self.cols):
                raise MatrixError('entry coordinate out of range')
            entries[(row, col)] = value
        self._entries = entries

    def _effective_symmetric(self):
        if self.rows != self.cols:
            return False
        for (row, col), value in self._entries.items():
            if self._entries.get((col, row)) != value:
                return False
        return True

    def _canonical_term_count(self):
        if self._effective_symmetric():
            return sum(1 for (row, col) in self._entries if row >= col)
        return len(self._entries)

    def _canonical_records(self, lower_triangle):
        return _entries_canonical_records(self._entries, lower_triangle)

    # -- solve / export -----------------------------------------------------

    def solve(self, vector, *, max_stored_terms=None):
        return _solve_entries(self._entries, self.rows, self.cols, vector,
                              max_stored_terms)

    def export(self, max_bytes, *, allow_binary=True):
        return _export_entries(self._entries, self.rows, self.cols, max_bytes,
                               allow_binary)


# ---------------------------------------------------------------------------
# Durable store: append-only journal, manifest, read-only snapshots.
# ---------------------------------------------------------------------------

_MANIFEST_NAME = 'manifest.json'
_LOG_PREFIX = 'log-'
_LOG_SUFFIX = '.dat'
_TEMP_SUFFIX = '.tmp'
_LOG_MAGIC = b'MMJ1'
_LOG_HEADER = struct.Struct('>4sII')
_BLOCK_COUNT = struct.Struct('>I')
_SNAPSHOT_NAME_RE = re.compile(r'\A[A-Za-z0-9_-]{1,64}\Z')
_MANIFEST_FORMAT = 'MMS1'
_READ_CHUNK = 1 << 20


def _uvarint_raw_encode(value):
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _uvarint_raw_decode(data, pos):
    value = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise MatrixError('truncated integer in store log')
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 4096:
            raise MatrixError('oversized integer in store log')


def _encode_stored_int(value):
    magnitude = value if value >= 0 else -value
    return _uvarint_raw_encode((magnitude << 1) | (1 if value < 0 else 0))


def _decode_stored_int(data, pos):
    unsigned, pos = _uvarint_raw_decode(data, pos)
    magnitude = unsigned >> 1
    return (-magnitude if unsigned & 1 else magnitude), pos


def _encode_block(contributions):
    payload = bytearray()
    payload += _BLOCK_COUNT.pack(len(contributions))
    for (row, col), value in contributions:
        payload += _uvarint_raw_encode(row)
        payload += _uvarint_raw_encode(col)
        payload += _encode_stored_int(value)
    header = _LOG_HEADER.pack(_LOG_MAGIC, len(payload), zlib.crc32(payload))
    return header + bytes(payload)


def _decode_block(payload, rows, cols):
    if len(payload) < 4:
        raise MatrixError('truncated store log block')
    count = _BLOCK_COUNT.unpack_from(payload, 0)[0]
    position = 4
    records = []
    for _ in range(count):
        row, position = _uvarint_raw_decode(payload, position)
        col, position = _uvarint_raw_decode(payload, position)
        value, position = _decode_stored_int(payload, position)
        if not (0 <= row < rows and 0 <= col < cols):
            raise MatrixError('store log coordinate out of range')
        records.append((row, col, value))
    if position != len(payload):
        raise MatrixError('store log block has trailing data')
    return records


def _replay_log(data, limit, rows, cols):
    """Replay complete blocks in ``data[:limit]``.

    Returns ``(entries, consumed)`` where ``consumed`` is the offset just
    past the last structurally valid block.  Cancellation is additive.
    """
    entries = {}
    position = 0
    limit = min(limit, len(data))
    while position < limit:
        if position + _LOG_HEADER.size > limit:
            break
        magic, length, checksum = _LOG_HEADER.unpack_from(data, position)
        if magic != _LOG_MAGIC:
            break
        end = position + _LOG_HEADER.size + length
        if end > limit:
            break
        payload = data[position + _LOG_HEADER.size:end]
        if zlib.crc32(payload) != checksum:
            break
        try:
            records = _decode_block(payload, rows, cols)
        except MatrixError:
            break
        for row, col, value in records:
            key = row, col
            new_value = entries.pop(key, 0) + value
            if new_value:
                entries[key] = new_value
        position = end
    return entries, position


def _read_prefix(fd, limit):
    chunks = []
    position = 0
    while position < limit:
        chunk = os.pread(fd, min(_READ_CHUNK, limit - position), position)
        if not chunk:
            break
        chunks.append(chunk)
        position += len(chunk)
    return b''.join(chunks)


def _atomic_write_bytes(path, data):
    temporary = path + _TEMP_SUFFIX
    with open(temporary, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_directory(os.path.dirname(path))


def _fsync_directory(directory):
    try:
        fd = os.open(directory or '.', os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _filesystem_bytes(directory):
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                info = os.stat(os.path.join(root, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


class MatrixSnapshot:
    """Read-only view of a store state fixed at snapshot time."""

    __slots__ = ('_rows', '_cols', '_fd', '_offset', '_terms', '_closed')

    def __init__(self, rows, cols, fd, offset, terms):
        self._rows = rows
        self._cols = cols
        self._fd = fd
        self._offset = offset
        self._terms = terms
        self._closed = False

    def _check_open(self):
        if self._closed:
            raise MatrixError('snapshot is closed')

    @property
    def rows(self):
        self._check_open()
        return self._rows

    @property
    def cols(self):
        self._check_open()
        return self._cols

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def _entries(self):
        data = _read_prefix(self._fd, self._offset)
        entries, consumed = _replay_log(data, len(data), self.rows, self.cols)
        if consumed != len(data):
            raise MatrixError('snapshot log prefix is corrupt')
        return entries

    def entries(self):
        self._check_open()
        return self._entries()

    def solve(self, vector, *, max_stored_terms=None):
        self._check_open()
        if len(vector) != self.cols or any(type(v) is not int for v in vector):
            raise MatrixError('wrong vector size or type')
        if max_stored_terms is not None:
            _strict_int('max_stored_terms', max_stored_terms)
            if max_stored_terms < 0:
                raise MatrixError('max_stored_terms must be >= 0')
            if self._terms > max_stored_terms:
                raise MatrixError('stored term quota exceeded')
        result = [0] * self.rows
        for (row, col), value in self._entries().items():
            result[row] += value * vector[col]
        return result

    def export(self, max_bytes, *, allow_binary=True):
        self._check_open()
        return _export_entries(self._entries(), self.rows, self.cols,
                               max_bytes, allow_binary)


class MatrixStore:
    """Durable sparse matrix storage backed by a journal in one directory."""

    def __init__(self):
        self._directory = None
        self._manifest_path = None
        self._log_fd = -1
        self._log_name = None
        self._log_offset = 0
        self._next_serial = 0
        self._entries = {}
        self._snapshots = []
        self._closed = False
        self.rows = None
        self.cols = None
        self.symmetric = False

    # -- opening ------------------------------------------------------------

    @classmethod
    def open(cls, directory, rows=None, cols=None, *, symmetric=False):
        store = cls()
        try:
            path = os.fspath(directory)
        except TypeError as error:
            raise MatrixError('directory must be a path-like object') from error
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        elif not isinstance(path, str):
            raise MatrixError('directory must resolve to a string path')
        if not path:
            raise MatrixError('directory must not be empty')
        store._directory = path
        store._manifest_path = os.path.join(path, _MANIFEST_NAME)
        created_directory = False
        if os.path.exists(path):
            if not os.path.isdir(path):
                raise MatrixError('store path is not a directory')
        else:
            try:
                os.makedirs(path)
            except OSError as error:
                raise MatrixError('cannot create store directory') from error
            created_directory = True
        try:
            manifest = store._load_manifest()
            if manifest is None:
                store._initialise(rows, cols, symmetric)
            else:
                store._reopen(manifest, rows, cols, symmetric)
        except BaseException:
            if store._log_fd >= 0:
                try:
                    os.close(store._log_fd)
                except OSError:
                    pass
                store._log_fd = -1
            if created_directory:
                try:
                    os.rmdir(path)
                except OSError:
                    pass
            raise
        return store

    def _load_manifest(self):
        try:
            with open(self._manifest_path, 'rb') as handle:
                raw = handle.read()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise MatrixError('cannot read store manifest') from error
        try:
            manifest = json.loads(raw.decode('ascii'))
        except (UnicodeDecodeError, ValueError) as error:
            raise MatrixError('malformed store manifest') from error
        if not isinstance(manifest, dict) or manifest.get('format') != _MANIFEST_FORMAT:
            raise MatrixError('malformed store manifest')
        return manifest

    def _initialise(self, rows, cols, symmetric):
        for name in os.listdir(self._directory):
            if name.endswith(_TEMP_SUFFIX):
                try:
                    os.unlink(os.path.join(self._directory, name))
                except OSError:
                    pass
        if os.listdir(self._directory):
            raise MatrixError('directory is not an empty store')
        _strict_int('rows', rows)
        _strict_int('cols', cols)
        if type(symmetric) is not bool:
            raise MatrixError('symmetric must be a bool')
        if not (1 <= rows <= _MAX_DIM and 1 <= cols <= _MAX_DIM):
            raise MatrixError('store dimensions out of range')
        if symmetric and rows != cols:
            raise MatrixError('symmetric store must be square')
        self.rows, self.cols, self.symmetric = rows, cols, symmetric
        self._next_serial = 1
        self._log_name = _LOG_PREFIX + '0' + _LOG_SUFFIX
        self._open_log(create=True)
        self._entries = {}
        self._snapshots = []
        self._write_manifest()

    def _reopen(self, manifest, rows, cols, symmetric):
        try:
            stored_rows = manifest['rows']
            stored_cols = manifest['cols']
            stored_symmetric = manifest['symmetric']
            log_relative = manifest['log']
            next_serial = manifest['next']
            snapshot_records = manifest['snapshots']
        except KeyError as error:
            raise MatrixError('malformed store manifest') from error
        if type(stored_rows) is not int or type(stored_cols) is not int:
            raise MatrixError('malformed store manifest')
        if type(stored_symmetric) is not bool or type(next_serial) is not int:
            raise MatrixError('malformed store manifest')
        if not (1 <= stored_rows <= _MAX_DIM and 1 <= stored_cols <= _MAX_DIM):
            raise MatrixError('malformed store manifest')
        if not isinstance(log_relative, str) or not isinstance(snapshot_records, list):
            raise MatrixError('malformed store manifest')
        if rows is not None or cols is not None:
            if rows is None or cols is None:
                raise MatrixError('rows and cols must be supplied together')
            _strict_int('rows', rows)
            _strict_int('cols', cols)
            if type(symmetric) is not bool:
                raise MatrixError('symmetric must be a bool')
            if (rows, cols, symmetric) != (stored_rows, stored_cols,
                                           stored_symmetric):
                raise MatrixError('explicit configuration does not match store')
        if not self._valid_log_name(log_relative):
            raise MatrixError('malformed store manifest')
        parsed = []
        seen = set()
        for record in snapshot_records:
            if not isinstance(record, dict):
                raise MatrixError('malformed store manifest')
            try:
                name = record['name']
                log_name = record['log']
                offset = record['offset']
                terms = record['terms']
                effective = record['effective']
            except KeyError as error:
                raise MatrixError('malformed store manifest') from error
            self._valid_snapshot_name(name)
            if name in seen:
                raise MatrixError('malformed store manifest')
            seen.add(name)
            if not self._valid_log_name(log_name):
                raise MatrixError('malformed store manifest')
            if type(offset) is not int or offset < 0:
                raise MatrixError('malformed store manifest')
            if type(terms) is not int or terms < 0 or type(effective) is not bool:
                raise MatrixError('malformed store manifest')
            log_path = os.path.join(self._directory, log_name)
            try:
                size = os.path.getsize(log_path)
            except OSError as error:
                raise MatrixError('snapshot log is missing') from error
            if offset > size:
                raise MatrixError('snapshot log is truncated')
            parsed.append({'name': name, 'log': log_name, 'offset': offset,
                           'terms': terms, 'effective': effective})
        self.rows, self.cols, self.symmetric = (stored_rows, stored_cols,
                                                stored_symmetric)
        self._next_serial = max(next_serial, 1)
        self._log_name = log_relative
        self._snapshots = parsed
        self._open_log(create=False)
        self._recover_log()
        for record in self._snapshots:
            if record['log'] == self._log_name and record['offset'] > self._log_offset:
                raise MatrixError('snapshot offset exceeds durable log')
        self._remove_orphans()

    def _valid_log_name(self, name):
        if not isinstance(name, str):
            return False
        if not (name.startswith(_LOG_PREFIX) and name.endswith(_LOG_SUFFIX)):
            return False
        middle = name[len(_LOG_PREFIX):-len(_LOG_SUFFIX)]
        return middle.isdigit()

    def _open_log(self, create):
        path = os.path.join(self._directory, self._log_name)
        flags = os.O_RDWR | os.O_APPEND
        if create:
            flags |= os.O_CREAT | os.O_EXCL
        try:
            self._log_fd = os.open(path, flags, 0o644)
        except OSError as error:
            raise MatrixError('cannot open store log') from error
        self._log_offset = os.fstat(self._log_fd).st_size

    def _recover_log(self):
        data = _read_file(self._log_fd, self._log_offset)
        entries, consumed = _replay_log(data, len(data), self.rows, self.cols)
        if consumed != len(data):
            try:
                os.ftruncate(self._log_fd, consumed)
                os.fsync(self._log_fd)
            except OSError as error:
                raise MatrixError('cannot repair store log') from error
        self._log_offset = consumed
        self._entries = entries

    def _remove_orphans(self):
        keep = {self._log_name, _MANIFEST_NAME}
        keep.update(record['log'] for record in self._snapshots)
        try:
            listing = os.listdir(self._directory)
        except OSError:
            return
        for name in listing:
            if name in keep or name.endswith(_TEMP_SUFFIX):
                if name.endswith(_TEMP_SUFFIX):
                    try:
                        os.unlink(os.path.join(self._directory, name))
                    except OSError:
                        pass
                continue
            if self._valid_log_name(name):
                path = os.path.join(self._directory, name)
                if os.path.isfile(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    # -- manifest -----------------------------------------------------------

    def _write_manifest(self):
        manifest = {
            'format': _MANIFEST_FORMAT,
            'version': 1,
            'rows': self.rows,
            'cols': self.cols,
            'symmetric': self.symmetric,
            'log': self._log_name,
            'next': self._next_serial,
            'snapshots': [dict(record) for record in self._snapshots],
        }
        data = json.dumps(manifest, sort_keys=True,
                          separators=(',', ':')).encode('ascii') + b'\n'
        _atomic_write_bytes(self._manifest_path, data)

    # -- commit -------------------------------------------------------------

    def _append_block(self, contributions):
        block = _encode_block(contributions)
        view = memoryview(block)
        written = 0
        try:
            while written < len(block):
                written += os.write(self._log_fd, view[written:])
            os.fsync(self._log_fd)
        except OSError as error:
            try:
                os.ftruncate(self._log_fd, self._log_offset)
            except OSError:
                pass
            raise MatrixError('cannot persist store commit') from error
        self._log_offset += len(block)

    def _merge(self, contributions):
        old = {key: self._entries.get(key) for key, _value in contributions}
        try:
            for key, value in contributions:
                new_value = self._entries.pop(key, 0) + value
                if new_value:
                    self._entries[key] = new_value
            self._append_block(contributions)
        except BaseException:
            for key, value in old.items():
                if value is None:
                    self._entries.pop(key, None)
                else:
                    self._entries[key] = value
            raise

    # -- guard --------------------------------------------------------------

    def _check_open(self):
        if self._closed:
            raise MatrixError('store is closed')

    # -- ingestion ----------------------------------------------------------

    def ingest(self, source):
        self._check_open()
        stream = _Stream(source)
        if stream.peek(4) == _MAGIC:
            return self._ingest_binary(stream)
        return self._ingest_ascii(stream)

    def _ingest_ascii(self, stream):
        rows, cols, symmetric, entries = _read_ascii(stream)
        if (rows, cols) != (self.rows, self.cols):
            raise MatrixError('stream dimensions do not match store')
        if self.symmetric and not symmetric:
            raise MatrixError('symmetric store rejects a general profile')
        contributions = [(key, value) for key, value in entries.items() if value]
        self._merge(contributions)
        return 1

    def _ingest_binary(self, stream):
        applied = 0
        while True:
            frame = _read_frame(stream)
            if frame is None:
                break
            flags, rows, cols, count, payload = frame
            if (rows, cols) != (self.rows, self.cols):
                raise MatrixError('frame dimensions do not match store')
            frame_symmetric = bool(flags & _FLAG_SYMMETRIC)
            if self.symmetric and not frame_symmetric:
                raise MatrixError('symmetric store rejects a general frame')
            delta = bool(flags & _FLAG_DELTA)
            # Validate fully before the frame's contributions reach the log.
            contributions = []
            frame_entries = {}
            for row, col, value in _iter_records(payload, rows, cols, count,
                                                 delta, frame_symmetric):
                key = row - 1, col - 1
                frame_entries[key] = frame_entries.get(key, 0) + value
                if frame_symmetric and row != col:
                    mirror = col - 1, row - 1
                    frame_entries[mirror] = frame_entries.get(mirror, 0) + value
            for key, value in frame_entries.items():
                if value:
                    contributions.append((key, value))
            self._merge(contributions)
            applied += 1
        if applied == 0:
            raise MatrixError('MMB1 stream contains no frames')
        return applied

    # -- inspection ---------------------------------------------------------

    def entries(self):
        self._check_open()
        return dict(self._entries)

    def set_entry(self, key, value):
        self._check_open()
        if type(value) is not int:
            raise MatrixError('entry value must be a strict int')
        row, col = self._validate_key(key)
        key = row, col
        old = self._entries.get(key, 0)
        if value == old:
            return
        contributions = [(key, value - old)]
        self._merge(contributions)

    def set_entries(self, mapping):
        self._check_open()
        entries = {}
        for key, value in mapping.items():
            if type(value) is not int or not value:
                raise MatrixError('entries must be nonzero strict ints')
            row, col = self._validate_key(key)
            entries[(row, col)] = value
        keys = set(self._entries) | set(entries)
        contributions = []
        for key in keys:
            delta = entries.get(key, 0) - self._entries.get(key, 0)
            if delta:
                contributions.append((key, delta))
        self._merge(contributions)

    def _validate_key(self, key):
        try:
            row, col = key
        except (TypeError, ValueError) as error:
            raise MatrixError('invalid entry coordinate') from error
        if type(row) is not int or type(col) is not int:
            raise MatrixError('invalid entry coordinate')
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise MatrixError('entry coordinate out of range')
        return row, col

    def solve(self, vector, *, max_stored_terms=None):
        self._check_open()
        return _solve_entries(self._entries, self.rows, self.cols, vector,
                              max_stored_terms)

    def export(self, max_bytes, *, allow_binary=True):
        self._check_open()
        return _export_entries(self._entries, self.rows, self.cols, max_bytes,
                               allow_binary)

    # -- snapshots ----------------------------------------------------------

    def _valid_snapshot_name(self, name):
        if type(name) is not str or not _SNAPSHOT_NAME_RE.match(name):
            raise MatrixError('invalid snapshot name')
        return name

    def _snapshot_metadata(self):
        effective = _entries_effective_symmetric(self._entries, self.rows,
                                                 self.cols)
        return _entries_term_count(self._entries, effective), effective

    def _new_snapshot(self, name):
        terms, effective = self._snapshot_metadata()
        log_name = self._log_name
        if name is None:
            fd = os.dup(self._log_fd)
            return MatrixSnapshot(self.rows, self.cols, fd, self._log_offset,
                                  terms)
        path = os.path.join(self._directory, log_name)
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError as error:
            raise MatrixError('cannot open snapshot log') from error
        self._snapshots.append({'name': name, 'log': log_name,
                                'offset': self._log_offset, 'terms': terms,
                                'effective': effective})
        try:
            self._write_manifest()
        except BaseException:
            self._snapshots.pop()
            os.close(fd)
            raise
        return MatrixSnapshot(self.rows, self.cols, fd, self._log_offset,
                              terms)

    def snapshot(self, name=None):
        self._check_open()
        if name is None:
            return self._new_snapshot(None)
        self._valid_snapshot_name(name)
        if any(record['name'] == name for record in self._snapshots):
            raise MatrixError('snapshot name is already in use')
        return self._new_snapshot(name)

    def open_snapshot(self, name):
        self._check_open()
        self._valid_snapshot_name(name)
        record = None
        for candidate in self._snapshots:
            if candidate['name'] == name:
                record = candidate
                break
        if record is None:
            raise MatrixError('snapshot is not registered')
        path = os.path.join(self._directory, record['log'])
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError as error:
            raise MatrixError('snapshot log is missing') from error
        return MatrixSnapshot(self.rows, self.cols, fd, record['offset'],
                              record['terms'])

    def list_snapshots(self):
        self._check_open()
        return tuple(record['name'] for record in self._snapshots)

    def drop_snapshot(self, name):
        self._check_open()
        self._valid_snapshot_name(name)
        remaining = [record for record in self._snapshots
                     if record['name'] != name]
        if len(remaining) == len(self._snapshots):
            raise MatrixError('snapshot is not registered')
        saved = self._snapshots
        self._snapshots = remaining
        try:
            self._write_manifest()
        except BaseException:
            self._snapshots = saved
            raise

    # -- compaction ---------------------------------------------------------

    def compact(self, *, max_bytes=None):
        self._check_open()
        if max_bytes is not None:
            _strict_int('max_bytes', max_bytes)
            if max_bytes < 0:
                raise MatrixError('max_bytes must be >= 0')
        new_serial = self._next_serial
        new_name = '%s%d%s' % (_LOG_PREFIX, new_serial, _LOG_SUFFIX)
        new_path = os.path.join(self._directory, new_name)
        while os.path.exists(new_path):
            new_serial += 1
            new_name = '%s%d%s' % (_LOG_PREFIX, new_serial, _LOG_SUFFIX)
            new_path = os.path.join(self._directory, new_name)

        block = _encode_block([((row, col), value)
                               for (row, col), value in self._entries.items()])
        new_temp = new_path + _TEMP_SUFFIX

        # Only registered snapshots must stay openable, so only their logs are
        # retained.  Open handles keep an unlinked inode alive on POSIX and
        # need no on-disk copy.
        needed = {}
        for record in self._snapshots:
            needed[record['log']] = max(needed.get(record['log'], 0),
                                        record['offset'])
        needed.pop(new_name, None)

        manifest_data = json.dumps({
            'format': _MANIFEST_FORMAT,
            'version': 1,
            'rows': self.rows,
            'cols': self.cols,
            'symmetric': self.symmetric,
            'log': new_name,
            'next': new_serial + 1,
            'snapshots': [dict(record) for record in self._snapshots],
        }, sort_keys=True, separators=(',', ':')).encode('ascii') + b'\n'
        manifest_temp = self._manifest_path + _TEMP_SUFFIX
        trims = {}
        created = [new_temp, manifest_temp]
        try:
            _write_bytes_file(new_temp, block)
            for log_name, offset in needed.items():
                path = os.path.join(self._directory, log_name)
                try:
                    size = os.path.getsize(path)
                except OSError as error:
                    raise MatrixError('snapshot log is missing') from error
                if offset >= size:
                    continue
                trimmed_temp = path + _TEMP_SUFFIX
                _copy_prefix(path, trimmed_temp, offset)
                created.append(trimmed_temp)
                trims[log_name] = trimmed_temp
            _write_bytes_file(manifest_temp, manifest_data)

            if max_bytes is not None:
                predicted = len(manifest_data) + len(block)
                for log_name in needed:
                    path = os.path.join(self._directory, log_name)
                    if log_name in trims:
                        predicted += os.path.getsize(trims[log_name])
                    else:
                        predicted += os.path.getsize(path)
                if predicted > max_bytes:
                    raise MatrixError('directory cannot fit the byte budget')

            os.replace(new_temp, new_path)
            _fsync_directory(self._directory)
            # Commit point: the manifest atomically switches to the new log.
            os.replace(manifest_temp, self._manifest_path)
            _fsync_directory(self._directory)
            # Shrinking retained logs is safe after the commit; a crash here
            # merely leaves a log longer than its snapshot needs.
            for log_name, trimmed_temp in trims.items():
                os.replace(trimmed_temp,
                           os.path.join(self._directory, log_name))
            _fsync_directory(self._directory)
        except BaseException:
            for path in created:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            raise

        # Point the live store at the compacted log.
        try:
            os.close(self._log_fd)
        except OSError:
            pass
        self._log_name = new_name
        self._next_serial = new_serial + 1
        try:
            self._log_fd = os.open(new_path, os.O_RDWR | os.O_APPEND)
        except OSError as error:
            raise MatrixError('cannot open compacted store log') from error
        self._log_offset = os.fstat(self._log_fd).st_size

        keep = {new_name, _MANIFEST_NAME}
        keep.update(record['log'] for record in self._snapshots)
        for name in os.listdir(self._directory):
            if name in keep:
                continue
            if name.endswith(_TEMP_SUFFIX) or self._valid_log_name(name):
                path = os.path.join(self._directory, name)
                if os.path.isfile(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
        _fsync_directory(self._directory)
        total = _filesystem_bytes(self._directory)
        if max_bytes is not None and total > max_bytes:
            raise MatrixError('directory cannot fit the byte budget')
        return total

    # -- shutdown -----------------------------------------------------------

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            os.close(self._log_fd)
        except OSError:
            pass
        self._log_fd = -1


def _read_file(fd, length):
    chunks = []
    position = 0
    while position < length:
        chunk = os.pread(fd, min(_READ_CHUNK, length - position), position)
        if not chunk:
            break
        chunks.append(chunk)
        position += len(chunk)
    return b''.join(chunks)


def _write_bytes_file(path, data):
    with open(path, 'wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_prefix(source, destination, length):
    with open(source, 'rb') as reader:
        with open(destination, 'wb') as writer:
            remaining = length
            while remaining:
                chunk = reader.read(min(_READ_CHUNK, remaining))
                if not chunk:
                    raise MatrixError('snapshot log is truncated')
                writer.write(chunk)
                remaining -= len(chunk)
            writer.flush()
            os.fsync(writer.fileno())
