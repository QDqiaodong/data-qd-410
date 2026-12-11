"""Read bounded integer Matrix Market coordinate streams and multiply them.

Two wire formats are supported:

* the classic ASCII Matrix Market ``coordinate integer`` profile (general or
  symmetric, lower triangle);
* the binary ``MMB1`` framed format, with absolute or cursor-delta
  coordinates, uvarint/svarint payloads and a per-frame CRC32 trailer.

Only sequential ``read(n)`` / ``readline(limit)`` access is ever required on
the underlying source object.
"""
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


def _read_ascii(stream):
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
    entries = {}
    for _ in range(count):
        row, col, value = numbers(line(stream), 3)
        if not (1 <= row <= rows and 1 <= col <= cols
                and _INT64_MIN <= value <= _INT64_MAX) or (symmetric and row < col):
            raise MatrixError('coordinate outside declared triangle or range')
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
        records = []
        for row, col in sorted(self._entries):
            if lower_triangle and row < col:
                continue
            for piece in _split_value(self._entries[(row, col)]):
                records.append((row + 1, col + 1, piece))
        return records

    # -- solve / export -----------------------------------------------------

    def solve(self, vector, *, max_stored_terms=None):
        if len(vector) != self.cols or any(type(v) is not int for v in vector):
            raise MatrixError('wrong vector size or type')
        if max_stored_terms is not None:
            _strict_int('max_stored_terms', max_stored_terms)
            if max_stored_terms < 0:
                raise MatrixError('max_stored_terms must be >= 0')
            if self._canonical_term_count() > max_stored_terms:
                raise MatrixError('stored term quota exceeded')
        result = [0] * self.rows
        for (row, col), value in self._entries.items():
            result[row] += value * vector[col]
        return result

    def export(self, max_bytes, *, allow_binary=True):
        _strict_int('max_bytes', max_bytes)
        if max_bytes < 0:
            raise MatrixError('max_bytes must be >= 0')
        if type(allow_binary) is not bool:
            raise MatrixError('allow_binary must be a bool')

        profiles = [_PROFILE_GENERAL]
        if self._effective_symmetric():
            profiles.append(_PROFILE_SYMMETRIC)

        candidates = []
        for profile in profiles:
            symmetric = profile == _PROFILE_SYMMETRIC
            records = self._canonical_records(symmetric)
            if len(records) <= _ASCII_RECORD_LIMIT:
                candidates.append(_build_ascii(records, self.rows, self.cols, profile))
            if allow_binary:
                candidates.append(_build_mmb1(records, self.rows, self.cols,
                                              symmetric, False))
                candidates.append(_build_mmb1(records, self.rows, self.cols,
                                              symmetric, True))
        if not candidates:
            raise MatrixError('no export candidate is available')
        best = min(candidates, key=len)
        if len(best) > max_bytes:
            raise MatrixError('all export candidates exceed the byte budget')
        return best
