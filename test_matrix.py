import io
import struct
import unittest
import zlib
from io import BytesIO

from demo import SAMPLE, main
from matrix import (
    MatrixError,
    MatrixSession,
    _INT64_MAX,
    _INT64_MIN,
    _UINT64_MAX,
    _svarint_decode,
    _svarint_encode,
    _uvarint_decode,
    _uvarint_encode,
    read,
)

MAGIC = b'MMB1'


def uvarint(value):
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def svarint(value):
    return uvarint((value << 1) ^ (value >> 63))


def encode_frame(rows, cols, records, *, symmetric=False, delta=False,
                 flags=None, corrupt_crc=False):
    flags = ((1 if symmetric else 0) | (2 if delta else 0)) if flags is None else flags
    payload = bytearray()
    row = col = 1
    for r, c, value in records:
        if delta:
            payload += svarint(r - row) + svarint(c - col) + svarint(value)
        else:
            payload += uvarint(r) + uvarint(c) + svarint(value)
        row, col = r, c
    head = struct.pack('>4sBIIII', MAGIC, flags, rows, cols,
                       len(records), len(payload))
    body = head + bytes(payload)
    crc = 0 if corrupt_crc else zlib.crc32(body)
    return body + struct.pack('>I', crc)


class SequentialOnly:
    """Source exposing only read/readline, never seek."""

    def __init__(self, data):
        self._io = BytesIO(data)

    def read(self, n=-1):
        return self._io.read(n)

    def readline(self, limit=-1):
        return self._io.readline(limit)


class MatrixTests(unittest.TestCase):
    def test_symmetric_product(self):
        main()

    def test_duplicate_cancellation(self):
        data = b'%%MatrixMarket matrix coordinate integer general\n1 2 2\n1 2 5\n1 2 -5\n'
        matrix = read(BytesIO(data))
        self.assertEqual(matrix.entries, {})
        self.assertEqual(matrix.multiply([9, 8]), [0])

    def test_dimension_and_truncated_payload(self):
        for data in (SAMPLE[:-6], SAMPLE.replace(b'3 3 4', b'3 2 4', 1), SAMPLE + b'1 1 4\n'):
            with self.assertRaises(MatrixError):
                read(BytesIO(data))


class VarintTests(unittest.TestCase):
    def test_uvarint_round_trip_and_limits(self):
        values = [0, 1, 127, 128, 16383, 16384, 1 << 63,
                  _UINT64_MAX - 1, _UINT64_MAX]
        for value in values:
            encoded = _uvarint_encode(value)
            self.assertLessEqual(len(encoded), 10)
            decoded, pos = _uvarint_decode(encoded, 0)
            self.assertEqual((decoded, pos), (value, len(encoded)))

    def test_non_minimal_uvarint_rejected(self):
        for encoded in (b'\x80\x00', b'\xff\x00', b'\x81\x00',
                        b'\x80\x80\x00', b'\x80' * 9 + b'\x00'):
            with self.assertRaises(MatrixError):
                _uvarint_decode(encoded, 0)

    def test_uvarint_overflow_rejected(self):
        for encoded in (b'\x80' * 9 + b'\x02', b'\xff' * 9 + b'\x02',
                        b'\x80' * 10):
            with self.assertRaises(MatrixError):
                _uvarint_decode(encoded, 0)

    def test_svarint_zigzag_round_trip(self):
        for value in [0, -1, 1, -2, 2, _INT64_MIN, _INT64_MAX]:
            encoded = _svarint_encode(value)
            decoded, pos = _svarint_decode(encoded, 0)
            self.assertEqual((decoded, pos), (value, len(encoded)))


class MMB1ReadTests(unittest.TestCase):
    def test_absolute_general_round_trip(self):
        data = encode_frame(3, 2, [(1, 1, 5), (3, 2, -7)])
        matrix = read(SequentialOnly(data))
        self.assertEqual((matrix.rows, matrix.cols), (3, 2))
        self.assertEqual(matrix.entries, {(0, 0): 5, (2, 1): -7})

    def test_delta_and_symmetric_mirror(self):
        data = encode_frame(3, 3, [(1, 1, 2), (2, 1, 3), (3, 3, 4)],
                            symmetric=True, delta=True)
        matrix = read(SequentialOnly(data))
        self.assertEqual(matrix.entries,
                         {(0, 0): 2, (1, 0): 3, (0, 1): 3, (2, 2): 4})

    def test_multi_frame_concatenation_and_cancellation(self):
        data = (encode_frame(2, 2, [(1, 1, 5), (2, 2, 7)])
                + encode_frame(2, 2, [(1, 1, -5)]))
        matrix = read(SequentialOnly(data))
        self.assertEqual(matrix.entries, {(1, 1): 7})

    def test_empty_frame(self):
        matrix = read(SequentialOnly(encode_frame(2, 2, [])))
        self.assertEqual(matrix.entries, {})
        self.assertEqual((matrix.rows, matrix.cols), (2, 2))

    def test_rejected_streams(self):
        good = encode_frame(2, 2, [(1, 1, 1)])
        cases = [
            good + b'x',                                   # residual bytes
            MAGIC,                                         # truncated header
            good[:-5],                                     # truncated trailer
            encode_frame(2, 2, [(1, 1, 1)], corrupt_crc=True),
            encode_frame(2, 2, [], flags=0x04),            # reserved flag
            encode_frame(2, 3, [], symmetric=True),        # non-square symmetric
            encode_frame(2, 2, [(3, 1, 1)]),               # coordinate out of range
            encode_frame(3, 3, [(1, 2, 1)], symmetric=True),  # upper triangle
            b'',                                           # no frames
        ]
        for data in cases:
            with self.assertRaises(MatrixError):
                read(SequentialOnly(data))

    def test_dimension_mismatch_between_frames(self):
        data = encode_frame(2, 2, []) + encode_frame(3, 2, [])
        with self.assertRaises(MatrixError):
            read(SequentialOnly(data))

    def test_non_minimal_uvarint_rejected(self):
        payload = b'\x80\x00' + uvarint(1) + svarint(1)
        head = struct.pack('>4sBIIII', MAGIC, 0, 2, 2, 1, len(payload))
        body = head + payload
        data = body + struct.pack('>I', zlib.crc32(body))
        with self.assertRaises(MatrixError):
            read(SequentialOnly(data))

    def test_payload_must_be_exhausted(self):
        payload = uvarint(1) + uvarint(1) + svarint(1) + b'\x00'
        head = struct.pack('>4sBIIII', MAGIC, 0, 2, 2, 1, len(payload))
        body = head + payload
        data = body + struct.pack('>I', zlib.crc32(body))
        with self.assertRaises(MatrixError):
            read(SequentialOnly(data))


class SessionTests(unittest.TestCase):
    def test_constructor_validation(self):
        for args in ((0, 1), (65537, 1), (1.5, 1), (True, 1), (1, False)):
            with self.assertRaises(MatrixError):
                MatrixSession(*args)
        with self.assertRaises(MatrixError):
            MatrixSession(2, 3, symmetric=True)
        with self.assertRaises(MatrixError):
            MatrixSession(2, 2, symmetric=1)

    def test_ascii_ingest_atomicity_and_profile_rules(self):
        session = MatrixSession(2, 2)
        data = (b'%%MatrixMarket matrix coordinate integer general\n'
                b'2 2 2\n1 1 3\n2 2 4\n')
        self.assertEqual(session.ingest(SequentialOnly(data)), 1)
        self.assertEqual(session.entries(), {(0, 0): 3, (1, 1): 4})
        bad = (b'%%MatrixMarket matrix coordinate integer general\n'
               b'3 2 1\n1 1 1\n')
        with self.assertRaises(MatrixError):
            session.ingest(SequentialOnly(bad))
        self.assertEqual(session.entries(), {(0, 0): 3, (1, 1): 4})

        symmetric = MatrixSession(3, 3, symmetric=True)
        with self.assertRaises(MatrixError):
            symmetric.ingest(SequentialOnly(data))
        sym = (b'%%MatrixMarket matrix coordinate integer symmetric\n'
               b'3 3 1\n2 1 6\n')
        self.assertEqual(symmetric.ingest(SequentialOnly(sym)), 1)
        self.assertEqual(symmetric.entries(), {(1, 0): 6, (0, 1): 6})

    def test_binary_frame_isolation(self):
        session = MatrixSession(2, 2)
        session.ingest(SequentialOnly(encode_frame(2, 2, [(1, 1, 5)])))
        with self.assertRaises(MatrixError):
            session.ingest(SequentialOnly(
                encode_frame(2, 2, [(1, 1, 1)], corrupt_crc=True)))
        self.assertEqual(session.entries(), {(0, 0): 5})
        with self.assertRaises(MatrixError):
            session.ingest(SequentialOnly(encode_frame(2, 2, [(3, 1, 1)])))
        self.assertEqual(session.entries(), {(0, 0): 5})
        # the stream stays usable after a rejected frame
        session.ingest(SequentialOnly(encode_frame(2, 2, [(2, 2, -2)])))
        self.assertEqual(session.entries(), {(0, 0): 5, (1, 1): -2})

    def test_solve_quota_follows_effective_symmetry(self):
        session = MatrixSession(3, 3)
        session.ingest(SequentialOnly(
            encode_frame(3, 3, [(2, 1, 7), (3, 3, 2)], symmetric=True)))
        # 2 canonical lower-triangle terms, 3 stored coordinates
        self.assertEqual(session.entries(),
                         {(1, 0): 7, (0, 1): 7, (2, 2): 2})
        vector = [1, 2, 3]
        expected = [14, 7, 6]
        self.assertEqual(session.solve(vector, max_stored_terms=2), expected)
        with self.assertRaises(MatrixError):
            session.solve(vector, max_stored_terms=1)
        session.ingest(SequentialOnly(encode_frame(3, 3, [(1, 3, 9)])))
        # symmetry broken: canonical count becomes the full 4 coordinates
        with self.assertRaises(MatrixError):
            session.solve(vector, max_stored_terms=3)
        self.assertEqual(session.solve(vector, max_stored_terms=4),
                         [14 + 27, 7, 6])

    def test_export_budgets_and_round_trip(self):
        session = MatrixSession(4096, 4096)
        session.ingest(SequentialOnly(encode_frame(4096, 4096, [(100, 100, 5)])))
        binary = session.export(28)
        self.assertLessEqual(len(binary), 28)
        with self.assertRaises(MatrixError):
            session.export(27)
        ascii_only = session.export(71, allow_binary=False)
        self.assertLessEqual(len(ascii_only), 71)
        with self.assertRaises(MatrixError):
            session.export(70, allow_binary=False)
        for blob in (binary, ascii_only):
            back = read(SequentialOnly(blob))
            self.assertEqual(back.entries, session.entries())
            vector = [3] * 4096
            self.assertEqual(back.multiply(vector), session.solve(vector))

    def test_export_splits_oversized_values(self):
        session = MatrixSession(1, 1)
        session.set_entry((0, 0), (1 << 63) + 5)
        blob = session.export(10 ** 9)
        self.assertEqual(read(SequentialOnly(blob)).entries,
                         {(0, 0): (1 << 63) + 5})

    def test_export_ascii_suppressed_above_record_limit(self):
        session = MatrixSession(65536, 65536)
        session.set_entries({(i % 65536, i // 65536): 1 for i in range(100001)})
        with self.assertRaises(MatrixError):
            session.export(10 ** 9, allow_binary=False)
        blob = session.export(10 ** 9)
        self.assertEqual(read(SequentialOnly(blob)).entries, session.entries())


if __name__ == '__main__':
    unittest.main()
