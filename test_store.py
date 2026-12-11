import io
import os
import pathlib
import shutil
import struct
import tempfile
import tracemalloc
import unittest
import zlib

from matrix import MatrixError, MatrixSession, MatrixStore, read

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
                 corrupt_crc=False):
    flags = (1 if symmetric else 0) | (2 if delta else 0)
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


def ascii_matrix(text):
    return io.BytesIO(text)


def ascii_stream(rows, cols, records, *, symmetric=False):
    profile = b'symmetric' if symmetric else b'general'
    lines = [b'%%MatrixMarket matrix coordinate integer ' + profile,
             b'%d %d %d' % (rows, cols, len(records))]
    lines.extend(b'%d %d %d' % record for record in records)
    return io.BytesIO(b'\n'.join(lines) + b'\n')


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='mmstore-')
        self.addCleanup(shutil.rmtree, self.root, True)

    def path(self, name='store'):
        return os.path.join(self.root, name)


class OpenTests(StoreTestCase):
    def test_fresh_open_validates_configuration(self):
        cases = [
            (None, None), (True, 4), (4, True), (0, 4), (4, 65537),
            (1.5, 4), ('4', 4),
        ]
        for rows, cols in cases:
            with self.assertRaises(MatrixError):
                MatrixStore.open(self.path('bad%d' % len(os.listdir(self.root))),
                                 rows, cols)
        with self.assertRaises(MatrixError):
            MatrixStore.open(self.path('square'), 4, 4, symmetric=1)
        with self.assertRaises(MatrixError):
            MatrixStore.open(self.path('rect'), 4, 5, symmetric=True)

    def test_fresh_open_accepts_pathlike_and_persists_configuration(self):
        store = MatrixStore.open(pathlib.Path(self.path()), 4, 4,
                                 symmetric=True)
        self.assertEqual((store.rows, store.cols, store.symmetric),
                         (4, 4, True))
        store.close()
        store = MatrixStore.open(self.path())
        self.assertEqual((store.rows, store.cols, store.symmetric),
                         (4, 4, True))
        self.assertEqual(MatrixStore.open(self.path(), 4, 4,
                                          symmetric=True).rows, 4)

    def test_reopen_configuration_must_match_exactly(self):
        MatrixStore.open(self.path(), 3, 4).close()
        for rows, cols, symmetric in ((3, None, False), (None, 4, False),
                                      (3, 4, True), (4, 4, False),
                                      (3, 5, False)):
            with self.assertRaises(MatrixError):
                MatrixStore.open(self.path(), rows, cols, symmetric=symmetric)
        self.assertEqual(MatrixStore.open(self.path(), 3, 4, symmetric=False).rows, 3)

    def test_non_empty_uninitialised_directory_is_refused(self):
        directory = self.path()
        os.makedirs(directory)
        with open(os.path.join(directory, 'stray'), 'wb') as handle:
            handle.write(b'x')
        with self.assertRaises(MatrixError):
            MatrixStore.open(directory, 4, 4)

    def test_close_is_idempotent_and_locks_the_store(self):
        store = MatrixStore.open(self.path(), 4, 4)
        store.close()
        store.close()
        operations = [
            lambda: store.entries(),
            lambda: store.solve([0] * 4),
            lambda: store.export(1 << 20),
            lambda: store.set_entry((0, 0), 1),
            lambda: store.set_entries({(0, 0): 1}),
            lambda: store.ingest(ascii_stream(4, 4, [])),
            lambda: store.snapshot(),
            lambda: store.snapshot('name'),
            lambda: store.open_snapshot('name'),
            lambda: store.list_snapshots(),
            lambda: store.drop_snapshot('name'),
            lambda: store.compact(),
        ]
        for operation in operations:
            with self.assertRaises(MatrixError):
                operation()


class PersistenceTests(StoreTestCase):
    def test_committed_mutations_survive_without_close(self):
        store = MatrixStore.open(self.path(), 4, 4)
        store.set_entry((1, 1), 5)
        store.set_entries({(0, 0): 3, (2, 3): -7})
        store.ingest(ascii_stream(4, 4, [(4, 4, 2)]))
        # Do not close: emulate a process that exits right after the commit.
        reopened = MatrixStore.open(self.path())
        self.assertEqual(reopened.entries(),
                         {(0, 0): 3, (2, 3): -7, (3, 3): 2})

    def test_ascii_ingest_is_atomic(self):
        store = MatrixStore.open(self.path(), 2, 2)
        store.ingest(ascii_stream(2, 2, [(1, 1, 3)]))
        with self.assertRaises(MatrixError):
            store.ingest(ascii_stream(3, 3, [(1, 1, 1)]))
        with self.assertRaises(MatrixError):
            store.ingest(ascii_matrix(
                b'%%MatrixMarket matrix coordinate integer general\n'
                b'2 2 1\n1 1 1\n2 2 2\n'))
        self.assertEqual(store.entries(), {(0, 0): 3})
        store.ingest(ascii_stream(2, 2, [(2, 2, 4)]))
        self.assertEqual(store.entries(), {(0, 0): 3, (1, 1): 4})

    def test_each_binary_frame_commits_independently(self):
        store = MatrixStore.open(self.path(), 3, 3, symmetric=True)
        good = encode_frame(3, 3, [(2, 1, 6)], symmetric=True)
        applied = store.ingest(io.BytesIO(
            good + encode_frame(3, 3, [(3, 3, 2)], symmetric=True)))
        self.assertEqual(applied, 2)
        self.assertEqual(store.entries(),
                         {(1, 0): 6, (0, 1): 6, (2, 2): 2})
        stream = (encode_frame(3, 3, [(1, 1, 1)], symmetric=True)
                  + encode_frame(3, 3, [(3, 1, 4)], symmetric=True,
                                 corrupt_crc=True))
        with self.assertRaises(MatrixError):
            store.ingest(io.BytesIO(stream))
        self.assertEqual(store.entries(),
                         {(1, 0): 6, (0, 1): 6, (2, 2): 2, (0, 0): 1})
        reopened = MatrixStore.open(self.path())
        self.assertEqual(reopened.entries(), store.entries())
        reopened.ingest(io.BytesIO(encode_frame(3, 3, [(1, 1, -1)],
                                                symmetric=True)))
        self.assertEqual(reopened.entries(),
                         {(1, 0): 6, (0, 1): 6, (2, 2): 2})

    def test_torn_journal_tail_is_discarded(self):
        store = MatrixStore.open(self.path(), 4, 4)
        store.set_entry((1, 1), 5)
        store.close()
        log = os.path.join(self.path(), 'log-0.dat')
        complete = os.path.getsize(log)
        with open(log, 'ab') as handle:
            handle.write(b'MMJ1\x00\x00\x00\x20\x00\x00')
        store = MatrixStore.open(self.path())
        self.assertEqual(store.entries(), {(1, 1): 5})
        self.assertEqual(os.path.getsize(log), complete)
        store.set_entry((2, 2), 7)
        store.close()
        self.assertEqual(MatrixStore.open(self.path()).entries(),
                         {(1, 1): 5, (2, 2): 7})

    def test_store_matches_session_semantics(self):
        store = MatrixStore.open(self.path(), 3, 3, symmetric=True)
        session = MatrixSession(3, 3, symmetric=True)
        stream = ascii_stream(3, 3, [(2, 1, 7), (3, 3, 2)], symmetric=True)
        self.assertEqual(store.ingest(stream), session.ingest(
            ascii_stream(3, 3, [(2, 1, 7), (3, 3, 2)], symmetric=True)))
        self.assertEqual(store.entries(), session.entries())
        vector = [1, 2, 3]
        for quota in (None, 0, 1, 2, 3):
            try:
                expected = session.solve(vector, max_stored_terms=quota)
            except MatrixError:
                with self.assertRaises(MatrixError):
                    store.solve(vector, max_stored_terms=quota)
            else:
                self.assertEqual(store.solve(vector, max_stored_terms=quota),
                                 expected)
        self.assertEqual(store.export(1 << 20),
                         session.export(1 << 20))
        self.assertEqual(read(io.BytesIO(store.export(1 << 20))).entries,
                         store.entries())


class SnapshotTests(StoreTestCase):
    def test_named_snapshot_validation_and_listing(self):
        store = MatrixStore.open(self.path(), 4, 4)
        handle = store.snapshot('v1')
        self.assertEqual(store.list_snapshots(), ('v1',))
        for name in ('', 'bad name', 'x' * 65, 7, b'bytes'):
            with self.assertRaises(MatrixError):
                store.snapshot(name)
        with self.assertRaises(MatrixError):
            store.snapshot('v1')
        with self.assertRaises(MatrixError):
            store.open_snapshot('missing')
        with self.assertRaises(MatrixError):
            store.drop_snapshot('missing')
        handle.close()
        store.close()

    def test_anonymous_snapshot_is_not_registered(self):
        store = MatrixStore.open(self.path(), 4, 4)
        anonymous = store.snapshot()
        self.assertEqual(store.list_snapshots(), ())
        self.assertIsInstance(anonymous.rows, int)
        store.close()
        anonymous.close()

    def test_snapshot_handle_keeps_its_own_state(self):
        store = MatrixStore.open(self.path(), 3, 3)
        store.set_entries({(0, 0): 1, (1, 1): 2})
        named = store.snapshot('v1')
        anonymous = store.snapshot()
        store.set_entries({(0, 0): 9})
        self.assertEqual(named.entries(), {(0, 0): 1, (1, 1): 2})
        self.assertEqual(anonymous.entries(), {(0, 0): 1, (1, 1): 2})
        self.assertEqual(named.solve([1, 1, 1]), [1, 2, 0])
        self.assertEqual(store.solve([1, 1, 1]), [9, 0, 0])
        store.drop_snapshot('v1')
        self.assertEqual(named.entries(), {(0, 0): 1, (1, 1): 2})
        store.compact()
        self.assertEqual(named.entries(), {(0, 0): 1, (1, 1): 2})
        self.assertEqual(anonymous.entries(), {(0, 0): 1, (1, 1): 2})
        store.close()
        blob = named.export(1 << 20)
        self.assertEqual(read(io.BytesIO(blob)).entries, named.entries())
        named.close()
        named.close()
        for operation in (named.entries, lambda: named.solve([1, 1, 1]),
                          lambda: named.export(1 << 20)):
            with self.assertRaises(MatrixError):
                operation()
        anonymous.close()

    def test_snapshot_term_quota_and_symmetry(self):
        store = MatrixStore.open(self.path(), 3, 3)
        store.ingest(io.BytesIO(encode_frame(
            3, 3, [(2, 1, 7), (3, 3, 2)], symmetric=True)))
        snapshot = store.snapshot('v1')
        vector = [1, 2, 3]
        self.assertEqual(snapshot.solve(vector, max_stored_terms=2),
                         [14, 7, 6])
        with self.assertRaises(MatrixError):
            snapshot.solve(vector, max_stored_terms=1)
        store.ingest(io.BytesIO(encode_frame(3, 3, [(1, 3, 9)])))
        # The old handle still reports the snapshot's own quota.
        self.assertEqual(snapshot.solve(vector, max_stored_terms=2),
                         [14, 7, 6])
        self.assertEqual(snapshot.solve(vector), [14, 7, 6])
        with self.assertRaises(MatrixError):
            store.solve(vector, max_stored_terms=3)
        snapshot.close()
        store.close()

    def test_named_snapshots_survive_reopen_and_drop(self):
        store = MatrixStore.open(self.path(), 4, 4)
        store.set_entries({(0, 0): 5})
        store.snapshot('a')
        store.set_entry((0, 0), 6)
        store.snapshot('b')
        store.close()
        store = MatrixStore.open(self.path())
        self.assertEqual(store.list_snapshots(), ('a', 'b'))
        self.assertEqual(store.open_snapshot('a').entries(), {(0, 0): 5})
        store.set_entry((0, 0), 7)
        store.snapshot('c')
        self.assertEqual(store.list_snapshots(), ('a', 'b', 'c'))
        store.drop_snapshot('b')
        self.assertEqual(store.list_snapshots(), ('a', 'c'))
        with self.assertRaises(MatrixError):
            store.drop_snapshot('b')
        store.close()
        store = MatrixStore.open(self.path())
        self.assertEqual(store.list_snapshots(), ('a', 'c'))
        self.assertEqual(store.open_snapshot('c').entries(), {(0, 0): 7})

    def test_snapshot_memory_budget(self):
        store = MatrixStore.open(self.path(), 1000, 1000)
        store.set_entries({(index // 1000, index % 1000): index + 1
                           for index in range(200000)})
        tracemalloc.start()
        try:
            handles = []
            for step in range(32):
                if step % 2:
                    handles.append(store.snapshot('snap%d' % (step // 2)))
                else:
                    handles.append(store.snapshot())
                if step % 3 == 0:
                    store.set_entry((step, step), step + 1)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLessEqual(peak, 8 * 1024 * 1024)
        self.assertEqual(len(handles), 32)
        for handle in handles:
            self.assertEqual(len(handle.entries()), 200000)
        for handle in handles:
            handle.close()
        store.close()


class CompactTests(StoreTestCase):
    def test_compact_validates_budget(self):
        store = MatrixStore.open(self.path(), 4, 4)
        total = store.compact()
        self.assertGreater(total, 0)
        self.assertEqual(store.compact(max_bytes=total), total)
        for budget in (-1, True, 1.5, '10'):
            with self.assertRaises(MatrixError):
                store.compact(max_bytes=budget)
        store.close()

    def test_compact_reclaims_cancelled_entries(self):
        store = MatrixStore.open(self.path(), 64, 64)
        store.set_entries({(index, index): index + 1 for index in range(64)})
        store.snapshot('keep')
        store.set_entries({})
        store.set_entry((0, 0), 1)
        before = sum(os.path.getsize(os.path.join(self.path(), name))
                     for name in os.listdir(self.path()))
        with self.assertRaises(MatrixError):
            store.compact(max_bytes=256)
        store.drop_snapshot('keep')
        total = store.compact(max_bytes=1024)
        self.assertLessEqual(total, 1024)
        self.assertLess(total, before)
        store.close()
        store = MatrixStore.open(self.path())
        self.assertEqual(store.entries(), {(0, 0): 1})

    def test_failed_compact_preserves_everything(self):
        store = MatrixStore.open(self.path(), 8, 8)
        for index in range(8):
            store.set_entry((index, index), index + 1)
        old = store.snapshot('old')
        for index in range(8):
            store.set_entry((index, index), -1)
        with self.assertRaises(MatrixError):
            store.compact(max_bytes=1)
        self.assertEqual(old.entries(), {(index, index): index + 1
                                       for index in range(8)})
        self.assertEqual(store.list_snapshots(), ('old',))
        store.close()
        store = MatrixStore.open(self.path())
        self.assertEqual(store.open_snapshot('old').entries(),
                         {(index, index): index + 1 for index in range(8)})
        self.assertEqual(store.entries(), {(index, index): -1
                                           for index in range(8)})

    def test_compact_after_drop_keeps_open_handle(self):
        store = MatrixStore.open(self.path(), 8, 8)
        store.set_entries({(index, index): index + 1 for index in range(8)})
        handle = store.snapshot('gone')
        store.drop_snapshot('gone')
        store.set_entries({(index, index): index + 100 for index in range(8)})
        total = store.compact()
        self.assertGreater(total, 0)
        self.assertEqual(handle.entries(), {(index, index): index + 1
                                            for index in range(8)})
        handle.close()
        total = store.compact()
        self.assertGreater(total, 0)
        store.close()

    def test_compact_keeps_snapshots_readable_across_reopen(self):
        store = MatrixStore.open(self.path(), 16, 16)
        store.set_entries({(index, index): index + 1 for index in range(16)})
        store.snapshot('v1')
        store.set_entries({})
        store.set_entry((1, 1), 9)
        old = store.compact()
        store.close()
        store = MatrixStore.open(self.path())
        self.assertEqual(store.entries(), {(1, 1): 9})
        self.assertEqual(len(store.open_snapshot('v1').entries()), 16)
        total = store.compact()
        self.assertEqual(total, old)


if __name__ == '__main__':
    unittest.main()
