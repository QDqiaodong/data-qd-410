from io import BytesIO
import unittest
from demo import SAMPLE, main
from matrix import MatrixError, read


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
