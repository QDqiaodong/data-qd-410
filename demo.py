from io import BytesIO
from matrix import MatrixError, read

SAMPLE = b'''%%MatrixMarket matrix coordinate integer symmetric
% synthetic coefficients
3 3 4
1 1 2
2 1 3
2 1 -1
3 3 4
'''


def main():
    mat = read(BytesIO(SAMPLE))
    result = mat.multiply([1, 2, 3])
    assert result == [6, 2, 12]
    print('Sparse symmetric product:', result)
    try:
        read(BytesIO(SAMPLE.replace(b'2 1 3', b'1 2 3')))
    except MatrixError as error:
        print('Invalid triangle refused:', error)
    else:
        raise AssertionError('invalid triangle accepted')


if __name__ == '__main__':
    main()
