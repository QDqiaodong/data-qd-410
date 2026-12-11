"""Read a bounded integer Matrix Market coordinate file and multiply it."""
from dataclasses import dataclass


class MatrixError(ValueError):
    pass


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
    header = line(source).lower().split()
    if header[:4] != ['%%matrixmarket', 'matrix', 'coordinate', 'integer'] or len(header) != 5 or header[4] not in ('general', 'symmetric'):
        raise MatrixError('unsupported Matrix Market profile')
    symmetric = header[4] == 'symmetric'
    text = line(source)
    for _ in range(1024):
        if not text.startswith('%'):
            break
        text = line(source)
    rows, cols, count = numbers(text, 3)
    if not (1 <= rows <= 65536 and 1 <= cols <= 65536 and 0 <= count <= 100000) or (symmetric and rows != cols):
        raise MatrixError('invalid matrix dimensions or entry count')
    entries = {}
    for _ in range(count):
        row, col, value = numbers(line(source), 3)
        if not (1 <= row <= rows and 1 <= col <= cols and -(1 << 63) <= value < 1 << 63) or (symmetric and row < col):
            raise MatrixError('coordinate outside declared triangle or range')
        key = row - 1, col - 1
        entries[key] = entries.get(key, 0) + value
        if symmetric and row != col:
            mirror = col - 1, row - 1
            entries[mirror] = entries.get(mirror, 0) + value
    if source.read(1):
        raise MatrixError('data after declared coordinates')
    return Matrix(rows, cols, {key: value for key, value in entries.items() if value})
