# Sparse matrix intake

Read a blocking binary Matrix Market stream in the integer coordinate general or symmetric profile. Symmetric files supply the lower triangle. Duplicate contributions add exactly, zero sums disappear, and `multiply()` computes an exact integer matrix/vector product. The reader caps dimensions, entry count and line length. Optional comment lines are accepted before dimensions, and no data may follow the declared coordinate records.

Python 3.11 standard library. The original synthetic example contains duplicate coordinates and returns `[6, 2, 12]`; an incorrect triangular entry is rejected.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```
