"""A saved dataset's rows on disk, read one at a time: rows.jsonl and its index, rows.index.

rows.jsonl stays what it always was (one JSON row per line, the format every reader of a
dataset knows); rows.index beside it records where each row starts and which split it is
in, so a row is one seek and one read, a split is a list of positions, and nothing has to
hold every row in memory:

    with RowStore(path) as rows:          # path: datasets/<id>
        train = rows.split("train")        # a Sequence: len, [i], [a:b], iteration
        first = train[0]

The index is 8 bytes per row (its start) and 1 byte (its split), kept in compact arrays,
never Python objects per row. Datasets saved before the index existed get one the first
time they are opened, written beside the rows atomically; an index that does not match
its rows (a different size, a different count) is rebuilt, never trusted.

Standard library only: datasets.py, which imports nothing heavy, writes with it.
"""

import json
import locale
import os
import struct
import threading
from array import array
from collections.abc import Sequence
from pathlib import Path

ROWS = "rows.jsonl"
INDEX = "rows.index"
MAGIC = b"LAYAROWS"
VERSION = 1
# magic, version, encoding code, row count, rows.jsonl size
HEADER = struct.Struct("<8sIIQQ")
SPLIT_CODES = {"train": 1, "val": 2, "test": 3}
SPLIT_NAMES = {code: name for name, code in SPLIT_CODES.items()}
# How rows.jsonl is encoded. The studio writes UTF-8; on Windows, datasets saved before it said
# so were written in the locale's encoding (open() without one), which the index remembers.
ENCODINGS = {0: "utf-8", 1: "locale"}


def _encoding_name(code):
    if ENCODINGS.get(code) == "locale":
        return locale.getpreferredencoding(False)
    return "utf-8"


def _array(typecode, size):
    """An array of a fixed byte size: 'Q' for 8-byte offsets on every platform."""
    a = array(typecode)
    if a.itemsize != size:  # pragma: no cover - every CPython platform has 8-byte Q
        raise RuntimeError(f"array({typecode!r}) is {a.itemsize} bytes here, not {size}")
    return a


def write_index(directory, offsets, codes, size, encoding=0):
    """Write rows.index atomically: offsets (n+1 row starts, the last one rows.jsonl's size)."""
    directory = Path(directory)
    n = len(codes)
    if len(offsets) != n + 1 or offsets[n] != size:
        raise ValueError("the index does not describe its rows")
    tmp = directory / f".{INDEX}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(HEADER.pack(MAGIC, VERSION, encoding, n, size))
            if not (isinstance(offsets, array) and offsets.typecode == "Q"):
                offsets = _array_of("Q", offsets)
            f.write(_little(offsets).tobytes())
            f.write(bytes(codes))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, directory / INDEX)
    finally:
        if tmp.exists():
            tmp.unlink()


def _array_of(typecode, values):
    out = _array(typecode, 8)
    out.extend(values)
    return out


def _little(a):
    if struct.pack("=H", 1) == struct.pack("<H", 1):
        return a
    b = array(a.typecode, a)  # pragma: no cover - big-endian hosts
    b.byteswap()
    return b


class RowWriter:
    """Writes rows.jsonl (UTF-8) and its index: append(row, split), then close()."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.file = open(self.directory / ROWS, "wb")
        self.offsets = _array("Q", 8)
        self.offsets.append(0)
        self.codes = bytearray()
        self.size = 0

    def append(self, row):
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        self.file.write(data)
        self.size += len(data)
        self.offsets.append(self.size)
        self.codes.append(SPLIT_CODES[row["split"]])

    def close(self):
        if self.file.closed:
            return
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        write_index(self.directory, self.offsets, self.codes, self.size)

    def abort(self):
        if not self.file.closed:
            self.file.close()


def write_rows(directory, rows):
    """rows.jsonl and rows.index from rows that each carry their split."""
    writer = RowWriter(directory)
    try:
        for row in rows:
            writer.append(row)
    except BaseException:
        writer.abort()
        raise
    writer.close()
    return len(writer.codes)


def build_index(directory):
    """Index a rows.jsonl that has none (saved before the index), in one streaming pass.

    Rows are read as load_dataset always read them: blank lines skipped, UTF-8, or the
    locale's encoding for a file written before the studio named one."""
    directory = Path(directory)
    path = directory / ROWS
    for encoding in (0, 1):
        name = _encoding_name(encoding)
        offsets, codes = _array("Q", 8), bytearray()
        position = 0
        try:
            with open(path, "rb") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line.decode(name))
                        offsets.append(position)
                        codes.append(SPLIT_CODES[row["split"]])
                    position += len(line)
        except UnicodeDecodeError:
            if encoding == 0:
                continue
            raise
        offsets.append(position)
        # Blank lines are whitespace after a row: it is read with it, and json ignores it.
        try:
            write_index(directory, offsets, codes, position, encoding)
        except OSError:
            pass  # a read-only workspace still reads; the index is rebuilt next time
        return offsets, codes, encoding, position
    raise AssertionError("unreachable")  # pragma: no cover


def read_index(directory):
    """(offsets, codes, encoding, size) of a dataset, rebuilding an index that is missing,
    unreadable or does not match rows.jsonl."""
    directory = Path(directory)
    try:
        size = (directory / ROWS).stat().st_size
    except OSError as error:
        raise FileNotFoundError(f"{directory.name} has no rows") from error
    try:
        with open(directory / INDEX, "rb") as f:
            magic, version, encoding, n, recorded = HEADER.unpack(f.read(HEADER.size))
            if (
                magic != MAGIC
                or version != VERSION
                or recorded != size
                or encoding not in ENCODINGS
            ):
                raise ValueError("stale index")
            offsets = _array("Q", 8)
            offsets.frombytes(f.read(8 * (n + 1)))
            codes = bytearray(f.read(n))
            if f.read(1) or len(offsets) != n + 1 or len(codes) != n:
                raise ValueError("truncated index")
            offsets = _little(offsets)
            if offsets[n] != size or any(c not in SPLIT_NAMES for c in set(codes)):
                raise ValueError("index does not match its rows")
            return offsets, codes, encoding, size
    except (OSError, ValueError, struct.error):
        return build_index(directory)


class RowStore(Sequence):
    """A saved dataset's rows, read from disk on demand. Thread-safe; close() when done."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.offsets, self.codes, encoding, self.size = read_index(self.directory)
        self.encoding = _encoding_name(encoding)
        self._file = open(self.directory / ROWS, "rb")
        self._lock = threading.Lock()

    def __len__(self):
        return len(self.codes)

    def _read(self, i):
        start, end = self.offsets[i], self.offsets[i + 1]
        with self._lock:
            self._file.seek(start)
            data = self._file.read(end - start)
        if len(data) != end - start:
            raise OSError(f"{self.directory.name}/{ROWS} changed while it was read")
        return json.loads(data.decode(self.encoding))

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._read(j) for j in range(*i.indices(len(self)))]
        n = len(self)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("row index out of range")
        return self._read(i)

    def __iter__(self):
        """Every row in order, read sequentially through its own buffered handle."""
        with open(self.directory / ROWS, "rb", buffering=1 << 20) as f:
            if len(self):
                f.seek(self.offsets[0])  # past blank lines a file written by hand may start with
            for i in range(len(self)):
                data = f.read(self.offsets[i + 1] - self.offsets[i])
                yield json.loads(data.decode(self.encoding))

    def positions(self, split):
        code = SPLIT_CODES[split]
        out = array("I" if len(self) < 2**32 else "Q")
        codes = self.codes
        for i in range(len(codes)):
            if codes[i] == code:
                out.append(i)
        return out

    def split(self, split):
        return SplitView(self, self.positions(split))

    def split_counts(self):
        return {name: self.codes.count(code) for name, code in SPLIT_CODES.items()}

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SplitView(Sequence):
    """Some of a RowStore's rows (a split), by position; rows are read when asked for."""

    def __init__(self, store, positions):
        self.store = store
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self.store._read(p) for p in self.positions[i]]
        return self.store._read(self.positions[i])

    def __iter__(self):
        for p in self.positions:
            yield self.store._read(p)

    def global_index(self, i):
        return self.positions[i]
