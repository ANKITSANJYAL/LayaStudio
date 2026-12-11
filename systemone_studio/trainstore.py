"""What training keeps on disk instead of in memory: encoded items, and every row's state
tokens, tokenized once.

Items. The trainers encode (row, question) pairs into items - token ids, option markers,
targets, a weight - and batch them. An ItemStore holds them in a scratch file: append()
while encoding, then items[i], items[a:b] and iteration read them back, one batch at a
time. What stays in memory is 12 bytes per item (its offset, its length for batching). An
item reads back exactly as it was appended (lists of the same ints and floats, the same
tuples), so the trainers' batching, losses and metrics are unchanged.

State tokens. A row's state is tokenized the same way however its question's options are
ordered: only the short question-and-options prefix depends on the order. So the state's
token ids are computed once per dataset and tokenizer and kept on disk (TokenCache, under
datasets/<id>/cache/), and every epoch (which shuffles options again) and every later run
with the same tokenizer reads them back instead of tokenizing again. The prefix is still
built per item, from the same functions, through a memo of the few distinct question and
option texts (MemoTokens). A cache is identified by everything its ids depend on - the
dataset's digest, the tokenizer's files, the cap the ids are cut to and the source of the
function that makes them - so a change to any of them is a new cache, never a stale one.
"""

import hashlib
import inspect
import json
import os
import shutil
import tempfile
import threading
from array import array
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

FORMAT = 1
ITEM_ARRAYS = {"ids": "i", "markers": "i", "target": "d"}


# ----------------------------------------------------------------------------- items


def _encode(item):
    """An item as bytes: its token lists as packed arrays, everything else as JSON."""
    arrays, blobs, rest = [], [], {}
    for key, value in item.items():
        code = ITEM_ARRAYS.get(key)
        if (
            code
            and type(value) is list
            and all(type(v) is (int if code == "i" else float) for v in value)
        ):
            try:
                packed = array(code, value)
            except OverflowError:
                packed = None
            if packed is not None:
                arrays.append([key, len(value)])
                blobs.append(packed.tobytes())
                continue
        rest[key] = {"t": list(value)} if isinstance(value, tuple) else {"v": value}
    head = json.dumps({"a": arrays, "r": rest}, separators=(",", ":")).encode()
    return len(head).to_bytes(4, "little") + head + b"".join(blobs)


def _decode(data):
    size = int.from_bytes(data[:4], "little")
    head = json.loads(data[4 : 4 + size])
    item, at = {}, 4 + size
    for key, count in head["a"]:
        packed = array(ITEM_ARRAYS[key])
        end = at + count * packed.itemsize
        packed.frombytes(data[at:end])
        item[key], at = packed.tolist(), end
    for key, value in head["r"].items():
        item[key] = tuple(value["t"]) if "t" in value else value["v"]
    return item


class ItemStore(Sequence):
    """Encoded items in a scratch file. append() then read: len, [i], [a:b], iteration;
    lengths[i] is len(items[i]["ids"]), for batching without reading an item."""

    def __init__(self, directory, name="items"):
        fd, path = tempfile.mkstemp(prefix=f"{name}-", suffix=".bin", dir=directory)
        self.path = Path(path)
        self._file = os.fdopen(fd, "w+b", buffering=1 << 20)
        self.offsets = array("Q", [0])
        self.lengths = array("I")
        self._lock = threading.Lock()
        self._writing = True

    def append(self, item):
        data = _encode(item)
        with self._lock:
            if not self._writing:  # a read moved the position: back to the end, once
                self._file.seek(self.offsets[-1])
                self._writing = True
            self._file.write(data)
        self.offsets.append(self.offsets[-1] + len(data))
        self.lengths.append(len(item.get("ids", ())))

    def __len__(self):
        return len(self.lengths)

    def _read(self, i):
        with self._lock:
            if self._writing:
                self._file.flush()
                self._writing = False
            self._file.seek(self.offsets[i])
            data = self._file.read(self.offsets[i + 1] - self.offsets[i])
        return _decode(data)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._read(j) for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("item index out of range")
        return self._read(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._read(i)

    def longest(self):
        return max(self.lengths) if self.lengths else 0

    def close(self):
        """Release the file and delete it."""
        if not self._file.closed:
            self._file.close()
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def longest(items):
    """The longest item's token count, without reading the items of an ItemStore."""
    if isinstance(items, ItemStore):
        return items.longest()
    return max(len(it["ids"]) for it in items)


class Scratch:
    """A run's scratch folder (run_dir/.scratch) for item stores and the best weights,
    removed when the run ends, however it ends. Things added with keep() are closed first."""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self._made_run_dir = not self.run_dir.exists()
        self.path = self.run_dir / ".scratch"
        shutil.rmtree(self.path, ignore_errors=True)  # an earlier attempt's leftovers
        self.path.mkdir(parents=True)
        self._open = []

    def items(self, name):
        return self.keep(ItemStore(self.path, name))

    def keep(self, resource):
        self._open.append(resource)
        return resource

    def close(self):
        while self._open:
            try:
                self._open.pop().close()
            except Exception:  # noqa: BLE001 - cleanup goes on
                pass
        shutil.rmtree(self.path, ignore_errors=True)
        if self._made_run_dir:
            try:  # a run folder made only for scratch, by a run that wrote nothing
                self.run_dir.rmdir()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ----------------------------------------------------------------------------- tokens


class MemoTokens:
    """A tokenizer that remembers its answers for short texts: the question and option texts
    every item's prefix tokenizes again. Answers are copied out, never shared, and long texts
    (states) pass straight through, so a memo never grows with the dataset."""

    def __init__(self, tok, size=8192, longest=4096):
        self._tok, self._size, self._longest = tok, size, longest
        self._memo = OrderedDict()

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def _cached(self, method, text, kwargs):
        if not isinstance(text, str) or len(text) > self._longest:
            return getattr(self._tok, method)(text, **kwargs)
        key = (method, text, tuple(sorted(kwargs.items())))
        found = self._memo.get(key)
        if found is None:
            found = getattr(self._tok, method)(text, **kwargs)
            self._memo[key] = found
            if len(self._memo) > self._size:
                self._memo.popitem(last=False)
        else:
            self._memo.move_to_end(key)
        if isinstance(found, dict):
            return {k: list(v) if isinstance(v, list) else v for k, v in found.items()}
        return list(found)

    def __call__(self, text, **kwargs):
        return self._cached("__call__", text, kwargs)

    def encode(self, text, **kwargs):
        return self._cached("encode", text, kwargs)


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
)


def tokenizer_fingerprint(folder):
    """The SHA-256 of a tokenizer's files: a cache made with other files is another cache."""
    h = hashlib.sha256()
    for name in TOKENIZER_FILES:
        path = Path(folder) / name
        if path.is_file():
            h.update(name.encode() + b"\0")
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


def source_fingerprint(*functions):
    """The source of the functions that make a cache's ids: changing them changes the cache."""
    h = hashlib.sha256()
    for function in functions:
        try:
            h.update(inspect.getsource(function).encode())
        except (OSError, TypeError):
            h.update(repr(function).encode())
    return h.hexdigest()


class TokenCache(Sequence):
    """Every row's token ids (cut to a cap) and full length, by row position, from disk."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        self.offsets = array("Q")
        self.full = array("I")
        with open(self.path / "index.bin", "rb") as f:
            n = self.meta["rows"]
            self.offsets.frombytes(f.read(8 * (n + 1)))
            self.full.frombytes(f.read(4 * n))
        if len(self.offsets) != n + 1 or len(self.full) != n:
            raise ValueError("the token cache's index is incomplete")
        if os.path.getsize(self.path / "ids.bin") != 4 * self.offsets[n]:
            raise ValueError("the token cache's ids do not match its index")
        self._file = open(self.path / "ids.bin", "rb")
        self._lock = threading.Lock()
        self.hits = 0

    def __len__(self):
        return len(self.full)

    def __getitem__(self, i):
        start, end = self.offsets[i], self.offsets[i + 1]
        ids = array("i")
        with self._lock:
            self._file.seek(4 * start)
            ids.frombytes(self._file.read(4 * (end - start)))
            self.hits += 1
        return ids.tolist()

    def full_length(self, i):
        return self.full[i]

    def view(self, split):
        """The cache read by a split's own positions (rowstore.SplitView)."""
        return _CacheView(self, split.positions)

    def close(self):
        self._file.close()


class _CacheView(Sequence):
    def __init__(self, cache, positions):
        self.cache, self.positions = cache, positions

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        return self.cache[self.positions[i]]


def _valid(path, identity):
    try:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return meta.get("identity") == identity and meta.get("complete") is True


def ensure_cache(dataset_folder, rows, identity, tokenize, cap=None, log=None):
    """The TokenCache of a dataset's rows for an identity (a dict of everything the ids
    depend on), made now if no complete one exists: tokenize(row) -> ids, kept to cap.

    Made in a private folder and renamed into place only when complete, so a crash leaves
    nothing that looks finished, and two runs making the same cache do not mix their files
    (the second to finish uses the first's). A cache that cannot be written (a read-only
    workspace) is made in a temporary folder that is removed when it is closed."""
    identity = {**identity, "format": FORMAT, "cap": cap, "rows": len(rows)}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    root = Path(dataset_folder) / "cache"
    path = root / f"tokens-{key}"
    if _valid(path, identity):
        try:
            cache = TokenCache(path)
            cache.created = False
            return cache
        except (OSError, ValueError):
            shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        # Only complete caches are ever renamed into place: this one was damaged since.
        shutil.rmtree(path, ignore_errors=True)
    try:
        root.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f".tokens-{key}-", dir=root))
    except OSError:
        work = Path(tempfile.mkdtemp(prefix="systemone-tokens-"))
        root = None
    try:
        offsets, full = array("Q", [0]), array("I")
        with open(work / "ids.bin", "wb") as f:
            for i, row in enumerate(rows):
                ids = tokenize(row)
                full.append(len(ids))
                kept = ids if cap is None else ids[:cap]
                f.write(array("i", kept).tobytes())
                offsets.append(offsets[-1] + len(kept))
                if log and (i + 1) % 10000 == 0:
                    log(i + 1)
        with open(work / "index.bin", "wb") as f:
            f.write(offsets.tobytes())
            f.write(full.tobytes())
        meta = {"identity": identity, "rows": len(full), "tokens": offsets[-1], "complete": True}
        (work / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        if root is None:
            cache = TokenCache(work)
            cache.temporary = work
            cache.created = True
            return _Temporary(cache)
        try:
            os.rename(work, path)
        except OSError:
            if not _valid(path, identity):
                raise
            shutil.rmtree(work, ignore_errors=True)
        cache = TokenCache(path)
        cache.created = True
        return cache
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


class _Temporary(TokenCache):
    """A cache in a temporary folder, removed on close()."""

    def __init__(self, cache):
        self.__dict__.update(cache.__dict__)

    def close(self):
        super().close()
        shutil.rmtree(self.temporary, ignore_errors=True)
