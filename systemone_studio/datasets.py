"""Datasets: reading labeled rows, checking them and splitting them, with no ML library.

Everything here is the standard library, so a dataset gets the same answer wherever it is
checked: on this machine when the studio makes one (engine.create_dataset), on a server that
checks an upload before any GPU is rented, and on the GPU before training starts
(cloud.prepare_run). The same file, questions and seed give the same rows, the same split and
the same digest everywhere.

    questions, rows, report = validate(questions, text, "train.jsonl", seed=13)

Rows come as JSONL, a JSON array, {"rows": [...]}, CSV or TSV (README, "Your data"). A row
without a "split" is placed by assign_splits: 80/10/10, stratified by the first question's
label, from the seed. The report has the rows and decisions per split, the labels, the options
per question and the checkpoint kinds (kinds.py) whose trainers answer every question.
"""

import csv
import hashlib
import io
import json
import math
import random
import re
from array import array

from . import decider, julia

# The question types of laya_mlx's common.QTYPES, in its order (tests/test_datasets.py checks).
QUESTION_TYPES = ("choice", "score", "noul")
STATE_KEYS = ("state", "text", "input", "message", "content")
SPLITS = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
MIN_ROWS = 10


# ----------------------------------------------------------------------------- questions


def internal_question(qdef):
    """A question in the model's internal form ({"t", "ins", "crit"}), or ValueError.

    The rules and messages of laya_mlx's Agent._to_internal (laya-mlx, Apache-2.0,
    github.com/mizorewww/laya-mlx), adapted here because that module imports MLX, which
    only Apple silicon has, and datasets are made on every machine. tests/test_engine.py
    checks the two agree wherever laya_mlx can be imported.
    """
    if not isinstance(qdef, dict):
        raise ValueError("Each question must be a dictionary")
    kind = qdef.get("type")
    if kind not in QUESTION_TYPES:
        raise ValueError(f"Unknown question type {kind!r}; expected choice, score, or noul")
    if "instructions" not in qdef:
        raise ValueError("Question is missing instructions")
    criteria = qdef.get("criteria")
    if kind == "choice":
        if isinstance(criteria, list):
            if not all(isinstance(c, str) for c in criteria):
                raise ValueError("Choice labels must be strings")
            if len(set(criteria)) != len(criteria):
                raise ValueError("Choice labels must be unique")
            criteria = dict.fromkeys(criteria)
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("Choice criteria must be a nonempty dictionary or list")
        if not all(isinstance(k, str) for k in criteria):
            raise ValueError("Choice labels must be strings")
    elif kind == "score":
        if not isinstance(criteria, list) or not criteria:
            raise ValueError("Score criteria must be a nonempty list")
    elif criteria is not None and not isinstance(criteria, dict):
        raise ValueError("Noul criteria must be a dictionary with false/true descriptions")
    instructions = qdef["instructions"]
    if not isinstance(instructions, str):
        instructions = json.dumps(instructions)
    return {"t": kind, "ins": instructions, "crit": criteria}


def option_labels(qdef):
    """Answer names in the model's option order: criteria keys, level indices, false/true."""
    if qdef["type"] == "choice":
        return list(qdef["criteria"])
    if qdef["type"] == "score":
        return [str(i) for i in range(len(qdef["criteria"]))]
    return ["false", "true"]


def option_names(qdef):
    """Human-readable names for reports: level text for score questions."""
    if qdef["type"] == "score":
        return [
            f"{i}: {c}" if isinstance(c, str) else str(i) for i, c in enumerate(qdef["criteria"])
        ]
    return option_labels(qdef)


def validate_questions(questions):
    if isinstance(questions, str):
        questions = json.loads(questions)
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty JSON object keyed by question id")
    for qid, qdef in questions.items():
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", qid):
            raise ValueError(f"Question id {qid!r} must use letters, digits, '_', '.' or '-'")
        try:
            internal_question(qdef)
        except ValueError as error:
            raise ValueError(f"Question {qid!r}: {error}") from None
    return questions


def resolve_label(qdef, value):
    """Map one answer value to an option index, accepting the forgiving spellings people use."""
    kind, labels = qdef["type"], option_labels(qdef)
    if kind == "choice":
        text = str(value)
        if text in labels:
            return labels.index(text)
        folded = [
            i for i, label in enumerate(labels) if label.strip().lower() == text.strip().lower()
        ]
        if len(folded) == 1:
            return folded[0]
        shown = ", ".join(labels[:8]) + (" ..." if len(labels) > 8 else "")
        raise ValueError(f"unknown label {text!r} (expected one of: {shown})")
    if kind == "score":
        if isinstance(value, bool):
            raise ValueError("score answers must be a level index, not true/false")
        if isinstance(value, (int, float)) and float(value).is_integer():
            index = int(value)
        else:
            text = str(value).strip()
            match = re.fullmatch(r"(?:level\s*)?(\d+)", text, re.IGNORECASE)
            levels = [str(c).strip().lower() for c in qdef["criteria"]]
            if match:
                index = int(match.group(1))
            elif text.lower() in levels:
                index = levels.index(text.lower())
            else:
                raise ValueError(f"unknown score level {value!r}")
        if not 0 <= index < len(labels):
            raise ValueError(f"score level {index} is outside 0..{len(labels) - 1}")
        return index
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in ("true", "yes", "y", "t", "1"):
        return 1
    if text in ("false", "no", "n", "f", "0"):
        return 0
    raise ValueError(f"noul answers must be true/false or a probability, got {value!r}")


def answer_target(qdef, value):
    """Return the gold distribution over options. Dicts are soft labels (e.g. from annotators)."""
    n = len(option_labels(qdef))
    if isinstance(value, str) and value.strip().startswith("{"):
        value = json.loads(value)
    if isinstance(value, dict):
        probs = [0.0] * n
        for key, p in value.items():
            p = float(p)
            if not math.isfinite(p) or p < 0:
                raise ValueError(f"soft label probability for {key!r} must be >= 0")
            probs[resolve_label(qdef, key)] += p
        total = sum(probs)
        if total <= 0:
            raise ValueError("soft label probabilities sum to zero")
        return [p / total for p in probs]
    if qdef["type"] == "noul" and not isinstance(value, bool):
        try:
            p = float(value)
        except (TypeError, ValueError):
            p = None
        if p is not None and not (isinstance(value, str) and value.strip() in ("0", "1")):
            if not 0.0 <= p <= 1.0:
                raise ValueError("noul probability must be between 0 and 1")
            return [1.0 - p, p]
    target = [0.0] * n
    target[resolve_label(qdef, value)] = 1.0
    return target


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def left_out(questions):
    """The questions each checkpoint kind's trainer leaves out, and why: {kind: {qid: reason}}.

    The trainers' own rules: Julia 1 answers 2 to 20 options (julia.encode_items), Decider 2 to
    255 choice options and 2 to 10 score levels (decider.render_question). Laya has no count
    limit; its options share a token budget, which only its tokenizer can measure (the
    dataset analysis does, and the trainers refuse a run none of whose rows fit it before
    the baseline)."""
    out = {"laya": {}, "julia": {}, "decider": {}}
    for qid, qdef in questions.items():
        count = len(julia.option_texts(qdef))
        if not 2 <= count <= julia.MAX_OPTIONS:
            out["julia"][qid] = f"{count} options; Julia 1 answers 2 to {julia.MAX_OPTIONS}"
        try:
            decider.render_question(qdef)
        except ValueError as error:
            out["decider"][qid] = str(error)
    return out


def fits(questions):
    """Why each checkpoint kind's trainer would leave a question out: {kind: ["qid: reason"]}."""
    return {
        kind: [f"{qid}: {reason}" for qid, reason in reasons.items()]
        for kind, reasons in left_out(questions).items()
    }


def decisions(rows, questions, kind=None):
    """Decisions per split, {"train", "val", "test"}: on every question, or on the questions a
    checkpoint kind's trainer answers (left_out)."""
    skip = left_out(questions)[kind] if kind else {}
    counts = {"train": 0, "val": 0, "test": 0}
    for row in rows:
        counts[row["split"]] += sum(qid not in skip for qid in row["targets"])
    return counts


# ----------------------------------------------------------------------------- reading files
# Every format is read incrementally from a text stream opened with newline="" (endings kept, as
# the bytes have them): a line, a CSV record or one element of a JSON array at a time, in reads
# of READ_CHARS. What each reader yields is what the whole-text readers this replaced yielded
# from the same file: the same records, numbered the same way (tests/test_ingest.py checks).

READ_CHARS = 1 << 20  # what a reader takes from a stream at a time
MAX_RECORD_CHARS = 64 * 2**20  # one line, CSV line or JSON element at most
BOM = "﻿"


class _TooLong:
    """Stands for a line longer than MAX_RECORD_CHARS, which is skipped, never held."""


TOO_LONG = _TooLong()


def open_text(path, errors="strict"):
    """A dataset file as a text stream for the readers: UTF-8, endings untranslated."""
    return open(path, encoding="utf-8", errors=errors, newline="")


def _lines(stream, limit=None):
    """The physical lines of a stream (endings kept) as text.lstrip(BOM).strip() leaves them:
    leading BOMs, leading whitespace and blank lines dropped, and trailing blank lines and the
    last line's trailing whitespace too. Blank lines inside are kept (a quoted CSV cell or a
    JSONL line number may need them); a line over the limit comes as TOO_LONG."""
    limit = MAX_RECORD_CHARS if limit is None else limit
    first, leading = True, True
    last, blanks = None, []  # blanks: [line, repeats], held until a line with text follows
    while True:
        line = stream.readline(limit + 1)
        if not line:
            break
        if len(line) > limit:
            while line and not line.endswith(("\n", "\r")):
                line = stream.readline(READ_CHARS)
            line = TOO_LONG
        else:
            if first:
                line, first = line.lstrip(BOM), False
            if leading:
                line = line.lstrip()
                if not line:
                    continue
            if not line.strip():
                if blanks and blanks[-1][0] == line:
                    blanks[-1][1] += 1
                else:
                    blanks.append([line, 1])
                continue
        first = leading = False
        if last is not None:
            yield last
        for blank, repeats in blanks:
            for _ in range(repeats):
                yield blank
        last, blanks = line, []
    if last is not None:
        yield last if last is TOO_LONG else last.rstrip()


def _jsonl(stream):
    number = 0
    for line in _lines(stream):
        if line is TOO_LONG:
            number += 1
            yield number, ValueError(f"the line is longer than {MAX_RECORD_CHARS:,} characters")
            continue
        # str.splitlines also ends lines at \v, \f, \x1c-\x1e, \x85,   and  ,
        # which a stream's lines do not: split again, as the whole text was.
        for part in line.splitlines():
            number += 1
            if part.strip():
                try:
                    yield number, json.loads(part)
                except json.JSONDecodeError as error:
                    yield number, ValueError(f"invalid JSON: {error.msg}")


def _csv(stream, delimiter):
    def lines():
        for line in _lines(stream):
            if line is TOO_LONG:
                raise ValueError(f"a line is longer than {MAX_RECORD_CHARS:,} characters")
            yield line

    reader = csv.DictReader(lines(), delimiter=delimiter)
    for i, record in enumerate(reader, start=2):
        yield i, {k.strip(): v for k, v in record.items() if k is not None}


_JSON_SPACE = re.compile(r"[ \t\n\r]*")
_DECODER = json.JSONDecoder()
_NUMBER_TAIL = re.compile(r"[0-9.eE+\-]*\Z")


class _JsonText:
    """A JSON document read through a window that holds the value being decoded and little
    else: values are decoded with json's own decoder, so they are exactly what json.loads
    makes of them."""

    def __init__(self, stream):
        self.stream, self.buf, self.pos, self.base, self.eof = stream, "", 0, 0, False
        # Where the stripped document starts, and the newlines dropped from the window since:
        # errors name a line, column and character as json.loads of the stripped text did.
        self.origin, self.newlines, self.last_newline = 0, 0, -1

    def start(self):
        self.origin = self.base + self.pos
        self.newlines, self.last_newline = 0, self.origin - 1

    def more(self, at_least=0):
        if self.eof:
            return False
        chunk = self.stream.read(max(READ_CHARS, at_least))
        if not chunk:
            # The whole text was stripped: its end is the last character that is not space.
            self.eof = True
            self.buf = self.buf.rstrip()
            self.pos = min(self.pos, len(self.buf))
            return False
        if self.pos:
            begin = max(0, self.origin - self.base)
            if begin < self.pos:
                self.newlines += self.buf.count("\n", begin, self.pos)
                found = self.buf.rfind("\n", begin, self.pos)
                if found >= 0:
                    self.last_newline = self.base + found
            self.base += self.pos
            self.buf, self.pos = self.buf[self.pos :], 0
        self.buf += chunk
        return True

    def error(self, message, pos=None):
        pos = self.pos if pos is None else pos
        begin = max(0, self.origin - self.base)
        line = self.newlines + self.buf.count("\n", begin, pos) + 1
        found = self.buf.rfind("\n", begin, pos)
        last = self.base + found if found >= 0 else self.last_newline
        at = self.base + pos - self.origin
        column = self.base + pos - last
        return ValueError(f"{message}: line {line} column {column} (char {at})")

    def peek(self):
        """The next character after JSON whitespace, or "" at the end."""
        while True:
            end = _JSON_SPACE.match(self.buf, self.pos).end()
            if end < len(self.buf):
                self.pos = end
                return self.buf[end]
            # Space the window ends in stays in it until a read shows whether it is the
            # document's end (which the whole-text reader stripped) - unless it is long.
            if end - self.pos > READ_CHARS:
                self.pos = end
            if not self.more():
                self.pos = min(end, len(self.buf))
                return ""

    def skip_space(self, bom=False):
        """Any whitespace str.strip removes (the whole text was stripped), and BOMs first."""
        while True:
            while self.pos < len(self.buf) and (
                self.buf[self.pos].isspace() or (bom and self.buf[self.pos] == BOM)
            ):
                bom = bom and self.buf[self.pos] == BOM
                self.pos += 1
            if self.pos < len(self.buf) or not self.more():
                return

    def expect(self, char):
        if self.peek() != char:
            raise self.error(f"Expecting {char!r} delimiter")
        self.pos += 1

    def value(self):
        while True:
            self.peek()
            try:
                value, end = _DECODER.raw_decode(self.buf, self.pos)
                # A number the window ends in (or only number characters follow) may go on
                # in the next read: "0." then "3". Every other value ends at its delimiter.
                if self.eof or not _NUMBER_TAIL.match(self.buf, end):
                    self.pos = end
                    return value
            except json.JSONDecodeError as error:
                if self.eof:
                    raise self.error(error.msg, error.pos) from None
            held = len(self.buf) - self.pos
            if held > MAX_RECORD_CHARS:
                raise self.error(f"a JSON value is longer than {MAX_RECORD_CHARS:,} characters")
            self.more(held)  # read as much again: a long value costs linear time, not quadratic

    def elements(self):
        self.expect("[")
        if self.peek() == "]":
            self.pos += 1
            return
        number = 0
        while True:
            number += 1
            yield number, self.value()
            char = self.peek()
            self.pos += 1
            if char == "]":
                return
            if char != ",":
                raise self.error("Expecting ',' delimiter", self.pos - 1)


def _json(stream):
    """The rows of a JSON array or of {"rows": [...]}, one element at a time."""
    text = _JsonText(stream)
    text.skip_space(bom=True)
    text.start()
    top = char = text.peek()
    if char == "[":
        yield from text.elements()
    elif char == "{":
        text.pos += 1
        found = False
        if text.peek() == "}":
            text.pos += 1
        else:
            while True:
                if text.peek() != '"':
                    raise text.error("Expecting property name enclosed in double quotes")
                key = text.value()
                text.expect(":")
                if key == "rows" and found:
                    raise ValueError('The JSON file has "rows" twice')
                if key == "rows" and text.peek() == "[":
                    found = True
                    yield from text.elements()
                else:
                    text.value()  # another key's value (it must still be JSON)
                char = text.peek()
                text.pos += 1
                if char == "}":
                    break
                if char != ",":
                    raise text.error("Expecting ',' delimiter", text.pos - 1)
    else:
        raise text.error("Expecting value")
    text.skip_space()
    if text.pos < len(text.buf):
        raise text.error("Extra data")
    if top == "{" and not found:
        raise ValueError('JSON files must contain a list of rows or {"rows": [...]}')


def file_format(stream, filename):
    """ "csv", "tsv", "json" or "jsonl": by the name for CSV and TSV, else by the first
    character, as the studio always chose ([ is a JSON array; { is JSON in a .json file and
    JSONL otherwise). The stream is left at its start."""
    name = (filename or "").lower()
    if name.endswith(".csv"):
        return "csv"
    if name.endswith(".tsv"):
        return "tsv"
    char, at_start = "", True
    while True:
        chunk = stream.read(READ_CHARS)
        if not chunk:
            break
        if at_start:
            chunk = chunk.lstrip(BOM)
            at_start = not chunk
        chunk = chunk.lstrip()
        if chunk:
            char = chunk[0]
            break
    stream.seek(0)
    return "json" if char == "[" or (char == "{" and name.endswith(".json")) else "jsonl"


def records(stream, filename):
    """Yield (line, record) from a stream of JSONL, a JSON array, {"rows": [...]}, CSV or TSV.

    A record that cannot be read comes as an exception in its place; a file that cannot be
    read at all raises (ValueError, csv.Error)."""
    kind = file_format(stream, filename)
    if kind in ("csv", "tsv"):
        return _csv(stream, "\t" if kind == "tsv" else ",")
    return _json(stream) if kind == "json" else _jsonl(stream)


def _records(text, filename):
    """records() of a whole text (the studio's reader before files were streamed)."""
    yield from records(io.StringIO(text, newline=""), filename)


def _cell_state(value):
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    return value


def normalize_record(record, questions):
    if isinstance(record, Exception):
        raise record
    if not isinstance(record, dict):
        raise ValueError("each row must be an object")
    key = next((k for k in STATE_KEYS if k in record), None)
    if key is None:
        raise ValueError(f"missing state (use one of: {', '.join(STATE_KEYS)})")
    state = _cell_state(record[key])
    if state is None or (isinstance(state, str) and not state.strip()):
        raise ValueError("state is empty")
    answers = record.get("answers")
    if answers is None:
        answers = {k: v for k, v in record.items() if k in questions}
    if not isinstance(answers, dict):
        raise ValueError("answers must be an object keyed by question id")
    targets = {}
    for qid, value in answers.items():
        if qid not in questions:
            raise ValueError(f"answer for unknown question {qid!r}")
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            targets[qid] = answer_target(questions[qid], value)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{qid}: {error}") from None
    if not targets:
        raise ValueError("row has no labeled questions")
    row = {"state": state, "targets": targets}
    split = str(record.get("split", "")).strip().lower()
    if split:
        if split not in SPLITS:
            raise ValueError(f"split must be train, val or test, got {split!r}")
        row["split"] = SPLITS[split]
    if record.get("id") not in (None, ""):
        row["id"] = str(record["id"])
    return row


def parse_rows(text, filename, questions):
    rows, errors = [], _Errors(keep=None)
    rollback, fatal = _read_rows(
        io.StringIO(text, newline=""), filename, questions, rows.append, errors
    )
    if fatal is not None:
        if rollback:
            rows, errors = [], _Errors(keep=None)
        errors.add(filename, 0, fatal)
    return rows, errors.first


# ----------------------------------------------------------------------------- the split


def assign_splits(rows, questions, seed, has_test_file, val_frac=0.1, test_frac=0.1):
    """Stratified, deterministic split for rows without an explicit split field."""
    free = [r for r in rows if "split" not in r]
    has_test = has_test_file or any(r.get("split") == "test" for r in rows)
    first = next(iter(questions))
    rng = random.Random(seed)
    rng.shuffle(free)
    free.sort(key=lambda r: str(argmax(r["targets"][first])) if first in r["targets"] else "~")
    golden = (math.sqrt(5) - 1) / 2
    for j, row in enumerate(free):
        u = (j * golden) % 1.0
        if not has_test and u < test_frac:
            row["split"] = "test"
        elif u < (0 if has_test else test_frac) + val_frac:
            row["split"] = "val"
        else:
            row["split"] = "train"
    for needed in ("val", "test"):
        if not any(r["split"] == needed for r in rows):
            train = [r for r in rows if r["split"] == "train"]
            if len(train) < 3:
                raise ValueError("Not enough rows to create train, validation and test splits")
            train[-1]["split"] = needed


FREE, TRAIN, VAL, TEST = 0, 1, 2, 3
SPLIT_CODE = {"train": TRAIN, "val": VAL, "test": TEST}
SPLIT_NAME = {TRAIN: "train", VAL: "val", TEST: "test"}


def plan_splits(codes, keys, seed, has_test_file, val_frac=0.1, test_frac=0.1):
    """assign_splits on a compact description of the rows, in place: codes holds each row's
    split (FREE without one), keys the first question's label index (-1 without one).

    The same split, row for row: the free rows' positions are shuffled by the same generator
    (a shuffle depends only on the length), then stably ordered by the same keys (a bucket per
    key, in the keys' text order) and placed by the same golden-ratio sequence. About 9 bytes
    per row, where assign_splits held every row."""
    typecode = "I" if len(codes) < 2**32 else "Q"
    free = array(typecode, (i for i in range(len(codes)) if codes[i] == FREE))
    has_test = has_test_file or TEST in codes
    random.Random(seed).shuffle(free)
    buckets = {}
    for i in free:
        bucket = buckets.get(keys[i])
        if bucket is None:
            bucket = buckets[keys[i]] = array(typecode)
        bucket.append(i)
    del free
    golden = (math.sqrt(5) - 1) / 2
    j = 0
    for key in sorted(buckets, key=lambda k: "~" if k < 0 else str(k)):
        for i in buckets.pop(key):
            u = (j * golden) % 1.0
            if not has_test and u < test_frac:
                codes[i] = TEST
            elif u < (0 if has_test else test_frac) + val_frac:
                codes[i] = VAL
            else:
                codes[i] = TRAIN
            j += 1
    for needed in (VAL, TEST):
        if needed not in codes:
            if codes.count(TRAIN) < 3:
                raise ValueError("Not enough rows to create train, validation and test splits")
            codes[codes.rindex(TRAIN)] = needed


def split_counts(rows):
    return {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}


def label_counts(rows, questions):
    counts = {}
    for qid, qdef in questions.items():
        labels = option_labels(qdef)
        per = {s: {label: 0 for label in labels} for s in ("train", "val", "test")}
        for row in rows:
            if qid in row["targets"]:
                per[row["split"]][labels[argmax(row["targets"][qid])]] += 1
        counts[qid] = per
    return counts


def decisions_from_labels(labels, questions, kind=None):
    """decisions() from a report's label counts: every labeled decision is counted there once."""
    skip = left_out(questions)[kind] if kind else {}
    counts = {"train": 0, "val": 0, "test": 0}
    for qid, per in labels.items():
        if qid not in skip:
            for split in counts:
                counts[split] += sum(per[split].values())
    return counts


def digest(questions, rows):
    """The dataset's identity: its questions and its split rows, as canonical JSON."""
    return hashlib.sha256(
        json.dumps([questions, rows], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class _Digest:
    """digest() of rows that arrive one at a time: the same bytes, hashed as they come."""

    def __init__(self, questions):
        self.hash = hashlib.sha256()
        self.hash.update(
            ("[" + json.dumps(questions, sort_keys=True, ensure_ascii=False) + ", [").encode()
        )
        self.rows = 0

    def add(self, row):
        text = json.dumps(row, sort_keys=True, ensure_ascii=False)
        self.hash.update(((", " if self.rows else "") + text).encode())
        self.rows += 1

    def hexdigest(self):
        self.hash.update(b"]]")
        return self.hash.hexdigest()


# ----------------------------------------------------------------------------- the check


class _Errors:
    """The rows that could not be read: the first `keep` of them, and how many."""

    def __init__(self, keep=100):
        self.keep, self.first, self.count = keep, [], 0

    def add(self, filename, line, error):
        self.count += 1
        if self.keep is None or len(self.first) < self.keep:
            self.first.append({"file": filename, "line": line, "error": error})

    def mark(self):
        return len(self.first), self.count

    def rollback(self, mark):
        del self.first[mark[0] :]
        self.count = mark[1]


class ListSpool:
    """Rows between the two passes, in memory (validate: what it returns is a list anyway)."""

    def __init__(self):
        self.rows = []

    def append(self, row):
        self.rows.append(row)

    def mark(self):
        return len(self.rows)

    def rollback(self, mark):
        del self.rows[mark:]

    def __iter__(self):
        return iter(self.rows)


class FileSpool:
    """Rows between the two passes, on disk: one JSON line each, read back in order."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "w+b")
        self.count = 0

    def append(self, row):
        self.file.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        self.count += 1

    def mark(self):
        return self.file.tell(), self.count

    def rollback(self, mark):
        self.file.seek(mark[0])
        self.file.truncate()
        self.count = mark[1]

    def __iter__(self):
        self.file.flush()
        with open(self.path, "rb") as f:
            for line in f:
                yield json.loads(line.decode("utf-8"))

    def close(self):
        self.file.close()


def _read_rows(stream, filename, questions, emit, errors):
    """Read one file: emit(row) each valid row, errors.add() each one that is not. A file
    that cannot be read is one error at line 0; for JSON, read whole before it was streamed,
    that also takes back its rows (the caller's rollback) - returns whether to."""
    kind = None
    try:
        kind = file_format(stream, filename)
        for line, record in records(stream, filename):
            try:
                row = normalize_record(record, questions)
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                errors.add(filename, line, str(error))
                continue
            emit(row)
    except (ValueError, csv.Error, json.JSONDecodeError) as error:
        return kind == "json", str(error)
    return False, None


def check(
    questions,
    train,
    train_name,
    test=None,
    test_name=None,
    seed=13,
    max_bytes=None,
    max_rows=None,
    size=0,
    spool=None,
    sink=None,
    progress=None,
):
    """validate() on streams, holding no more than a few bytes per row: (questions, report).

    train and test are seekable text streams (open_text, or io.StringIO(text, newline="")),
    test None when there is no test file; size is their size in bytes, for max_bytes. Pass 1
    reads, checks and normalizes the rows into the spool (ListSpool, or FileSpool on disk) and
    notes each row's split and first label; the split is planned (plan_splits); pass 2 reads
    the spool back, gives each row its split and id, hashes it and counts it, and hands it to
    sink(row) in order. progress(rows, errors), when given, is called every 10,000 rows."""
    questions = validate_questions(questions)
    if max_bytes is not None and size > max_bytes:
        raise ValueError(
            f"The dataset is {size / 2**20:.1f} MB; the limit is {max_bytes / 2**20:g} MB"
        )
    spool = ListSpool() if spool is None else spool
    first = next(iter(questions))
    codes, keys, errors = bytearray(), array("i"), _Errors()
    state = {"rows": 0}

    def emit(row):
        state["rows"] += 1
        if max_rows is not None and state["rows"] + errors.count > max_rows:
            return  # counted for the message, not kept
        spool.append(row)
        codes.append(SPLIT_CODE[row["split"]] if "split" in row else FREE)
        keys.append(argmax(row["targets"][first]) if first in row["targets"] else -1)
        if progress and state["rows"] % 10000 == 0:
            progress(state["rows"], errors.count)

    for stream, name, is_test in ((train, train_name, False), (test, test_name, True)):
        if stream is None:
            continue
        mark = (spool.mark(), len(codes), errors.mark(), state["rows"])

        def add(row, _is_test=is_test):
            if _is_test:
                row["split"] = "test"
            emit(row)

        rollback, fatal = _read_rows(stream, name, questions, add, errors)
        if fatal is not None:
            if rollback:
                spool.rollback(mark[0])
                del codes[mark[1] :]
                del keys[mark[1] :]
                errors.rollback(mark[2])
                state["rows"] = mark[3]
            errors.add(name, 0, fatal)
    total = state["rows"]
    if max_rows is not None and total + errors.count > max_rows:
        raise ValueError(
            f"The dataset has {total + errors.count:,} rows; the limit is {max_rows:,}"
        )
    if total < MIN_ROWS:
        detail = ""
        if errors.first:
            detail = f" First error: line {errors.first[0]['line']}: {errors.first[0]['error']}"
        raise ValueError(f"Need at least {MIN_ROWS} valid labeled rows, found {total}.{detail}")
    plan_splits(codes, keys, seed, test is not None)
    keys = None  # pass 2 needs only the splits

    splits = ("train", "val", "test")
    counts = dict.fromkeys(splits, 0)
    per_split = dict.fromkeys(splits, 0)
    labels = {qid: option_labels(qdef) for qid, qdef in questions.items()}
    label_count = {
        qid: {s: {label: 0 for label in names} for s in splits} for qid, names in labels.items()
    }
    hashed = _Digest(questions)
    for i, row in enumerate(spool):
        split = SPLIT_NAME[codes[i]]
        row["split"] = split
        row.setdefault("id", str(i))
        hashed.add(row)
        counts[split] += 1
        per_split[split] += len(row["targets"])
        for qid, target in row["targets"].items():
            label_count[qid][split][labels[qid][argmax(target)]] += 1
        if sink is not None:
            sink(row)
    if hashed.rows != total:
        raise RuntimeError(f"Read back {hashed.rows} of the {total} rows checked")
    problems = fits(questions)
    report = {
        "seed": seed,
        "sha256": hashed.hexdigest(),
        "size_bytes": size,
        "rows": counts,
        "decisions": per_split,
        "labels": label_count,
        "questions": {
            qid: {"type": qdef["type"], "options": len(option_labels(qdef))}
            for qid, qdef in questions.items()
        },
        "max_options": max(len(option_labels(qdef)) for qdef in questions.values()),
        "fits": problems,
        "kinds": [kind for kind, reasons in problems.items() if not reasons],
        "errors": errors.first,
        "error_count": errors.count,
    }
    return questions, report


def validate(
    questions,
    train_text,
    train_name,
    test_text=None,
    test_name=None,
    seed=13,
    max_bytes=None,
    max_rows=None,
):
    """Read, check and split a dataset without writing anything. (questions, rows, report)

    Raises ValueError for what cannot train: bad questions, a file over max_bytes, more than
    max_rows rows, or fewer than MIN_ROWS valid labeled rows. Rows that cannot be read are
    reported (the first 100, and how many) and left out, as the studio has always done.
    check() on the texts: a dataset saved from files (engine.create_dataset_from_files) is
    the same dataset, row for row, with the same digest."""
    questions = validate_questions(questions)
    size = sum(len(text.encode()) for text in (train_text, test_text) if text)
    rows = []
    questions, report = check(
        questions,
        io.StringIO(train_text or "", newline=""),
        train_name,
        io.StringIO(test_text, newline="") if test_text else None,
        test_name,
        seed,
        max_bytes,
        max_rows,
        size=size,
        sink=rows.append,
    )
    return questions, rows, report
