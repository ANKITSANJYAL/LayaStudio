"""Streaming ingestion (datasets.check, engine.create_dataset_from_files) and the saved rows'
index (rowstore): the same dataset as the whole-text reader made, without holding it.

The reference below is the reader the studio had before files were streamed, kept verbatim:
every file here must give the same rows, split, digest, report and errors through both.
Nothing here needs a model or an ML library.
"""

import csv
import hashlib
import io
import json
import random
import threading
import tracemalloc

import pytest
from common import QUESTIONS, make_rows

from systemone_studio import datasets, engine, rowstore

# ----------------------------------------------------------------------------- the reference


def reference_records(text, filename):
    name = (filename or "").lower()
    stripped = text.lstrip("﻿").strip()
    if name.endswith((".csv", ".tsv")):
        delimiter = "\t" if name.endswith(".tsv") else ","
        reader = csv.DictReader(io.StringIO(stripped), delimiter=delimiter)
        for i, record in enumerate(reader, start=2):
            yield i, {k.strip(): v for k, v in record.items() if k is not None}
        return
    if stripped.startswith("[") or (stripped.startswith("{") and name.endswith(".json")):
        data = json.loads(stripped)
        rows = data.get("rows") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError('JSON files must contain a list of rows or {"rows": [...]}')
        yield from enumerate(rows, start=1)
        return
    for i, line in enumerate(stripped.splitlines(), start=1):
        if line.strip():
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError as error:
                yield i, ValueError(f"invalid JSON: {error.msg}")


def reference_parse(text, filename, questions):
    rows, errors = [], []
    try:
        for line, record in reference_records(text, filename):
            try:
                rows.append(datasets.normalize_record(record, questions))
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                errors.append({"file": filename, "line": line, "error": str(error)})
    except (ValueError, csv.Error, json.JSONDecodeError) as error:
        errors.append({"file": filename, "line": 0, "error": str(error)})
    return rows, errors


def reference_validate(questions, train_text, train_name, test_text=None, test_name=None, seed=13):
    questions = datasets.validate_questions(questions)
    size = sum(len(text.encode()) for text in (train_text, test_text) if text)
    rows, errors = reference_parse(train_text, train_name, questions)
    if test_text:
        test_rows, test_errors = reference_parse(test_text, test_name, questions)
        for row in test_rows:
            row["split"] = "test"
        rows += test_rows
        errors += test_errors
    if len(rows) < datasets.MIN_ROWS:
        detail = f" First error: line {errors[0]['line']}: {errors[0]['error']}" if errors else ""
        raise ValueError(
            f"Need at least {datasets.MIN_ROWS} valid labeled rows, found {len(rows)}.{detail}"
        )
    datasets.assign_splits(rows, questions, seed, bool(test_text))
    for i, row in enumerate(rows):
        row.setdefault("id", str(i))
    problems = datasets.fits(questions)
    report = {
        "seed": seed,
        "sha256": datasets.digest(questions, rows),
        "size_bytes": size,
        "rows": datasets.split_counts(rows),
        "decisions": datasets.decisions(rows, questions),
        "labels": datasets.label_counts(rows, questions),
        "questions": {
            qid: {"type": qdef["type"], "options": len(datasets.option_labels(qdef))}
            for qid, qdef in questions.items()
        },
        "max_options": max(len(datasets.option_labels(qdef)) for qdef in questions.values()),
        "fits": problems,
        "kinds": [kind for kind, reasons in problems.items() if not reasons],
        "errors": errors[:100],
        "error_count": len(errors),
    }
    return questions, rows, report


# ----------------------------------------------------------------------------- generated files

PIECES = ["alpha", "beta", "red", "x,y", 'q"u', "line\nbreak", "tab\tt", "é", " ", "  ", '{"a":1}']


def random_row(r, i):
    row = {"state": " ".join(r.choice(PIECES) for _ in range(r.randint(1, 4)))}
    if r.random() < 0.9:
        row["topic"] = r.choice(["alpha", "beta", "gamma", "Alpha", "delta"])
    if r.random() < 0.5:
        row["level"] = r.choice([0, 1, 2, "high", 5])
    if r.random() < 0.5:
        row["flag"] = r.choice(["yes", "no", 0.3, True])
    if r.random() < 0.15:
        row["split"] = r.choice(["train", "val", "test", "valid", "nope"])
    if r.random() < 0.1:
        row["id"] = f"r{i}"
    return row


def random_file(r):
    rows = [random_row(r, i) for i in range(r.randint(0, 60))]
    kind = r.choice(["jsonl", "json", "object", "csv", "tsv", "jsonl_bad", "json_bad"])
    newline = r.choice(["\n", "\r\n"])
    if kind.startswith("jsonl"):
        lines = [json.dumps(x, ensure_ascii=r.random() < 0.5) for x in rows]
        if kind == "jsonl_bad":
            lines.insert(r.randint(0, len(lines)), "not json")
        if r.random() < 0.3:
            lines.insert(r.randint(0, len(lines)), "")
        text, name = newline.join(lines), r.choice(["t.jsonl", "t.txt", "t.json"])
    elif kind in ("json", "object", "json_bad"):
        body = {"meta": {"x": [1, 2]}, "rows": rows, "z": 1} if kind == "object" else rows
        text = json.dumps(body, indent=r.choice([None, 2]))
        if kind == "json_bad":
            text = text[: max(1, len(text) - r.randint(1, 30))]
        name = "t.json"
    else:
        out = io.StringIO()
        writer = csv.writer(out, delimiter="," if kind == "csv" else "\t", lineterminator=newline)
        writer.writerow(["text", "topic", "level", "split"])
        for x in rows:
            writer.writerow(
                [x["state"], x.get("topic", ""), x.get("level", ""), x.get("split", "")]
            )
        text, name = out.getvalue(), "t." + kind
    if r.random() < 0.3:
        text = "﻿" + text
    if r.random() < 0.3:
        text = r.choice(["\n\n", "  ", "\r\n "]) + text
    if r.random() < 0.3:
        text += r.choice(["\n\n", "   ", "\n \n"])
    return text, name


def outcome(function, *args):
    try:
        return "ok", function(*args)
    except ValueError as error:
        return "error", str(error)


@pytest.mark.parametrize("window", [datasets.READ_CHARS, 64, 5])
def test_streaming_reads_what_the_whole_text_reader_read(window, monkeypatch):
    """Rows, split, digest, report and errors: equal for every file, whatever the read size
    (a small one puts every value across reads)."""
    monkeypatch.setattr(datasets, "READ_CHARS", window)
    for seed in range(400):
        r = random.Random(seed)
        train = random_file(r)
        test = random_file(r) if r.random() < 0.25 else (None, None)
        args = (QUESTIONS, *train, *test, r.randint(0, 50))
        assert outcome(datasets.validate, *args) == outcome(reference_validate, *args), seed


def jsonl(rows):
    return "\n".join(json.dumps(r) for r in rows)


def save(tmp_path, name, text):
    path = tmp_path / name
    path.write_bytes(text.encode())
    return path


def without_times(meta):
    return {k: v for k, v in meta.items() if k not in ("created", "ingest")}


@pytest.mark.parametrize("fmt", ["jsonl", "csv", "json"])
def test_a_file_saves_the_dataset_its_text_did(tmp_path, fmt):
    rows = make_rows(90)
    if fmt == "jsonl":
        text = jsonl(rows)
    elif fmt == "json":
        text = json.dumps({"rows": rows}, indent=2)
    else:
        text = "text,topic,flag\r\n" + "".join(
            f'"{r["state"]},\r\nmore",{r["answers"]["topic"]},{r["answers"]["flag"]}\r\n'
            for r in rows
        )
    by_text = engine.create_dataset("a", QUESTIONS, text, f"t.{fmt}", workspace=tmp_path / "x")
    path = save(tmp_path, f"t.{fmt}", text)
    by_file = engine.create_dataset_from_files(
        "a", QUESTIONS, path, f"t.{fmt}", workspace=tmp_path / "y"
    )
    assert without_times(by_file) == without_times(by_text)
    folder = f"datasets/{by_file['id']}/rows.jsonl"
    assert (tmp_path / "y" / folder).read_bytes() == (tmp_path / "x" / folder).read_bytes()
    _, rows_back, _ = engine.load_dataset(by_file["id"], tmp_path / "y")
    assert rows_back == datasets.validate(QUESTIONS, text, f"t.{fmt}")[1]
    assert by_file["ingest"]["rows_kept"] == 90 and by_file["ingest"]["stored_bytes"] > 0


def test_a_bom_and_bytes_that_are_not_utf8_read_as_a_browser_reads_them(tmp_path):
    rows = make_rows(30)
    data = (
        b"\xef\xbb\xbf" + jsonl(rows).encode() + b'\n{"state": "bad \xff byte", "topic": "alpha"}'
    )
    path = tmp_path / "t.jsonl"
    path.write_bytes(data)
    meta = engine.create_dataset_from_files("u", QUESTIONS, path, "t.jsonl", workspace=tmp_path)
    expected = datasets.validate(QUESTIONS, data.decode("utf-8", "replace")[1:], "t.jsonl")[2]
    assert meta["sha256"] == expected["sha256"] and meta["size_bytes"] == len(data) - 3
    # Refusing such bytes instead (the platform's check): the file cannot be read at all.
    with pytest.raises(ValueError, match="can't decode byte 0xff"):
        engine.create_dataset_from_files(
            "s", QUESTIONS, path, "t.jsonl", workspace=tmp_path / "s", errors="strict"
        )


def test_an_empty_file_and_a_file_of_bad_rows_are_refused_and_leave_nothing(tmp_path):
    for text in ("", "\n \n", "not json\n" * 50):
        path = save(tmp_path, "t.jsonl", text)
        with pytest.raises(ValueError, match="Need at least 10 valid labeled rows, found 0"):
            engine.create_dataset_from_files("e", QUESTIONS, path, "t.jsonl", workspace=tmp_path)
    assert not list((tmp_path / "datasets").glob("*"))
    assert not list((tmp_path / "tmp").glob("*"))


def test_a_line_too_long_to_hold_is_one_bad_row(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "MAX_RECORD_CHARS", 200)
    rows = make_rows(20)
    huge = json.dumps({"state": "x" * 5000, "answers": {"topic": "alpha"}})
    text = jsonl(rows[:10]) + "\n" + huge + "\n" + jsonl(rows[10:])
    _, kept, report = datasets.validate(QUESTIONS, text, "t.jsonl")
    assert len(kept) == 20 and report["error_count"] == 1
    assert report["errors"][0]["line"] == 11 and "longer than 200" in report["errors"][0]["error"]
    monkeypatch.setattr(datasets, "READ_CHARS", 16)
    with pytest.raises(ValueError, match="longer than 200"):
        list(datasets.records(io.StringIO(json.dumps([json.loads(huge)]), newline=""), "t.json"))


def test_broken_json_takes_back_the_whole_file_as_before(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "READ_CHARS", 32)  # rows are read before the break is seen
    text = json.dumps(make_rows(40))[:-40]
    reference = reference_parse(text, "t.json", QUESTIONS)
    assert datasets.parse_rows(text, "t.json", QUESTIONS) == reference
    assert reference[0] == [] and reference[1][0]["line"] == 0


class FailingStream(io.StringIO):
    """A file whose disk goes away after some lines have been read."""

    def __init__(self, text, after):
        super().__init__(text, newline="")
        self.after = after

    def readline(self, *args):
        self.after -= 1
        if self.after < 0:
            raise OSError("the disk went away")
        return super().readline(*args)


def test_a_failure_halfway_leaves_no_dataset_and_no_temporary_files(tmp_path):
    text = jsonl(make_rows(500))
    stream = FailingStream(text, after=300)
    with pytest.raises(OSError, match="went away"):
        engine.ingest("f", QUESTIONS, (stream, "t.jsonl"), None, 13, {}, len(text), tmp_path)
    assert not list((tmp_path / "datasets").glob("*"))
    assert not list((tmp_path / "tmp").glob("*"))


def test_too_little_disk_is_refused_before_reading(tmp_path, monkeypatch):
    path = save(tmp_path, "t.jsonl", jsonl(make_rows(30)))

    class Usage:
        free = 1024

    monkeypatch.setattr(engine.shutil, "disk_usage", lambda _: Usage)
    with pytest.raises(ValueError, match="Not enough free disk space"):
        engine.create_dataset_from_files("d", QUESTIONS, path, "t.jsonl", workspace=tmp_path)


def test_the_same_dataset_saved_at_once_twice_is_one_dataset(tmp_path):
    path = save(tmp_path, "t.jsonl", jsonl(make_rows(400)))
    results = []

    def make():
        try:
            meta = engine.create_dataset_from_files(
                "same", QUESTIONS, path, "t.jsonl", workspace=tmp_path / "ws"
            )
            results.append(("made", meta["id"]))
        except ValueError as error:
            results.append(("exists", str(error)))

    threads = [threading.Thread(target=make) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(kind for kind, _ in results) == ["exists"] * 3 + ["made"]
    (folder,) = (tmp_path / "ws" / "datasets").iterdir()
    with rowstore.RowStore(folder) as store:
        assert len(store) == 400
    assert not list((tmp_path / "ws" / "tmp").glob("ingest-*"))


# ----------------------------------------------------------------------------- the index


def made(tmp_path, n=120):
    meta = engine.create_dataset(
        "idx", QUESTIONS, jsonl(make_rows(n)), "t.jsonl", workspace=tmp_path
    )
    return meta, tmp_path / "datasets" / meta["id"]


def test_rows_read_by_position_and_split_are_the_saved_rows(tmp_path):
    meta, folder = made(tmp_path)
    _, rows, _ = engine.load_dataset(meta["id"], tmp_path)
    with rowstore.RowStore(folder) as store:
        assert len(store) == len(rows) and store[5] == rows[5] and store[-1] == rows[-1]
        assert store[3:9] == rows[3:9]
        for split in ("train", "val", "test"):
            view = store.split(split)
            assert list(view) == [r for r in rows if r["split"] == split]
            assert view[0] == next(r for r in rows if r["split"] == split)
            assert len(view) == meta["rows"][split]
        assert store.split_counts() == meta["rows"]


def test_a_dataset_saved_before_the_index_gets_one(tmp_path):
    meta, folder = made(tmp_path)
    _, rows, _ = engine.load_dataset(meta["id"], tmp_path)
    (folder / rowstore.INDEX).unlink()
    # As the studio wrote it before: no index, and blank lines a hand edit might leave.
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    (folder / rowstore.ROWS).write_bytes(("\n" + text.replace("\n", "\n\n", 3) + "\n\n").encode())
    assert engine.load_dataset(meta["id"], tmp_path)[1] == rows
    assert (folder / rowstore.INDEX).is_file()
    with rowstore.RowStore(folder) as store:
        assert list(store.split("val")) == [r for r in rows if r["split"] == "val"]


@pytest.mark.parametrize("damage", ["truncate", "garbage", "rows_changed"])
def test_an_index_that_does_not_match_its_rows_is_rebuilt(tmp_path, damage):
    meta, folder = made(tmp_path)
    _, rows, _ = engine.load_dataset(meta["id"], tmp_path)
    index = folder / rowstore.INDEX
    if damage == "truncate":
        index.write_bytes(index.read_bytes()[:-7])
    elif damage == "garbage":
        index.write_bytes(b"\0" * 100)
    else:
        rows = rows[:-1]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (folder / rowstore.ROWS).write_bytes(text.encode())
    with rowstore.RowStore(folder) as store:
        assert list(store) == rows and store[len(rows) - 1] == rows[-1]


def test_a_saved_dataset_is_whole_or_absent(tmp_path):
    meta, folder = made(tmp_path)
    assert sorted(p.name for p in folder.iterdir()) == [
        "meta.json",
        "questions.json",
        "rows.index",
        "rows.jsonl",
    ]
    with pytest.raises(ValueError, match="already exists"):
        made(tmp_path)
    assert not list((tmp_path / "tmp").iterdir())


# ----------------------------------------------------------------------------- memory


def write_big(path, n):
    """n rows of about 300 bytes, written a row at a time."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        for i in range(n):
            text = " ".join(random.Random(i).choice(PIECES[:3]) for _ in range(40))
            f.write(json.dumps({"state": f"{i} {text}", "topic": ["alpha", "beta"][i % 2]}) + "\n")
    return path.stat().st_size


def peak_traced(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_ingestion_memory_does_not_grow_with_the_file(tmp_path):
    """Python memory at its peak while a file becomes a dataset: a few bytes a row for the
    split, not the file. Four times the rows may not need even twice the memory, and the
    larger file's peak is a small part of its size. (The reader it replaced held the text,
    every row and every row's JSON at once: several times the file.)"""
    peaks, sizes = [], []
    for n in (5_000, 20_000):
        path = tmp_path / f"{n}.jsonl"
        sizes.append(write_big(path, n))
        workspace = tmp_path / f"ws{n}"
        peaks.append(
            peak_traced(
                lambda: engine.create_dataset_from_files(
                    "m", QUESTIONS, path, f"{n}.jsonl", workspace=workspace
                )
            )
        )
    # A constant (the 1 MiB read buffers) and a few bytes a row: the file's growth is not
    # the memory's.
    assert peaks[1] < 2 * peaks[0]
    assert peaks[1] - peaks[0] < (sizes[1] - sizes[0]) / 20
    text = (tmp_path / "20000.jsonl").read_text(encoding="utf-8")
    old = peak_traced(lambda: reference_validate(QUESTIONS, text, "t.jsonl"))
    assert old > 5 * peaks[1]


def test_reading_a_split_holds_one_row_at_a_time(tmp_path):
    path = tmp_path / "big.jsonl"
    write_big(path, 20_000)
    meta = engine.create_dataset_from_files("r", QUESTIONS, path, "big.jsonl", workspace=tmp_path)
    folder = tmp_path / "datasets" / meta["id"]
    digest = hashlib.sha256()

    def scan():
        with rowstore.RowStore(folder) as store:
            for row in store.split("train"):
                digest.update(row["state"].encode())

    assert peak_traced(scan) < path.stat().st_size / 10
