"""A submission can reuse validation only for the same archive and protocol."""
import os
import zipfile
from unittest.mock import patch

import pytest
from tools import codabench_submit as client


def test_validate_then_submit_and_invalidate(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = tmp_path / "result.zip"
    sequences = tmp_path / "sequences.txt"
    sequences.write_text("match\n")
    info = tmp_path / "match" / "seqinfo.ini"
    info.parent.mkdir()
    info.write_text("[Sequence]\nseqLength=2\n")
    options = ["--zip", str(path), "--dataset", "sportsmot", "--sequences-file",
               str(sequences), "--seqinfo-root", str(tmp_path)]
    row = "2,1,0,0,1,1,1,1,1,1\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("match.txt", row)
    with patch.object(client, "_validate_rows", wraps=client._validate_rows) as scan:
        client.main(["validate", *options])
        client.main(["submit", *options, "--competition", "1", "--phase", "1",
                     "--task", "1", "--name", "local", "--dry-run"])
        assert scan.call_count == 1
        receipt, = (tmp_path / "cache").rglob("*.json")
        receipt.write_text("broken")
        client.main(["validate", *options])
        assert scan.call_count == 2
        info.write_text("[Sequence]\nseqLength=1\n")
        with pytest.raises(SystemExit, match="seqLength"):
            client.main(["validate", *options])
        sequences.write_text("another\n")
        with pytest.raises(SystemExit, match="missing"):
            client.main(["validate", *options])
        sequences.write_text("match\n")
        info.write_text("[Sequence]\nseqLength=2\n")
        old = path.stat()
        replacement = tmp_path / "replacement.zip"
        with zipfile.ZipFile(replacement, "w") as archive:
            archive.writestr("match.txt", row.replace(",", ";", 1))
        assert replacement.stat().st_size == old.st_size
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(path)
        with pytest.raises(SystemExit, match="columns"):
            client.main(["validate", *options])
        assert scan.call_count == 5


def test_validation_works_without_writable_cache(tmp_path, monkeypatch):
    archive_path = tmp_path / "mot20.zip"
    monkeypatch.setenv("XDG_CACHE_HOME", str(archive_path))
    with zipfile.ZipFile(archive_path, "w") as archive:
        for sequence in client.MOT20_SEQUENCES:
            archive.writestr(sequence + ".txt", "1,1,0,0,1,1,1,1,1,1\n")
    client.main(["validate", "--dataset", "mot20", "--zip", str(archive_path)])
