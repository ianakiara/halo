"""CPU unit tests for scripts/fall_stream_v2 UP-Fall builder & sparse pose collector."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest

from scripts.fall_stream_v2 import build_upfall_dataset as bud
from scripts.fall_stream_v2 import eval_v2, pose_sparse

SAMPLE_CSV = """\
path,label,start,end,subject,cam,dataset
Subject1/Activity1/Trial1/Subject1Activity1Trial1Camera1,8,0.0,2.8,1,1,up_fall
Subject1/Activity1/Trial1/Subject1Activity1Trial1Camera1,1,2.8,5.0,1,1,up_fall
Subject1/Activity1/Trial1/Subject1Activity1Trial1Camera1,2,5.0,9.8,1,1,up_fall
Subject1/Activity11/Trial1/Subject1Activity11Trial1Camera1,6,0.0,59.9,1,1,up_fall
Subject11/Activity1/Trial1/Subject11Activity1Trial1Camera1,8,0.0,2.5,11,1,up_fall
Subject11/Activity1/Trial1/Subject11Activity1Trial1Camera1,1,2.5,4.8,11,1,up_fall
Subject11/Activity11/Trial1/Subject11Activity11Trial1Camera1,6,0.0,59.9,11,1,up_fall
Subject2/Activity1/Trial1/Subject2Activity1Trial1Camera1,8,0.0,2.4,2,1,up_fall
Subject2/Activity1/Trial1/Subject2Activity1Trial1Camera1,1,2.4,4.6,2,1,up_fall
Subject2/Activity11/Trial1/Subject2Activity11Trial1Camera1,6,0.0,59.9,2,1,up_fall
"""

DIR_COUNTS = {
    "Subject1/Activity1/Trial1/Camera1": 195,
    "Subject1/Activity11/Trial1/Camera1": 1000,
    "Subject11/Activity1/Trial1/Camera1": 96,
    "Subject11/Activity11/Trial1/Camera1": 1000,
    "Subject2/Activity1/Trial1/Camera1": 92,
    "Subject2/Activity11/Trial1/Camera1": 1000,
}


def test_parse_and_zero_leakage() -> None:
    clips = bud.parse_up_fall_csv(SAMPLE_CSV, DIR_COUNTS, max_adl_duration=12.0)
    assert len(clips) == 6
    by_id = {c.clip_id: c for c in clips}
    assert by_id["upfall__s01_a01_t01_c1"].split == "train"
    assert by_id["upfall__s01_a01_t01_c1"].fall_spans == ((2.8, 5.0),)
    assert by_id["upfall__s01_a11_t01_c1"].duration == 12.0
    assert by_id["upfall__s11_a01_t01_c1"].split == "dev"
    assert by_id["upfall__s02_a01_t01_c1"].split == "sealed"

    train_rows = bud.sample_train_windows(clips, seed=42)
    dev_rows = [r for c in clips if c.split == "dev" for r in bud.dense_looks(c)]
    sealed_rows = [r for c in clips if c.split == "sealed" for r in bud.dense_looks(c)]

    assert len(train_rows) >= 4
    assert any(r["label"] == "fall" for r in train_rows)
    assert any(r["label"] == "not_fall" for r in train_rows)
    assert all(len(r["frames"]) == 4 for r in train_rows + dev_rows + sealed_rows)

    leak = bud.verify_zero_leakage(clips, train_rows, dev_rows, sealed_rows)
    assert leak["passed"] is True
    assert leak["subject_overlap"] == 0
    assert leak["clip_overlap"] == 0
    assert leak["frame_overlap"] == 0


def test_sparse_pose_collects_exact_referenced_frames(tmp_path: Path) -> None:
    wf = tmp_path / "w.jsonl"
    rows = [
        {"id": "1", "split": "dev", "clip_id": "c1", "frame_idx": [2, 6, 10, 14]},
        {"id": "2", "split": "dev", "clip_id": "c1", "frame_idx": [4, 8, 12, 16]},
        {"id": "3", "split": "sealed", "clip_id": "c2", "frame_idx": [2, 6, 10, 14]},
    ]
    wf.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    needed = pose_sparse.collect_needed_indices([wf], {"dev"})
    assert needed == {"c1": [2, 4, 6, 8, 10, 12, 14, 16]}


def test_eval_v2_guards_and_activity_breakdown(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        eval_v2.main(["--data", str(tmp_path), "--split", "sealed", "--out", str(tmp_path / "o"), "--tune"])
    with pytest.raises(SystemExit):
        eval_v2.main(["--data", str(tmp_path), "--split", "sealed", "--out", str(tmp_path / "o")])

    clips = [
        {"clip_id": "c1", "activity": 1},
        {"clip_id": "c2", "activity": 9},
    ]
    per_clip = {
        "c1": {"is_fall": True, "caught": 1.0, "fa_clip": 0.0},
        "c2": {"is_fall": False, "caught": 0.0, "fa_clip": 0.5},
    }
    bd = eval_v2.activity_breakdown(per_clip, clips)
    assert bd["activity_01"]["recall"] == 1.0
    assert bd["activity_09"]["fa_rate"] == 0.5


def test_frame_replay_checks_exact_source_indices_and_jpeg_digests(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "data"
    staged = tmp_path / "staged"
    raw_dir = tmp_path / "source_jpegs"
    raw_dir.mkdir()
    csv_text = (
        "path,label,start,end,subject,cam,dataset\n"
        "Subject2/Activity5/Trial1/Subject2Activity5Trial1Camera1,1,0,2.0073,2,1,up_fall\n"
    )
    camera = "Subject2/Activity5/Trial1/Camera1"
    monkeypatch.setattr(bud, "_load_omnifall_csv", lambda: csv_text)
    monkeypatch.setattr(bud, "_load_upfall_tree_counts", lambda *_: {camera: 110})
    manifest = bud.build_upfall_dataset(source_dir, metadata_only=True)
    clip_id = "upfall__s02_a05_t01_c1"
    index_path = source_dir / bud.SOURCE_INDICES_NAME
    source_indices = json.loads(index_path.read_bytes())[clip_id]
    assert source_indices[10] == 68
    assert manifest["sha256"][index_path.name] == hashlib.sha256(index_path.read_bytes()).hexdigest()
    clips = json.loads((source_dir / "clips.jsonl").read_text(encoding="utf-8"))
    assert bud.clip_src_indices(110, clips["raw_fps"], clips["duration"])[10] == 69

    # Simulate the recorded release, which has no trusted index sidecar.
    del manifest["sha256"][index_path.name]
    expected_files = {
        f"frames/{clip_id}/{k:06d}.jpg": f"frame_{index:04d}.jpg"
        for k, index in [(2, 15), (6, 42), (10, 69), (14, 97)]
    }
    requested = []

    def download(*, repo_id, repo_type, revision, filename, token):
        assert (repo_id, repo_type, revision, token) == (bud.UPFALL_REPO, "dataset", bud.UPFALL_REV, False)
        assert filename.startswith(f"{camera}/")
        requested.append(filename)
        raw_file = raw_dir / Path(filename).name
        raw_file.write_bytes(raw_file.name.encode())
        return str(raw_file)

    class FakeHub:
        hf_hub_download = staticmethod(download)

    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name: FakeHub if name == "huggingface_hub" else real_import(name)
    )
    monkeypatch.setattr(bud, "_resize_and_save_jpg", lambda src, dst: dst.write_bytes(src.read_bytes()))

    sums_path = source_dir / "SHA256SUMS"
    sums_lines = [f"{hashlib.sha256(name.encode()).hexdigest()}  {rel}\n" for rel, name in expected_files.items()]
    sums_path.write_text("".join(sums_lines), encoding="utf-8")
    manifest["sha256"][sums_path.name] = hashlib.sha256(sums_path.read_bytes()).hexdigest()
    metadata = bud.verify_split_metadata(source_dir, "sealed", manifest["sha256"])

    first_jpeg, first_raw_name = next(iter(expected_files.items()))
    present = source_dir / first_jpeg
    present.parent.mkdir(parents=True)
    present.write_bytes(first_raw_name.encode())
    first = bud.ensure_split_frames(source_dir, "sealed", staged, workers=1, metadata_sha256=metadata)
    assert first["sha256_verified"] == len(expected_files)
    assert requested == [f"{camera}/{name}" for name in list(expected_files.values())[1:]]
    assert (staged / f"frames/{clip_id}/000010.jpg").read_bytes() == b"frame_0069.jpg"

    cold_bad = tmp_path / "cold_bad"
    monkeypatch.setattr(bud, "_resize_and_save_jpg", lambda src, dst: dst.write_bytes(b"wrong bytes"))
    with pytest.raises(RuntimeError, match="Frame sha256 mismatch"):
        bud.ensure_split_frames(source_dir, "sealed", cold_bad, workers=1, metadata_sha256=metadata)
    assert not (cold_bad / f"frames/{clip_id}/000010.jpg").exists()

    requested.clear()

    def unexpected_csv():
        pytest.fail("Complete frame replay should only verify local JPEGs")

    monkeypatch.setattr(bud, "_load_omnifall_csv", unexpected_csv)
    warm = bud.ensure_split_frames(
        staged, "sealed", tmp_path / "unused", workers=1, reuse_complete_source=True, metadata_sha256=metadata
    )
    assert warm["out_dir"] == str(staged)
    assert warm["sha256_verified"] == len(expected_files)
    assert requested == []
    (staged / first_jpeg).write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="Frame sha256 mismatch"):
        bud.ensure_split_frames(staged, "sealed", staged, workers=1, metadata_sha256=metadata)

    # A forged checksum manifest must fail the receipt check, and an incomplete one must fail frame verification.
    sums_path.write_text("".join(sums_lines[1:]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Metadata sha256 mismatch.*SHA256SUMS"):
        bud.verify_split_metadata(source_dir, "sealed", manifest["sha256"])
    manifest["sha256"][sums_path.name] = hashlib.sha256(sums_path.read_bytes()).hexdigest()
    incomplete_metadata = bud.verify_split_metadata(source_dir, "sealed", manifest["sha256"])
    with pytest.raises(RuntimeError, match="Missing SHA-256 checksum"):
        bud.ensure_split_frames(
            source_dir, "sealed", tmp_path / "missing_sum", workers=1, metadata_sha256=incomplete_metadata
        )


def test_eval_dataset_revision_is_pinned(tmp_path: Path, monkeypatch) -> None:
    requested = []
    snapshot_path = tmp_path / eval_v2.EVAL_DATASET_REVISION

    def download(**kwargs):
        requested.append(kwargs)
        return str(snapshot_path)

    class FakeHub:
        snapshot_download = staticmethod(download)

    monkeypatch.setattr(importlib, "import_module", lambda name: FakeHub)
    with pytest.raises(ValueError, match="local copy"):
        eval_v2._load_eval_data(eval_v2.EVAL_DATASET, "main", tmp_path)
    assert not requested
    snapshot, revision = eval_v2._load_eval_data(eval_v2.EVAL_DATASET, None, tmp_path)
    assert snapshot.name == revision == eval_v2.EVAL_DATASET_REVISION
    assert requested == [
        {
            "repo_id": eval_v2.EVAL_DATASET,
            "repo_type": "dataset",
            "revision": eval_v2.EVAL_DATASET_REVISION,
            "cache_dir": tmp_path / "hf_eval_data",
            "token": False,
        }
    ]
    snapshot_path = tmp_path / ("0" * 40)
    with pytest.raises(RuntimeError, match="snapshot does not match revision"):
        eval_v2._load_eval_data(eval_v2.EVAL_DATASET, None, tmp_path)


def test_eval_pose_cache_requires_pins_and_file_hashes(tmp_path: Path, monkeypatch) -> None:
    clips = {"clip"}
    cached = tmp_path / "cached"
    cached.mkdir()
    (cached / "clip.json").write_text("{}", encoding="utf-8")
    windows = tmp_path / "windows.jsonl"
    metadata = {windows.name: "window-digest", "SHA256SUMS": "frame-manifest-digest"}
    launched = []

    def run(command, *, env, check):
        assert check
        script = Path(command[3]).name
        launched.append(script)
        if script == "pin.py":
            assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "0"
        else:
            assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
            assert Path(env["HF_HUB_CACHE"]).parent == Path(env["HF_HOME"])
            assert command[command.index("--cand") + 1] == "vitpose-b-rot"
            dest = Path(command[command.index("--pose-dir") + 1])
            (dest / "clip.json").write_text('{"frames": []}', encoding="utf-8")

    monkeypatch.setattr(eval_v2.subprocess, "run", run)
    tail = (tmp_path, tmp_path, windows, clips, "dev", "cpu", metadata)
    fresh, receipt = eval_v2._prepare_pose(cached, *tail)
    assert fresh != cached
    assert launched == ["pin.py", "pose_sparse.py"]
    for repo, (revision, sha256) in eval_v2.pin.PINS.items():
        assert receipt["models"][repo] == {"revision": revision, "weights_sha256": sha256}
    assert eval_v2._prepare_pose(fresh, *tail) == (fresh, receipt)
    assert len(launched) == 2
    (fresh / "clip.json").write_text("tampered", encoding="utf-8")
    rebuilt, _ = eval_v2._prepare_pose(fresh, *tail)
    assert rebuilt != fresh
    assert launched == ["pin.py", "pose_sparse.py"] * 2


@pytest.mark.parametrize(
    ("target", "changes", "error"),
    [
        (None, None, None),
        ("clips.jsonl", {"subject": 2}, "invalid subject/split metadata"),
        ("windows_W2_F4_dense_dev.jsonl", {"subject": 2}, "does not match dev clip/subject metadata"),
        ("windows_W2_F4_dense_dev.jsonl", {"split": "sealed"}, "does not match dev clip/subject metadata"),
        ("windows_W2_F4_dense_dev.jsonl", {"frame_times": [0.0]}, "frame times do not match its frame indices"),
        ("margins.jsonl", None, "missing 1 look IDs"),
        ("margins.jsonl", {"id": "unexpected"}, "unexpected or duplicate margin look ID"),
        ("margins.jsonl", {"id": "fall|0.25", "t1": 2.25}, "unexpected or duplicate margin look ID"),
        ("margins.jsonl", {"clip_id": "no_fall"}, "mismatched clip ID, timestamp or label"),
        ("margins.jsonl", {"t1": 2.25}, "mismatched clip ID, timestamp or label"),
        ("margins.jsonl", {"label": "not_fall"}, "mismatched clip ID, timestamp or label"),
    ],
)
def test_eval_v2_margins_replay_checks_split_and_exact_look_coverage(
    tmp_path: Path, monkeypatch, target: str | None, changes: dict | None, error: str | None
) -> None:
    clips, windows = [], []
    for cid, label in (("fall", "fall"), ("no_fall", "not_fall")):
        clips.append(
            {
                "clip_id": cid,
                "subject": 11,
                "split": "dev",
                "activity": 5,
                "n_frames": 18,
                "duration": 2.25,
                "fall_spans": [[0.5, 1.75]] if label == "fall" else [],
            }
        )
        for t0 in (0.0, 0.25):
            frame_idx = bud.window_frame_idx(t0, 18)
            windows.append(
                {
                    "id": f"{cid}|{t0}",
                    "clip_id": cid,
                    "subject": 11,
                    "split": "dev",
                    "t0": t0,
                    "t1": t0 + bud.LOOK_SEC,
                    "label": label,
                    "frame_idx": frame_idx,
                    "frame_times": [index / bud.BASE_FPS for index in frame_idx],
                    "frames": [f"frames/{cid}/{index:06d}.jpg" for index in frame_idx],
                }
            )
    margins = [{**{key: row[key] for key in ("id", "clip_id", "t1", "label")}, "margin": 2.0} for row in windows]
    metadata = {
        "clips.jsonl": clips,
        "clips_dev.jsonl": clips,
        "windows_W2_F4_dense_dev.jsonl": windows,
    }
    if target is not None:
        rows = margins if target == "margins.jsonl" else metadata[target]
        if changes is None:
            rows.pop()
        else:
            rows[0].update(changes)
    hashes = {}
    for name, rows in {**metadata, "margins.jsonl": margins, "SHA256SUMS": []}.items():
        content = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (tmp_path / name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sha256": hashes, "sources": {}}), encoding="utf-8")
    monkeypatch.setattr(eval_v2, "DATA_MANIFEST", manifest)
    rule_path = tmp_path / "rule.json"
    rule_path.write_text(json.dumps({**eval_v2.NATIVE_ZERO_RULE, "thr": 0.875}), encoding="utf-8")
    out = tmp_path / "out"
    args = [
        "--data",
        str(tmp_path),
        "--split",
        "dev",
        "--out",
        str(out),
        "--bootstrap",
        "8",
        "--margins-path",
        str(tmp_path / "margins.jsonl"),
        "--rule-json",
        str(rule_path),
    ]

    if error is not None:
        with pytest.raises(ValueError, match=error):
            eval_v2.main([*args, "--tune"])
        assert not (out / "tuned_rule.json").exists()
        assert not (out / "report.json").exists()
    else:
        assert eval_v2.main(args) == 0
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        mixed = {
            "clips": 2,
            "type": "mixed",
            "fall_clips": 1,
            "caught": 1.0,
            "recall": 1.0,
            "nofall_clips": 1,
            "fa_clips": 1.0,
            "fa_rate": 1.0,
        }
        assert report["by_activity"]["activity_05"] == mixed
        assert report["native_zero"]["by_activity"]["activity_05"] == mixed
        assert report["metrics"]["f1"] == pytest.approx(2 / 3)
        assert report["looks"] == len(windows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
