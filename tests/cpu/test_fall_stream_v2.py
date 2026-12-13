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


def test_ensure_split_frames_downloads_only_missing_and_verifies_sha256(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "hf_meta"
    out_dir = tmp_path / "staged"
    data_dir.mkdir()

    clips = bud.parse_up_fall_csv(SAMPLE_CSV, DIR_COUNTS, max_adl_duration=12.0)
    sealed_clips = [c for c in clips if c.split == "sealed"]
    sealed_rows = [r for c in sealed_clips for r in bud.dense_looks(c)][:2]
    needed_pairs = bud.collect_required_frames(sealed_clips, [sealed_rows])

    (data_dir / "clips.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "clip_id": c.clip_id,
                    "split": c.split,
                    "subject": c.subject,
                    "activity": c.activity,
                    "trial": c.trial,
                    "cam": c.cam,
                    "duration": c.duration,
                    "n_frames": c.n_frames,
                    "fps": bud.BASE_FPS,
                    "raw_n_frames": c.raw_n_frames,
                    "raw_fps": c.raw_fps,
                    "fall_spans": [list(sp) for sp in c.fall_spans],
                    "hf_dir": c.hf_dir,
                }
            )
            + "\n"
            for c in sealed_clips
        ),
        encoding="utf-8",
    )
    (data_dir / "windows_W2_F4_dense_sealed.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sealed_rows),
        encoding="utf-8",
    )

    src_cache = tmp_path / "fake_hf"
    src_cache.mkdir()
    sample_img = src_cache / "src.jpg"
    sample_img.write_bytes(b"\xff\xd8\xff\xe0MOCK_JPG_DATA\xff\xd9")
    downloaded: list[str] = []

    def _fake_resize(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"NORMALIZED:" + src.read_bytes())

    monkeypatch.setattr(bud, "_resize_and_save_jpg", _fake_resize)

    class _FakeHub:
        @staticmethod
        def hf_hub_download(repo_id: str, repo_type: str, revision: str, filename: str, token: bool) -> str:
            assert repo_id == bud.UPFALL_REPO
            assert revision == bud.UPFALL_REV
            assert token is False
            downloaded.append(filename)
            return str(sample_img)

    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: _FakeHub if name == "huggingface_hub" else real_import(name, *a, **kw),
    )

    first = bud.ensure_split_frames(data_dir, "sealed", out_dir, workers=1)
    expected_n = sum(len(v) for v in needed_pairs.values())
    assert first["frames_ready"] == expected_n
    assert len(downloaded) == expected_n

    # Compute actual saved digests and write SHA256SUMS; second run must skip all downloads and pass SHA-256 check
    downloaded.clear()
    sums_lines = []
    for cid, pairs in sorted(needed_pairs.items()):
        for k, _ in pairs:
            rel = f"frames/{cid}/{k:06d}.jpg"
            h = hashlib.sha256((out_dir / rel).read_bytes()).hexdigest()
            sums_lines.append(f"{h}  {rel}\n")
    (data_dir / "SHA256SUMS").write_text("".join(sums_lines), encoding="utf-8")
    (out_dir / "SHA256SUMS").unlink(missing_ok=True)
    second = bud.ensure_split_frames(data_dir, "sealed", out_dir, workers=1)
    assert second["sha256_verified"] == expected_n
    assert downloaded == []

    # Corrupt checksum must raise RuntimeError
    (out_dir / "SHA256SUMS").write_text(
        sums_lines[0].replace(sums_lines[0][0], "0" if sums_lines[0][0] != "0" else "1", 1), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        bud.ensure_split_frames(out_dir, "sealed", out_dir, workers=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
