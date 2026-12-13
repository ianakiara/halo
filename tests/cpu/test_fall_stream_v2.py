"""CPU unit tests for scripts/fall_stream_v2 UP-Fall builder & sparse pose collector."""

from __future__ import annotations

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
