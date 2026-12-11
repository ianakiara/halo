"""Run a licence-clean pose estimator on frames and write Apple-tag-like JSON (COCO-17 joints, normalised, top-left).

Only uses packages in the Halo image (torch 2.11, torchvision 0.26, transformers 5.24.1, pillow): runs unchanged on
Linux + NVIDIA. Weights come from public HF Hub / torchvision URLs.

Usage: python -I pose_run.py CAND FRAMES_ROOT OUT_DIR [--device cpu|mps|cuda] [--times APPLE_TAG_DIR]
  CAND: vitpose-b (RT-DETR r50 o365 + ViTPose-B simple), vitpose-pb (RT-DETR + ViTPose++-B, COCO head),
        kprcnn (torchvision Keypoint R-CNN R50-FPN)
  FRAMES_ROOT/<clip>/NNNN.jpg (ffmpeg numbering from 1, native fps given by --src-fps)
  --times: pick the frame nearest each Apple tag time t (so the two tracks see the same frames)
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

COCO = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
DET = "PekingU/rtdetr_r50vd_coco_o365"
POSE = {
    "vitpose-b": "usyd-community/vitpose-base-simple",
    "vitpose-pb": "usyd-community/vitpose-plus-base",
    "vitpose-b-rot": "usyd-community/vitpose-base-simple",
}


class VitPose:
    def __init__(self, cand, dev):
        from transformers import (  # noqa: PLC0415
            AutoImageProcessor,
            RTDetrForObjectDetection,
            VitPoseForPoseEstimation,
        )

        self.dev, self.plus, self.rot = dev, cand == "vitpose-pb", cand.endswith("-rot")
        self.dp = AutoImageProcessor.from_pretrained(DET)
        self.dm = RTDetrForObjectDetection.from_pretrained(DET).to(dev).eval()
        self.pp = AutoImageProcessor.from_pretrained(POSE[cand])
        self.pm = VitPoseForPoseEstimation.from_pretrained(POSE[cand]).to(dev).eval()

    @torch.inference_mode()
    def __call__(self, img, det_thr=0.3):
        W, H = img.size
        t0 = time.perf_counter()
        x = self.dp(images=img, return_tensors="pt").to(self.dev)
        r = self.dp.post_process_object_detection(
            self.dm(**x), target_sizes=torch.tensor([(H, W)]), threshold=det_thr
        )[0]
        keep = r["labels"] == 0
        boxes, bsc = r["boxes"][keep].float().cpu(), r["scores"][keep].float().cpu()
        if self.rot and not len(boxes):  # fallen people score low: keep the best person box down to 0.05
            r = self.dp.post_process_object_detection(
                self.dm(**x), target_sizes=torch.tensor([(H, W)]), threshold=0.05
            )[0]
            keep = r["labels"] == 0
            if keep.any():
                i = int(r["scores"].masked_fill(~keep, -1).argmax())
                boxes, bsc = r["boxes"][i : i + 1].float().cpu(), r["scores"][i : i + 1].float().cpu()
        t1 = time.perf_counter()
        if self.rot and len(boxes):
            return self._rot(img, boxes, bsc, W, H, t0, t1)
        people = []
        if len(boxes):
            b = boxes.clone()
            b[:, 2:] -= b[:, :2]  # VOC -> COCO xywh
            x = self.pp(img, boxes=[b.numpy()], return_tensors="pt").to(self.dev)
            if self.plus:
                x["dataset_index"] = torch.zeros(len(b), dtype=torch.long, device=self.dev)  # 0 = COCO head
            out = self.pm(**x)
            res = self.pp.post_process_pose_estimation(out, boxes=[b.numpy()])[0]
            for p, bb, s in zip(res, b, bsc, strict=False):
                kp, ks = p["keypoints"].float().cpu(), p["scores"].float().cpu()
                people.append(
                    {
                        "box": [bb[0].item() / W, bb[1].item() / H, bb[2].item() / W, bb[3].item() / H],
                        "score": round(s.item(), 3),
                        "kp": {
                            COCO[i]: [
                                round(kp[i, 0].item() / W, 4),
                                round(kp[i, 1].item() / H, 4),
                                round(ks[i].item(), 3),
                            ]
                            for i in range(17)
                        },
                    }
                )
        if self.dev == "mps":
            torch.mps.synchronize()
        if self.dev == "cuda":
            torch.cuda.synchronize()
        return people, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3

    def _pose(self, img, box):  # one box (VOC) on one image -> (17x2 keypoints, 17 scores)
        b = box.clone().unsqueeze(0)
        b[:, 2:] -= b[:, :2]
        x = self.pp(img, boxes=[b.numpy()], return_tensors="pt").to(self.dev)
        p = self.pp.post_process_pose_estimation(self.pm(**x), boxes=[b.numpy()])[0][0]
        return p["keypoints"].float().cpu(), p["scores"].float().cpu()

    def _rot(self, img, boxes, bsc, W, H, t0, t1):
        """Rotation test-time augmentation: a lying person is a sideways person to a model trained on upright crops.
        For a box wider than 0.8 x its height, also pose the crop turned 90 and 270 degrees and keep the orientation
        with the highest mean joint score, mapped back to the frame."""
        people = []
        for bb, s in zip(boxes, bsc, strict=False):
            kp, ks = self._pose(img, bb)
            best = (ks.mean().item(), kp, ks)
            x0, y0, x1, y1 = [float(v) for v in bb]
            bw, bh = x1 - x0, y1 - y0
            if bw > 0.8 * bh:
                cx0, cy0 = max(0.0, x0 - 0.15 * bw), max(0.0, y0 - 0.15 * bh)
                cx1, cy1 = min(float(W), x1 + 0.15 * bw), min(float(H), y1 + 0.15 * bh)
                crop = img.crop((int(cx0), int(cy0), int(cx1), int(cy1)))
                cw, ch = crop.size
                for tr in (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270):
                    rimg = crop.transpose(tr)
                    rw, rh = rimg.size
                    rk, rs = self._pose(rimg, torch.tensor([0.0, 0.0, float(rw), float(rh)]))
                    u, v = rk[:, 0], rk[:, 1]
                    if tr == Image.Transpose.ROTATE_90:  # counter-clockwise: (x, y) -> (y, cw - 1 - x)
                        bx, by = cw - 1 - v, u
                    else:  # clockwise: (x, y) -> (ch - 1 - y, x)
                        bx, by = v, ch - 1 - u
                    if rs.mean().item() > best[0]:
                        best = (rs.mean().item(), torch.stack([bx + int(cx0), by + int(cy0)], 1), rs)
            _, kp, ks = best
            people.append(
                {
                    "box": [x0 / W, y0 / H, bw / W, bh / H],
                    "score": round(max(s.item(), 0.5), 3),
                    "det_score": round(s.item(), 3),
                    "kp": {
                        COCO[i]: [round(kp[i, 0].item() / W, 4), round(kp[i, 1].item() / H, 4), round(ks[i].item(), 3)]
                        for i in range(17)
                    },
                }
            )
        if self.dev == "mps":
            torch.mps.synchronize()
        if self.dev == "cuda":
            torch.cuda.synchronize()
        return people, (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3


class KpRcnn:
    def __init__(self, cand, dev):
        from torchvision.models.detection import (  # noqa: PLC0415
            KeypointRCNN_ResNet50_FPN_Weights,
            keypointrcnn_resnet50_fpn,
        )

        self.dev = dev
        self.m = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1).to(dev).eval()

    @torch.inference_mode()
    def __call__(self, img, det_thr=0.3):
        from torchvision.transforms.functional import pil_to_tensor  # noqa: PLC0415

        W, H = img.size
        t0 = time.perf_counter()
        o = self.m([pil_to_tensor(img).float().div(255).to(self.dev)])[0]
        people = []
        for bb, lab, s, kp, ks in zip(
            o["boxes"].cpu(),
            o["labels"].cpu(),
            o["scores"].cpu(),
            o["keypoints"].cpu(),
            o["keypoints_scores"].cpu(),
            strict=False,
        ):
            if lab != 1 or s < det_thr:
                continue
            ksig = torch.sigmoid(ks / 4)  # raw logits -> (0,1) score, monotone; only for thresholding/plots
            people.append(
                {
                    "box": [
                        bb[0].item() / W,
                        bb[1].item() / H,
                        (bb[2] - bb[0]).item() / W,
                        (bb[3] - bb[1]).item() / H,
                    ],
                    "score": round(s.item(), 3),
                    "kp": {
                        COCO[i]: [
                            round(kp[i, 0].item() / W, 4),
                            round(kp[i, 1].item() / H, 4),
                            round(ksig[i].item(), 3),
                        ]
                        for i in range(17)
                    },
                }
            )
        if self.dev == "cuda":
            torch.cuda.synchronize()
        return people, (time.perf_counter() - t0) * 1e3, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("frames")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--times")
    ap.add_argument("--src-fps", type=float, default=30.0)
    a = ap.parse_args()
    model = (KpRcnn if a.cand == "kprcnn" else VitPose)(a.cand, a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    timing = []
    for clip in sorted(p for p in Path(a.frames).iterdir() if p.is_dir()):
        files = sorted(clip.glob("*.jpg"))
        if a.times:
            with open(Path(a.times) / f"{clip.name}.json") as f:
                tag = json.load(f)
            fps = len(files) / tag["duration"] if tag.get("duration") else a.src_fps  # clips are 15 or 30 fps
            picks = [(f["t"], files[min(len(files) - 1, round(f["t"] * fps))]) for f in tag["frames"]]
        else:
            picks = [(i / a.src_fps, f) for i, f in enumerate(files)]
        frames = []
        for t, f in picks:
            people, ms_det, ms_pose = model(Image.open(f).convert("RGB"))
            frames.append({"t": t, "file": f.name, "people": people})
            timing.append((ms_det, ms_pose))
        with open(out / f"{clip.name}.json", "w") as f:
            json.dump({"cand": a.cand, "device": a.device, "frames": frames}, f)
        print(clip.name, len(frames), "frames,", sum(bool(f["people"]) for f in frames), "with a person", flush=True)
    warm = timing[3:] or timing
    det = sorted(x[0] for x in warm)
    pose = sorted(x[1] for x in warm)
    s = {
        "cand": a.cand,
        "device": a.device,
        "frames": len(timing),
        "median_ms_detector": det[len(det) // 2],
        "median_ms_pose": pose[len(pose) // 2],
        "median_ms_total": sorted(x[0] + x[1] for x in warm)[len(warm) // 2],
    }
    with open(out / "_timing.json", "w") as f:
        json.dump(s, f)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
