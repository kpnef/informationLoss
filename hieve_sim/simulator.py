from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

import numpy as np
import random
import statistics

from .calc_engine import AISimEngine, CallbackContext
from .hieve_reader import MOTLabelSequence, MOTDetSequence, FrameDet
from .metrics import BoxList, compute_motp_idf1, pretty_float
from .track import BYTETracker
from .track.basetrack import BaseTrack
from .utils import LOGGER


class SimpleResults:
    """A tiny detection container compatible with our BYTETracker implementation."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xywh = xywh.astype(np.float32, copy=False)  # center-based
        self.conf = conf.astype(np.float32, copy=False)
        self.cls = cls.astype(np.float32, copy=False)

    def __len__(self):
        return int(self.xywh.shape[0])

    def __getitem__(self, item):
        # item can be boolean mask or indices
        return SimpleResults(self.xywh[item], self.conf[item], self.cls[item])


def _empty_results() -> SimpleResults:
    return SimpleResults(
        xywh=np.zeros((0, 4), dtype=np.float32),
        conf=np.zeros((0,), dtype=np.float32),
        cls=np.zeros((0,), dtype=np.float32),
    )


def _det_to_results(frame_det: FrameDet) -> SimpleResults:
    """Convert one-frame detections (score, ltwh) -> SimpleResults."""
    if not frame_det:
        return _empty_results()
    xywh = []
    conf = []
    for score, ltwh in frame_det:
        x, y, w, h = map(float, ltwh)
        xywh.append([x + w / 2.0, y + h / 2.0, w, h])
        conf.append(float(score))
    xywh = np.asarray(xywh, dtype=np.float32)
    conf = np.asarray(conf, dtype=np.float32)
    cls = np.zeros((len(frame_det),), dtype=np.float32)
    return SimpleResults(xywh=xywh, conf=conf, cls=cls)


@dataclass(frozen=True)
class SourceSpec:
    """One simulated video/channel.

    Important project rule (as requested by user):
      - **All detections MUST come from the DET file.**
      - We DO NOT allow using GT as a detection source.

    A channel is considered "active" only when both GT and DET are provided and num_frames>0.
    """
    name: str
    fps: float
    num_frames: int
    gt: Optional[MOTLabelSequence] = None
    det: Optional[MOTDetSequence] = None


@dataclass
class ChannelSimResult:
    name: str
    gt_path: Optional[str]
    det_path: Optional[str]
    fps: float
    tick_ms: int
    num_frames: int
    # per frame: list of (pred_id, ltwh)
    pred_frames: List[BoxList]
    # per frame: list of (gt_id, ltwh)
    gt_frames: List[BoxList]
    metrics: dict


@dataclass
class OverallSimResult:
    metrics: dict


def _init_tracker(fps: float, tracker_cfg: Optional[dict]) -> BYTETracker:
    if tracker_cfg is None:
        tracker_cfg = {}
    default_args = dict(
        track_high_thresh=0.6,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        track_buffer=90,
        match_thresh=0.8,  # cost threshold on 1-IoU
        fuse_score=False,
    )
    default_args.update(tracker_cfg)
    args = SimpleNamespace(**default_args)
    return BYTETracker(args=args, frame_rate=max(1, int(round(fps))))


def _as_gt_frames(gt_seq: Optional[MOTLabelSequence], num_frames: int) -> List[BoxList]:
    out: List[BoxList] = [[] for _ in range(max(0, int(num_frames)))]
    if gt_seq is None:
        return out
    # clamp to min length
    n = min(num_frames, gt_seq.num_frames)
    for i in range(n):
        out[i] = [(gid, ltwh.copy()) for gid, ltwh in gt_seq.frames[i]]
    return out


def run_simulation_sources(
    sources: List[SourceSpec],
    *,
    tick_ms: int = 100,
    iou_thr: float = 0.5,
    tracker_cfg: Optional[dict] = None,
    seed: int = 0,
    verbose_engine: bool = False,
) -> Tuple[List[ChannelSimResult], OverallSimResult]:
    """Run multi-channel sparse scheduling simulation + ByteTrack fill.

    Returns:
      (per_channel_results, overall_result)
    """
    if not sources:
        return [], OverallSimResult(metrics={
            "motp": None, "idf1": None, "idp": None, "idr": None,
            "idtp": 0, "idfp": 0, "idfn": 0,
            "total_gt": 0, "total_pred": 0, "total_matches": 0,
        })

    np.random.seed(seed)
    random.seed(seed)
    BaseTrack.reset_id()

    # Only "active" channels participate in scheduling/tracking.
    # A channel is active iff GT and DET are both provided and num_frames>0.
    active_indices = [i for i, s in enumerate(sources) if (s.gt is not None and s.det is not None and s.num_frames > 0)]
    active_sources = [sources[i] for i in active_indices]

    if not active_sources:
        # Nothing to simulate. Still return per-channel stubs + empty overall.
        empty_overall = OverallSimResult(metrics={
            "motp": None, "idf1": None, "idp": None, "idr": None,
            "idtp": 0, "idfp": 0, "idfn": 0,
            "total_gt": 0, "total_pred": 0, "total_matches": 0,
        })
        stubs: List[ChannelSimResult] = []
        for s in sources:
            stubs.append(ChannelSimResult(
                name=s.name,
                gt_path=(s.gt.path if s.gt is not None else None),
                det_path=(s.det.path if s.det is not None else None),
                fps=s.fps,
                tick_ms=tick_ms,
                num_frames=max(0, int(s.num_frames)),
                pred_frames=[[] for _ in range(max(0, int(s.num_frames)))],
                gt_frames=_as_gt_frames(s.gt, max(0, int(s.num_frames))),
                metrics={
                    "motp": None,
                    "idf1": None,
                    "idp": None,
                    "idr": None,
                    "idtp": 0,
                    "idfp": 0,
                    "idfn": 0,
                    "total_gt": 0,
                    "total_pred": 0,
                    "total_matches": 0,
                },
            ))
        return stubs, empty_overall

    trackers = [_init_tracker(src.fps, tracker_cfg) for src in active_sources]
    engine = AISimEngine(
        channel_bytetracks=trackers,
        channel_weights=[1] * len(active_sources),
        channel_fps=[src.fps for src in active_sources],
        channel_num_frames=[int(src.num_frames) for src in active_sources],
    )

    # Per-channel state
    last_frame_done = [-1] * len(active_sources)

    sampled_frames_idx: List[List[int]] = [[] for _ in range(len(active_sources))]

    # Prepare per-channel outputs for ALL sources (including inactive ones)
    pred_frames_all: List[List[BoxList]] = [[[] for _ in range(max(0, int(src.num_frames)))] for src in sources]
    gt_frames_all: List[List[BoxList]] = [_as_gt_frames(src.gt, max(0, int(src.num_frames))) for src in sources]

    # Shortcuts for active storage (views into *_all)
    pred_frames = [pred_frames_all[i] for i in active_indices]
    gt_frames = [gt_frames_all[i] for i in active_indices]

    # total virtual time = **min** duration among channels (project rule)
    total_ms = int(min(((max(0, src.num_frames) / max(1e-6, src.fps)) * 1000.0) for src in active_sources)) if active_sources else 0

    def callback(ctx: CallbackContext) -> bool:
        ch = ctx.ch
        src = active_sources[ch]
        fps = src.fps
        num_frames = src.num_frames

        # map virtual time to frame index (0-based)
        frame = int((ctx.now_ms * fps) / 1000.0)
        # IMPORTANT: prev_ms must come from ctx.prev_ms (last time this channel was scheduled).
        # If ctx.prev_ms is None (first time), force pre_frame to -1 so we always process the initial frame.
        if ctx.prev_ms is None:
            pre_frame = -1
        else:
            pre_frame = int((ctx.prev_ms * fps) / 1000.0)

        # If current frame is the same as the previous scheduled frame for this channel,
        # we must NOT advance virtual time (handled by AISimEngine); just report no-progress.
        if frame == pre_frame:
            return False
        if frame >= num_frames:
            return False
        if frame <= last_frame_done[ch]:
            return False

        # record sampling point for this channel (frame indices where we actually try to use DET)
        sampled_frames_idx[ch].append(frame)

        # Delta frames to advance and store
        delta = frame - last_frame_done[ch]
        # Determine detections for the "target" frame.
        # Project rule: detections MUST come from DET file (never from GT).
        if src.det is None or frame >= src.det.num_frames:
            frame_det = []
        else:
            frame_det = src.det.frames[frame]

        # Debug: confirm that "empty" channels still enter the callback and yield 0-length data.
        if verbose_engine and (src.name.startswith("empty") or (src.gt is not None and str(src.gt.path).startswith("<empty:"))):
            print(
                f"[cb] {src.name} now_ms={ctx.now_ms} frame={frame} prev_ms={ctx.prev_ms} pre_frame={pre_frame} det_len={len(frame_det)}"
            )

        dets = _det_to_results(frame_det)

        # Update tracker and collect history for each predicted step
        # Fast-path: if no detections and no active tracks, avoid calling update for speed.
        if len(dets) == 0 and not trackers[ch].tracked_stracks and not trackers[ch].lost_stracks:
            # Still need to fill empty predictions for skipped frames.
            for fr_idx in range(last_frame_done[ch] + 1, frame + 1):
                if 0 <= fr_idx < num_frames:
                    pred_frames[ch][fr_idx] = []
            last_frame_done[ch] = frame
            return True

        trackers[ch].update(dets, n=delta)
        hist = trackers[ch].pop_box_history()  # length==delta

        # Write outputs for frames last+1 ... frame
        start_f = last_frame_done[ch] + 1
        for k, boxes in enumerate(hist):
            fr_idx = start_f + k
            if fr_idx >= num_frames:
                break
            out_list: BoxList = []
            # boxes shape (K,8): xyxy, track_id, score, cls, idx
            if boxes is not None and len(boxes):
                for row in boxes:
                    x1, y1, x2, y2, tid, score, cls_id, det_idx = row.tolist()
                    ltwh = np.asarray([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)
                    out_list.append((int(tid), ltwh))
            pred_frames[ch][fr_idx] = out_list

        last_frame_done[ch] = frame

        return True

    engine.set_callback(callback)
    engine.run_blocking(tick_ms=tick_ms, total_ms=total_ms, virtual_time=True, verbose=verbose_engine)

    # Flush each channel to the end (predict only), if needed
    for ch, src in enumerate(active_sources):
        num_frames = src.num_frames
        remain = (num_frames - 1) - last_frame_done[ch]
        if remain > 0:
            trackers[ch].update(_empty_results(), n=remain)
            hist = trackers[ch].pop_box_history()
            start_f = last_frame_done[ch] + 1
            for k, boxes in enumerate(hist):
                fr_idx = start_f + k
                if fr_idx >= num_frames:
                    break
                out_list: BoxList = []
                if boxes is not None and len(boxes):
                    for row in boxes:
                        x1, y1, x2, y2, tid, score, cls_id, det_idx = row.tolist()
                        ltwh = np.asarray([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)
                        out_list.append((int(tid), ltwh))
                pred_frames[ch][fr_idx] = out_list
            last_frame_done[ch] = num_frames - 1

    # Metrics per channel
    results: List[ChannelSimResult] = []
    active_pos = {orig_idx: pos for pos, orig_idx in enumerate(active_indices)}
    for orig_idx, src in enumerate(sources):
        if orig_idx in active_pos:
            pos = active_pos[orig_idx]
            m = compute_motp_idf1(gt_frames[pos], pred_frames[pos], iou_thr=iou_thr)
            metrics = {
                "motp": m.motp,
                "idf1": m.idf1,
                "idp": m.idp,
                "idr": m.idr,
                "idtp": m.idtp,
                "idfp": m.idfp,
                "idfn": m.idfn,
                "total_gt": m.total_gt,
                "total_pred": m.total_pred,
                "total_matches": m.total_matches,
            }

            # Sampling stats (how sparse the DET callbacks are on the GT timeline)
            sf = sorted(set(sampled_frames_idx[pos]))
            max_frame = src.num_frames - 1
            gaps = [sf[i] - sf[i-1] for i in range(1, len(sf))]
            metrics.update({
                "sampled_count": len(sf),
                "gt_frames": max_frame + 1,
                "sample_ratio": float(len(sf) / (max_frame + 1)) if max_frame >= 0 else 0.0,
                "gap_mean": float(statistics.mean(gaps)) if gaps else 0.0,
                "gap_p95": float(statistics.quantiles(gaps, n=20)[18]) if len(gaps) >= 20 else (float(max(gaps)) if gaps else 0.0),
                "gap_max": float(max(gaps)) if gaps else 0.0,
            })

            results.append(ChannelSimResult(
                name=src.name,
                gt_path=(src.gt.path if src.gt is not None else None),
                det_path=(src.det.path if src.det is not None else None),
                fps=src.fps,
                tick_ms=tick_ms,
                num_frames=src.num_frames,
                pred_frames=pred_frames_all[orig_idx],
                gt_frames=gt_frames_all[orig_idx],
                metrics=metrics,
            ))
        else:
            # Inactive channel: no compute, no frames.
            results.append(ChannelSimResult(
                name=src.name,
                gt_path=(src.gt.path if src.gt is not None else None),
                det_path=(src.det.path if src.det is not None else None),
                fps=src.fps,
                tick_ms=tick_ms,
                num_frames=max(0, int(src.num_frames)),
                pred_frames=pred_frames_all[orig_idx],
                gt_frames=gt_frames_all[orig_idx],
                metrics={
                    "motp": None,
                    "idf1": None,
                    "idp": None,
                    "idr": None,
                    "idtp": 0,
                    "idfp": 0,
                    "idfn": 0,
                    "total_gt": 0,
                    "total_pred": 0,
                    "total_matches": 0,
                },
            ))

    # Overall metrics across all channels (concatenate timelines, offset IDs by channel)
    # Overall metrics across ACTIVE channels only.
    global_gt: List[BoxList] = []
    global_pr: List[BoxList] = []
    for aidx, src in enumerate(active_sources):
        id_off = aidx * 1_000_000_000  # avoid cross-channel id collisions
        for t in range(src.num_frames):
            g = [(id_off + gid, box) for (gid, box) in gt_frames[aidx][t]]
            p = [(id_off + pid, box) for (pid, box) in pred_frames[aidx][t]]
            global_gt.append(g)
            global_pr.append(p)

    gm = compute_motp_idf1(global_gt, global_pr, iou_thr=iou_thr)
    overall = OverallSimResult(metrics={
        "motp": gm.motp,
        "idf1": gm.idf1,
        "idp": gm.idp,
        "idr": gm.idr,
        "idtp": gm.idtp,
        "idfp": gm.idfp,
        "idfn": gm.idfn,
        "total_gt": gm.total_gt,
        "total_pred": gm.total_pred,
        "total_matches": gm.total_matches,
    })

    return results, overall


def run_simulation(
    sequences: List[MOTLabelSequence],
    *,
    fps: float = 30.0,
    tick_ms: int = 100,
    iou_thr: float = 0.5,
    tracker_cfg: Optional[dict] = None,
    seed: int = 0,
    verbose_engine: bool = False,
) -> Tuple[List[ChannelSimResult], OverallSimResult]:
    """Deprecated.

    Project rule: detections must come from a DET file, not from GT.
    Use JSON config mode with per-source GT+DET instead.
    """
    raise RuntimeError("run_simulation() is disabled: detections must come from DET files. Use --config with gt+det.")


def save_mot_predictions(out_path: str, pred_frames: List[BoxList]) -> None:
    """Save predictions as MOTChallenge-style CSV.

    Output format (common in MOTChallenge):
      frame, id, x, y, w, h, score, -1, -1, -1

    We output score=1.0 for all predicted boxes.
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for fr, boxes in enumerate(pred_frames):
        for tid, ltwh in boxes:
            x, y, w, h = map(float, ltwh)
            lines.append(f"{fr+1},{int(tid)},{x:.3f},{y:.3f},{w:.3f},{h:.3f},1,-1,-1,-1")
    p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
