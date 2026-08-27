#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename


CASE_RE = re.compile(r"^C\d{8}$")
DEFAULT_V4_ROOT = Path("/mnt/nas4/shun/ELMA/v4")
DEFAULT_VIDEO_ROOT = Path("/mnt/nas4/shun/ELMA/ELMA_test_visualize/tracks")
APP_ROOT = Path(__file__).resolve().parent
DEFAULT_UPLOAD_ROOT = Path("/mnt/nas4/shun/ELMA/elma-check-app-uploads")


@dataclass(frozen=True)
class PredictionSpec:
    label: str
    path: Path


def parse_prediction(value: str) -> PredictionSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError("prediction must be LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("prediction must be LABEL=PATH")
    return PredictionSpec(label.strip(), Path(raw_path).expanduser().resolve())


def normalize_joints(value: Any) -> np.ndarray:
    """Normalize HML3D/FlowMDM arrays to float32 [T, 22, 3]."""
    array = np.asarray(value)
    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"expected a 3-D motion array, got {array.shape}")
    if array.shape[1:] == (22, 3):
        result = array
    elif array.shape[:2] == (22, 3):
        result = array.transpose(2, 0, 1)
    elif array.shape[0] == 22 and array.shape[2] == 3:
        result = array.transpose(1, 0, 2)
    else:
        raise ValueError(f"cannot identify joint axes in {array.shape}; expected [T,22,3] or [22,3,T]")
    if not np.isfinite(result).all():
        raise ValueError("motion contains NaN or infinite values")
    return np.asarray(result, dtype=np.float32)


def prediction_arrays(path: Path) -> tuple[list[np.ndarray], dict[str, Any]]:
    loaded = np.load(path, allow_pickle=True)
    payload: Any = loaded
    if isinstance(loaded, np.ndarray) and loaded.shape == () and loaded.dtype == object:
        payload = loaded.item()
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict):
        if "motion" not in payload:
            raise ValueError("FlowMDM result dictionary has no 'motion' key")
        raw = np.asarray(payload["motion"])
        metadata = {
            "text": payload.get("text", []),
            "lengths": np.asarray(payload.get("lengths", [])).reshape(-1).tolist(),
        }
    else:
        raw = np.asarray(payload)

    if raw.ndim == 3:
        motions = [normalize_joints(raw)]
    elif raw.ndim == 4:
        motions = [normalize_joints(raw[index]) for index in range(raw.shape[0])]
    else:
        raise ValueError(f"unsupported prediction shape: {raw.shape}")
    lengths = metadata.get("lengths", [])
    for index, length in enumerate(lengths[: len(motions)]):
        frame_count = max(1, min(int(length), motions[index].shape[0]))
        motions[index] = motions[index][:frame_count]
    return motions, metadata


def resolve_prediction_path(spec: PredictionSpec, case_id: str) -> Path | None:
    raw = str(spec.path)
    if "{case_id}" in raw:
        candidate = Path(raw.format(case_id=case_id))
        return candidate if candidate.is_file() else None
    if spec.path.is_file():
        # A single file applies to one case only when its path identifies it.
        return spec.path if case_id in spec.path.as_posix() else None
    if not spec.path.is_dir():
        return None
    candidates = (
        spec.path / case_id / "results.npy",
        spec.path / f"{case_id}.npy",
        spec.path / f"{case_id}_results.npy",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = sorted(spec.path.glob(f"**/*{case_id}*/results.npy"))
    return matches[0] if matches else None


class ElmaCheckApp:
    def __init__(
        self,
        v4_root: Path,
        video_root: Path,
        predictions: list[PredictionSpec],
        upload_root: Path = DEFAULT_UPLOAD_ROOT,
    ):
        self.v4_root = v4_root.resolve()
        self.video_root = video_root.resolve()
        self.predictions = predictions
        self.upload_root = upload_root.resolve()
        self.upload_root.mkdir(parents=True, exist_ok=True)
        self.case_sets = json.loads((APP_ROOT / "cases.json").read_text(encoding="utf-8"))["sets"]
        self.allowed_ids = {case_id for group in self.case_sets for case_id in group["cases"]}
        self.flask = Flask(__name__)
        self.flask.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024
        self._register_routes()

    def uploaded_entries(self, case_id: str) -> list[tuple[str, str, Path]]:
        case_root = self.upload_root / case_id
        if not case_root.is_dir():
            return []
        entries = []
        for metadata_path in sorted(case_root.glob("*.json")):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                motion_path = case_root / str(metadata["motion_file"])
                label = str(metadata["label"]).strip()
                upload_id = metadata_path.stem
            except (KeyError, OSError, ValueError, TypeError):
                continue
            if motion_path.is_file() and label and re.fullmatch(r"[A-Za-z0-9_-]+", upload_id):
                entries.append((upload_id, label, motion_path))
        return entries

    def require_case(self, case_id: str) -> None:
        if case_id not in self.allowed_ids or not CASE_RE.fullmatch(case_id):
            abort(404)

    def case_info(self, case_id: str) -> dict[str, Any]:
        text_path = self.v4_root / "texts" / f"{case_id}.json"
        if not text_path.is_file():
            raise FileNotFoundError(text_path)
        payload = json.loads(text_path.read_text(encoding="utf-8"))
        segments = []
        for index, label in enumerate(payload.get("frame_ann", {}).get("labels", []), start=1):
            review = label.get("text_review") or {}
            segments.append({
                "id": int(review.get("target_segment_id", index)),
                "start": float(label.get("start_t", 0.0)),
                "end": float(label.get("end_t", 0.0)),
                "text": str(label.get("proc_label", "")),
                "is_anaphora": bool(review.get("is_anaphora", False)),
                "source_segment_ids": review.get("source_segment_ids", []),
            })
        sources = [{"id": "gt", "label": "GT (ELMA v4)", "kind": "gt"}]
        warnings = []
        for spec_index, spec in enumerate(self.predictions):
            path = resolve_prediction_path(spec, case_id)
            if path is None:
                continue
            try:
                motions, _ = prediction_arrays(path)
            except Exception as exc:
                warnings.append(f"{spec.label}: {exc}")
                continue
            for sample_index in range(len(motions)):
                suffix = f" #{sample_index + 1}" if len(motions) > 1 else ""
                sources.append({
                    "id": f"pred-{spec_index}-{sample_index}",
                    "label": f"{spec.label}{suffix}",
                    "kind": "prediction",
                })
        for upload_id, label, path in self.uploaded_entries(case_id):
            try:
                motions, _ = prediction_arrays(path)
            except Exception as exc:
                warnings.append(f"{label}: {exc}")
                continue
            for sample_index in range(len(motions)):
                suffix = f" #{sample_index + 1}" if len(motions) > 1 else ""
                sources.append({
                    "id": f"upload-{upload_id}-{sample_index}",
                    "label": f"{label}{suffix}",
                    "kind": "prediction",
                })
        return {
            "id": case_id,
            "segments": segments,
            "sources": sources,
            "video_available": (self.video_root / f"{case_id}.mp4").is_file(),
            "warnings": warnings,
        }

    def source_motion(self, case_id: str, source_id: str) -> np.ndarray:
        if source_id == "gt":
            return normalize_joints(np.load(self.v4_root / "HML3D" / "new_joints" / f"{case_id}.npy"))
        match = re.fullmatch(r"pred-(\d+)-(\d+)", source_id)
        upload_match = re.fullmatch(r"upload-([A-Za-z0-9_-]+)-(\d+)", source_id)
        if match:
            spec_index, sample_index = map(int, match.groups())
            if spec_index >= len(self.predictions):
                abort(404)
            path = resolve_prediction_path(self.predictions[spec_index], case_id)
            if path is None:
                abort(404)
        elif upload_match:
            upload_id, raw_sample_index = upload_match.groups()
            sample_index = int(raw_sample_index)
            entries = {entry_id: path for entry_id, _, path in self.uploaded_entries(case_id)}
            path = entries.get(upload_id)
            if path is None:
                abort(404)
        else:
            abort(404)
        motions, _ = prediction_arrays(path)
        if sample_index >= len(motions):
            abort(404)
        return motions[sample_index]

    def _register_routes(self) -> None:
        app = self.flask

        @app.get("/")
        def index():
            return render_template("index.html")

        @app.get("/api/bootstrap")
        def bootstrap():
            cases = {case_id: self.case_info(case_id) for case_id in sorted(self.allowed_ids)}
            return jsonify({"sets": self.case_sets, "cases": cases, "fps": 20})

        @app.get("/api/motion/<case_id>/<source_id>")
        def motion(case_id: str, source_id: str):
            self.require_case(case_id)
            try:
                joints = self.source_motion(case_id, source_id)
            except (FileNotFoundError, ValueError) as exc:
                abort(404, str(exc))
            return jsonify({"fps": 20, "frames": joints.tolist()})

        @app.get("/video/<case_id>")
        def video(case_id: str):
            self.require_case(case_id)
            path = self.video_root / f"{case_id}.mp4"
            if not path.is_file():
                abort(404)
            return send_file(path, mimetype="video/mp4", conditional=True, etag=True, max_age=86400)

        @app.post("/api/prediction/<case_id>")
        def upload_prediction(case_id: str):
            self.require_case(case_id)
            uploaded = request.files.get("file")
            if uploaded is None or not uploaded.filename:
                return jsonify({"error": "results.npy を選択してください。"}), 400
            if Path(uploaded.filename).suffix.lower() != ".npy":
                return jsonify({"error": ".npy ファイルだけを読み込めます。"}), 400
            requested_label = str(request.form.get("label", "")).strip()
            label = requested_label or Path(uploaded.filename).stem or "FlowMDM"
            safe_hint = secure_filename(label)[:40] or "flowmdm"
            upload_id = f"{time.time_ns()}_{safe_hint}"
            case_root = self.upload_root / case_id
            case_root.mkdir(parents=True, exist_ok=True)
            temporary_path = case_root / f".{upload_id}.npy"
            motion_path = case_root / f"{upload_id}.npy"
            metadata_path = case_root / f"{upload_id}.json"
            uploaded.save(temporary_path)
            try:
                motions, _ = prediction_arrays(temporary_path)
            except Exception as exc:
                temporary_path.unlink(missing_ok=True)
                return jsonify({"error": f"FlowMDM形式として読み込めません: {exc}"}), 400
            temporary_path.replace(motion_path)
            metadata_path.write_text(
                json.dumps({"label": label, "motion_file": motion_path.name}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return jsonify({"ok": True, "label": label, "samples": len(motions), "case": self.case_info(case_id)})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--v4-root", type=Path, default=DEFAULT_V4_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--upload-root", type=Path, default=DEFAULT_UPLOAD_ROOT)
    parser.add_argument(
        "--prediction", action="append", type=parse_prediction, default=[], metavar="LABEL=PATH",
        help="FlowMDM results root/file/template; repeat to compare models. Template may contain {case_id}.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    service = ElmaCheckApp(args.v4_root, args.video_root, args.prediction, args.upload_root)
    service.flask.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
