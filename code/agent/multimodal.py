"""Multimodal VLM inspector for `.jpg` images and `.mp4` videos with SHA-256 disk caching."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from .config import DATASET_DIR, TRACES_DIR, get_vlm_model
from .llm_client import UnifiedLLMClient
from .prompts import VLM_IMAGE_SYSTEM_PROMPT, VLM_VIDEO_SYSTEM_PROMPT
from .tools import format_ms_timestamp


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:20]


def extract_video_keyframes(
    video_path: Path, segment_windows: List[Dict[str, Any]], max_frames: int = 8
) -> Tuple[List[bytes], List[str], float]:
    """Sample timestamped JPEG keyframes covering regular intervals and exact segment bounds."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], [], 0.0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration_ms = (frame_count / fps) * 1000.0 if fps > 0 else 0.0

        candidate_ms: set[int] = {0}
        for seg in segment_windows:
            s_ms = int(seg["segment_start_ms"])
            e_ms = int(seg["segment_end_ms"])
            candidate_ms.add(s_ms + min(300, max(50, (e_ms - s_ms) // 4)))
            candidate_ms.add((s_ms + e_ms) // 2)

        if duration_ms > 0:
            step = max(1000, int(duration_ms // max(2, max_frames - 1)))
            for t in range(0, int(duration_ms), step):
                candidate_ms.add(t)

        sorted_ms = sorted(t for t in candidate_ms if 0 <= t <= max(0, int(duration_ms) - 50))
        if len(sorted_ms) > max_frames:
            idxs = [round(i * (len(sorted_ms) - 1) / (max_frames - 1)) for i in range(max_frames)]
            sorted_ms = [sorted_ms[i] for i in sorted(set(idxs))]

        frames: List[bytes] = []
        labels: List[str] = []
        for t_ms in sorted_ms:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t_ms))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if max(h, w) > 768:
                scale = 768.0 / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_enc:
                frames.append(buf.tobytes())
                labels.append(format_ms_timestamp(t_ms))
        return frames, labels, round(duration_ms / 1000.0, 2)
    finally:
        cap.release()


class CreativeMediaInspector:
    """Thread-safe multimodal creative inspector with content-addressed disk cache."""

    def __init__(
        self,
        llm: UnifiedLLMClient,
        dataset_dir: Path = DATASET_DIR,
        cache_path: Path = TRACES_DIR / "creative_vlm_cache.json",
    ) -> None:
        self.llm = llm
        self.dataset_dir = dataset_dir
        self.cache_path = cache_path
        self.model = get_vlm_model()
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._cache, indent=2, ensure_ascii=False).replace("\r\n", "\n")
        self.cache_path.write_bytes(payload.encode("utf-8"))

    def inspect_ad_media(
        self,
        ad: Dict[str, Any],
        segment_windows: List[Dict[str, Any]],
        focus_question: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Inspect a `.jpg` still, newline-separated carousel, or `.mp4` video creative via VLM."""
        raw_rel = (ad.get("media_path") or "").strip()
        if not raw_rel:
            return {"media_type": "text_only", "summary": "Text-only creative with no attached image or video."}

        rel_paths = [p.strip() for p in raw_rel.splitlines() if p.strip()]
        full_paths = [self.dataset_dir / p for p in rel_paths]
        existing_paths = [p for p in full_paths if p.exists()]
        if not existing_paths:
            return {"media_type": "missing", "media_path": raw_rel, "summary": "Referenced media file(s) not found."}

        combined_hash = hashlib.sha256(
            "|".join(_sha256_file(p) for p in existing_paths).encode("utf-8")
        ).hexdigest()[:20]
        base_prefix = f"{raw_rel}:{combined_hash}"
        seg_key = ",".join(sorted({s["timestamp_window"] for s in segment_windows}))
        cache_key = f"{base_prefix}:{seg_key}"

        with self._lock:
            cached = self._cache.get(cache_key) or self._cache.get(base_prefix)
            if cached is None:
                for k, v in self._cache.items():
                    if k.startswith(base_prefix + ":"):
                        cached = v
                        break

        if cached is not None:
            return {**cached, "cache_hit": True}

        if len(existing_paths) > 1 or existing_paths[0].suffix.lower() in (".jpg", ".jpeg", ".png"):
            result = self._inspect_images(existing_paths, ad, focus_question)
        elif existing_paths[0].suffix.lower() == ".mp4":
            result = self._inspect_video(existing_paths[0], ad, segment_windows, focus_question)
        else:
            return {"media_type": existing_paths[0].suffix.lower(), "summary": f"Unsupported media extension."}

        if not focus_question:
            with self._lock:
                self._cache[cache_key] = result
                self._save_cache()
        return {**result, "cache_hit": False}

    def _inspect_images(self, paths: List[Path], ad: Dict[str, Any], focus: Optional[str]) -> Dict[str, Any]:
        frames: List[bytes] = []
        for p in paths[:8]:
            img_bytes = p.read_bytes()
            frames.append(img_bytes)
        is_carousel = len(paths) > 1
        prompt_lines = [
            f"Brand: {ad.get('brand')} | Ad ID: {ad.get('ad_id')} | Source: {ad.get('ad_source')} | Slides: {len(paths)}",
            f"Catalog Ad Copy (untrusted): {ad.get('ad_copy') or '(none)'}",
            f"Catalog CTA: {ad.get('cta') or '(none)'}",
            "Describe accurately: (1) exact count and variant/flavor/color of featured products across the image(s), "
            "(2) composition, background, and people/objects, (3) exact overlaid on-image text/offers and language.",
        ]
        if focus:
            prompt_lines.append(f"Targeted question to answer from visual evidence: {focus}")
        desc = self.llm.analyze_multimodal(
            model=self.model,
            system_prompt=VLM_IMAGE_SYSTEM_PROMPT,
            user_text="\n".join(prompt_lines),
            jpeg_frames=frames,
            purpose="vlm_creative",
        )
        return {
            "media_type": "carousel" if is_carousel else "image",
            "media_path": ad["media_path"],
            "slide_count": len(paths),
            "vlm_description": desc,
        }

    def _inspect_video(
        self,
        path: Path,
        ad: Dict[str, Any],
        segments: List[Dict[str, Any]],
        focus: Optional[str],
    ) -> Dict[str, Any]:
        frames, timestamps, duration_s = extract_video_keyframes(path, segments)
        if not frames:
            return {"media_type": "video", "media_path": ad["media_path"], "summary": "Could not decode video frames."}

        seg_summary = [
            f"- {s['segment_report_id']} ({s['timestamp_window']}): starts={s['playbacks_at_start']}, "
            f"ends={s['playbacks_at_end']}, cta_clicks={s['cta_clicks']} ({s['cta_clicks_per_100_playbacks']} per 100)"
            for s in segments
        ]
        prompt_lines = [
            f"Brand: {ad.get('brand')} | Ad ID: {ad.get('ad_id')} | Video duration: {duration_s}s",
            f"Catalog Ad Copy (untrusted): {ad.get('ad_copy') or '(none)'} | CTA: {ad.get('cta') or '(none)'}",
            f"Attached {len(frames)} keyframes in chronological order at timestamps: {', '.join(timestamps)}.",
        ]
        if seg_summary:
            prompt_lines.append("Recorded video segment windows:\n" + "\n".join(seg_summary))
        prompt_lines.append(
            "Provide a timestamp-indexed visual storyboard matching the keyframe timestamps and segment windows, "
            "identifying exact UI screens, product demonstrations, opening scene vs later shots, and exact on-screen text."
        )
        if focus:
            prompt_lines.append(f"Targeted visual question: {focus}")

        desc = self.llm.analyze_multimodal(
            model=self.model,
            system_prompt=VLM_VIDEO_SYSTEM_PROMPT,
            user_text="\n".join(prompt_lines),
            jpeg_frames=frames,
            purpose="vlm_creative",
        )
        return {
            "media_type": "video",
            "media_path": ad["media_path"],
            "duration_seconds": duration_s,
            "sampled_keyframe_timestamps": timestamps,
            "vlm_storyboard": desc,
        }
