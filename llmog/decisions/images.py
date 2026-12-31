"""Question builders and typed-answer parsers for the Decisions API."""

from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# Image limits enforced by Jev (strictest of the Decisions models).  The live
# API rejects sides < 280 px (280*280 == MIN_PIXELS), sides > 1568 px, and
# images outside the min/max area bounds.  Keeping every image inside these
# bounds makes requests safe across providers.
MIN_SIDE = 280
MAX_SIDE = 1568
MIN_PIXELS = 78_400
MAX_PIXELS = 2_458_624


def noul_question(
    instructions: str, criteria: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    q: Dict[str, Any] = {"type": "noul", "instructions": instructions}
    if criteria:
        q["criteria"] = criteria
    return q


def choice_question(
    instructions: str, criteria: Dict[str, Optional[str]]
) -> Dict[str, Any]:
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def score_question(instructions: str, criteria: List[str]) -> Dict[str, Any]:
    return {"type": "score", "instructions": instructions, "criteria": criteria}


def box_question(instructions: str) -> Dict[str, Any]:
    return {"type": "box", "instructions": instructions}


def count_question(instructions: str, max_count: int = 5) -> Dict[str, Any]:
    """Choice question asking how many instances are visible (0..max_count)."""
    limit = max(1, int(max_count or 1))
    criteria: Dict[str, str] = {"0": "None are visible."}
    for i in range(1, limit):
        verb = "is" if i == 1 else "are"
        criteria[str(i)] = f"Exactly {i} {verb} visible."
    criteria[f"{limit}+"] = f"{limit} or more are visible."
    return choice_question(instructions, criteria)


def image_to_pil(image: Any) -> Image.Image:
    """Coerce a path, PIL image, or RGB numpy array into a PIL RGB image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image type for Decisions call: {type(image)!r}")


@dataclass
class PreparedImage:
    """Image resized/padded to Decisions limits, with coordinate mapping."""

    image: Image.Image
    orig_size: Tuple[int, int]
    content_rect: Tuple[int, int, int, int]  # (ox, oy, cw, ch) in prepared px

    @property
    def size(self) -> Tuple[int, int]:
        return self.image.size

    def data_uri(self, quality: int = 92) -> str:
        buf = io.BytesIO()
        self.image.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def image_part(self, quality: int = 92) -> Dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": self.data_uri(quality)}}

    def box_to_bbox_1000(self, box: Dict[str, Any]) -> Optional[List[int]]:
        """Map a Jev ``box`` answer (fractions of the sent image) to 0-1000."""
        try:
            top = float(box.get("top"))
            bottom = float(box.get("bottom"))
            left = float(box.get("left"))
            right = float(box.get("right"))
        except (TypeError, ValueError):
            return None
        return self.fractions_to_bbox_1000(left, top, right, bottom)

    def fractions_to_bbox_1000(
        self,
        left: float,
        top: float,
        right: float,
        bottom: float,
    ) -> Optional[List[int]]:
        """Map image fractions of the sent image to 0-1000 content space."""
        if not all(np.isfinite(v) for v in (top, bottom, left, right)):
            return None
        pw, ph = self.image.size
        ox, oy, cw, ch = self.content_rect
        if cw <= 0 or ch <= 0:
            return None
        # Fractions of the *prepared* (possibly padded) image -> content px.
        x1_c = left * pw - ox
        y1_c = top * ph - oy
        x2_c = right * pw - ox
        y2_c = bottom * ph - oy
        x1 = max(0.0, min(1.0, x1_c / cw))
        y1 = max(0.0, min(1.0, y1_c / ch))
        x2 = max(0.0, min(1.0, x2_c / cw))
        y2 = max(0.0, min(1.0, y2_c / ch))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        bx1 = int(round(x1 * 1000))
        by1 = int(round(y1 * 1000))
        bx2 = int(round(x2 * 1000))
        by2 = int(round(y2 * 1000))
        if bx2 - bx1 < 1 or by2 - by1 < 1:
            return None
        return [bx1, by1, bx2, by2]


def prepare_image_for_decisions(image: Any) -> PreparedImage:
    """Resize/pad an image to satisfy Decisions (Jev) image limits."""
    pil = image_to_pil(image)
    w0, h0 = pil.size
    if w0 <= 0 or h0 <= 0:
        raise ValueError("Image has invalid dimensions.")

    s_low = max(MIN_SIDE / w0, MIN_SIDE / h0, (MIN_PIXELS / (w0 * h0)) ** 0.5)
    s_high = min(MAX_SIDE / w0, MAX_SIDE / h0, (MAX_PIXELS / (w0 * h0)) ** 0.5)

    if s_low <= s_high:
        scale = min(max(1.0, s_low), s_high)
        cw = max(1, int(round(w0 * scale)))
        ch = max(1, int(round(h0 * scale)))
        cw = max(1, min(MAX_SIDE, cw))
        ch = max(1, min(MAX_SIDE, ch))
        resized = pil.resize((cw, ch), Image.Resampling.LANCZOS)
        return PreparedImage(
            image=resized, orig_size=(w0, h0), content_rect=(0, 0, cw, ch)
        )

    # Extreme aspect ratio: no single uniform scale satisfies both bounds.
    # Fit inside the max bounds, then pad the short side / area to the minimum.
    scale = max(1e-6, s_high)
    cw = max(1, int(round(w0 * scale)))
    ch = max(1, int(round(h0 * scale)))
    cw = max(1, min(MAX_SIDE, cw))
    ch = max(1, min(MAX_SIDE, ch))
    pw = max(cw, MIN_SIDE)
    ph = max(ch, MIN_SIDE)
    if pw * ph < MIN_PIXELS:
        if ph >= pw:
            ph = min(MAX_SIDE, max(ph, int(np.ceil(MIN_PIXELS / pw))))
        else:
            pw = min(MAX_SIDE, max(pw, int(np.ceil(MIN_PIXELS / ph))))
        if pw * ph < MIN_PIXELS:
            pw = max(pw, MIN_SIDE)
            ph = max(ph, MIN_SIDE)
    resized = pil.resize((cw, ch), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (pw, ph), color=(127, 127, 127))
    ox = (pw - cw) // 2
    oy = (ph - ch) // 2
    canvas.paste(resized, (ox, oy))
    return PreparedImage(
        image=canvas,
        orig_size=(w0, h0),
        content_rect=(ox, oy, cw, ch),
    )


# ---------------------------------------------------------------------------
# Answer readers
# ---------------------------------------------------------------------------


def answer_probability(answer: Any) -> Optional[float]:
    if not isinstance(answer, dict):
        return None
    if answer.get("type") not in (None, "noul"):
        return None
    try:
        value = float(answer.get("noul"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return max(0.0, min(1.0, value))


def answer_choice(answer: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(answer, dict) or answer.get("type") not in (None, "choice"):
        return None
    choice = answer.get("choice")
    if choice is None:
        return None
    probs = answer.get("probabilities")
    if not isinstance(probs, dict):
        probs = {}
    try:
        confidence = float(answer.get("confidence"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        confidence = None
    return {
        "choice": str(choice),
        "probabilities": probs,
        "confidence": confidence,
    }


def answer_box(answer: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(answer, dict) or answer.get("type") not in (None, "box"):
        return None
    box = answer.get("box")
    if not isinstance(box, dict):
        return None
    try:
        conf = float(answer.get("confidence", 1.0))
    except (TypeError, ValueError):
        conf = 0.0
    return {"box": box, "confidence": max(0.0, min(1.0, conf))}


def _parse_count_label(raw: Any, max_count: int) -> Optional[int]:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = int(raw)
        return max(0, min(max_count, value))
    text = str(raw or "").strip().lower()
    if not text:
        return None
    if text in ("none", "no", "zero"):
        return 0
    match = re.search(r"\d+", text)
    if not match:
        return None
    return max(0, min(max_count, int(match.group(0))))


def answer_count(answer: Any, max_count: int = 5) -> Optional[Dict[str, Any]]:
    """Parse a count Choice answer into count and P(count > 0).

    The existence probability is derived from the choice probability mass on
    non-zero options when available, falling back to the answer confidence.
    """
    limit = max(1, int(max_count or 1))
    parsed = answer_choice(answer)
    if parsed is None:
        return None
    count = _parse_count_label(parsed.get("choice"), limit)
    if count is None:
        return None

    exists: Optional[float] = None
    probs = parsed.get("probabilities")
    if isinstance(probs, dict) and probs:
        total = 0.0
        positive = 0.0
        parsed_any = False
        for key, raw_value in probs.items():
            label_count = _parse_count_label(key, limit)
            if label_count is None:
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            value = max(0.0, min(1.0, value))
            parsed_any = True
            total += value
            if label_count > 0:
                positive += value
        if parsed_any and total > 0.0:
            exists = positive / total

    if exists is None:
        confidence = parsed.get("confidence")
        if confidence is not None:
            try:
                exists = float(confidence)
            except (TypeError, ValueError):
                exists = None
        if exists is None:
            exists = 1.0 if count > 0 else 0.0
    if not np.isfinite(exists):
        exists = 1.0 if count > 0 else 0.0

    return {
        "count": count,
        "exists_probability": max(0.0, min(1.0, float(exists))),
        "confidence": parsed.get("confidence"),
    }
