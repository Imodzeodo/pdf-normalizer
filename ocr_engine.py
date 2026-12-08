"""
ocr_engine.py — macOS Apple Vision (우선) / Tesseract (폴백) OCR 엔진 및 투명 PDF 텍스트 레이어 삽입 모듈
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pymupdf

_VISION_AVAILABLE: Optional[bool] = None
_KOREA_FONT: Optional[pymupdf.Font] = None


def is_vision_available() -> bool:
    """macOS Apple Vision Framework 사용 가능 여부"""
    global _VISION_AVAILABLE
    if _VISION_AVAILABLE is not None:
        return _VISION_AVAILABLE
    if sys.platform != "darwin":
        _VISION_AVAILABLE = False
        return False
    try:
        import Vision  # noqa: F401
        import Quartz  # noqa: F401
        from Foundation import NSData  # noqa: F401
        _VISION_AVAILABLE = True
    except Exception:
        _VISION_AVAILABLE = False
    return _VISION_AVAILABLE


def is_tesseract_available() -> bool:
    """시스템 tesseract CLI 사용 가능 여부"""
    return shutil.which("tesseract") is not None


def get_ocr_backend() -> Optional[str]:
    """사용 가능한 최적 OCR 백엔드 이름 반환 ('apple-vision', 'tesseract', None)"""
    if is_vision_available():
        return "apple-vision"
    if is_tesseract_available():
        return "tesseract"
    return None


def has_sufficient_ink(page: pymupdf.Page, clip: Optional[pymupdf.Rect] = None) -> bool:
    """완전 백지 페이지인지 빠르게 판별 (백지에는 불필요한 OCR 생략)"""
    pix = page.get_pixmap(dpi=24, colorspace=pymupdf.csGRAY, clip=clip)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    h, w = arr.shape
    roi = arr[int(h * 0.04):max(1, int(h * 0.96)), int(w * 0.04):max(1, int(w * 0.96))]
    return float((roi < 185).mean()) > 0.0015


def _ocr_with_apple_vision(
    png_bytes: bytes,
    target_rect: pymupdf.Rect,
    langs: Sequence[str],
) -> List[Dict]:
    import Vision
    import Quartz
    from Foundation import NSData

    ns_data = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
    ci_img = Quartz.CIImage.imageWithData_(ns_data)
    if ci_img is None:
        return []

    handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(ci_img, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setRecognitionLanguages_(list(langs))
    req.setUsesLanguageCorrection_(True)

    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        return []

    results = req.results() or []
    w = target_rect.width
    h = target_rect.height
    x_off = target_rect.x0
    y_off = target_rect.y0

    lines: List[Dict] = []
    for obs in results:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        txt = str(cands[0].string()).strip()
        if not txt:
            continue
        bb = obs.boundingBox()
        # Vision 좌표계: 좌하단 원점 [0..1] -> PyMuPDF 좌표계: 좌상단 원점
        x0 = x_off + float(bb.origin.x) * w
        x1 = x_off + float(bb.origin.x + bb.size.width) * w
        y0 = y_off + (1.0 - float(bb.origin.y + bb.size.height)) * h
        y1 = y_off + (1.0 - float(bb.origin.y)) * h
        box_h = max(4.0, y1 - y0)
        n_ch = len(txt.replace(" ", ""))
        if n_ch == 0:
            continue
        est_fsize = box_h * 0.85
        lines.append({
            "text": txt,
            "n_chars": n_ch,
            "bbox": (x0, y0, x1, y1),
            "sizes": [est_fsize] * n_ch,
        })

    # 위->아래, 좌->우 읽기 순서 정렬
    lines.sort(key=lambda ln: (round(ln["bbox"][1] / 6.0), ln["bbox"][0]))
    return lines


def _map_lang_to_tesseract(langs: Sequence[str]) -> str:
    mapping = {
        "ko": "kor",
        "en": "eng",
        "ja": "jpn",
        "zh": "chi_sim",
        "fr": "fra",
        "de": "deu",
        "es": "spa",
    }
    res = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True)
    installed = set(res.stdout.splitlines()[1:]) if res.returncode == 0 else {"eng"}
    selected = []
    for code in langs:
        prefix = code.split("-")[0].lower()
        t_code = mapping.get(prefix, prefix)
        if t_code in installed and t_code not in selected:
            selected.append(t_code)
    if not selected:
        selected = ["eng"] if "eng" in installed else list(installed)[:1]
    return "+".join(selected)


def _ocr_with_tesseract(
    png_bytes: bytes,
    img_w: int,
    img_h: int,
    target_rect: pymupdf.Rect,
    langs: Sequence[str],
) -> List[Dict]:
    lang_str = _map_lang_to_tesseract(langs)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png_bytes)
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            ["tesseract", str(tmp_path), "stdout", "-l", lang_str, "--psm", "3", "tsv"],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    if res.returncode != 0:
        return []

    sx = target_rect.width / max(1, img_w)
    sy = target_rect.height / max(1, img_h)

    grouped: Dict[Tuple[str, str, str], List[dict]] = {}
    for row in res.stdout.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12:
            continue
        txt = parts[11].strip()
        if not txt:
            continue
        try:
            conf = float(parts[10])
            left, top, width, height = int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])
        except ValueError:
            continue
        if conf < 20 or width <= 0 or height <= 0:
            continue
        key = (parts[2], parts[3], parts[4])  # block, par, line
        grouped.setdefault(key, []).append({
            "text": txt,
            "x0": target_rect.x0 + left * sx,
            "y0": target_rect.y0 + top * sy,
            "x1": target_rect.x0 + (left + width) * sx,
            "y1": target_rect.y0 + (top + height) * sy,
        })

    lines: List[Dict] = []
    for words in grouped.values():
        words.sort(key=lambda item: item["x0"])
        ltext = " ".join(w["text"] for w in words).strip()
        n_ch = len(ltext.replace(" ", ""))
        if n_ch == 0:
            continue
        x0 = min(w["x0"] for w in words)
        y0 = min(w["y0"] for w in words)
        x1 = max(w["x1"] for w in words)
        y1 = max(w["y1"] for w in words)
        est_fsize = max(4.0, (y1 - y0) * 0.85)
        lines.append({
            "text": ltext,
            "n_chars": n_ch,
            "bbox": (x0, y0, x1, y1),
            "sizes": [est_fsize] * n_ch,
        })
    lines.sort(key=lambda ln: (round(ln["bbox"][1] / 6.0), ln["bbox"][0]))
    return lines


def run_ocr_on_page(
    page: pymupdf.Page,
    clip: Optional[pymupdf.Rect] = None,
    dpi: int = 200,
    langs: Sequence[str] = ("ko-KR", "en-US"),
) -> List[Dict]:
    """페이지(또는 clip 영역)에 OCR을 수행하여 PyMuPDF 좌표계 기준 라인 리스트 반환"""
    backend = get_ocr_backend()
    if backend is None:
        return []

    target_rect = pymupdf.Rect(clip) if clip is not None else pymupdf.Rect(page.rect)
    if target_rect.width < 10 or target_rect.height < 10:
        return []

    pix = page.get_pixmap(dpi=dpi, clip=target_rect)
    png_bytes = pix.tobytes("png")

    if backend == "apple-vision":
        return _ocr_with_apple_vision(png_bytes, target_rect, langs)
    return _ocr_with_tesseract(png_bytes, pix.width, pix.height, target_rect, langs)


def transform_ocr_lines(
    ocr_lines: List[Dict],
    src_clip: pymupdf.Rect,
    dest_rect: pymupdf.Rect,
) -> List[Dict]:
    """
    회전(rotate=0) 없는 일반 페이지에서 원본 OCR 라인 좌표를
    src_clip -> dest_rect 변환에 맞춰 매핑 (재-OCR 없이 즉시 출력 페이지에 삽입용).
    """
    if src_clip.width <= 0 or src_clip.height <= 0:
        return []
    scale_x = dest_rect.width / src_clip.width
    scale_y = dest_rect.height / src_clip.height

    transformed: List[Dict] = []
    for ln in ocr_lines:
        x0, y0, x1, y1 = ln["bbox"]
        cx = (x0 + x1) / 2.0
        cy = (y0 + y1) / 2.0
        if not (src_clip.x0 <= cx <= src_clip.x1 and src_clip.y0 <= cy <= src_clip.y1):
            continue
        nx0 = dest_rect.x0 + max(0.0, x0 - src_clip.x0) * scale_x
        ny0 = dest_rect.y0 + max(0.0, y0 - src_clip.y0) * scale_y
        nx1 = dest_rect.x0 + min(src_clip.width, x1 - src_clip.x0) * scale_x
        ny1 = dest_rect.y0 + min(src_clip.height, y1 - src_clip.y0) * scale_y
        if nx1 <= nx0 + 1.0 or ny1 <= ny0 + 1.0:
            continue
        n_ch = ln["n_chars"]
        est_fsize = max(4.0, (ny1 - ny0) * 0.85)
        transformed.append({
            "text": ln["text"],
            "n_chars": n_ch,
            "bbox": (nx0, ny0, nx1, ny1),
            "sizes": [est_fsize] * n_ch,
        })
    return transformed


def embed_ocr_text_layer(page: pymupdf.Page, ocr_lines: List[Dict]) -> int:
    """
    출력 PDF 페이지에 검색·복사 가능한 투명(render_mode=3) 한글/영문 OCR 텍스트 레이어를 삽입.
    각 줄의 실제 폭을 morph 행렬로 bounding box에 정확히 맞춰 드래그 선택 정밀도를 높임.
    """
    global _KOREA_FONT
    if not ocr_lines:
        return 0

    if _KOREA_FONT is None:
        _KOREA_FONT = pymupdf.Font("korea")

    page.insert_font(fontname="korea", fontbuffer=_KOREA_FONT.buffer)

    inserted = 0
    for ln in ocr_lines:
        txt = ln["text"].strip()
        if not txt:
            continue
        x0, y0, x1, y1 = ln["bbox"]
        box_w = max(2.0, x1 - x0)
        box_h = max(4.0, y1 - y0)
        fsize = max(3.5, box_h * 0.85)

        tw = _KOREA_FONT.text_length(txt, fontsize=fsize)
        if tw <= 0:
            continue
        sx = box_w / tw
        # 극단적 왜곡 방지 (예: 1글자 박스 노이즈)
        sx = max(0.25, min(3.0, sx))

        baseline_y = y1 - box_h * 0.12
        pt = pymupdf.Point(x0, baseline_y)
        page.insert_text(
            pt,
            txt,
            fontname="korea",
            fontsize=fsize,
            render_mode=3,  # invisible searchable text
            morph=(pt, pymupdf.Matrix(sx, 1.0)),
        )
        inserted += 1
    return inserted
