"""
color_filter.py — 스캔 페이지 이미지의 흑백 변환·회색조·컬러 대비 보정 (numpy + PyMuPDF만 사용)

원리
  1. 종이 배경 밝기 추정: 작은 블록 평균 -> 최대값 필터(글자 제거) -> 부드럽게 -> 원래 크기로 확대
  2. 픽셀 밝기를 배경으로 나눠 조명 얼룩·책등 그림자·누런 종이를 균일한 흰색으로 평탄화
  3. 모드별 처리
     - bw      : 평탄화한 밝기에 Otsu 문턱값 -> 1비트 흑백 (해상도가 낮으면 확대 후 이진화해 글자 테두리를 매끈하게)
     - gray    : 평탄화 + 검은점 조정 -> 회색조 JPEG
     - enhance : 컬러 유지, 같은 배율로 RGB를 평탄화 + 검은점 조정 -> 컬러 JPEG
  사진·컬러 화보가 넓게 차지하는 페이지는 망가지지 않도록 원본 그대로 둠.

이미지는 원본 PDF 안의 같은 이미지 객체를 그 자리에서 교체하므로, 페이지 안 위치·기존 OCR 텍스트 레이어는 그대로 유지됨.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import numpy as np
import pymupdf

COLOR_MODES = ("original", "bw", "gray", "enhance")
COLOR_MODE_LABELS = {
    "original": "원본 유지",
    "bw": "흑백",
    "gray": "회색조 + 대비 보정",
    "enhance": "컬러 유지 + 대비 보정",
}

_PAPER_WHITE = 245.0   # 배경으로 추정된 밝기를 이 값으로 맞춘 뒤, 이 값 이상은 완전한 흰색이 되도록 늘림
_WHITE_POINT = 230.0   # 평탄화 후 이 밝기 이상은 종이로 보고 완전한 흰색 처리 (종이 결·JPEG 노이즈 제거)
_GAMMA = 1.35          # 중간 톤을 어둡게 해 흐린 글자를 진하게
_JPEG_QUALITY = 85
_STRIP = 512           # 한 번에 처리하는 행 수 (메모리 사용량 제한)


# ---------------------------------------------------------------- 기본 연산

def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """(2r+1)x(2r+1) 평균 필터 (누적합, 가장자리 복제)"""
    if r <= 0:
        return a
    k = 2 * r + 1
    p = np.pad(a.astype(np.float64), r, mode="edge")
    c = np.cumsum(p, axis=0)
    c = np.vstack([np.zeros((1, c.shape[1])), c])
    rows = (c[k:] - c[:-k]) / k
    c = np.cumsum(rows, axis=1)
    c = np.hstack([np.zeros((c.shape[0], 1)), c])
    return ((c[:, k:] - c[:, :-k]) / k).astype(np.float32)


def _max_filter(a: np.ndarray, r: int) -> np.ndarray:
    """(2r+1)x(2r+1) 최대값 필터 (가로·세로 분리)"""
    if r <= 0:
        return a
    h, w = a.shape
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    out = p[:, 0:w].copy()
    for dx in range(1, 2 * r + 1):
        np.maximum(out, p[:, dx:dx + w], out=out)
    p = np.pad(out, ((r, r), (0, 0)), mode="edge")
    out = p[0:h].copy()
    for dy in range(1, 2 * r + 1):
        np.maximum(out, p[dy:dy + h], out=out)
    return out


def _resize_bilinear(small: np.ndarray, H: int, W: int, r0: int = 0, r1: Optional[int] = None) -> np.ndarray:
    """2D 배열을 (H, W)로 양선형 보간했을 때의 r0:r1 행만 계산 (픽셀 중심 정렬, 띠 단위 처리용)"""
    h, w = small.shape
    r1 = H if r1 is None else r1
    ys = (np.arange(r0, r1, dtype=np.float32) + 0.5) * (h / H) - 0.5
    xs = (np.arange(W, dtype=np.float32) + 0.5) * (w / W) - 0.5
    y0 = np.clip(np.floor(ys).astype(np.int64), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(np.int64), 0, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = np.clip(ys - y0, 0.0, 1.0)[:, None]
    wx = np.clip(xs - x0, 0.0, 1.0)[None, :]
    rows = small[y0].astype(np.float32) * (1.0 - wy) + small[y1].astype(np.float32) * wy
    return rows[:, x0] * (1.0 - wx) + rows[:, x1] * wx


def _block_mean(a: np.ndarray, block: int) -> np.ndarray:
    """block x block 평균으로 축소 (남는 가장자리는 버림, 최소 1x1)"""
    H, W = a.shape[:2]
    h = max(1, H // block)
    w = max(1, W // block)
    bh = min(block, H)
    bw = min(block, W)
    cut = a[:h * bh, :w * bw]
    if a.ndim == 2:
        return cut.reshape(h, bh, w, bw).mean(axis=(1, 3), dtype=np.float32)
    return cut.reshape(h, bh, w, bw, a.shape[2]).mean(axis=(1, 3), dtype=np.float32)


def _otsu(vals: np.ndarray) -> int:
    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128
    p = hist / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    return int(np.argmax(sigma_b))


# ---------------------------------------------------------------- 분석

def _background_small(small: np.ndarray) -> np.ndarray:
    """블록 평균 지도에서 글자를 지운 종이 배경 밝기 지도 (축소 크기). 원래 크기는 띠마다 _bg_rows로 확대."""
    # 블록 4~5개(약 0.1인치 x 4) 범위의 최대값이면 본문 글자 안쪽까지 종이 밝기로 채워짐
    return _box_blur(_max_filter(small, 4), 4)


def _bg_rows(bg_small: np.ndarray, H: int, W: int, r0: int, r1: int) -> np.ndarray:
    # 아주 어두운 곳(손가락·책등 바깥)에서 나눗셈이 폭주하지 않도록 하한
    return np.maximum(_resize_bilinear(bg_small, H, W, r0, r1), 40.0)


def _luma(rgb_rows: np.ndarray) -> np.ndarray:
    f = rgb_rows.astype(np.float32)
    return f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114


def _looks_like_photo(small_rgb: Optional[np.ndarray], small_L: np.ndarray) -> bool:
    """
    사진·화보·컬러 도판이 넓게 차지하는 페이지인지 (블록 평균 기준).
    본문 글자는 블록 평균으로 뭉개면 밝은 회색(약 200 이상)이 되지만, 사진은 넓은 영역이 중간·어두운 톤이거나 색이 있음.
    """
    h, w = small_L.shape
    my, mx = int(h * 0.08), int(w * 0.08)
    inner_L = small_L[my:h - my or None, mx:w - mx or None]
    if inner_L.size < 16:
        return False
    bg = _box_blur(_max_filter(small_L, 4), 4)[my:h - my or None, mx:w - mx or None]
    norm = inner_L / np.maximum(bg, 40.0) * 255.0
    dark_frac = float((norm < 150).mean())
    colorful_frac = 0.0
    if small_rgb is not None:
        inner = small_rgb[my:h - my or None, mx:w - mx or None]
        sat = inner.max(axis=2) - inner.min(axis=2)
        colorful_frac = float(((sat > 40) & (inner.min(axis=2) < 225)).mean())
    return dark_frac > 0.15 or colorful_frac > 0.15


# ---------------------------------------------------------------- 이미지 교체

def _write_bw_image(doc: pymupdf.Document, xref: int, black: np.ndarray) -> None:
    H, W = black.shape
    packed = np.packbits(~black, axis=1)  # DeviceGray 1비트: 1=흰색, 0=검정
    doc.update_object(
        xref,
        f"<</Type/XObject/Subtype/Image/Width {W}/Height {H}/ColorSpace/DeviceGray/BitsPerComponent 1>>",
    )
    doc.update_stream(xref, packed.tobytes(), compress=True)


def _write_jpeg_image(doc: pymupdf.Document, xref: int, arr: np.ndarray) -> None:
    H, W = arr.shape[:2]
    if arr.ndim == 2:
        cs, cs_name = pymupdf.csGRAY, "DeviceGray"
    else:
        cs, cs_name = pymupdf.csRGB, "DeviceRGB"
    pix = pymupdf.Pixmap(cs, W, H, np.ascontiguousarray(arr).tobytes(), False)
    jpg = pix.tobytes("jpeg", jpg_quality=_JPEG_QUALITY)
    doc.update_object(
        xref,
        f"<</Type/XObject/Subtype/Image/Width {W}/Height {H}/ColorSpace/{cs_name}/BitsPerComponent 8>>",
    )
    doc.update_stream(xref, jpg, compress=False)
    doc.xref_set_key(xref, "Filter", "/DCTDecode")  # update_stream(compress=False)는 Filter를 지우므로 다시 지정


def _process_image(doc: pymupdf.Document, xref: int, img_info: tuple, rect: pymupdf.Rect, mode: str) -> str:
    """반환: 'processed' | 'skipped_photo' | 'skipped'"""
    smask, bpc = img_info[1], img_info[4]
    if smask or bpc == 1:  # 투명 마스크가 있는 이미지, 이미 흑백(1비트)인 이미지는 건드리지 않음
        return "skipped"
    try:
        pix = pymupdf.Pixmap(doc, xref)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        if pix.colorspace is None or pix.colorspace.n not in (1, 3):
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    except Exception:
        return "skipped"
    W, H, n = pix.width, pix.height, pix.n
    if W < 50 or H < 50:
        return "skipped"
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(H, W, n)

    # 페이지 위 실제 해상도(dpi)
    long_pt = max(rect.width, rect.height)
    dpi = max(W, H) / max(1.0, long_pt / 72.0)
    if long_pt > 1300:
        # A3보다 큰 페이지 = 휴대폰 사진을 72dpi로 그대로 PDF로 만든 경우가 대부분 -> A4 크기 사진으로 보고 해상도 추정
        dpi = max(dpi, max(W, H) / 11.69)
    block = max(3, int(round(dpi / 40.0)))

    if n == 3:
        small_rgb = _block_mean(arr, block)
        small_L = small_rgb[..., 0] * 0.299 + small_rgb[..., 1] * 0.587 + small_rgb[..., 2] * 0.114
    else:
        small_rgb = None
        small_L = _block_mean(arr[..., 0], block)

    if _looks_like_photo(small_rgb, small_L):
        return "skipped_photo"

    bgL_small = _background_small(small_L)

    def norm_rows(r0: int, r1: int) -> np.ndarray:
        """r0:r1 행의 조명 평탄화 밝기 (종이 = 약 _PAPER_WHITE)"""
        L = _luma(arr[r0:r1]) if n == 3 else arr[r0:r1, :, 0].astype(np.float32)
        L *= _PAPER_WHITE
        L /= _bg_rows(bgL_small, H, W, r0, r1)
        return L

    # 메모리 절약: 큰 사진(1200만 화소 등)도 띠 단위로 처리
    strips = [(r0, min(H, r0 + _STRIP)) for r0 in range(0, H, _STRIP)]

    if mode == "bw":
        Ln = np.empty((H, W), dtype=np.uint8)
        for r0, r1 in strips:
            x = norm_rows(r0, r1)
            x *= 255.0 / _PAPER_WHITE
            np.clip(x, 0, 255, out=x)
            Ln[r0:r1] = x
        thr = _otsu(Ln[::2, ::2])
        thr = int(min(205, max(120, thr + 10)))  # 흐린 획이 끊기지 않도록 약간 밝은 쪽으로
        # 저해상도 스캔은 확대 후 이진화해야 글자 테두리가 계단처럼 깨지지 않음 (목표 약 300dpi, 최대 3배)
        factor = min(3.0, 300.0 / dpi) if dpi < 240 else 1.0
        factor = min(factor, math.sqrt(40e6 / float(W * H)))  # 확대 결과는 최대 약 4000만 화소
        if factor > 1.05:
            Ho, Wo = int(round(H * factor)), int(round(W * factor))
            black = np.empty((Ho, Wo), dtype=bool)
            for r0 in range(0, Ho, _STRIP):
                r1 = min(Ho, r0 + _STRIP)
                black[r0:r1] = _resize_bilinear(Ln, Ho, Wo, r0, r1) < thr
        else:
            black = Ln < thr
        del Ln
        # 외톨이 검은 점(종이 티끌) 제거
        hh, ww = black.shape
        nb = np.zeros((hh, ww), dtype=np.uint8)
        pb = np.pad(black, 1)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                nb += pb[dy:dy + hh, dx:dx + ww]
        del pb
        black &= nb >= 1
        _write_bw_image(doc, xref, black)
        return "processed"

    # gray / enhance: 종이 노이즈(약 230 이상)는 완전한 흰색으로, 글자는 검은점 조정 + 감마로 진하게
    sub = arr[::4, ::4]
    Ls = _luma(sub) if n == 3 else sub[..., 0].astype(np.float32)
    Ls *= _PAPER_WHITE / np.maximum(_resize_bilinear(bgL_small, Ls.shape[0], Ls.shape[1]), 40.0)
    bp = float(np.clip(np.percentile(Ls, 1.0) * 0.8, 0.0, 80.0))
    wp = _WHITE_POINT

    def tone(x: np.ndarray) -> np.ndarray:
        x -= bp
        x *= 1.0 / max(1.0, wp - bp)
        np.clip(x, 0.0, 1.0, out=x)
        np.power(x, _GAMMA, out=x)
        x *= 255.0
        return x

    if mode == "gray" or n == 1:  # 원본이 회색조면 enhance도 회색조로 출력
        out = np.empty((H, W), dtype=np.uint8)
        for r0, r1 in strips:
            out[r0:r1] = tone(norm_rows(r0, r1))
    else:
        # 채널별로 종이 배경을 따로 추정해 나누면 누런 종이·색 조명까지 중립 흰색으로 맞춰짐
        bg_c_small = [_background_small(small_rgb[..., c]) for c in range(3)]
        out = np.empty((H, W, 3), dtype=np.uint8)
        for r0, r1 in strips:
            for c in range(3):
                ch = arr[r0:r1, :, c].astype(np.float32)
                ch *= _PAPER_WHITE
                ch /= _bg_rows(bg_c_small[c], H, W, r0, r1)
                out[r0:r1, :, c] = tone(ch)
    _write_jpeg_image(doc, xref, out)
    return "processed"


def apply_color_mode(
    doc: pymupdf.Document,
    page_indices: Iterable[int],
    mode: str,
    verbose: bool = True,
) -> Dict[str, int]:
    """
    doc(메모리 상의 원본 문서) 안의 페이지 이미지들을 mode에 맞게 그 자리에서 교체.
    페이지 면적의 20% 이상을 차지하는 이미지만 처리 (작은 아이콘·도장 등은 그대로).
    """
    stats = {"processed": 0, "skipped_photo": 0, "skipped": 0, "no_image": 0}
    if mode == "original":
        return stats
    seen = set()
    pages = list(page_indices)
    for i, pno in enumerate(pages):
        page = doc[pno]
        page_area = abs(page.rect)
        found = False
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                rects = page.get_image_rects(xref)
            except Exception:
                rects = []
            if not rects:
                continue
            best = max(rects, key=lambda r: abs(r & page.rect))
            if abs(best & page.rect) < page_area * 0.20:
                continue
            found = True
            if xref in seen:
                continue
            seen.add(xref)
            stats[_process_image(doc, xref, img, best, mode)] += 1
        if not found:
            stats["no_image"] += 1
        if verbose and (i + 1) % 25 == 0:
            print(f"      색상 처리: {i + 1}/{len(pages)} 페이지")
    return stats
