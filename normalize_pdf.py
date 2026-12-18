#!/usr/bin/env python3
"""
normalize_pdf.py — 스캔 도서(vFlat 등) PDF 페이지 크기·배율(글자 크기)·여백 통일 및 양면 분할 CLI 도구

주요 기능:
  1. 90도 회전 페이지 자동 감지 및 정방향 회전
  2. 양면(스프레드) 스캔 페이지 자동 감지 및 2페이지 분할
  3. 손가락·책 두께(책등 경계선)·검은 외곽 테두리 자동 제거
  4. 전체 페이지의 본문 글자 크기(확대/축소 비율) 및 가로 정렬 통일
  5. A4 세로 등 지정 규격으로 페이지 크기 완전 통일
  6. 원본 이미지 재압축 없이 무손실 변환 + 기존 OCR 텍스트 레이어 보존
  7. 사진 파일(jpg·png·heic 등)·사진 폴더 입력: 사진 속 종이를 찾아 반듯하게 펴서 PDF로

사용 예:
  python3 normalize_pdf.py input.pdf
  python3 normalize_pdf.py input.pdf -o output.pdf --page-size a4 --split-spreads
  python3 normalize_pdf.py input.pdf --dry-run
  python3 normalize_pdf.py photo1.jpg photo2.jpg
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pymupdf

from color_filter import COLOR_MODE_LABELS, COLOR_MODES, apply_color_mode
from photo_doc import IMAGE_EXTS, flatten_photo_pages, images_to_pdf
from text_export import default_txt_note, txt_path_for, write_text_file
from ocr_engine import (
    detect_rotation_tesseract,
    embed_ocr_text_layer,
    get_ocr_backend,
    has_sufficient_ink,
    ocr_lines_look_unreliable,
    run_ocr_on_page,
    transform_ocr_lines,
)


PAGE_SIZES_PT = {
    "a4": (595.28, 841.89),
    "letter": (612.0, 792.0),
    "b5": (498.90, 708.66),
    "a5": (419.53, 595.28),
}

MM_TO_PT = 72.0 / 25.4

# 페이지 배치 방식
LAYOUT_MODES = ("normalize", "rotate", "keep")
LAYOUT_LABELS = {
    "normalize": "전체 정리",
    "rotate": "회전만 바로잡기",
    "keep": "그대로 두기",
}


class UserInputError(ValueError):
    """잘못된 옵션·입력 파일 등 사용자에게 짧은 메시지로 알려야 하는 오류"""


@dataclass
class TextMetrics:
    """특정 영역(서브페이지) 내 OCR 텍스트 분석 결과"""
    n_chars: int
    n_lines: int
    n_long_lines: int
    col_x0: float
    col_x1: float
    body_w: float
    content_bbox: Optional[Tuple[float, float, float, float]]  # (x0, y0, x1, y1) 노이즈 제외 전체 텍스트
    main_bbox: Optional[Tuple[float, float, float, float]]     # 하단 쪽번호 제외 주 본문 영역
    med_font_size: float


@dataclass
class PageAction:
    """출력 페이지 1장을 만들기 위한 변환 계획"""
    src_page: int          # 1-based 원본 페이지 번호
    part: str              # "full", "left", "right"
    rotate: int            # show_pdf_page rotate (0, 90, 180, 270; PyMuPDF는 반시계 기준, 270=시계90)
    clip_rect: Tuple[float, float, float, float]   # 원본 페이지 좌표계 기준 clip
    dest_rect: Tuple[float, float, float, float]   # 출력 A4 페이지 좌표계 기준 배치 영역
    scale: float
    reason: str
    body_w_before: float
    body_w_after: float
    ocr_embed: bool = False
    strip_old_text: bool = False
    out_size: Optional[Tuple[float, float]] = None  # None이면 지정 용지(A4 등), 아니면 이 크기(pt)로 출력


def page_has_existing_text(page: pymupdf.Page, min_chars: int = 5) -> bool:
    """페이지에 기존 텍스트/OCR 레이어가 충분히 존재하는지 확인"""
    txt = page.get_text().strip().replace(" ", "").replace("\n", "")
    return len(txt) >= min_chars


def get_lines_for_page(
    page: pymupdf.Page,
    sub_rect: pymupdf.Rect,
    precomputed_lines: Optional[List[dict]] = None,
) -> List[dict]:
    """precomputed_lines가 있으면 sub_rect 내부 것만 필터링, 없으면 PDF 텍스트에서 추출"""
    if precomputed_lines is not None:
        filtered = []
        for ln in precomputed_lines:
            x0, y0, x1, y1 = ln["bbox"]
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            if sub_rect.x0 <= cx <= sub_rect.x1 and sub_rect.y0 <= cy <= sub_rect.y1:
                filtered.append(ln)
        return filtered
    return extract_spans_in_rect(page, sub_rect)


def render_gray(page: pymupdf.Page, dpi: int = 60, clip: Optional[pymupdf.Rect] = None) -> np.ndarray:
    """페이지를 저해상도 그레이스케일 numpy 배열(H, W)로 렌더링"""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, clip=clip)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)


def is_color_cover_page(page: pymupdf.Page) -> bool:
    """풀 컬러 표지/화보 페이지인지 판별 (채도 및 비백색 면적 기준)"""
    pix = page.get_pixmap(dpi=24, colorspace=pymupdf.csRGB)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).astype(np.int16)
    # 채도가 있는 픽셀(RGB 채널 간 최대 차이 > 35) 비율
    sat = (arr.max(axis=2) - arr.min(axis=2)) > 35
    sat_ratio = float(sat.mean())
    # 어둡거나 색이 채워진 면적 비율
    non_white = (arr.min(axis=2) < 220).mean()
    return sat_ratio > 0.15 and float(non_white) > 0.35


def get_primary_image_rect(page: pymupdf.Page) -> pymupdf.Rect:
    """페이지 내 가장 큰 이미지의 사각형 반환 (없으면 page.rect)"""
    imgs = page.get_images(full=True)
    best_rect = None
    best_area = 0.0
    for im in imgs:
        for r in page.get_image_rects(im[0]):
            area = r.width * r.height
            if area > best_area:
                best_area = area
                best_rect = r
    if best_rect is None or best_area < page.rect.width * page.rect.height * 0.2:
        return pymupdf.Rect(page.rect)
    return best_rect & page.rect


def detect_180_rotation(
    page: pymupdf.Page,
    im_rect: pymupdf.Rect,
    footer_is_bottom: bool,
    precomputed_lines: Optional[List[dict]] = None,
) -> int:
    """
    180도 거꾸로 뒤집혀 스캔된 페이지를 자동 감지 (반환: 0 또는 180).
    문서 대부분이 하단 쪽번호 구조인데, 특정 페이지만 최상단(y < 10%)에
    쪽번호성 짧은 단독 줄이 있고 본문이 최하단 가까이 내려와 있으면 180도 회전으로 판정.
    """
    if not footer_is_bottom:
        return 0

    # 글줄 방향 정보(Apple Vision 결과 또는 기존 텍스트 레이어)가 충분하면 그것만 믿음:
    # Vision은 뒤집힌 글자도 읽고 방향을 (-1, 0)으로 알려주므로, 대부분 바로 읽히는 페이지는 뒤집힌 게 아님.
    # (아래 쪽번호 위치 규칙은 표지처럼 위에 숫자 줄이 있고 아래에 쪽번호가 없는 페이지를 뒤집는 오판이 있었음)
    counts, total = text_dir_counts(page, precomputed_lines)
    if total >= 20:
        return 180 if counts[180] / total >= 0.60 else 0

    raw_lines = get_lines_for_page(page, im_rect, precomputed_lines)
    if len(raw_lines) < 5:
        return 0

    h = im_rect.height
    y0_im = im_rect.y0

    top_lines = [ln for ln in raw_lines if (ln["bbox"][1] + ln["bbox"][3]) / 2.0 < y0_im + h * 0.10]
    bot_lines = [ln for ln in raw_lines if (ln["bbox"][1] + ln["bbox"][3]) / 2.0 > y0_im + h * 0.88]
    mid_lines = [
        ln for ln in raw_lines
        if y0_im + h * 0.10 <= (ln["bbox"][1] + ln["bbox"][3]) / 2.0 <= y0_im + h * 0.88
    ]

    if not top_lines or not mid_lines:
        return 0
    # 본문이 꽉 찬 페이지에만 적용 (표지·속표지·장 표지처럼 글이 적은 페이지는 판단 근거 부족)
    if sum(ln["n_chars"] for ln in mid_lines) < 150 or len(mid_lines) < 6:
        return 0

    has_top_folio = any(
        ln["n_chars"] <= 25 and any(ch.isdigit() for ch in ln["text"])
        for ln in top_lines
    )
    if not has_top_folio:
        return 0

    top_folio_max_y = max(ln["bbox"][3] for ln in top_lines)
    first_mid_y = min(ln["bbox"][1] for ln in mid_lines)
    gap_below_top = (first_mid_y - top_folio_max_y) / max(1.0, h)

    has_bot_folio = any(
        ln["n_chars"] <= 25 and any(ch.isdigit() for ch in ln["text"])
        for ln in bot_lines
    )
    if gap_below_top >= 0.04 and not has_bot_folio:
        return 180
    return 0


def count_line_peaks(proj: np.ndarray, min_val: float = 0.015, max_band_width: int = 32) -> int:
    """1D 잉크 투영 프로파일에서 글줄에 해당하는 주기적 봉우리(연속 구간) 개수를 셈"""
    if proj.size < 10:
        return 0
    # 배경 평균보다 뚜렷하게 어두운 구간만 글줄 후보로 간주
    thresh = max(min_val, float(np.median(proj)) + 0.012)
    active = proj > thresh
    peaks = 0
    in_run = False
    run_len = 0
    for v in active:
        if v:
            if not in_run:
                in_run = True
                run_len = 1
            else:
                run_len += 1
        else:
            if in_run:
                if 1 <= run_len <= max_band_width:
                    peaks += 1
                in_run = False
                run_len = 0
    if in_run and 1 <= run_len <= max_band_width:
        peaks += 1
    return peaks


def detect_spine_columns_mask(gray: np.ndarray, dark_thresh: int = 175) -> np.ndarray:
    """
    페이지 위에서 아래까지 끊어짐 없이 길게 관통하는 진짜 책등/테두리 세로선 열(column) 마스크 반환.
    90도 누워있는 본문 글줄은 글자/자모 사이 빈 틈으로 인해 최대 연속 검은 길이(max_run)가
    높이의 2~5%에 불과하지만, 책등/페이지 경계 세로선은 20% 이상 길게 연속됨.
    """
    h, w = gray.shape
    mid = gray[int(h * 0.05):max(1, int(h * 0.95)), :]
    mh = mid.shape[0]
    if mh < 20:
        return np.zeros(w, dtype=bool)

    dark_bool = mid < dark_thresh
    col_dark = (mid < 165).mean(axis=0)
    # 1차 후보: 어두운 픽셀 비율이 22% 이상인 열만 정밀 검사 (속도 최적화)
    cand_cols = np.where(col_dark > 0.22)[0]
    mask = np.zeros(w, dtype=bool)
    if len(cand_cols) == 0:
        return mask

    # 약간의 스캔 끊김(1~2px)은 허용하기 위해 세로 3px 윈도우로 부드럽게 연결한 뒤 최대 연속 길이 측정
    min_run = max(12, int(mh * 0.20))
    for c in cand_cols:
        col = dark_bool[:, c]
        # 1px 끊김 메우기: col[i] or (col[i-1] and col[i+1])
        filled = col.copy()
        if mh >= 3:
            filled[1:-1] |= (col[:-2] & col[2:])
        # 최대 연속 True 길이 계산
        padded = np.concatenate(([False], filled, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        max_run = int((ends - starts).max()) if len(starts) > 0 else 0
        if max_run >= min_run:
            mask[c] = True
    return mask


def _iter_line_dirs(
    page: pymupdf.Page,
    precomputed_lines: Optional[List[dict]] = None,
):
    """(글자 수, (dx, dy)) 쌍을 차례로 돌려줌. OCR 결과가 있으면 그 방향 정보를, 없으면 PDF 텍스트 레이어를 사용."""
    if precomputed_lines is not None:
        for ln in precomputed_lines:
            d = ln.get("dir")
            if d is not None:  # tesseract 결과에는 방향 정보가 없음
                yield ln["n_chars"], d
        return
    d = page.get_text("dict")
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            txt = "".join(s["text"] for s in l["spans"]).strip()
            yield len(txt.replace(" ", "")), l["dir"]


def detect_text_dir_rotation(
    page: pymupdf.Page,
    precomputed_lines: Optional[List[dict]] = None,
) -> int:
    """
    텍스트 줄 방향 벡터(dir)로 90/180/270도 회전을 즉시 감지.
    - 기존 텍스트 레이어가 있으면 PyMuPDF line['dir']
    - 이미지 전용 페이지는 Apple Vision OCR이 알려주는 글줄 방향(topLeft->topRight)
      (Vision은 누운/뒤집힌 글자도 읽어내므로 OCR 없는 PDF에서도 회전을 정확히 판정)
    PyMuPDF show_pdf_page(..., rotate=rot) 기준: 270=시계90, 90=반시계90, 180=뒤집기.
    """
    counts, total = text_dir_counts(page, precomputed_lines)
    if total < 20:
        return 0
    best_rot, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_rot == 0 or best_cnt / total < 0.60:
        return 0
    if best_rot in (90, 270):
        # 세로형 페이지를 눕히는 판정은 본문이 충분할 때만 (표지·속표지의 세로쓰기 제목 오판 방지)
        r = page.rect
        if r.height >= r.width and best_cnt < 150:
            return 0
    return best_rot


def text_dir_counts(
    page: pymupdf.Page,
    precomputed_lines: Optional[List[dict]] = None,
) -> Tuple[Dict[int, int], int]:
    """글줄 방향별 글자 수 집계 ({필요한 회전각: 글자 수}, 합계). 4글자 미만 줄은 제외."""
    counts = {0: 0, 90: 0, 180: 0, 270: 0}
    total = 0
    for n_ch, (dx, dy) in _iter_line_dirs(page, precomputed_lines):
        if n_ch < 4:
            continue
        if dx > 0.7:
            counts[0] += n_ch
        elif dx < -0.7:
            counts[180] += n_ch
        elif dy < -0.7:
            # 텍스트가 아래->위로 향함 (반시계 90도 누워있음 -> 시계 90도 = 270 회전 필요)
            counts[270] += n_ch
        elif dy > 0.7:
            # 텍스트가 위->아래로 향함 (시계 90도 누워있음 -> 반시계 90도 = 90 회전 필요)
            counts[90] += n_ch
        else:
            continue
        total += n_ch
    return counts, total


def orientation_from_lines(page: pymupdf.Page, lines: List[dict]) -> Optional[int]:
    """
    Apple Vision 결과의 글줄 방향으로 필요한 회전각 판정. 글자가 너무 적으면 None(다른 방법으로 판정).
    """
    counts, total = text_dir_counts(page, lines)
    if total < 20:
        return None
    best, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best == 0 or best_cnt / total < 0.60:
        return 0
    if best in (90, 270) and page.rect.height >= page.rect.width * 1.25 and best_cnt < 150:
        # 확실히 세로로 긴 페이지를 눕히는 건 본문이 충분할 때만 (표지·속표지의 세로쓰기 제목 오판 방지)
        return 0
    return best


def text_layer_looks_garbled(page: pymupdf.Page) -> bool:
    """
    기존 텍스트 레이어가 누운·뒤집힌 글자를 억지로 읽은 엉터리인지 대략 판단 (tesseract 경로용).
    1~2글자짜리 줄이 많거나, 한글·영문·숫자·일반 문장부호가 아닌 글자(한자 오인식 등)가 많으면 의심.
    """
    lines = [ln for ln in page.get_text().split("\n") if ln.strip()]
    if len(lines) < 5:
        return False
    short = sum(1 for ln in lines if len(ln.replace(" ", "")) <= 2) / len(lines)
    chars = [ch for ch in "".join(lines) if not ch.isspace()]
    if not chars:
        return False
    ok_punct = set(".,:;!?\"'()[]-–—·…‘’“”/%&*~<>「」『』《》〈〉")
    normal = sum(
        1 for ch in chars
        if ("\uac00" <= ch <= "\ud7a3") or ch.isascii() and (ch.isalnum() or ch in ok_punct) or ch in ok_punct
    )
    return short > 0.40 or normal / len(chars) < 0.80


def detect_90_rotation(
    page: pymupdf.Page,
    ref_aspect: float = 0.66,
    precomputed_lines: Optional[List[dict]] = None,
) -> int:
    """
    페이지가 90도(또는 텍스트 방향상 180도) 회전되어 누워 있는지 감지.
    OCR 텍스트가 없는 순수 이미지 PDF(윈도우 등), ABBYY 오인식으로 글자가 깨진 회전 페이지,
    글줄이 적은 챕터 표지/일러스트 회전 페이지까지 모두 정확히 감지.
    반환값은 PyMuPDF show_pdf_page()의 rotate 인자 (0, 90=반시계90, 180, 270=시계90).
    """
    # 1) PDF 자체 텍스트 방향 벡터(line['dir'])가 명확하면 가로/세로 무관 즉시 판정
    dir_rot = detect_text_dir_rotation(page, precomputed_lines)
    if dir_rot != 0:
        return dir_rot

    im_r = get_primary_image_rect(page)
    r = page.rect
    if r.width <= r.height and im_r.width <= im_r.height:
        return 0

    aspect = im_r.width / max(1.0, im_r.height)
    tm = analyze_text_metrics(page, im_r, precomputed_lines=precomputed_lines)

    # OCR이 회전된 글자를 억지로 읽어 1~2글자씩 깨져 있는 상태인지 판별
    # (예: ABBYY가 90도 누운 한글을 '표\n쯓\n8\n|\nII...'처럼 1~2글자 줄들로 깨뜨린 경우)
    avg_chars_per_line = (tm.n_chars / max(1, tm.n_lines)) if tm.n_lines > 0 else 0.0
    is_garbled_ocr = (tm.n_chars > 0 and tm.n_chars < 120 and avg_chars_per_line < 3.5)

    text_cx = im_r.x0 + im_r.width * 0.5
    rotated_detected = False

    if tm.n_chars >= 40 and not is_garbled_ocr and tm.content_bbox is not None:
        # 정상 OCR 텍스트가 있는 경우: 순수 텍스트 영역 내부에서 가로/세로 글줄 투영 비교
        tx0, ty0, tx1, ty1 = tm.content_bbox
        text_cx = (tx0 + tx1) / 2.0
        pad = 8.0
        text_roi_rect = pymupdf.Rect(
            max(im_r.x0, tx0 - pad),
            max(im_r.y0, ty0 - pad),
            min(im_r.x1, tx1 + pad),
            min(im_r.y1, ty1 + pad),
        )
        if text_roi_rect.width >= 30 and text_roi_rect.height >= 30:
            gray = render_gray(page, dpi=48, clip=text_roi_rect)
            roi = (gray < 185).astype(np.float32)
            if roi.mean() >= 0.005:
                h_diff = float(np.var(np.diff(roi.mean(axis=1))))
                v_diff = float(np.var(np.diff(roi.mean(axis=0))))
                if v_diff / (h_diff + 1e-12) >= 3.0:
                    rotated_detected = True
    else:
        # OCR이 없거나, 극소수이거나, 90도 회전으로 OCR이 깨진 페이지 -> 이미지 기반 정밀 판정
        gray = render_gray(page, dpi=48, clip=im_r)
        gh, gw = gray.shape
        if gh >= 40 and gw >= 40:
            spine_mask = detect_spine_columns_mask(gray)
            dilated_spine = spine_mask.copy()
            for shift in range(1, 5):
                dilated_spine[shift:] |= spine_mask[:-shift]
                dilated_spine[:-shift] |= spine_mask[shift:]

            bin_img = (gray < 180).astype(np.float32)
            bin_img[:, dilated_spine] = 0.0
            roi = bin_img[int(gh * 0.08):int(gh * 0.92), int(gw * 0.08):int(gw * 0.92)]

            if roi.mean() >= 0.002:
                h_proj = roi.mean(axis=1)
                v_proj = roi.mean(axis=0)
                h_diff = float(np.var(np.diff(h_proj)))
                v_diff = float(np.var(np.diff(v_proj)))
                ratio = v_diff / (h_diff + 1e-12)
                v_peaks = count_line_peaks(v_proj)
                h_peaks = count_line_peaks(h_proj)

                col_sum = roi.sum(axis=0)
                if col_sum.sum() > 0:
                    cx_norm = 0.08 + 0.84 * float((np.arange(len(col_sum)) * col_sum).sum() / col_sum.sum()) / max(1, len(col_sum))
                    text_cx = im_r.x0 + im_r.width * cx_norm

                has_inner_v_spine = bool(spine_mask[int(gw * 0.06):int(gw * 0.94)].any())

                # (a) 세로 본문 글줄이 4줄 이상 명확하게 서 있는 경우 (일반 90도 회전 본문 페이지)
                #     단, 좌/우 안쪽에 세로 책등선이 있는 손가락+빈 페이지는 회전 오탐 방지
                if not has_inner_v_spine and aspect >= 1.20 and ratio >= 2.2 and v_peaks >= 4 and v_peaks > h_peaks:
                    rotated_detected = True
                else:
                    # (b) 챕터 표지/일러스트처럼 글줄이 적지만(1~3줄), 페이지 자체의 종횡비가
                    #     단면 페이지의 90도 회전 비율(1 / ref_aspect)과 일치하고
                    #     좌우 책등 세로선이 없으며 양면 스프레드도 아닌 경우!
                    expected_rot_aspect = 1.0 / max(0.45, min(0.85, ref_aspect))
                    is_rotated_aspect = (aspect >= max(1.30, expected_rot_aspect * 0.86))
                    if is_rotated_aspect and not has_inner_v_spine:
                        # 양면 스프레드가 아닌지 확인
                        if detect_spread_split_x(page, im_r, ref_aspect, precomputed_lines=precomputed_lines) is None:
                            # OCR이 깨졌거나 없으면서, 세로 글줄/그래픽 변동이 있거나 상하단에 가로 경계선이 있는 경우
                            if is_garbled_ocr or tm.n_chars == 0:
                                if ratio >= 0.8 or v_peaks >= 1:
                                    rotated_detected = True

    if not rotated_detected:
        return 0

    # 90도 회전 확정! 시계 90도(270) vs 반시계 90도(90) 결정:
    full_gray = render_gray(page, dpi=36, clip=im_r)
    fh, _ = full_gray.shape
    top_dark = float((full_gray[:max(1, int(fh * 0.08)), :] < 170).mean())
    bot_dark = float((full_gray[int(fh * 0.92):, :] < 170).mean())
    if top_dark > bot_dark * 2.5 and top_dark > 0.05 and text_cx < im_r.x0 + im_r.width * 0.4:
        return 90
    return 270


def extract_spans_in_rect(
    page: pymupdf.Page,
    sub_rect: pymupdf.Rect,
) -> List[dict]:
    """sub_rect 내부에 중심이 포함되는 모든 비공백 OCR 스팬 추출"""
    d = page.get_text("dict", clip=sub_rect)
    spans = []
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            line_spans = []
            for s in l["spans"]:
                t = s["text"].strip()
                if not t:
                    continue
                bx = s["bbox"]
                cx = (bx[0] + bx[2]) / 2.0
                cy = (bx[1] + bx[3]) / 2.0
                if sub_rect.x0 <= cx <= sub_rect.x1 and sub_rect.y0 <= cy <= sub_rect.y1:
                    line_spans.append({
                        "text": t,
                        "bbox": bx,
                        "size": s["size"],
                    })
            if line_spans:
                lx0 = min(s["bbox"][0] for s in line_spans)
                ly0 = min(s["bbox"][1] for s in line_spans)
                lx1 = max(s["bbox"][2] for s in line_spans)
                ly1 = max(s["bbox"][3] for s in line_spans)
                ltext = " ".join(s["text"] for s in line_spans)
                n_ch = sum(len(s["text"].replace(" ", "")) for s in line_spans)
                spans.append({
                    "text": ltext,
                    "n_chars": n_ch,
                    "bbox": (lx0, ly0, lx1, ly1),
                    "sizes": [s["size"] for s in line_spans for _ in range(len(s["text"].replace(" ", "")))],
                })
    return spans


def filter_noise_lines(lines: List[dict], sub_rect: pymupdf.Rect) -> List[dict]:
    """
    손가락·책등 영역에 오인식된 소수의 고립 OCR 노이즈 라인을 제거하고
    주 본문 클러스터 + 하단 쪽번호/러닝헤드 라인만 남김.
    """
    if not lines:
        return []

    sub_w = sub_rect.width
    # x구간 투영으로 1D 클러스터링 (겹치거나 gap <= sub_w * 0.14이면 같은 클러스터)
    sorted_lines = sorted(lines, key=lambda l: l["bbox"][0])
    clusters: List[List[dict]] = []
    gap_thresh = sub_w * 0.14

    for ln in sorted_lines:
        x0, _, x1, _ = ln["bbox"]
        if not clusters:
            clusters.append([ln])
            continue
        cur_max_x = max(item["bbox"][2] for item in clusters[-1])
        if x0 <= cur_max_x + gap_thresh:
            clusters[-1].append(ln)
        else:
            clusters.append([ln])

    if len(clusters) == 1:
        return lines

    # 글자 수가 가장 많은 주 클러스터 선택
    clusters.sort(key=lambda cl: sum(item["n_chars"] for item in cl), reverse=True)
    main_cluster = clusters[0]
    main_chars = sum(item["n_chars"] for item in main_cluster)
    main_x0 = min(item["bbox"][0] for item in main_cluster)
    main_x1 = max(item["bbox"][2] for item in main_cluster)

    kept = list(main_cluster)
    for cl in clusters[1:]:
        cl_chars = sum(item["n_chars"] for item in cl)
        cl_x0 = min(item["bbox"][0] for item in cl)
        cl_x1 = max(item["bbox"][2] for item in cl)
        # 보조 클러스터가 전체의 12% 이상이면(예: 2단 조판, 목차 등) 유지
        if cl_chars >= max(30, main_chars * 0.12):
            kept.extend(cl)
        else:
            # 하단 쪽번호/러닝헤드처럼 주 클러스터 근처에 있으면 유지
            cl_y0 = min(item["bbox"][1] for item in cl)
            near_x = (cl_x1 >= main_x0 - sub_w * 0.12) and (cl_x0 <= main_x1 + sub_w * 0.12)
            in_footer = cl_y0 >= sub_rect.y0 + sub_rect.height * 0.80
            if near_x and in_footer:
                kept.extend(cl)
    return kept


def analyze_text_metrics(
    page: pymupdf.Page,
    sub_rect: pymupdf.Rect,
    precomputed_lines: Optional[List[dict]] = None,
) -> TextMetrics:
    """서브페이지 영역의 노이즈 제거된 본문 폭·콘텐츠 바운딩 박스 계산"""
    raw_lines = get_lines_for_page(page, sub_rect, precomputed_lines)
    lines = filter_noise_lines(raw_lines, sub_rect)
    if not lines:
        return TextMetrics(0, 0, 0, 0.0, 0.0, 0.0, None, None, 0.0)

    all_sizes = [sz for ln in lines for sz in ln["sizes"]]
    med_fs = float(statistics.median(all_sizes)) if all_sizes else 0.0
    n_chars = sum(ln["n_chars"] for ln in lines)

    all_x0 = min(ln["bbox"][0] for ln in lines)
    all_y0 = min(ln["bbox"][1] for ln in lines)
    all_x1 = max(ln["bbox"][2] for ln in lines)
    all_y1 = max(ln["bbox"][3] for ln in lines)
    content_bbox = (all_x0, all_y0, all_x1, all_y1)

    # 주 본문 라인(하단 쪽번호 제외, 8자 이상)
    footer_y = sub_rect.y0 + sub_rect.height * 0.88
    body_lines = [
        ln for ln in lines
        if ln["n_chars"] >= 8 and ln["bbox"][1] < footer_y
    ]
    if not body_lines:
        body_lines = [ln for ln in lines if ln["n_chars"] >= 4]

    if body_lines:
        mx0 = min(ln["bbox"][0] for ln in body_lines)
        my0 = min(ln["bbox"][1] for ln in body_lines)
        mx1 = max(ln["bbox"][2] for ln in body_lines)
        my1 = max(ln["bbox"][3] for ln in body_lines)
        main_bbox = (mx0, my0, mx1, my1)
    else:
        main_bbox = content_bbox

    # 풀폭 본문 줄들의 왼쪽 정렬선(15퍼센타일)과 오른쪽 정렬선(85퍼센타일)으로 정확한 본문 컬럼 폭 측정
    # 10자 이상 또는 페이지 내 최대 줄 폭의 65% 이상인 줄을 "긴 줄"로 분류
    max_lw = max((ln["bbox"][2] - ln["bbox"][0]) for ln in body_lines) if body_lines else 0.0
    long_lines = [
        ln for ln in body_lines
        if ln["n_chars"] >= 10 and (ln["bbox"][2] - ln["bbox"][0]) >= max_lw * 0.65
    ]

    if len(long_lines) >= 5:
        x0s = sorted(ln["bbox"][0] for ln in long_lines)
        x1s = sorted(ln["bbox"][2] for ln in long_lines)
        col_x0 = x0s[max(0, int(len(x0s) * 0.15))]
        col_x1 = x1s[min(len(x1s) - 1, int(len(x1s) * 0.85))]
        body_w = max(0.0, col_x1 - col_x0)
    elif long_lines:
        col_x0 = min(ln["bbox"][0] for ln in long_lines)
        col_x1 = max(ln["bbox"][2] for ln in long_lines)
        body_w = max(0.0, col_x1 - col_x0)
    else:
        col_x0, col_x1 = all_x0, all_x1
        body_w = max(0.0, col_x1 - col_x0)

    return TextMetrics(
        n_chars=n_chars,
        n_lines=len(lines),
        n_long_lines=len(long_lines),
        col_x0=col_x0,
        col_x1=col_x1,
        body_w=body_w,
        content_bbox=content_bbox,
        main_bbox=main_bbox,
        med_font_size=med_fs,
    )


def detect_spread_split_x(
    page: pymupdf.Page,
    im_rect: pymupdf.Rect,
    ref_aspect: float,
    precomputed_lines: Optional[List[dict]] = None,
    photo: bool = False,
) -> Optional[float]:
    """
    양면 스프레드 페이지인지 판별하고, 맞다면 분할 x좌표(페이지 좌표계)를 반환.
    아니면 None 반환.
    photo=True: 사진에서 종이를 찾아 손가락까지 정리한 페이지. 가로가 조금만 길어도(>= 1.0) 후보로 보되,
    보통 기준보다 좁으면 가운데 제본선 그림자가 뚜렷할 때만 분할 (2단 가로 문서를 자르지 않도록)
    """
    aspect = im_rect.width / max(1.0, im_rect.height)
    # 단면 가로 페이지(손가락 포함)는 보통 ~1.06-1.11, 양면 스프레드는 보통 >= 1.15
    normal_gate = max(1.13, ref_aspect * 1.70)
    if aspect < (1.0 if photo else normal_gate):
        return None
    need_spine = aspect < normal_gate

    mid_x = (im_rect.x0 + im_rect.x1) / 2.0
    raw_lines = get_lines_for_page(page, im_rect, precomputed_lines)

    if raw_lines:
        left_lines = [ln for ln in raw_lines if (ln["bbox"][0] + ln["bbox"][2]) / 2.0 < mid_x]
        right_lines = [ln for ln in raw_lines if (ln["bbox"][0] + ln["bbox"][2]) / 2.0 >= mid_x]
        left_chars = sum(ln["n_chars"] for ln in left_lines)
        right_chars = sum(ln["n_chars"] for ln in right_lines)
        total_chars = left_chars + right_chars

        # 양쪽 반페이지 모두 실질적인 텍스트가 존재해야 진짜 양면 스프레드
        if total_chars >= 120:
            if min(left_chars, right_chars) < max(60, total_chars * 0.20):
                return None

            # 중앙 35%~65% 범위에서 좌측 텍스트 끝과 우측 텍스트 시작 사이 골짜기 탐색
            search_lo = im_rect.x0 + im_rect.width * 0.35
            search_hi = im_rect.x0 + im_rect.width * 0.65

            # 중앙을 가로지르는 긴 줄이 전체의 15% 이상이면 양면이 아니라 넓은 단일 페이지(표 등)
            crossing = [
                ln for ln in raw_lines
                if ln["bbox"][0] < mid_x - im_rect.width * 0.05
                and ln["bbox"][2] > mid_x + im_rect.width * 0.05
                and ln["n_chars"] >= 10
            ]
            if len(crossing) >= max(3, len(raw_lines) * 0.15):
                return None

            left_edge = max((ln["bbox"][2] for ln in left_lines if ln["bbox"][2] < search_hi), default=search_lo)
            right_edge = min((ln["bbox"][0] for ln in right_lines if ln["bbox"][0] > search_lo), default=search_hi)

            if right_edge > left_edge:
                gutter_lo, gutter_hi = left_edge, right_edge
            else:
                gutter_lo, gutter_hi = search_lo, search_hi

            # 골짜기 안에서 제본선(세로로 가장 어두운 선)이 있으면 그 근처, 없으면 골짜기 중앙
            gray = render_gray(page, dpi=48, clip=im_rect)
            h, w = gray.shape
            c0 = max(0, int((gutter_lo - im_rect.x0) / im_rect.width * w))
            c1 = min(w - 1, int((gutter_hi - im_rect.x0) / im_rect.width * w))
            if c1 > c0 + 4:
                # 중앙 80% 높이에서 각 열의 평균 밝기 확인
                band = gray[int(h * 0.10):int(h * 0.90), c0:c1]
                col_mean = band.mean(axis=0)
                min_idx = int(np.argmin(col_mean))
                # 제본선 그림자가 뚜렷하면(주변보다 어두우면) 그 지점에서 분할, 아니면 골짜기 중앙
                if col_mean[min_idx] < np.median(col_mean) - 10:
                    split_col = c0 + min_idx
                    return im_rect.x0 + (split_col / w) * im_rect.width
            if need_spine:
                return None
            return (gutter_lo + gutter_hi) / 2.0

    # 텍스트가 거의 없는 순수 이미지 스프레드 (OCR 없는 윈도우 환경 포함)
    if need_spine and not photo:
        return None
    if aspect < (1.0 if photo else max(1.22, ref_aspect * 1.85)):
        return None
    gray = render_gray(page, dpi=48, clip=im_rect)
    h, w = gray.shape
    spine_mask = detect_spine_columns_mask(gray)
    bin_img = (gray < 180).astype(np.float32)
    bin_img[:, spine_mask] = 0.0
    roi = bin_img[int(h * 0.08):int(h * 0.92), :]
    # 세로 글줄 성향이 강하면 회전 페이지이지 양면이 아님
    h_diff = float(np.var(np.diff(roi.mean(axis=1))))
    v_diff = float(np.var(np.diff(roi.mean(axis=0))))
    if v_diff > h_diff * 1.5:
        return None
    # 좌·우 양쪽 반페이지 모두에 실제 가로 글줄(>= 4줄)과 뚜렷한 행 변동 에너지가 존재해야 진짜 양면 스프레드
    # (손가락·책등이 한쪽에 찍힌 단면 가로 페이지를 양면으로 오분할하는 것을 방지)
    left_roi = roi[:, int(w * 0.04):int(w * 0.46)]
    right_roi = roi[:, int(w * 0.54):int(w * 0.96)]
    left_hproj = left_roi.mean(axis=1)
    right_hproj = right_roi.mean(axis=1)
    left_peaks = count_line_peaks(left_hproj)
    right_peaks = count_line_peaks(right_hproj)
    left_hdiff = float(np.var(np.diff(left_hproj)))
    right_hdiff = float(np.var(np.diff(right_hproj)))
    min_hdiff = min(left_hdiff, right_hdiff)
    max_hdiff = max(left_hdiff, right_hdiff, 1e-12)
    if left_peaks >= 4 and right_peaks >= 4 and min_hdiff > 0.0005 and (min_hdiff / max_hdiff) >= 0.15:
        # 중앙 40%~60%에서 제본선 또는 가장 비어있는 열 탐색
        c0, c1 = int(w * 0.40), int(w * 0.60)
        band = gray[int(h * 0.10):int(h * 0.90), c0:c1]
        col_mean = band.mean(axis=0)
        min_idx = int(np.argmin(col_mean))
        if col_mean[min_idx] < np.median(col_mean) - 10:
            return im_rect.x0 + ((c0 + min_idx) / w) * im_rect.width
        if need_spine or aspect < max(1.22, ref_aspect * 1.85):
            return None
        return mid_x
    return None


def find_clean_paper_rect(
    page: pymupdf.Page,
    sub_rect: pymupdf.Rect,
    tm: TextMetrics,
    ref_aspect: float,
    is_cover: bool = False,
    crop_artifacts: bool = True,
) -> Tuple[pymupdf.Rect, str]:
    """
    서브페이지 영역에서 손가락·책 두께(책등 세로 경계선)·외곽 검은 스캔 테두리를
    제거한 순수 종이 직사각형(paper_rect)을 찾아 반환.
    """
    if not crop_artifacts or is_cover:
        return pymupdf.Rect(sub_rect), "no-crop"

    gray = render_gray(page, dpi=72, clip=sub_rect)
    h, w = gray.shape
    if h < 20 or w < 20:
        return pymupdf.Rect(sub_rect), "tiny"

    sx = sub_rect.width / w
    sy = sub_rect.height / h

    def pt_to_col(x_pt: float) -> int:
        return max(0, min(w - 1, int(round((x_pt - sub_rect.x0) / sx))))

    def pt_to_row(y_pt: float) -> int:
        return max(0, min(h - 1, int(round((y_pt - sub_rect.y0) / sy))))

    # 어두운 픽셀 비율 (각 열 / 각 행)
    # 상하 5% 제외하여 상하 끝 테두리 영향을 배제하고 세로 책등선만 정밀 탐지
    mid_band = gray[int(h * 0.05):int(h * 0.95), :]
    col_dark = (mid_band < 165).mean(axis=0)

    # 5등분 중 4구간 이상 길게 이어지는 진짜 책등/테두리 세로선만 판정 (본문 글줄 오인 방지)
    is_spine_col = detect_spine_columns_mask(gray, dark_thresh=175)

    aspect = sub_rect.width / max(1.0, sub_rect.height)
    notes = []

    # 텍스트(또는 OCR 없을 때는 이미지 잉크) 보호 영역 (절대 침범하면 안 되는 안전 구간)
    if tm.content_bbox is not None and tm.n_chars > 0:
        tx0_c = pt_to_col(tm.content_bbox[0])
        tx1_c = pt_to_col(tm.content_bbox[2])
        ty0_r = pt_to_row(tm.content_bbox[1])
        ty1_r = pt_to_row(tm.content_bbox[3])
        protect_x0 = max(0, tx0_c - int(10 / sx))
        protect_x1 = min(w - 1, tx1_c + int(10 / sx))
        protect_y0 = max(0, ty0_r - int(10 / sy))
        protect_y1 = min(h - 1, ty1_r + int(10 / sy))
    else:
        # OCR이 없는 순수 이미지 페이지: 책등 선을 제외한 실제 글줄 잉크 바운딩 박스를 보호
        clean_bin = (gray < 175).astype(np.float32)
        dilated_sp = is_spine_col.copy()
        for sh in range(1, max(3, int(w * 0.015))):
            dilated_sp[sh:] |= is_spine_col[:-sh]
            dilated_sp[:-sh] |= is_spine_col[sh:]
        clean_bin[:, dilated_sp] = 0.0
        # 외곽 4% 제외
        inner_bin = clean_bin[int(h * 0.04):int(h * 0.96), int(w * 0.04):int(w * 0.96)]
        row_ink = inner_bin.mean(axis=1)
        col_ink = inner_bin.mean(axis=0)
        ink_rows = np.where(row_ink > 0.012)[0]
        ink_cols = np.where(col_ink > 0.012)[0]
        if len(ink_cols) > 10 and len(ink_rows) > 10:
            # 책등 바깥쪽의 손가락 덩어리를 배제하기 위해 가장 큰 주 가로 클러스터(글줄 덩어리) 선택
            # 간단한 gap 분할 (폭의 8% 이상 빈 공간이면 분리)
            gap_c = max(8, int(w * 0.08))
            splits = np.where(np.diff(ink_cols) > gap_c)[0] + 1
            groups = np.split(ink_cols, splits)
            # 각 그룹 중 가로 글줄(행 방향 변동)이 가장 풍부한 그룹을 본문으로 선택
            best_g = max(
                groups,
                key=lambda g: (
                    count_line_peaks(inner_bin[:, g[0]:g[-1] + 1].mean(axis=1)),
                    float(inner_bin[:, g[0]:g[-1] + 1].sum()),
                ),
            )
            protect_x0 = max(0, int(w * 0.04) + int(best_g[0]) - int(10 / sx))
            protect_x1 = min(w - 1, int(w * 0.04) + int(best_g[-1]) + int(10 / sx))
            protect_y0 = max(0, int(h * 0.04) + int(ink_rows[0]) - int(10 / sy))
            protect_y1 = min(h - 1, int(h * 0.04) + int(ink_rows[-1]) + int(10 / sy))
        else:
            protect_x0 = int(w * 0.12)
            protect_x1 = int(w * 0.88)
            protect_y0 = int(h * 0.12)
            protect_y1 = int(h * 0.88)

    left_c = 0
    right_c = w - 1
    top_r = 0
    bot_r = h - 1

    # 1) 손가락·책 두께가 포함된 넓은 페이지(aspect > ref_aspect * 1.05)에서 강한 세로 책등선 제거
    #    일반 페이지에서도 외곽 12% 이내에 뚜렷한 책등/검은 띠가 있으면 제거
    max_side_scan = int(w * 0.55) if aspect > ref_aspect * 1.05 else int(w * 0.14)

    # 왼쪽에서 책등/테두리 세로선 탐색 (0 .. min(protect_x0, max_side_scan))
    left_limit = min(protect_x0, max_side_scan)
    if left_limit > 3:
        spine_indices = np.where(is_spine_col[:left_limit])[0]
        if len(spine_indices) > 0:
            # 가장 오른쪽(종이 안쪽에 가까운) 책등 경계선
            cut_c = int(spine_indices[-1]) + 1
            # 책등 경계선 바로 옆의 옅은 그림자(어두운 픽셀 비율 > 0.04)를 건너뛰어 깨끗한 흰 여백까지 이동
            shadow_limit = min(protect_x0, cut_c + int(w * 0.06))
            while cut_c < shadow_limit and col_dark[cut_c] > 0.03:
                cut_c += 1
            # 옅은 종이 겹침 선(gray < 215 비율 > 0.25)이 바로 옆에 하나 더 있으면(책 두께 여러 장) 그것도 통과
            if aspect > ref_aspect * 1.05:
                faint_dark = (mid_band < 215).mean(axis=0)
                faint_top = (mid_band[:mid_band.shape[0] // 2, :] < 215).mean(axis=0)
                faint_bot = (mid_band[mid_band.shape[0] // 2:, :] < 215).mean(axis=0)
                faint_spine = (faint_dark > 0.30) & (faint_top > 0.20) & (faint_bot > 0.20)
                extra_limit = min(protect_x0, cut_c + int(w * 0.10))
                extra_idx = np.where(faint_spine[cut_c:extra_limit])[0]
                if len(extra_idx) > 0:
                    cut_c = cut_c + int(extra_idx[-1]) + 2
                    # 한계값은 루프 전에 한 번만 계산 (루프 안에서 cut_c 기준으로 다시 계산하면 3% 제한이 무의미해짐)
                    faint_limit = min(protect_x0, cut_c + int(w * 0.03))
                    while cut_c < faint_limit and faint_dark[cut_c] > 0.08:
                        cut_c += 1
            if cut_c > left_c:
                left_c = cut_c
                notes.append(f"L-spine:{cut_c}/{w}")

    # 오른쪽에서 책등/테두리 세로선 탐색 (max(protect_x1, w - max_side_scan) .. w)
    right_start = max(protect_x1, w - max_side_scan)
    if right_start < w - 3:
        spine_indices = np.where(is_spine_col[right_start:])[0]
        if len(spine_indices) > 0:
            # 가장 왼쪽(종이 안쪽에 가까운) 책등 경계선
            cut_c = right_start + int(spine_indices[0]) - 1
            shadow_limit = max(protect_x1, cut_c - int(w * 0.06))
            while cut_c > shadow_limit and col_dark[cut_c] > 0.03:
                cut_c -= 1
            if aspect > ref_aspect * 1.05:
                faint_dark = (mid_band < 215).mean(axis=0)
                faint_top = (mid_band[:mid_band.shape[0] // 2, :] < 215).mean(axis=0)
                faint_bot = (mid_band[mid_band.shape[0] // 2:, :] < 215).mean(axis=0)
                faint_spine = (faint_dark > 0.30) & (faint_top > 0.20) & (faint_bot > 0.20)
                extra_start = max(protect_x1, cut_c - int(w * 0.10))
                extra_idx = np.where(faint_spine[extra_start:cut_c])[0]
                if len(extra_idx) > 0:
                    cut_c = extra_start + int(extra_idx[0]) - 2
                    faint_limit = max(protect_x1, cut_c - int(w * 0.03))
                    while cut_c > faint_limit and faint_dark[cut_c] > 0.08:
                        cut_c -= 1
            if cut_c < right_c:
                right_c = cut_c
                notes.append(f"R-spine:{w - cut_c}/{w}")

    # 2) 만약 여전히 aspect가 비정상적으로 넓다면(예: 책등선이 희미해서 못 잡힌 손가락 페이지),
    #    본문 텍스트가 충분하고(>= 80자, 정상 문장 줄) 자르려는 바깥쪽에 일러스트/그림이 없을 때만 트리밍
    cur_w = max(1, right_c - left_c)
    cur_aspect = (cur_w * sx) / max(1.0, sub_rect.height)
    avg_cpl = (tm.n_chars / max(1, tm.n_lines)) if tm.n_lines > 0 else 0.0
    if (
        cur_aspect > ref_aspect * 1.18
        and tm.content_bbox is not None
        and tm.n_chars >= 80
        and avg_cpl >= 5.0
    ):
        expected_w_c = int((sub_rect.height * ref_aspect) / sx)
        text_cx_c = (tx0_c + tx1_c) / 2.0
        cur_mid_c = (left_c + right_c) / 2.0
        if text_cx_c > cur_mid_c:
            new_left = min(protect_x0 - int(20 / sx), right_c - expected_w_c)
            if new_left > left_c:
                left_c = new_left
                notes.append("L-aspect-trim")
        else:
            new_right = max(protect_x1 + int(20 / sx), left_c + expected_w_c)
            if new_right < right_c:
                right_c = new_right
                notes.append("R-aspect-trim")

    # 3) 상·하·좌·우 최외곽(3% 이내) 검은 스캔 테두리 선 미세 제거
    inner_w = max(1, right_c - left_c)
    inner_gray = gray[:, left_c:right_c]
    row_dark = (inner_gray < 150).mean(axis=1)

    max_tb_trim = int(h * 0.035)
    # 상단 검은 테두리
    top_dark_idx = np.where(row_dark[:min(protect_y0, max_tb_trim)] > 0.08)[0]
    if len(top_dark_idx) > 0:
        top_r = int(top_dark_idx[-1]) + 2
        notes.append(f"T-edge:{top_r}")

    # 하단 검은 테두리
    bot_scan_start = max(protect_y1, h - max_tb_trim)
    if bot_scan_start < h:
        bot_dark_idx = np.where(row_dark[bot_scan_start:] > 0.08)[0]
        if len(bot_dark_idx) > 0:
            bot_r = bot_scan_start + int(bot_dark_idx[0]) - 2
            notes.append(f"B-edge:{h - bot_r}")

    # 좌우 최외곽 2.5% 검은 띠 미세 제거
    max_lr_edge = int(w * 0.025)
    l_edge_end = min(protect_x0, left_c + max_lr_edge)
    if l_edge_end > left_c:
        l_idx = np.where(col_dark[left_c:l_edge_end] > 0.08)[0]
        if len(l_idx) > 0:
            left_c = left_c + int(l_idx[-1]) + 2
    r_edge_start = max(protect_x1, right_c - max_lr_edge)
    if r_edge_start < right_c:
        r_idx = np.where(col_dark[r_edge_start:right_c] > 0.08)[0]
        if len(r_idx) > 0:
            right_c = r_edge_start + int(r_idx[0]) - 2

    # 안전 검증: 최소 크기 보장
    if right_c <= left_c + 20 or bot_r <= top_r + 20:
        return pymupdf.Rect(sub_rect), "fallback-full"

    paper_rect = pymupdf.Rect(
        sub_rect.x0 + left_c * sx,
        sub_rect.y0 + top_r * sy,
        sub_rect.x0 + right_c * sx,
        sub_rect.y0 + bot_r * sy,
    ) & sub_rect

    return paper_rect, (",".join(notes) if notes else "clean")


def compute_placement(
    paper_rect: pymupdf.Rect,
    tm: TextMetrics,
    out_w: float,
    out_h: float,
    min_margin_pt: float,
    target_body_w: float,
    ref_body_ratio: float,
    is_cover: bool,
    normalize_scale: bool,
) -> Tuple[pymupdf.Rect, pymupdf.Rect, float, str]:
    """
    paper_rect와 텍스트 메트릭을 바탕으로 최종 (clip_rect, dest_rect, scale, mode) 계산.
    모든 출력은 (out_w x out_h) A4 세로 규격 내에 정확히 배치됨.
    """
    pw = max(1.0, paper_rect.width)
    ph = max(1.0, paper_rect.height)

    # 표지 페이지: 여백 최소화로 A4 세로에 꽉 차게 배치
    if is_cover:
        m = min(6.0, min_margin_pt)
        avail_w = out_w - 2 * m
        avail_h = out_h - 2 * m
        scale = min(avail_w / pw, avail_h / ph)
        dw, dh = pw * scale, ph * scale
        dx0 = (out_w - dw) / 2.0
        dy0 = (out_h - dh) / 2.0
        return paper_rect, pymupdf.Rect(dx0, dy0, dx0 + dw, dy0 + dh), scale, "cover"

    # 기본 종이 맞춤 스케일 (A4 안전 여백 기준)
    avail_w = out_w - 2 * min_margin_pt
    avail_h = out_h - 2 * min_margin_pt
    paper_scale = min(avail_w / pw, avail_h / ph)

    # 본문 폭 기반 정밀 스케일 적용 대상 여부 판별
    body_ratio = tm.body_w / pw if pw > 0 else 0.0
    is_regular_body = (
        normalize_scale
        and tm.n_long_lines >= 6
        and tm.body_w > 50.0
        and tm.content_bbox is not None
        # 저자 소개 날개(p2)나 판권(p386)처럼 원래 좁은 특수 컬럼 제외
        and body_ratio >= ref_body_ratio * 0.72
        and body_ratio <= ref_body_ratio * 1.35
    )

    if not is_regular_body:
        # 비-본문 페이지 (빈 페이지, 쪽번호만 있는 페이지, 목차, 속표지, 저자소개, 판권 등)
        # paper_rect 자체를 A4 세로에 표준 종이 크기로 배치하여 배율 일관성 유지
        dw, dh = pw * paper_scale, ph * paper_scale
        dx0 = (out_w - dw) / 2.0
        dy0 = (out_h - dh) / 2.0
        return paper_rect, pymupdf.Rect(dx0, dy0, dx0 + dw, dy0 + dh), paper_scale, "paper-fit"

    # 일반 본문 페이지: 본문 폭을 target_body_w로 통일!
    desired_scale = target_body_w / tm.body_w
    # 과도한 확대/축소 방지를 위해 paper_scale 대비 [0.80, 1.25] 범위로 제한
    scale = max(paper_scale * 0.80, min(paper_scale * 1.25, desired_scale))

    cx0, cy0, cx1, cy1 = tm.content_bbox
    # 콘텐츠(텍스트+쪽번호+여유)가 A4 안전 여백을 절대 넘지 않도록 스케일 상한 클램핑
    pad_src = 16.0  # 원본 좌표계 기준 아이콘/밑줄 보호 여유
    safe_src_x0 = max(paper_rect.x0, cx0 - pad_src)
    safe_src_x1 = min(paper_rect.x1, cx1 + pad_src)
    safe_src_y0 = max(paper_rect.y0, cy0 - pad_src)
    safe_src_y1 = min(paper_rect.y1, cy1 + pad_src)

    req_w = max(1.0, safe_src_x1 - safe_src_x0)
    req_h = max(1.0, safe_src_y1 - safe_src_y0)
    max_content_scale = min(avail_w / req_w, avail_h / req_h)
    scale = min(scale, max_content_scale)

    # 가로 배치: 본문 컬럼의 중심 (col_x0 + col_x1)/2 를 A4 가로 정중앙(out_w/2)에 정렬!
    col_cx = (tm.col_x0 + tm.col_x1) / 2.0
    # paper_rect 전체를 scale로 배치했을 때의 가상 좌표
    v_x0 = out_w / 2.0 - (col_cx - paper_rect.x0) * scale
    v_x1 = v_x0 + pw * scale

    # 만약 paper_rect가 A4 좌/우 여백을 넘어가면, paper_rect의 clip을 A4 안전 영역까지만 부드럽게 잘라냄
    # (콘텐츠는 이미 avail_w 안에 들어오므로 흰 종이 여백만 잘림!)
    clip_x0 = paper_rect.x0
    clip_x1 = paper_rect.x1
    dest_x0 = v_x0
    dest_x1 = v_x1

    # 먼저 안전 콘텐츠 영역이 좌우 경계를 넘지 않도록 미세 이동 보정
    c_dest_x0 = dest_x0 + (safe_src_x0 - clip_x0) * scale
    c_dest_x1 = dest_x0 + (safe_src_x1 - clip_x0) * scale
    if c_dest_x0 < min_margin_pt:
        shift = min_margin_pt - c_dest_x0
        dest_x0 += shift
        dest_x1 += shift
    elif c_dest_x1 > out_w - min_margin_pt:
        shift = (out_w - min_margin_pt) - c_dest_x1
        dest_x0 += shift
        dest_x1 += shift

    # 종이 여백이 A4 바깥으로 삐져나가면 clip 트리밍
    if dest_x0 < 0.0:
        clip_x0 += (-dest_x0) / scale
        dest_x0 = 0.0
    if dest_x1 > out_w:
        clip_x1 -= (dest_x1 - out_w) / scale
        dest_x1 = out_w

    # 세로 배치:
    # 풀 페이지(콘텐츠 높이 >= 종이 높이의 65%)는 콘텐츠 중심을 A4 수직 중심에 맞춰 덜컹거림 제거,
    # 반쪽짜리(장 시작/끝 페이지)는 종이(paper_rect) 상단 비율을 유지하여 자연스러운 위치 보존!
    content_h_ratio = (cy1 - cy0) / ph
    if content_h_ratio >= 0.65:
        content_cy = (cy0 + cy1) / 2.0
        v_y0 = out_h / 2.0 - (content_cy - paper_rect.y0) * scale
    else:
        v_y0 = (out_h - ph * scale) / 2.0
    v_y1 = v_y0 + ph * scale

    clip_y0 = paper_rect.y0
    clip_y1 = paper_rect.y1
    dest_y0 = v_y0
    dest_y1 = v_y1

    # 안전 콘텐츠 영역이 상하 안전 여백 안에 들어오도록 미세 이동 보정
    c_dest_y0 = dest_y0 + (safe_src_y0 - clip_y0) * scale
    c_dest_y1 = dest_y0 + (safe_src_y1 - clip_y0) * scale
    if c_dest_y0 < min_margin_pt:
        shift = min_margin_pt - c_dest_y0
        dest_y0 += shift
        dest_y1 += shift
    elif c_dest_y1 > out_h - min_margin_pt:
        shift = (out_h - min_margin_pt) - c_dest_y1
        dest_y0 += shift
        dest_y1 += shift

    if dest_y0 < 0.0:
        clip_y0 += (-dest_y0) / scale
        dest_y0 = 0.0
    if dest_y1 > out_h:
        clip_y1 -= (dest_y1 - out_h) / scale
        dest_y1 = out_h

    final_clip = pymupdf.Rect(clip_x0, clip_y0, clip_x1, clip_y1)
    final_dest = pymupdf.Rect(dest_x0, dest_y0, dest_x1, dest_y1)
    return final_clip, final_dest, scale, "body-norm"


def parse_page_selection(spec: Optional[str], total: int) -> List[int]:
    """'1,6,40-45,127' 같은 페이지 범위 문자열을 0-based 인덱스 리스트로 변환 ('5-'=5쪽부터 끝까지, '-3'=처음부터 3쪽까지)"""
    if not spec:
        return list(range(total))
    indices = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                lo = int(a) if a.strip() else 1
                hi = int(b) if b.strip() else total
                if lo > hi:
                    lo, hi = hi, lo
                lo = max(1, lo)
                hi = min(total, hi)
                indices.extend(range(lo - 1, hi))
            else:
                p = int(part)
                if 1 <= p <= total:
                    indices.append(p - 1)
        except ValueError:
            raise UserInputError(f"--pages 형식이 잘못되었습니다: '{part}' (예: '1,6,40-45,127' 또는 '5-')") from None
    if not indices:
        raise UserInputError(f"--pages '{spec}'에 해당하는 페이지가 없습니다 (문서는 1~{total}쪽).")
    return sorted(set(indices))


def build_temp_rotated_doc(src_doc: pymupdf.Document, pno: int, rot: int) -> pymupdf.Document:
    """90도 회전된 페이지를 임시 단일 페이지 PDF로 생성하여 회전된 좌표계에서 분석 가능하게 함"""
    src_page = src_doc[pno]
    r = src_page.rect
    tmp = pymupdf.open()
    if rot in (90, 270):
        tp = tmp.new_page(width=r.height, height=r.width)
    else:
        tp = tmp.new_page(width=r.width, height=r.height)
    tp.show_pdf_page(tp.rect, src_doc, pno, rotate=rot)
    return tmp


def map_rotated_rect_to_orig(
    rot_rect: pymupdf.Rect,
    orig_rect: pymupdf.Rect,
    rot: int,
) -> pymupdf.Rect:
    """
    회전된 임시 페이지(build_temp_rotated_doc)의 사각형 rot_rect를
    원본 페이지 좌표계로 역변환.
    PyMuPDF show_pdf_page(..., rotate=rot)는 반시계 방향 회전.
    """
    W, H = orig_rect.width, orig_rect.height
    rx0, ry0, rx1, ry1 = rot_rect.x0, rot_rect.y0, rot_rect.x1, rot_rect.y1
    if rot == 0:
        return pymupdf.Rect(rot_rect)
    if rot == 270:
        # 시계 90도 회전 결과 (크기 H x W):
        # orig (x, y) -> rot (H - y, x)
        # 역변환: x = ry, y = H - rx
        ox0, ox1 = ry0, ry1
        oy0, oy1 = H - rx1, H - rx0
        return pymupdf.Rect(ox0, oy0, ox1, oy1) & orig_rect
    if rot == 90:
        # 반시계 90도 회전 결과 (크기 H x W):
        # orig (x, y) -> rot (y, W - x)
        # 역변환: x = W - ry, y = rx
        ox0, ox1 = W - ry1, W - ry0
        oy0, oy1 = rx0, rx1
        return pymupdf.Rect(ox0, oy0, ox1, oy1) & orig_rect
    if rot == 180:
        return pymupdf.Rect(W - rx1, H - ry1, W - rx0, H - ry0) & orig_rect
    return pymupdf.Rect(rot_rect)


def ocr_rotated_into_orig(
    src_doc: pymupdf.Document,
    pno: int,
    rot: int,
    dpi: int,
    langs: Sequence[str],
) -> List[dict]:
    """
    누운 페이지를 회전 상태로 OCR한 뒤, 결과 좌표를 원래(누운) 페이지 좌표로 되돌림.
    '그대로 두기'에서 tesseract처럼 누운 글자를 못 읽는 엔진을 쓸 때 사용. 글줄 방향(dir)도 원래 방향으로 지정.
    """
    tmp = build_temp_rotated_doc(src_doc, pno, rot)
    try:
        tp = tmp[0]
        lines = run_ocr_on_page(tp, dpi=dpi, langs=langs) if has_sufficient_ink(tp) else []
    finally:
        tmp.close()
    orig_rect = pymupdf.Rect(src_doc[pno].rect)
    # show_pdf_page rotate=rot로 세웠다면 원래 페이지에서 글줄은 이 방향으로 진행
    orig_dir = {270: (0.0, -1.0), 90: (0.0, 1.0), 180: (-1.0, 0.0)}.get(rot, (1.0, 0.0))

    def back(box):
        return tuple(map_rotated_rect_to_orig(pymupdf.Rect(box), orig_rect, rot))

    out = []
    for ln in lines:
        item = dict(ln)
        item["bbox"] = back(ln["bbox"])
        item["dir"] = orig_dir
        if ln.get("words"):
            item["words"] = [(t, back(b)) for t, b in ln["words"]]
        out.append(item)
    return out


def parse_rotate_overrides(spec: Optional[str]) -> dict:
    """'6:270,382:180' 형식의 수동 회전 지정 문자열 파싱 (1-based 페이지 -> 각도)"""
    result = {}
    if not spec:
        return result
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            p_str, deg_str = item.split(":", 1)
            page_no = int(p_str.strip())
            deg = int(deg_str.strip()) % 360
        except ValueError:
            raise UserInputError(f"--rotate-pages 형식이 잘못되었습니다: '{item}' (예: '6:270,382:180')") from None
        if deg not in (0, 90, 180, 270):
            raise UserInputError(f"--rotate-pages 각도는 0/90/180/270 중 하나여야 합니다: '{item}'")
        result[page_no] = deg
    return result


def copy_toc_remapped(
    src_doc: pymupdf.Document,
    out_doc: pymupdf.Document,
    action_src_pages: Sequence[int],
) -> int:
    """
    원본 목차를 출력 문서로 복사. 각 항목은 해당 원본 쪽에서 나온 첫 출력 쪽으로 연결하고,
    --pages로 빠진 쪽을 가리키는 항목은 생략. 생략으로 계층이 건너뛰지 않도록 레벨을 보정.
    반환: 복사된 항목 수
    """
    try:
        toc = src_doc.get_toc(simple=True)
    except Exception:
        return 0
    if not toc:
        return 0
    first_out: Dict[int, int] = {}
    for out_idx, sp in enumerate(action_src_pages):
        first_out.setdefault(sp, out_idx + 1)

    new_toc = []
    prev_level = 0
    for item in toc:
        level, title, page = item[0], item[1], item[2]
        if page not in first_out:
            continue
        level = max(1, min(level, prev_level + 1))
        new_toc.append([level, title, first_out[page]])
        prev_level = level
    if not new_toc:
        return 0
    try:
        out_doc.set_toc(new_toc)
    except Exception:
        return 0
    return len(new_toc)


def normalize_pdf(
    input_path: Path,
    output_path: Optional[Path],
    page_size: str = "a4",
    split_spreads: bool = True,
    auto_rotate: bool = True,
    crop_artifacts: bool = True,
    normalize_scale: bool = True,
    margin_mm: float = 8.0,
    target_text_width_ratio: float = 0.70,
    ocr_mode: str = "auto",
    ocr_lang: str = "ko-KR,en-US",
    ocr_dpi: int = 200,
    pages_spec: Optional[str] = None,
    rotate_overrides_spec: Optional[str] = None,
    dry_run: bool = False,
    report_path: Optional[Path] = None,
    verbose: bool = True,
    color_mode: str = "original",
    layout: str = "normalize",
    display_name: Optional[str] = None,
    photo_pages: Optional[Sequence[int]] = None,
) -> List[PageAction]:
    if layout not in LAYOUT_MODES:
        raise UserInputError(f"--layout 값은 {', '.join(LAYOUT_MODES)} 중 하나여야 합니다: '{layout}'")
    if layout == "keep":
        auto_rotate = False  # 그대로 두기: 자동 회전도 하지 않음 (--rotate-pages 수동 지정만 반영)
    if color_mode not in COLOR_MODES:
        raise UserInputError(f"--color 값은 {', '.join(COLOR_MODES)} 중 하나여야 합니다: '{color_mode}'")
    out_w, out_h = PAGE_SIZES_PT[page_size.lower()]
    min_margin_pt = margin_mm * MM_TO_PT
    target_body_w = out_w * target_text_width_ratio
    rotate_overrides = parse_rotate_overrides(rotate_overrides_spec)
    ocr_langs = [s.strip() for s in ocr_lang.split(",") if s.strip()] or ["ko-KR", "en-US"]
    ocr_backend = get_ocr_backend() if ocr_mode != "off" else None

    if ocr_mode != "off" and ocr_backend is None and verbose:
        print("경고: 사용 가능한 OCR 엔진(Apple Vision 또는 tesseract)이 없어 OCR을 건너뜁니다.", file=sys.stderr)

    if output_path is not None and not dry_run:
        same_file = output_path.resolve() == input_path.resolve()
        if not same_file and output_path.exists():
            try:
                same_file = os.path.samefile(output_path, input_path)
            except OSError:
                same_file = False
        if same_file:
            raise UserInputError("출력 경로가 입력 파일과 같습니다. 원본이 덮어써지지 않도록 다른 -o 경로를 지정하세요.")

    src_doc = pymupdf.open(str(input_path))
    if src_doc.needs_pass:
        src_doc.close()
        raise UserInputError("암호가 걸린 PDF입니다. 암호를 해제한 사본으로 다시 실행하세요.")
    total_pages = len(src_doc)
    try:
        selected_indices = parse_page_selection(pages_spec, total_pages)
    except UserInputError:
        src_doc.close()
        raise

    # 휴대폰 사진을 그대로 PDF로 만든 페이지: 사진 속 종이를 찾아 반듯하게 펴고 배경(책상 등)을 잘라냄
    if layout == "normalize" and crop_artifacts:
        flat_changed, selected_indices = flatten_photo_pages(src_doc, selected_indices, verbose=verbose)
        photo_set = set(photo_pages or ()) | set(flat_changed)
        total_pages = len(src_doc)
    else:
        photo_set = set()

    ocr_cache: Dict[int, List[dict]] = {}
    # 맥(Apple Vision)이면 OCR 모드와 무관하게 이미지 글줄 방향으로 회전 판정 (쪽당 약 0.2초)
    vision_orient = auto_rotate and layout != "keep" and get_ocr_backend() == "apple-vision"

    def get_page_ocr_if_needed(pno: int, page: pymupdf.Page, allow_ocr: bool = True) -> Tuple[Optional[List[dict]], bool, bool]:
        """
        반환: (precomputed_lines 또는 None, ocr_embed_needed, strip_old_text)
        - 기존 텍스트가 있고 ocr_mode == 'auto' -> (None, False, False) (기존 OCR 그대로 사용!)
        - 기존 텍스트가 없거나 ocr_mode == 'force' -> OCR 실행 후 캐싱
        """
        has_txt = page_has_existing_text(page)
        if ocr_mode == "off" or ocr_backend is None or not allow_ocr:
            return None, False, False
        if ocr_mode == "auto" and has_txt:
            return None, False, False

        if pno not in ocr_cache:
            if has_sufficient_ink(page):
                ocr_cache[pno] = run_ocr_on_page(page, dpi=ocr_dpi, langs=ocr_langs)
            else:
                ocr_cache[pno] = []
        strip_old = (ocr_mode == "force" and has_txt)
        return ocr_cache[pno], True, strip_old

    if verbose:
        ocr_desc = f"{ocr_mode} ({ocr_backend})" if ocr_backend else "off"
        print(f"[1/3] 문서 분석 중: {display_name or input_path.name} ({total_pages}p, OCR={ocr_desc})")

    # --- Pass 1: 세로 페이지 샘플링으로 기준 종횡비(ref_aspect), 본문/종이 비율, 쪽번호 위치 산출 ---
    portrait_aspects = []
    body_ratios = []
    bot_folio_hits = 0
    top_folio_hits = 0
    sample_step = 1 if total_pages <= 80 else max(1, total_pages // 80)

    ocr_sample_budget = 10
    ocr_samples_used = 0

    # 그대로 두기 모드는 자르기·배율 계산을 하지 않으므로 문서 전체 분석 생략
    for i in (range(0, total_pages, sample_step) if layout != "keep" else ()):
        p = src_doc[i]
        im_r = get_primary_image_rect(p)
        if im_r.width < im_r.height:
            asp = im_r.width / max(1.0, im_r.height)
            portrait_aspects.append(asp)
            if asp < 0.74:
                has_txt = page_has_existing_text(p)
                pre_lines = None
                if not has_txt and ocr_mode != "off" and ocr_backend is not None and ocr_samples_used < ocr_sample_budget:
                    if has_sufficient_ink(p, clip=im_r):
                        pre_lines, _, _ = get_page_ocr_if_needed(i, p, allow_ocr=True)
                        ocr_samples_used += 1
                elif has_txt:
                    pre_lines = None
                else:
                    continue

                tm = analyze_text_metrics(p, im_r, precomputed_lines=pre_lines)
                if tm.n_long_lines >= 6 and tm.body_w > 100:
                    body_ratios.append(tm.body_w / im_r.width)
                raw_lns = get_lines_for_page(p, im_r, pre_lines)
                if any(
                    ln["n_chars"] <= 25 and any(c.isdigit() for c in ln["text"])
                    and (ln["bbox"][1] + ln["bbox"][3]) / 2.0 > im_r.y0 + im_r.height * 0.88
                    for ln in raw_lns
                ):
                    bot_folio_hits += 1
                if any(
                    ln["n_chars"] <= 25 and any(c.isdigit() for c in ln["text"])
                    and (ln["bbox"][1] + ln["bbox"][3]) / 2.0 < im_r.y0 + im_r.height * 0.10
                    for ln in raw_lns
                ):
                    top_folio_hits += 1

    ref_aspect = float(statistics.median(portrait_aspects)) if portrait_aspects else (out_w / out_h)
    ref_body_ratio = float(statistics.median(body_ratios)) if body_ratios else 0.72
    footer_is_bottom = bot_folio_hits >= max(3, top_folio_hits * 3)

    if verbose and layout != "normalize":
        print(f"      배치 방식: {LAYOUT_LABELS[layout]} (페이지 크기·여백·배율은 원본 그대로)")
    elif verbose:
        print(
            f"      기준 단면 종횡비={ref_aspect:.3f}, "
            f"기준 본문/종이 폭 비율={ref_body_ratio:.3f}, "
            f"쪽번호 위치={'하단' if footer_is_bottom else '기타'}, "
            f"목표 용지={page_size.upper()} ({out_w:.1f}x{out_h:.1f}pt), "
            f"목표 본문 폭={target_body_w:.1f}pt"
        )

    # --- Pass 2: 각 페이지 분석 및 변환 계획 생성 ---
    if verbose:
        step_desc = {
            "normalize": "회전·분할·크롭·배율 계산",
            "rotate": "회전 확인·OCR",
            "keep": "OCR",
        }[layout]
        print(f"[2/3] 페이지별 {step_desc} 중 ({len(selected_indices)}페이지 대상)...")

    actions: List[PageAction] = []
    # actions[i]에 삽입할 OCR 라인과 그 라인 좌표계의 clip (Pass 3에서 재-OCR 없이 좌표만 변환해 재사용)
    embed_sources: List[Optional[Tuple[List[dict], pymupdf.Rect]]] = []
    stats = {
        "rotated": 0,
        "split": 0,
        "spine_cropped": 0,
        "body_norm": 0,
        "paper_fit": 0,
        "cover": 0,
        "ocr_applied": 0,
        "ocr_reused": 0,
        "kept": 0,
    }

    for idx_pos, pno in enumerate(selected_indices):
        src_page = src_doc[pno]
        orig_rect = pymupdf.Rect(src_page.rect)

        # (0) OCR 필요 여부 판정: 기존 텍스트가 있으면 재사용, 없으면(또는 force면) OCR 수행
        src_ocr_lines, needs_ocr_embed, strip_old_text = get_page_ocr_if_needed(pno, src_page)
        if needs_ocr_embed:
            stats["ocr_applied"] += 1
        elif page_has_existing_text(src_page):
            stats["ocr_reused"] += 1

        # (1) 회전 감지 (수동 오버라이드 우선 -> 이미지 글줄 방향 -> 90도 자동 감지 -> 180도 자동 감지)
        vision_rot = None
        if (pno + 1) not in rotate_overrides and vision_orient:
            # 맥: 기존 텍스트 레이어는 믿지 않고(ABBYY·vFlat이 뒤집히거나 누운 페이지를 엉터리로 읽어
            # 바른 방향 글자처럼 넣어둔 경우가 많음) Apple Vision으로 이미지 자체의 글줄 방향을 확인
            orient_lines = src_ocr_lines
            if orient_lines is not None:
                vision_rot = orientation_from_lines(src_page, orient_lines)
            elif has_sufficient_ink(src_page):
                # 빠르게: 페이지 가운데 띠만 저해상도로 읽음(쪽당 약 0.2초). 글자가 부족하면 전체 페이지,
                # 그래도 부족하면(작은 글씨 등) 해상도를 올려 한 번 더
                pr = src_page.rect
                center = pymupdf.Rect(
                    pr.x0 + pr.width * 0.25, pr.y0 + pr.height * 0.38,
                    pr.x0 + pr.width * 0.75, pr.y0 + pr.height * 0.62,
                )
                for probe_clip, probe_dpi in ((center, 100), (None, 100), (None, 150)):
                    vision_rot = orientation_from_lines(
                        src_page, run_ocr_on_page(src_page, clip=probe_clip, dpi=probe_dpi, langs=ocr_langs)
                    )
                    if vision_rot is not None:
                        break
        if (pno + 1) in rotate_overrides:
            rot = rotate_overrides[pno + 1]
        elif vision_rot is not None:
            rot = vision_rot
        elif auto_rotate:
            rot = detect_90_rotation(src_page, ref_aspect=ref_aspect, precomputed_lines=src_ocr_lines)
            if rot == 0 and orig_rect.height > orig_rect.width:
                rot = detect_180_rotation(
                    src_page,
                    get_primary_image_rect(src_page),
                    footer_is_bottom,
                    precomputed_lines=src_ocr_lines,
                )
            # tesseract(윈도우·리눅스)는 글줄 방향 정보를 주지 않으므로, 가로형 페이지이거나
            # 인식 신뢰도가 낮은 페이지(누움·뒤집힘 의심)는 4방향 인식 비교로 한 번 더 확인
            if rot in (90, 270) and ocr_backend == "tesseract":
                # 이미지 모양만으로는 시계/반시계 방향을 자주 틀리므로 4방향 인식 비교로 방향 확정
                rot = detect_rotation_tesseract(src_page, ocr_langs) or rot
            elif rot == 0 and ocr_backend == "tesseract":
                im_chk = get_primary_image_rect(src_page)
                suspicious = im_chk.width > im_chk.height * 1.05 or (
                    im_chk.width / max(1.0, im_chk.height) > ref_aspect * 1.25
                )
                if src_ocr_lines:
                    suspicious = suspicious or ocr_lines_look_unreliable(src_ocr_lines)
                elif src_ocr_lines is None and page_has_existing_text(src_page):
                    suspicious = suspicious or text_layer_looks_garbled(src_page)
                if suspicious:
                    rot = detect_rotation_tesseract(src_page, ocr_langs)
        else:
            rot = 0

        if rot != 0 and not needs_ocr_embed and ocr_backend is not None and page_has_existing_text(src_page):
            # 회전이 필요한 페이지의 기존 텍스트는 대부분 엉터리(누운·뒤집힌 글자를 억지로 읽은 것)이므로
            # 지우고 바로 세운 상태로 새로 OCR
            needs_ocr_embed = True
            strip_old_text = True
            stats["ocr_applied"] += 1
            stats["ocr_reused"] -= 1

        tmp_doc = None
        if rot != 0:
            stats["rotated"] += 1
            tmp_doc = build_temp_rotated_doc(src_doc, pno, rot)
            work_page = tmp_doc[0]
            if needs_ocr_embed:
                work_ocr_lines = run_ocr_on_page(work_page, dpi=ocr_dpi, langs=ocr_langs) if has_sufficient_ink(work_page) else []
            else:
                work_ocr_lines = None
        else:
            work_page = src_page
            work_ocr_lines = src_ocr_lines

        if layout != "normalize":
            # 회전만 바로잡기 / 그대로 두기: 페이지 전체를 같은 크기(회전 시 가로·세로 교체)로 옮김
            if (
                layout == "keep"
                and rot == 0
                and needs_ocr_embed
                and ocr_backend == "tesseract"
                and src_ocr_lines is not None
            ):
                # tesseract는 누운 글자를 못 읽으므로, 누운 페이지로 의심되면 세워서 읽은 뒤 좌표만 되돌림
                im_chk = get_primary_image_rect(src_page)
                if im_chk.width > im_chk.height * 1.05 or ocr_lines_look_unreliable(src_ocr_lines):
                    r_t = detect_rotation_tesseract(src_page, ocr_langs)
                    if r_t:
                        work_ocr_lines = ocr_rotated_into_orig(src_doc, pno, r_t, ocr_dpi, ocr_langs)
            wr = pymupdf.Rect(work_page.rect)
            clip_orig = map_rotated_rect_to_orig(wr, orig_rect, rot)
            reason_parts = ["keep"]
            if rot != 0:
                reason_parts.append(f"rot={rot}")
            if needs_ocr_embed:
                reason_parts.append(f"ocr={ocr_backend}")
            actions.append(
                PageAction(
                    src_page=pno + 1,
                    part="full",
                    rotate=rot,
                    clip_rect=(clip_orig.x0, clip_orig.y0, clip_orig.x1, clip_orig.y1),
                    dest_rect=(0.0, 0.0, wr.width, wr.height),
                    scale=1.0,
                    reason="; ".join(reason_parts),
                    body_w_before=0.0,
                    body_w_after=0.0,
                    ocr_embed=needs_ocr_embed,
                    strip_old_text=strip_old_text,
                    out_size=(wr.width, wr.height),
                )
            )
            embed_sources.append(
                (work_ocr_lines, wr) if needs_ocr_embed and work_ocr_lines is not None else None
            )
            stats["kept"] += 1
            if tmp_doc is not None:
                tmp_doc.close()
            if verbose and (idx_pos + 1) % 25 == 0:
                print(f"      진행: {idx_pos + 1}/{len(selected_indices)} 페이지 분석 완료")
            continue

        work_im_rect = get_primary_image_rect(work_page)
        cover_flag = (pno == 0 or pno == total_pages - 1) and is_color_cover_page(work_page)

        # (2) 양면 스프레드 감지 및 분할
        split_x = None
        is_photo = pno in photo_set
        if split_spreads and ((not cover_flag and rot == 0) or is_photo):
            split_x = detect_spread_split_x(
                work_page, work_im_rect, ref_aspect, precomputed_lines=work_ocr_lines, photo=is_photo
            )

        if split_x is not None:
            stats["split"] += 1
            sub_items = [
                ("left", pymupdf.Rect(work_im_rect.x0, work_im_rect.y0, split_x, work_im_rect.y1)),
                ("right", pymupdf.Rect(split_x, work_im_rect.y0, work_im_rect.x1, work_im_rect.y1)),
            ]
        else:
            sub_items = [("full", work_im_rect)]

        # (3) 각 서브페이지 크롭 및 배치 계산
        for part_name, sub_rect in sub_items:
            tm = analyze_text_metrics(work_page, sub_rect, precomputed_lines=work_ocr_lines)
            paper_rect, crop_note = find_clean_paper_rect(
                work_page,
                sub_rect,
                tm,
                ref_aspect=ref_aspect,
                is_cover=cover_flag,
                crop_artifacts=crop_artifacts,
            )
            if "spine" in crop_note or "aspect-trim" in crop_note:
                stats["spine_cropped"] += 1

            tm_clean = analyze_text_metrics(work_page, paper_rect, precomputed_lines=work_ocr_lines)
            if tm_clean.n_chars > 0:
                tm = tm_clean

            clip_work, dest_rect, scale, mode = compute_placement(
                paper_rect=paper_rect,
                tm=tm,
                out_w=out_w,
                out_h=out_h,
                min_margin_pt=min_margin_pt,
                target_body_w=target_body_w,
                ref_body_ratio=ref_body_ratio,
                is_cover=cover_flag,
                normalize_scale=normalize_scale,
            )

            if mode == "body-norm":
                stats["body_norm"] += 1
            elif mode == "cover":
                stats["cover"] += 1
            else:
                stats["paper_fit"] += 1

            clip_orig = map_rotated_rect_to_orig(clip_work, orig_rect, rot)

            reason_parts = [mode]
            if rot != 0:
                reason_parts.append(f"rot={rot}")
            if part_name != "full":
                reason_parts.append(f"spread-{part_name}")
            if needs_ocr_embed:
                reason_parts.append(f"ocr={ocr_backend}")
            if crop_note and crop_note != "clean":
                reason_parts.append(crop_note)

            actions.append(
                PageAction(
                    src_page=pno + 1,
                    part=part_name,
                    rotate=rot,
                    clip_rect=(round(clip_orig.x0, 2), round(clip_orig.y0, 2), round(clip_orig.x1, 2), round(clip_orig.y1, 2)),
                    dest_rect=(round(dest_rect.x0, 2), round(dest_rect.y0, 2), round(dest_rect.x1, 2), round(dest_rect.y1, 2)),
                    scale=round(scale, 4),
                    reason="; ".join(reason_parts),
                    body_w_before=round(tm.body_w, 1),
                    body_w_after=round(tm.body_w * scale, 1),
                    ocr_embed=needs_ocr_embed,
                    strip_old_text=strip_old_text,
                )
            )
            embed_sources.append(
                (work_ocr_lines, pymupdf.Rect(clip_work))
                if needs_ocr_embed and work_ocr_lines is not None
                else None
            )

        if tmp_doc is not None:
            tmp_doc.close()

        if verbose and (idx_pos + 1) % 25 == 0:
            print(f"      진행: {idx_pos + 1}/{len(selected_indices)} 페이지 분석 완료")

    if verbose and layout != "normalize":
        print(
            f"      분석 완료 -> 출력 총 {len(actions)}페이지 "
            f"(회전 {stats['rotated']}, OCR신규 {stats['ocr_applied']}, 기존OCR유지 {stats['ocr_reused']})"
        )
    elif verbose:
        print(
            f"      분석 완료 -> 출력 총 {len(actions)}페이지 "
            f"(회전 {stats['rotated']}, 양면분할 {stats['split']}, "
            f"책등/손가락 제거 {stats['spine_cropped']}, "
            f"본문배율통일 {stats['body_norm']}, 종이맞춤 {stats['paper_fit']}, 표지 {stats['cover']}, "
            f"OCR신규 {stats['ocr_applied']}, 기존OCR유지 {stats['ocr_reused']})"
        )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "input": str(input_path),
                    "output": str(output_path) if output_path else None,
                    "ref_aspect": round(ref_aspect, 4),
                    "ref_body_ratio": round(ref_body_ratio, 4),
                    "ocr_mode": ocr_mode,
                    "color_mode": color_mode,
                    "layout": layout,
                    "ocr_backend": ocr_backend,
                    "stats": stats,
                    "actions": [asdict(a) for a in actions],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        if verbose:
            print(f"      리포트 저장: {report_path}")

    if dry_run:
        if verbose:
            print("[dry-run] 특수 처리된 페이지 목록:")
            for a in actions:
                if any(k in a.reason for k in ("rot=", "spread-", "spine", "aspect-trim", "cover", "ocr=")):
                    print(
                        f"  src p{a.src_page:3d} [{a.part:5s}] scale={a.scale:.3f} "
                        f"bodyW:{a.body_w_before:5.1f}->{a.body_w_after:5.1f} | {a.reason}"
                    )
        src_doc.close()
        return actions

    # --- Pass 3: 무손실 PDF 생성 (원본 이미지 재압축 없음 + 기존/신규 OCR 텍스트 레이어 반영) ---
    assert output_path is not None
    if verbose:
        print(f"[3/3] PDF 생성 중: {output_path}")

    if color_mode != "original":
        # 메모리에 열린 원본 문서의 페이지 이미지를 그 자리에서 교체 (원본 파일은 건드리지 않음)
        # OCR·분석은 이미 끝났으므로 원본 이미지 기준 결과가 그대로 쓰임
        if verbose:
            print(f"      색상 처리: {COLOR_MODE_LABELS[color_mode]}")
        used_pages = sorted({a.src_page - 1 for a in actions})
        cstats = apply_color_mode(src_doc, used_pages, color_mode, verbose=verbose)
        if verbose:
            msg = f"      색상 처리 완료: 이미지 {cstats['processed']}개"
            if cstats["skipped_photo"]:
                msg += f", 사진·컬러 화보로 보여 원본 유지 {cstats['skipped_photo']}개"
            print(msg)

    out_doc = pymupdf.open()
    for a_idx, a in enumerate(actions):
        pw, ph = a.out_size if a.out_size else (out_w, out_h)
        out_page = out_doc.new_page(width=pw, height=ph)
        src_clip_r = pymupdf.Rect(a.clip_rect)
        dest_r = pymupdf.Rect(a.dest_rect)
        out_page.show_pdf_page(
            dest_r,
            src_doc,
            a.src_page - 1,
            clip=src_clip_r,
            rotate=a.rotate,
            keep_proportion=True,
        )

        if a.strip_old_text:
            out_page.add_redact_annot(out_page.rect)
            out_page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
            )

        if a.ocr_embed and ocr_backend is not None:
            src_info = embed_sources[a_idx]
            if src_info is not None:
                # Pass 2에서 이미 OCR한 결과(회전 페이지는 회전된 좌표계 기준)를 clip -> dest로 좌표 변환만 해서 삽입
                ocr_lines, clip_work_r = src_info
                mapped_lines = transform_ocr_lines(ocr_lines, clip_work_r, dest_r)
                embed_ocr_text_layer(out_page, mapped_lines)
            else:
                if has_sufficient_ink(out_page):
                    final_lines = run_ocr_on_page(out_page, dpi=ocr_dpi, langs=ocr_langs)
                    embed_ocr_text_layer(out_page, final_lines)

    # 메타데이터 복사 (제목·저자 등 유지)
    meta = dict(src_doc.metadata or {})
    meta["producer"] = "normalize_pdf.py (PyMuPDF)"
    out_doc.set_metadata(meta)

    # 목차(책갈피) 복사: 양면 분할·페이지 선택으로 바뀐 쪽 번호에 맞춰 다시 연결
    toc_count = copy_toc_remapped(src_doc, out_doc, [a.src_page for a in actions])
    if verbose and toc_count:
        print(f"      목차(책갈피) {toc_count}개 유지")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(str(output_path), garbage=3, deflate=True)
    out_doc.close()
    src_doc.close()

    if verbose:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"완료! 저장 파일: {output_path} ({len(actions)}페이지, {size_mb:.1f} MB)")

    return actions


def _display_width(text: str) -> int:
    """터미널 표시 폭 (한글 등 전각 문자는 2칸)"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _ask_menu(title: str, rows: List[Tuple[str, str, str, str]], notes: Sequence[str] = ()) -> str:
    """
    번호 선택 메뉴. rows: (값, 이름, 시간, 설명). 1번이 기본값(Enter).
    번호나 값 이름(예: 'bw')을 입력받아 해당 값을 반환.
    """
    name_w = max(_display_width(r[1]) for r in rows) + 2
    time_w = max(_display_width(r[2]) for r in rows)
    time_w = time_w + 2 if time_w else 0
    print(title)
    for i, (_, name, t, desc) in enumerate(rows, 1):
        print(f"  {i}) {_pad(name, name_w)}{_pad(t, time_w)}{desc}")
    for line in notes:
        print(f"  {line}")
    by_key = {str(i): r[0] for i, r in enumerate(rows, 1)}
    by_key.update({r[0]: r[0] for r in rows})
    by_key[""] = rows[0][0]
    while True:
        try:
            ans = input("번호 입력 [Enter=1]: ").strip().lower()
        except EOFError:
            print()
            return rows[0][0]
        except KeyboardInterrupt:
            print("\n취소했습니다.")
            sys.exit(130)
        if ans in by_key:
            choice = by_key[ans]
            print(f"-> {next(r[1] for r in rows if r[0] == choice)}\n")
            return choice
        print(f"1~{len(rows)} 중에서 골라 주세요.")


def _fmt_duration(sec: float) -> str:
    if sec < 60:
        return f"약 {max(1, int(round(sec)))}초"
    m = sec / 60.0
    return f"약 {int(round(m))}분" if m < 90 else f"약 {m / 60.0:.1f}시간"


# 쪽당 OCR 시간 (맥 Apple Vision / tesseract 실측, 200dpi)
_OCR_SEC_PER_PAGE = {"apple-vision": 1.2, "tesseract": 3.7}


def ask_ocr_mode(input_path: Path, pages_spec: Optional[str]) -> str:
    """실행할 때 OCR 방식을 고르게 함 (문서에 이미 텍스트가 있는 쪽 수와 예상 시간 표시)"""
    backend = get_ocr_backend()
    if backend is None:
        print("OCR 엔진(Apple Vision 또는 tesseract)이 없어 OCR 없이 진행합니다. (설치 방법은 README 참고)\n")
        return "off"
    total = with_text = 0
    try:
        with pymupdf.open(str(input_path)) as doc:
            if not doc.needs_pass:
                idx = parse_page_selection(pages_spec, len(doc))
                total = len(idx)
                with_text = sum(1 for i in idx if page_has_existing_text(doc[i]))
    except Exception:
        total = 0
    per = _OCR_SEC_PER_PAGE.get(backend, 2.0)
    engine = "Apple Vision" if backend == "apple-vision" else "Tesseract"
    if total:
        info = f"현재 문서: {total}쪽 중 {with_text}쪽에 이미 텍스트(OCR)가 있음 · 엔진: {engine}"
        auto_t = f"+{_fmt_duration((total - with_text) * per)}" if total > with_text else "추가 시간 없음"
        force_t = f"+{_fmt_duration(total * per)}"
    else:
        info = f"엔진: {engine}"
        auto_t = force_t = f"쪽당 +{per:.0f}초"
    rows = [
        ("auto", "자동", auto_t, "텍스트 없는 쪽만 인식, 기존 텍스트는 그대로 사용"),
        ("force", "전체 새로", force_t, "기존 텍스트를 지우고 모든 쪽 다시 인식 (기존 OCR이 엉망일 때)"),
        ("off", "끄기", "추가 시간 없음", "가장 빠름, 새로 인식하지 않음 (기존 텍스트는 유지)"),
    ]
    return _ask_menu(f"OCR(글자 인식) 방식을 선택하세요:  [{info}]", rows)


def ask_layout_mode(photos: bool = False) -> str:
    """실행할 때 페이지 배치(자르기·확대) 방식을 고르게 함"""
    # 맥은 모든 페이지의 방향을 Apple Vision으로 확인 (쪽당 약 0.2초)
    t = "쪽당 +0.2초" if get_ocr_backend() == "apple-vision" else ""
    if photos:
        rows = [
            ("normalize", "전체 정리", "장당 +1~2초", "종이만 찾아 반듯하게 펴기(꽉 차게·기울여 찍어도 글줄 기준으로)·손가락/책상 지우기·펼친 책은 휘어짐 펴고 두 쪽으로 나누기"),
            ("rotate", "회전만 바로잡기", t, "누운·뒤집힌 사진만 세우고, 사진은 자르지 않음"),
            ("keep", "그대로 두기", "추가 시간 없음" if t else "", "사진 그대로 PDF로 묶고 OCR·색상 처리만"),
        ]
        return _ask_menu("페이지 배치 방식을 선택하세요:", rows)
    rows = [
        ("normalize", "전체 정리", t, "회전·양면 분할·손가락/책등 자르기·글자 크기 통일·A4 등 용지 통일"),
        ("rotate", "회전만 바로잡기", t, "누운·뒤집힌 페이지만 세우고, 크기·여백·배율은 원본 그대로"),
        ("keep", "그대로 두기", "추가 시간 없음" if t else "", "페이지는 손대지 않고 OCR·색상 처리만"),
    ]
    notes = ["(시간은 페이지 방향 확인에 드는 추가 시간)"] if t else []
    return _ask_menu("페이지 배치 방식을 선택하세요:", rows, notes=notes)


def ask_color_mode() -> str:
    """실행할 때 색상 처리 방식을 번호로 고르게 함"""
    # 시간은 300dpi 스캔 기준 맥 실측값
    rows = [
        ("original", "원본 유지", "추가 시간 없음", "화질 그대로"),
        ("bw", "흑백", "쪽당 +0.2초", "검정·흰색 두 색만, 글자 가장 선명, 파일 가장 작음"),
        ("enhance", "컬러 유지 + 대비 보정", "쪽당 +0.3초", "배경 하얗게, 글자 진하게, 색은 그대로"),
        ("gray", "회색조 + 대비 보정", "쪽당 +0.2초", "배경 하얗게, 글자 진하게, 회색 단계 유지"),
    ]
    return _ask_menu(
        "색상 처리 방식을 선택하세요:",
        rows,
        notes=["(시간은 300dpi 스캔 기준 추가 시간. 사진·컬러 화보 페이지는 자동으로 원본 유지)"],
    )


def ask_output_format(ocr_mode: str) -> bool:
    """실행할 때 결과 파일 형식을 고르게 함. TXT도 만들면 True"""
    rows = [
        ("pdf", "PDF만", "", "글자 검색·복사가 되는 PDF (텍스트 레이어 포함)"),
        ("txt", "PDF + TXT", "", "같은 이름의 .txt 파일에 본문 글자도 따로 저장 (두 단 페이지는 단 순서대로)"),
    ]
    note = default_txt_note(ocr_mode)
    return _ask_menu("결과 파일 형식을 선택하세요:", rows, notes=[note] if note else []) == "txt"


def main():
    parser = argparse.ArgumentParser(
        description="스캔 PDF의 페이지 크기·글자 크기(배율)·여백을 통일하고 양면/회전/손가락을 자동 보정합니다."
    )
    parser.add_argument(
        "input", type=Path, nargs="+",
        help="입력 PDF 파일 경로, 또는 사진 파일(jpg·png·heic 등) 여러 개나 사진이 든 폴더 (사진은 한 PDF로 묶음)",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="출력 PDF 파일 경로 (기본: <원본>_정리본.pdf)")
    parser.add_argument("--page-size", choices=list(PAGE_SIZES_PT.keys()), default="a4", help="출력 용지 규격 (기본: a4)")
    parser.add_argument("--split-spreads", action=argparse.BooleanOptionalAction, default=True, help="양면 페이지 자동 분할 (기본: 켜짐)")
    parser.add_argument("--auto-rotate", action=argparse.BooleanOptionalAction, default=True, help="90도 회전 페이지 자동 교정 (기본: 켜짐)")
    parser.add_argument("--crop-artifacts", action=argparse.BooleanOptionalAction, default=True, help="손가락·책등·외곽 검은 테두리 자동 제거 (기본: 켜짐)")
    parser.add_argument("--normalize-scale", action=argparse.BooleanOptionalAction, default=True, help="본문 글자 크기(배율) 통일 (기본: 켜짐)")
    parser.add_argument("--margin-mm", type=float, default=8.0, help="최소 안전 여백 mm (기본: 8.0)")
    parser.add_argument("--target-text-width-ratio", type=float, default=0.70, help="출력 폭 대비 목표 본문 폭 비율 (기본: 0.70)")
    parser.add_argument(
        "--layout",
        choices=list(LAYOUT_MODES),
        default=None,
        help="페이지 배치: normalize=전체 정리(자르기·배율·용지 통일), rotate=회전만 바로잡기, "
             "keep=그대로 두기(OCR·색상만) (지정하지 않으면 실행할 때 물어봄)",
    )
    parser.add_argument(
        "--color",
        choices=list(COLOR_MODES),
        default=None,
        help="색상 처리: original=원본 유지, bw=흑백, enhance=컬러 유지+대비 보정, gray=회색조+대비 보정 "
             "(지정하지 않으면 실행할 때 물어봄)",
    )
    parser.add_argument(
        "--ocr",
        choices=["auto", "force", "off"],
        default=None,
        help="OCR 모드: auto=텍스트 없는 페이지만 OCR, force=전체 재OCR, off=OCR 끔 (지정하지 않으면 실행할 때 물어봄)",
    )
    parser.add_argument("--ocr-lang", type=str, default="ko-KR,en-US", help="OCR 언어 목록, 쉼표 구분 (기본: ko-KR,en-US)")
    parser.add_argument("--ocr-dpi", type=int, default=200, help="OCR 렌더링 해상도 DPI (기본: 200)")
    parser.add_argument("--pages", type=str, default=None, help="특정 페이지만 처리 (예: '1,6,40-42,127')")
    parser.add_argument("--rotate-pages", type=str, default=None, help="특정 페이지 회전 수동 지정 (예: '6:270,382:180')")
    parser.add_argument(
        "--txt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="정리본 PDF와 같은 이름의 .txt(글자만)도 저장 (지정하지 않으면 실행할 때 물어봄, 스크립트 실행이면 끔)",
    )
    parser.add_argument("--dry-run", action="store_true", help="PDF 저장 없이 분석 및 계획만 출력")
    parser.add_argument("--report", type=Path, default=None, help="변환 상세 내역 JSON 리포트 저장 경로")
    parser.add_argument("-q", "--quiet", action="store_true", help="진행 로그 숨김")

    args = parser.parse_args()
    try:
        images, base = resolve_inputs(args.input)
        if args.output is not None and any(args.output.resolve() == im.resolve() for im in images):
            raise UserInputError("출력 경로가 입력 사진과 같습니다. 다른 -o 경로를 지정하세요.")
    except UserInputError as e:
        print(f"오류: {e}", file=sys.stderr)
        sys.exit(1)

    # 옵션으로 지정하지 않은 항목은, 터미널에서 직접 실행했으면 메뉴로 묻고 스크립트·파이프 실행이면 기본값
    interactive = sys.stdin.isatty() and not args.dry_run
    if args.layout is None:
        args.layout = ask_layout_mode(photos=bool(images)) if interactive else "normalize"

    tmp_dir = None
    display_name = None
    if images:
        # 사진은 임시 PDF로 묶어서 처리 (전체 정리 모드면 사진 속 종이를 찾아 반듯하게 폄)
        import tempfile
        tmp_dir = tempfile.mkdtemp(prefix="pdfnorm_")
        tmp_pdf = Path(tmp_dir) / "photos.pdf"
        if not args.quiet:
            print(f"사진 {len(images)}장을 PDF로 묶는 중...")
        try:
            doc, args.photo_pages = images_to_pdf(images, detect_paper=(args.layout == "normalize" and args.crop_artifacts), verbose=not args.quiet)
        except Exception as e:
            print(f"오류: 사진을 열 수 없습니다: {e}", file=sys.stderr)
            sys.exit(1)
        doc.save(str(tmp_pdf))
        doc.close()
        args.source = tmp_pdf
        display_name = images[0].name if len(images) == 1 else f"{images[0].name} 외 {len(images) - 1}장"
    else:
        args.source = base
        args.photo_pages = []

    try:
        if args.ocr is None:
            args.ocr = ask_ocr_mode(args.source, args.pages) if interactive else "auto"
        if args.color is None:
            args.color = ask_color_mode() if interactive else "original"
        if args.txt is None:
            args.txt = ask_output_format(args.ocr) if interactive else False

        output_path = args.output
        if output_path is None and not args.dry_run:
            suffix = {"normalize": "_정리본", "rotate": "_회전보정", "keep": "_원본크기"}[args.layout]
            suffix += {"original": "", "bw": "_흑백", "enhance": "_보정", "gray": "_회색"}[args.color]
            stem = base.name if base.is_dir() else base.stem
            if images and not base.is_dir() and len(images) > 1:
                stem += f"_외{len(images) - 1}장"
            output_path = base.with_name(f"{stem}{suffix}.pdf")

        _run(args, output_path, display_name)
        if args.txt and output_path is not None and not args.dry_run:
            txt_path = txt_path_for(output_path)
            n, empty = write_text_file(output_path, txt_path)
            if not args.quiet:
                msg = f"글자 파일 저장: {txt_path}"
                if empty:
                    msg += f" (글자가 없는 쪽 {empty}/{n}쪽)"
                print(msg)
    except UserInputError as e:
        print(f"오류: {e}", file=sys.stderr)
        sys.exit(2)
    finally:
        if tmp_dir:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _natural_key(p: Path):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def resolve_inputs(paths: Sequence[Path]) -> Tuple[List[Path], Path]:
    """
    입력 경로 정리. 반환: (사진 목록, 기준 경로)
    - PDF 하나: ([], pdf경로)
    - 사진 여러 장: (사진들, 첫 사진)
    - 폴더: (폴더 안 사진들을 이름 순으로, 폴더)
    """
    for p in paths:
        if not p.exists():
            raise UserInputError(f"입력 파일을 찾을 수 없습니다: {p}")
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0]
        imgs = sorted((f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS and not f.name.startswith(".")), key=_natural_key)
        if not imgs:
            raise UserInputError(f"폴더에 사진 파일(jpg·png·heic 등)이 없습니다: {folder}")
        return imgs, folder
    pdfs = [p for p in paths if p.suffix.lower() == ".pdf"]
    if pdfs:
        if len(paths) > 1:
            raise UserInputError("PDF는 한 번에 하나만 넣을 수 있습니다. (사진은 여러 장을 함께 넣을 수 있음)")
        return [], paths[0]
    bad = [p for p in paths if p.is_dir() or p.suffix.lower() not in IMAGE_EXTS]
    if bad:
        raise UserInputError(f"PDF나 사진 파일이 아닙니다: {bad[0]}")
    return list(paths), paths[0]




def _run(args, output_path: Optional[Path], display_name: Optional[str] = None) -> None:
    normalize_pdf(
        input_path=args.source,
        output_path=output_path,
        page_size=args.page_size,
        split_spreads=args.split_spreads,
        auto_rotate=args.auto_rotate,
        crop_artifacts=args.crop_artifacts,
        normalize_scale=args.normalize_scale,
        margin_mm=args.margin_mm,
        target_text_width_ratio=args.target_text_width_ratio,
        ocr_mode=args.ocr,
        ocr_lang=args.ocr_lang,
        ocr_dpi=args.ocr_dpi,
        pages_spec=args.pages,
        rotate_overrides_spec=args.rotate_pages,
        dry_run=args.dry_run,
        report_path=args.report,
        verbose=not args.quiet,
        color_mode=args.color,
        layout=args.layout,
        display_name=display_name,
        photo_pages=args.photo_pages,
    )


if __name__ == "__main__":
    main()
