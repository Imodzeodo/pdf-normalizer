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

사용 예:
  python3 normalize_pdf.py input.pdf
  python3 normalize_pdf.py input.pdf -o output.pdf --page-size a4 --split-spreads
  python3 normalize_pdf.py input.pdf --dry-run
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

from ocr_engine import (
    embed_ocr_text_layer,
    get_ocr_backend,
    has_sufficient_ink,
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


def detect_90_rotation(
    page: pymupdf.Page,
    precomputed_lines: Optional[List[dict]] = None,
) -> int:
    """
    가로 페이지가 90도 회전되어 누워 있는지 감지.
    반환값은 PyMuPDF show_pdf_page()의 rotate 인자 (0, 90=반시계90, 270=시계90).
    """
    r = page.rect
    if r.width <= r.height:
        return 0

    im_r = get_primary_image_rect(page)
    tm = analyze_text_metrics(page, im_r, precomputed_lines=precomputed_lines)

    # 텍스트가 거의 없는 빈 페이지(예: 쪽번호만 있는 페이지)는 책등 세로선을
    # 회전된 글줄로 오인하지 않도록 회전 대상에서 제외
    if tm.n_chars < 40 or tm.content_bbox is None:
        return 0

    # 책등 세로선을 배제하고 순수 텍스트 영역 내부만 검사
    tx0, ty0, tx1, ty1 = tm.content_bbox
    pad = 8.0
    text_roi_rect = pymupdf.Rect(
        max(im_r.x0, tx0 - pad),
        max(im_r.y0, ty0 - pad),
        min(im_r.x1, tx1 + pad),
        min(im_r.y1, ty1 + pad),
    )
    if text_roi_rect.width < 30 or text_roi_rect.height < 30:
        return 0

    gray = render_gray(page, dpi=48, clip=text_roi_rect)
    roi = (gray < 185).astype(np.float32)
    if roi.mean() < 0.005:
        return 0

    h_proj = roi.mean(axis=1)
    v_proj = roi.mean(axis=0)
    h_diff = float(np.var(np.diff(h_proj)))
    v_diff = float(np.var(np.diff(v_proj)))

    ratio = v_diff / (h_diff + 1e-12)
    if ratio < 4.0:
        return 0

    # 90도 회전 확정! 시계 90도(270) vs 반시계 90도(90) 결정:
    full_gray = render_gray(page, dpi=36, clip=im_r)
    fh, _ = full_gray.shape
    top_dark = float((full_gray[:max(1, int(fh * 0.08)), :] < 170).mean())
    bot_dark = float((full_gray[int(fh * 0.92):, :] < 170).mean())
    text_cx = (tx0 + tx1) / 2.0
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
) -> Optional[float]:
    """
    양면 스프레드 페이지인지 판별하고, 맞다면 분할 x좌표(페이지 좌표계)를 반환.
    아니면 None 반환.
    """
    aspect = im_rect.width / max(1.0, im_rect.height)
    # 단면 가로 페이지(손가락 포함)는 보통 ~1.06-1.11, 양면 스프레드는 보통 >= 1.15
    if aspect < max(1.13, ref_aspect * 1.70):
        return None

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
            return (gutter_lo + gutter_hi) / 2.0

    # 텍스트가 거의 없는 순수 이미지 스프레드
    if aspect < max(1.22, ref_aspect * 1.85):
        return None
    gray = render_gray(page, dpi=48, clip=im_rect)
    h, w = gray.shape
    roi = (gray[int(h * 0.1):int(h * 0.9), :] < 180)
    left_ink = float(roi[:, :w // 2].mean())
    right_ink = float(roi[:, w // 2:].mean())
    if min(left_ink, right_ink) > 0.005:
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
    col_vdark = (mid_band < 120).mean(axis=0)

    # 각 열에서 "세로로 연속된 어두운 선" 성격인지 확인:
    # 상단 절반과 하단 절반 모두에서 어두운 픽셀이 상당량 존재하면 본문 글자/아이콘이 아니라 책등/테두리 세로선!
    top_half_dark = (mid_band[:mid_band.shape[0] // 2, :] < 175).mean(axis=0)
    bot_half_dark = (mid_band[mid_band.shape[0] // 2:, :] < 175).mean(axis=0)
    is_spine_col = (
        ((col_dark > 0.30) & (top_half_dark > 0.20) & (bot_half_dark > 0.20))
        | (col_vdark > 0.25)
    )

    aspect = sub_rect.width / max(1.0, sub_rect.height)
    notes = []

    # 텍스트가 있는 보호 영역 (절대 침범하면 안 되는 안전 구간)
    if tm.content_bbox is not None and tm.n_chars > 0:
        tx0_c = pt_to_col(tm.content_bbox[0])
        tx1_c = pt_to_col(tm.content_bbox[2])
        ty0_r = pt_to_row(tm.content_bbox[1])
        ty1_r = pt_to_row(tm.content_bbox[3])
        # 소제목 왼쪽 교회 아이콘(약 30pt), 목차 검은 수평선 등 보호를 위해 기본 여유 설정
        # 단, 책등 선 탐색 시에는 텍스트 왼쪽 10pt까지만 보호하고 그 밖의 긴 세로선만 자름
        protect_x0 = max(0, tx0_c - int(10 / sx))
        protect_x1 = min(w - 1, tx1_c + int(10 / sx))
        protect_y0 = max(0, ty0_r - int(10 / sy))
        protect_y1 = min(h - 1, ty1_r + int(10 / sy))
    else:
        protect_x0 = int(w * 0.45)
        protect_x1 = int(w * 0.55)
        protect_y0 = int(h * 0.45)
        protect_y1 = int(h * 0.55)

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
                    while cut_c < min(protect_x0, cut_c + int(w * 0.03)) and faint_dark[cut_c] > 0.08:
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
                    while cut_c > max(protect_x1, cut_c - int(w * 0.03)) and faint_dark[cut_c] > 0.08:
                        cut_c -= 1
            if cut_c < right_c:
                right_c = cut_c
                notes.append(f"R-spine:{w - cut_c}/{w}")

    # 2) 만약 여전히 aspect가 비정상적으로 넓다면(예: 책등선이 희미해서 못 잡힌 손가락 페이지),
    #    텍스트 위치를 기준으로 표준 종이 폭(sub_h * ref_aspect)에 맞춰 안전하게 트리밍
    cur_w = max(1, right_c - left_c)
    cur_aspect = (cur_w * sx) / max(1.0, sub_rect.height)
    if cur_aspect > ref_aspect * 1.18 and tm.content_bbox is not None and tm.n_chars > 0:
        expected_w_c = int((sub_rect.height * ref_aspect) / sx)
        text_cx_c = (tx0_c + tx1_c) / 2.0
        cur_mid_c = (left_c + right_c) / 2.0
        if text_cx_c > cur_mid_c:
            # 텍스트가 오른쪽 -> 왼쪽에 남은 여백/손가락 자르기
            new_left = min(protect_x0 - int(20 / sx), right_c - expected_w_c)
            if new_left > left_c:
                left_c = new_left
                notes.append("L-aspect-trim")
        else:
            # 텍스트가 왼쪽 -> 오른쪽에 남은 여백/손가락 자르기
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
    """'1,6,40-45,127' 같은 페이지 범위 문자열을 0-based 인덱스 리스트로 변환"""
    if not spec:
        return list(range(total))
    indices = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo = max(1, int(a))
            hi = min(total, int(b))
            indices.extend(range(lo - 1, hi))
        else:
            p = int(part)
            if 1 <= p <= total:
                indices.append(p - 1)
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


def parse_rotate_overrides(spec: Optional[str]) -> dict:
    """'6:270,382:180' 형식의 수동 회전 지정 문자열 파싱 (1-based 페이지 -> 각도)"""
    result = {}
    if not spec:
        return result
    for item in spec.split(","):
        item = item.strip()
        if not item or ":" not in item:
            continue
        p_str, deg_str = item.split(":", 1)
        result[int(p_str.strip())] = int(deg_str.strip()) % 360
    return result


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
) -> List[PageAction]:
    out_w, out_h = PAGE_SIZES_PT[page_size.lower()]
    min_margin_pt = margin_mm * MM_TO_PT
    target_body_w = out_w * target_text_width_ratio
    rotate_overrides = parse_rotate_overrides(rotate_overrides_spec)
    ocr_langs = [s.strip() for s in ocr_lang.split(",") if s.strip()] or ["ko-KR", "en-US"]
    ocr_backend = get_ocr_backend() if ocr_mode != "off" else None

    if ocr_mode != "off" and ocr_backend is None and verbose:
        print("경고: 사용 가능한 OCR 엔진(Apple Vision 또는 tesseract)이 없어 OCR을 건너뜁니다.", file=sys.stderr)

    src_doc = pymupdf.open(str(input_path))
    total_pages = len(src_doc)
    selected_indices = parse_page_selection(pages_spec, total_pages)

    ocr_cache: Dict[int, List[dict]] = {}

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
        print(f"[1/3] 문서 분석 중: {input_path.name} ({total_pages}p, OCR={ocr_desc})")

    # --- Pass 1: 세로 페이지 샘플링으로 기준 종횡비(ref_aspect), 본문/종이 비율, 쪽번호 위치 산출 ---
    portrait_aspects = []
    body_ratios = []
    bot_folio_hits = 0
    top_folio_hits = 0
    sample_step = 1 if total_pages <= 80 else max(1, total_pages // 80)

    ocr_sample_budget = 10
    ocr_samples_used = 0

    for i in range(0, total_pages, sample_step):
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

    if verbose:
        print(
            f"      기준 단면 종횡비={ref_aspect:.3f}, "
            f"기준 본문/종이 폭 비율={ref_body_ratio:.3f}, "
            f"쪽번호 위치={'하단' if footer_is_bottom else '기타'}, "
            f"목표 용지={page_size.upper()} ({out_w:.1f}x{out_h:.1f}pt), "
            f"목표 본문 폭={target_body_w:.1f}pt"
        )

    # --- Pass 2: 각 페이지 분석 및 변환 계획 생성 ---
    if verbose:
        print(f"[2/3] 페이지별 회전·분할·크롭·배율 계산 중 ({len(selected_indices)}페이지 대상)...")

    actions: List[PageAction] = []
    stats = {
        "rotated": 0,
        "split": 0,
        "spine_cropped": 0,
        "body_norm": 0,
        "paper_fit": 0,
        "cover": 0,
        "ocr_applied": 0,
        "ocr_reused": 0,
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

        # (1) 회전 감지 (수동 오버라이드 우선 -> 90도 자동 감지 -> 180도 자동 감지)
        if (pno + 1) in rotate_overrides:
            rot = rotate_overrides[pno + 1]
        elif auto_rotate:
            rot = detect_90_rotation(src_page, precomputed_lines=src_ocr_lines)
            if rot == 0 and orig_rect.height > orig_rect.width:
                rot = detect_180_rotation(
                    src_page,
                    get_primary_image_rect(src_page),
                    footer_is_bottom,
                    precomputed_lines=src_ocr_lines,
                )
        else:
            rot = 0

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

        work_im_rect = get_primary_image_rect(work_page)
        cover_flag = (pno == 0 or pno == total_pages - 1) and is_color_cover_page(work_page)

        # (2) 양면 스프레드 감지 및 분할
        split_x = None
        if split_spreads and not cover_flag and rot == 0:
            split_x = detect_spread_split_x(work_page, work_im_rect, ref_aspect, precomputed_lines=work_ocr_lines)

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

        if tmp_doc is not None:
            tmp_doc.close()

        if verbose and (idx_pos + 1) % 25 == 0:
            print(f"      진행: {idx_pos + 1}/{len(selected_indices)} 페이지 분석 완료")

    if verbose:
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

    out_doc = pymupdf.open()
    for a in actions:
        out_page = out_doc.new_page(width=out_w, height=out_h)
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
            pno = a.src_page - 1
            if a.rotate == 0 and a.part == "full" and pno in ocr_cache:
                mapped_lines = transform_ocr_lines(ocr_cache[pno], src_clip_r, dest_r)
                embed_ocr_text_layer(out_page, mapped_lines)
            else:
                if has_sufficient_ink(out_page):
                    final_lines = run_ocr_on_page(out_page, dpi=ocr_dpi, langs=ocr_langs)
                    embed_ocr_text_layer(out_page, final_lines)

    # 메타데이터 복사 (기존 목차/제목 유지)
    meta = dict(src_doc.metadata or {})
    meta["producer"] = "normalize_pdf.py (PyMuPDF)"
    out_doc.set_metadata(meta)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(str(output_path), garbage=3, deflate=True)
    out_doc.close()
    src_doc.close()

    if verbose:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"완료! 저장 파일: {output_path} ({len(actions)}페이지, {size_mb:.1f} MB)")

    return actions


def main():
    parser = argparse.ArgumentParser(
        description="스캔 PDF의 페이지 크기·글자 크기(배율)·여백을 통일하고 양면/회전/손가락을 자동 보정합니다."
    )
    parser.add_argument("input", type=Path, help="입력 PDF 파일 경로")
    parser.add_argument("-o", "--output", type=Path, default=None, help="출력 PDF 파일 경로 (기본: <원본>_정리본.pdf)")
    parser.add_argument("--page-size", choices=list(PAGE_SIZES_PT.keys()), default="a4", help="출력 용지 규격 (기본: a4)")
    parser.add_argument("--split-spreads", action=argparse.BooleanOptionalAction, default=True, help="양면 페이지 자동 분할 (기본: 켜짐)")
    parser.add_argument("--auto-rotate", action=argparse.BooleanOptionalAction, default=True, help="90도 회전 페이지 자동 교정 (기본: 켜짐)")
    parser.add_argument("--crop-artifacts", action=argparse.BooleanOptionalAction, default=True, help="손가락·책등·외곽 검은 테두리 자동 제거 (기본: 켜짐)")
    parser.add_argument("--normalize-scale", action=argparse.BooleanOptionalAction, default=True, help="본문 글자 크기(배율) 통일 (기본: 켜짐)")
    parser.add_argument("--margin-mm", type=float, default=8.0, help="최소 안전 여백 mm (기본: 8.0)")
    parser.add_argument("--target-text-width-ratio", type=float, default=0.70, help="출력 폭 대비 목표 본문 폭 비율 (기본: 0.70)")
    parser.add_argument("--ocr", choices=["auto", "force", "off"], default="auto", help="OCR 모드: auto=텍스트 없는 페이지만 OCR(기본), force=전체 재OCR, off=OCR 끔")
    parser.add_argument("--ocr-lang", type=str, default="ko-KR,en-US", help="OCR 언어 목록, 쉼표 구분 (기본: ko-KR,en-US)")
    parser.add_argument("--ocr-dpi", type=int, default=200, help="OCR 렌더링 해상도 DPI (기본: 200)")
    parser.add_argument("--pages", type=str, default=None, help="특정 페이지만 처리 (예: '1,6,40-42,127')")
    parser.add_argument("--rotate-pages", type=str, default=None, help="특정 페이지 회전 수동 지정 (예: '6:270,382:180')")
    parser.add_argument("--dry-run", action="store_true", help="PDF 저장 없이 분석 및 계획만 출력")
    parser.add_argument("--report", type=Path, default=None, help="변환 상세 내역 JSON 리포트 저장 경로")
    parser.add_argument("-q", "--quiet", action="store_true", help="진행 로그 숨김")

    args = parser.parse_args()
    if not args.input.exists():
        print(f"오류: 입력 파일을 찾을 수 없습니다: {args.input}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output
    if output_path is None and not args.dry_run:
        output_path = args.input.with_name(f"{args.input.stem}_정리본.pdf")

    normalize_pdf(
        input_path=args.input,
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
    )


if __name__ == "__main__":
    main()
