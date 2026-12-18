"""
정리된 PDF의 글자(텍스트 레이어)를 읽는 순서대로 .txt로 저장.

OCR 글줄은 위->아래로만 정렬돼 있어서 두 단(왼쪽 단·오른쪽 단) 페이지를 그대로 뽑으면
두 단의 줄이 번갈아 섞임. 여기서는 단 사이 빈 세로 띠를 찾아 왼쪽 단을 다 읽은 뒤 오른쪽 단을 읽음.
"""
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pymupdf

Line = tuple  # (x0, y0, x1, y1, 글자, [(조각 x0, 조각 x1, 조각 글자), ...])


def _page_lines(page: pymupdf.Page) -> Tuple[List[Line], List[Line]]:
    """(가로 글줄, 그 밖의 방향 글줄)"""
    horiz: List[Line] = []
    other: List[Line] = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        for ln in b["lines"]:
            txt = "".join(s["text"] for s in ln["spans"]).strip()
            if not txt:
                continue
            x0, y0, x1, y1 = ln["bbox"]
            dx, dy = ln.get("dir", (1.0, 0.0))
            spans = [(s["bbox"][0], s["bbox"][2], s["text"]) for s in ln["spans"] if s["text"].strip()]
            (horiz if abs(dy) < 0.2 and dx > 0 else other).append((x0, y0, x1, y1, " ".join(txt.split()), spans))
    return horiz, other


def _image_gutters(page: pymupdf.Page, lines: List[Line]) -> List[float]:
    """
    글줄 상자로 단을 못 찾을 때(tesseract가 두 단을 한 줄로 이어 붙인 경우) 페이지 그림에서
    잉크가 거의 없는 세로 띠를 찾음
    """
    if len(lines) < 6:
        return []
    W, H = page.rect.width, page.rect.height
    pix = page.get_pixmap(matrix=pymupdf.Matrix(0.7, 0.7), colorspace=pymupdf.csGRAY, alpha=False)
    g = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    k = pix.width / W
    y0 = int(min(l[1] for l in lines) * k)
    y1 = int(max(l[3] for l in lines) * k)
    band = g[max(0, y0):max(y0 + 1, y1)] < 150
    prof = band.mean(axis=0)
    lo, hi = int(pix.width * 0.2), int(pix.width * 0.8)
    quiet = prof[lo:hi] <= 0.01
    best = None
    i = 0
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < len(quiet) and quiet[j]:
            j += 1
        if (j - i) >= max(3, 0.012 * pix.width) and (best is None or j - i > best[0]):
            best = (j - i, (lo + (i + j) / 2.0) / k)
        i = j
    if best is None:
        return []
    gx = best[1]
    left = prof[:int(gx * k)].mean()
    right = prof[int(gx * k):].mean()
    return [gx] if left > 0.01 and right > 0.01 else []


def _split_at(lines: List[Line], gutters: List[float], width: float) -> List[Line]:
    """단 경계를 넘는 글줄을 조각(단어) 경계에서 나눔 (경계 가까이에 조각 경계가 있을 때만)"""
    out: List[Line] = []
    for l in lines:
        pieces = [l]
        for g in gutters:
            nxt = []
            for p in pieces:
                x0, y0, x1, y1, _, spans = p
                if not (x0 < g < x1) or len(spans) < 2:
                    nxt.append(p)
                    continue
                cuts = [sp[0] for sp in spans[1:]]
                c = min(cuts, key=lambda c: abs(c - g))
                if abs(c - g) > 0.08 * width:
                    nxt.append(p)
                    continue
                a = [sp for sp in spans if sp[0] < c]
                b = [sp for sp in spans if sp[0] >= c]
                for part in (a, b):
                    if part:
                        t = " ".join("".join(sp[2] for sp in part).split())
                        nxt.append((part[0][0], y0, part[-1][1], y1, t, part))
            pieces = nxt
        out.extend(pieces)
    return out


def _find_gutters(lines: List[Line], width: float) -> List[float]:
    """단 사이 빈 세로 띠의 x 위치들 (한 단짜리면 빈 목록)"""
    # 그림 안의 짧은 이름표(9cm, A 등)는 단 사이 빈 띠에 걸쳐 있어도 무시
    cand = [l for l in lines if 0.06 * width <= (l[2] - l[0]) < 0.6 * width]
    if len(cand) < 6:
        return []
    n = int(width) + 1
    cov = np.zeros(n, dtype=np.int32)
    for l in cand:
        cov[max(0, int(l[0])):min(n, int(l[2]) + 1)] += 1
    lo, hi = int(width * 0.2), int(width * 0.8)
    empty = cov[lo:hi] <= max(1, int(0.04 * len(cand)))  # 단을 가로지르는 제목 한두 줄은 허용
    found: List[Tuple[int, float]] = []  # (빈 띠 폭, 위치)
    i = 0
    while i < len(empty):
        if not empty[i]:
            i += 1
            continue
        j = i
        while j < len(empty) and empty[j]:
            j += 1
        if (j - i) >= max(4, 0.01 * width):
            g = lo + (i + j) / 2.0
            left = sum(1 for l in cand if l[2] <= g)
            right = sum(1 for l in cand if l[0] >= g)
            if left >= max(3, 0.15 * len(cand)) and right >= max(3, 0.15 * len(cand)):
                found.append((j - i, g))
        i = j
    # 넓은 빈 띠부터 고르되, 나뉜 단이 너무 좁아지는(한 단 안의 그림·보기 사이 틈) 것은 버림
    x_lo = min(l[0] for l in lines)
    x_hi = max(l[2] for l in lines)
    min_col = 0.22 * (x_hi - x_lo)
    chosen: List[float] = []
    for _, g in sorted(found, reverse=True):
        edges = sorted(chosen + [g])
        bounds = [x_lo] + edges + [x_hi]
        if all(b - a >= min_col for a, b in zip(bounds[:-1], bounds[1:])):
            chosen.append(g)
    return sorted(chosen)


def _is_spanning(l: Line, gutters: List[float], width: float) -> bool:
    """단 경계를 넘는 제목·머리말인지 (그림 이름표처럼 짧게 걸친 것은 아님)"""
    for g in gutters:
        if l[0] < g - 0.05 * width and l[2] > g + 0.05 * width:
            return True
    return False


def _rows_text(lines: List[Line]) -> List[str]:
    """한 단 안의 글줄을 위->아래로, 같은 높이의 글줄(①…④ 보기 등)은 한 줄로 이어서"""
    if not lines:
        return []
    lines = sorted(lines, key=lambda l: ((l[1] + l[3]) / 2, l[0]))
    hs = [l[3] - l[1] for l in lines]
    med_h = float(np.median(hs)) if hs else 10.0
    rows: List[List[Line]] = []
    for l in lines:
        yc = (l[1] + l[3]) / 2
        if rows:
            r = rows[-1]
            ryc = sum((a[1] + a[3]) / 2 for a in r) / len(r)
            if abs(yc - ryc) < 0.5 * min(med_h, l[3] - l[1] + 1e-6, min(a[3] - a[1] for a in r) + 1e-6):
                r.append(l)
                continue
        rows.append([l])
    out: List[str] = []
    prev_bottom = None
    for r in rows:
        r.sort(key=lambda a: a[0])
        top = min(a[1] for a in r)
        if prev_bottom is not None and top - prev_bottom > 1.0 * med_h:
            out.append("")  # 문단·문제 사이 빈 줄
        out.append("   ".join(a[4] for a in r))
        prev_bottom = max(a[3] for a in r)
    return out


def page_reading_text(page: pymupdf.Page) -> str:
    """한 쪽의 글자를 읽는 순서대로 (여러 단이면 단 순서대로)"""
    horiz, other = _page_lines(page)
    width = page.rect.width
    gutters = _find_gutters(horiz, width)
    if not gutters:
        gutters = _image_gutters(page, horiz)
        if gutters:
            horiz = _split_at(horiz, gutters, width)
    parts: List[str] = []

    def emit(block: List[str]) -> None:
        if not block:
            return
        if parts and parts[-1] != "":
            parts.append("")
        parts.extend(block)

    if not gutters:
        emit(_rows_text(horiz))
    else:
        # 단 경계를 가로지르는 글줄(제목·머리말 등)이 나오면 거기서 끊고, 그 사이는 단 순서대로
        def col_of(l: Line) -> int:
            xc = (l[0] + l[2]) / 2
            return sum(1 for g in gutters if xc > g)

        spanning = sorted((l for l in horiz if _is_spanning(l, gutters, width)),
                          key=lambda l: (l[1] + l[3]) / 2)
        cols = [l for l in horiz if not _is_spanning(l, gutters, width)]
        cuts = [(l[1] + l[3]) / 2 for l in spanning]
        bounds = [-1e9] + cuts + [1e9]
        for k in range(len(bounds) - 1):
            if k > 0:
                emit(_rows_text([spanning[k - 1]]))
            seg = [l for l in cols if bounds[k] <= (l[1] + l[3]) / 2 < bounds[k + 1]]
            for c in range(len(gutters) + 1):
                emit(_rows_text([l for l in seg if col_of(l) == c]))
    emit(_rows_text(other))
    while parts and parts[-1] == "":
        parts.pop()
    return "\n".join(parts)


def write_text_file(pdf_path: Path, txt_path: Path) -> Tuple[int, int]:
    """
    PDF 글자를 쪽 표시와 함께 .txt(UTF-8)로 저장.
    반환: (전체 쪽 수, 글자가 없는 쪽 수)
    """
    chunks: List[str] = []
    empty = 0
    with pymupdf.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc):
            txt = page_reading_text(page)
            if not txt.strip():
                empty += 1
            chunks.append(f"=== {i + 1}쪽 ===\n{txt}".rstrip())
        n = len(doc)
    # 윈도우 메모장에서도 한글이 깨지지 않도록 BOM 포함 UTF-8
    txt_path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8-sig")
    return n, empty


def txt_path_for(output_pdf: Path) -> Path:
    return output_pdf.with_suffix(".txt")


def default_txt_note(ocr_mode: Optional[str]) -> str:
    return "(OCR을 껐으면 원래 글자가 없는 쪽은 비어 있게 됨)" if ocr_mode == "off" else ""
