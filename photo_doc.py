"""
photo_doc.py — 휴대폰으로 찍은 문서 사진에서 종이만 찾아 반듯하게 펴기 (numpy + PyMuPDF만 사용)

원리
  1. 사진을 작게 줄여(긴 변 480px) 가운데 부분에서 종이 색을 추정
  2. 종이 색과 비슷하고 충분히 밝은 픽셀 = 종이 후보 (책상 나무결·바닥 등은 채도·밝기가 달라 빠짐)
  3. 가장자리에서 이어지는 '종이 아닌 영역'을 배경으로 보고, 나머지(글자 구멍 포함)를 종이 영역으로 채움
  4. 종이 영역의 볼록 껍질을 꼭짓점 4개로 줄이고, 네 변을 경계점에 직선으로 다시 맞춰 모서리를 정밀하게 구함
  5. 원래 해상도에서 원근(투시) 변환으로 종이만 직사각형으로 펴서 잘라냄

종이와 배경이 잘 구분되지 않거나(흰 책상 위 흰 종이 등) 이미 종이만 찍힌 스캔이면 아무것도 하지 않음.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import pymupdf

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif", ".webp", ".heic", ".heif", ".jxr", ".pnm", ".pbm", ".pgm", ".ppm"}

_DETECT_SIDE = 480        # 종이 찾기용 축소 이미지 긴 변(px)
_JPEG_QUALITY = 90
_UPSCALE_TARGET = 2400.0  # 저해상도 사진은 긴 변이 이 정도가 되도록 키워서 처리 (최대 2배)
_STRIP = 256              # 펴기(원근 변환) 때 한 번에 처리하는 행 수


# ---------------------------------------------------------------- 작은 형태학 연산 (bool 배열)

def _shift_or(m: np.ndarray) -> np.ndarray:
    out = m.copy()
    out[1:] |= m[:-1]
    out[:-1] |= m[1:]
    out[:, 1:] |= m[:, :-1]
    out[:, :-1] |= m[:, 1:]
    return out


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    for _ in range(r):
        m = _shift_or(m)
    return m


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    return ~_dilate(~m, r)


def _reconstruct(seed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """seed에서 시작해 mask 안에서 4-이웃으로 이어진 영역 전체 (flood fill)"""
    cur = seed & mask
    while True:
        # 한 번에 여러 칸씩 번지게 해 반복 횟수를 줄임
        nxt = cur
        for _ in range(8):
            nxt = _shift_or(nxt) & mask
        if np.array_equal(nxt, cur):
            return cur
        cur = nxt


def _otsu(vals: np.ndarray) -> float:
    hist, edges = np.histogram(vals, bins=256)
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return float(edges[128])
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * centers)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m0 * total) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = 0
    return float(centers[int(np.argmax(between))])


# ---------------------------------------------------------------- 기하

def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """monotone chain. pts: (N,2) -> 반시계 방향 꼭짓점 (M,2)"""
    p = np.unique(pts, axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(tuple(q))
    upper: List = []
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(tuple(q))
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def _poly_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _reduce_to_quad(hull: np.ndarray) -> Optional[np.ndarray]:
    """볼록 다각형에서 면적 손실이 가장 작은 꼭짓점부터 지워 4각형으로 줄임"""
    pts = [tuple(p) for p in hull]
    if len(pts) < 4:
        return None
    while len(pts) > 4:
        n = len(pts)
        best_i, best_loss = 0, float("inf")
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            loss = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
            if loss < best_loss:
                best_i, best_loss = i, loss
        pts.pop(best_i)
    return np.array(pts, dtype=np.float64)


def _order_corners(q: np.ndarray) -> np.ndarray:
    """왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래 순서로 정렬"""
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]          # 화면 좌표(y 아래)에서 시계 방향
    start = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -start, axis=0)


def _fit_line(pts: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """최소제곱 직선: (점, 방향 단위벡터)"""
    if len(pts) < 5:
        return None
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def _intersect(l1, l2) -> Optional[np.ndarray]:
    (p, d), (q, e) = l1, l2
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-9:
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t * d


def _refine_quad(quad: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    """각 변 근처의 경계점에 직선을 다시 맞추고, 이웃 변끼리 교차점을 새 모서리로"""
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 1:
            return quad
        d = ab / L
        nrm = np.array([-d[1], d[0]])
        rel = boundary - a
        t = rel @ d
        dist = np.abs(rel @ nrm)
        # 모서리 부근(접힘·그림자)은 빼고 변 가운데 80%만 사용
        sel = (t > 0.1 * L) & (t < 0.9 * L) & (dist < max(3.0, 0.03 * L))
        fit = _fit_line(boundary[sel])
        lines.append(fit if fit is not None else (a, d))
    out = []
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])
        if p is None or np.hypot(*(p - quad[i])) > 0.1 * max(1.0, _diag(quad)):
            p = quad[i]
        out.append(p)
    return np.array(out)


def _sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    xi = np.clip(np.round(x - 0.5).astype(np.int64), 0, w - 1)
    yi = np.clip(np.round(y - 0.5).astype(np.int64), 0, h - 1)
    return img[yi, xi]


def _snap_to_edges(quad: np.ndarray, paperness: np.ndarray, inset: float = 1.0) -> np.ndarray:
    """
    각 변을 실제 종이 경계(종이다움이 안쪽→바깥쪽으로 가장 크게 떨어지는 곳)로 옮겨 다시 맞춤.
    종이 가장자리 그림자 때문에 영역이 조금 안쪽으로 잡혀도 실제 테두리로 넓혀 줌.
    마지막에 inset 픽셀만큼 안쪽으로 들여 배경이 가는 선으로 남지 않게 함.
    """
    h, w = paperness.shape
    lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 10:
            return quad
        d = ab / L
        out_n = -np.array([-d[1], d[0]])  # 시계 방향 꼭짓점 순서 -> 바깥쪽 법선
        K = int(max(4, round(0.05 * L)))
        offs = np.arange(-K, K + 1, dtype=np.float64)
        ts = np.linspace(0.1, 0.9, 40) * L
        P0 = a[None, :] + ts[:, None] * d[None, :]                    # (T,2)
        pts = P0[:, None, :] + offs[None, :, None] * out_n[None, None, :]  # (T,O,2)
        f = _sample(paperness, pts[..., 0], pts[..., 1])              # (T,O)
        # 안쪽 2칸 평균 - 바깥쪽 2칸 평균
        fp = np.pad(f, ((0, 0), (2, 2)), mode="edge")
        drop = (fp[:, 0:-4] + fp[:, 1:-3]) / 2 - (fp[:, 3:-1] + fp[:, 4:]) / 2
        best = np.argmax(drop, axis=1)
        strength = drop[np.arange(len(ts)), best]
        # 사진 밖으로 나가는 위치는 제외
        cand = P0 + offs[best][:, None] * out_n[None, :]
        ok = (strength > 0.08) & (cand[:, 0] > 1) & (cand[:, 0] < w - 1) & (cand[:, 1] > 1) & (cand[:, 1] < h - 1)
        if ok.sum() < 8:
            lines.append((a - out_n * inset, d))
            continue
        o = offs[best][ok]
        med = float(np.median(o))
        keep = np.abs(o - med) <= 1.5
        if keep.sum() < 8:
            lines.append((a - out_n * inset, d))
            continue
        fit = _fit_line(cand[ok][keep])
        c, dd = fit
        if np.dot(dd, d) < 0:
            dd = -dd
        lines.append((c - out_n * inset, dd))
    out = []
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])
        if p is None or np.hypot(*(p - quad[i])) > 0.1 * max(1.0, _diag(quad)):
            return quad
        out.append(p)
    return np.array(out)


def _expand_for_bulges(quad: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    """
    펼친 책처럼 테두리가 휘어 사각형 밖으로 불룩 나온 변은 바깥으로 넓혀 종이 전체를 담음
    (휘어진 면은 나중에 dewarp_curl이 곧게 폄). 반듯한 종이는 그대로.
    """
    lines = []
    changed = False
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        L = float(np.hypot(*ab))
        if L < 10:
            return quad
        d = ab / L
        out_n = -np.array([-d[1], d[0]])
        opp = 0.5 * (np.hypot(*(quad[(i + 2) % 4] - b)) + np.hypot(*(quad[(i + 3) % 4] - a)))
        rel = boundary - a
        t = rel @ d
        dist = rel @ out_n
        sel = (t > 0.05 * L) & (t < 0.95 * L) & (dist > 0) & (dist < 0.1 * opp)
        push = float(np.percentile(dist[sel], 99)) if sel.sum() > 10 else 0.0
        if push > 0.015 * opp:
            lines.append((a + out_n * (push + 1.0), d))
            changed = True
        else:
            lines.append((a, d))
    if not changed:
        return quad
    out = []
    for i in range(4):
        p = _intersect(lines[i - 1], lines[i])
        if p is None:
            return quad
        out.append(p)
    return np.array(out)


def _diag(q: np.ndarray) -> float:
    return float(max(np.hypot(*(q[2] - q[0])), np.hypot(*(q[3] - q[1]))))


def _quad_angles_ok(q: np.ndarray, lo: float = 55.0, hi: float = 125.0) -> bool:
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosang = float(np.dot(v1, v2) / max(1e-9, np.hypot(*v1) * np.hypot(*v2)))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        if not (lo <= ang <= hi):
            return False
    return True


# ---------------------------------------------------------------- 종이 찾기

def _paper_region(paper: np.ndarray, center: Tuple[int, int, int, int]) -> np.ndarray:
    """종이 후보 픽셀 -> 가운데를 포함하는 종이 덩어리 (글자·표 구멍은 채움)"""
    cy0, cy1, cx0, cx1 = center
    # 작은 틈 메우기 (종이 가장자리의 얇은 선 때문에 배경이 종이 안으로 새어 들지 않게)
    paper = _erode(_dilate(paper, 2), 2)
    # 사진 가장자리에서 이어지는 '종이 아님' = 배경, 나머지(글자·표 구멍 포함) = 종이
    border = np.zeros_like(paper)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    background = _reconstruct(border & ~paper, ~paper)
    region = ~background
    # 가운데를 포함하는 덩어리 하나만 (책상 위 다른 흰 물건 제외)
    seed = np.zeros_like(region)
    seed[cy0:cy1, cx0:cx1] = region[cy0:cy1, cx0:cx1]
    region = _reconstruct(seed, region)
    # 가장자리 들쭉날쭉한 부분 정리
    return _dilate(_erode(region, 2), 2)


def detect_paper_quad(rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    축소한 RGB 사진(H,W,3 uint8)에서 종이의 네 모서리를 찾음.
    반환: (4,2) [왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래] 픽셀 좌표 또는 None(못 찾음/필요 없음)
    """
    h, w = rgb.shape[:2]
    if h < 40 or w < 40:
        return None
    a = rgb.astype(np.float32)
    v = a.max(axis=2)
    mn = a.min(axis=2)
    s = (v - mn) / np.maximum(v, 1.0)
    # 밝기와 무관한 색 성분 (조명 그림자에 덜 민감)
    tot = np.maximum(a.sum(axis=2), 1.0)
    cr, cg = a[:, :, 0] / tot, a[:, :, 1] / tot

    # 가운데 영역의 밝은 픽셀(글자 제외)로 종이 색 추정
    cy0, cy1, cx0, cx1 = int(h * 0.3), int(h * 0.7), int(w * 0.3), int(w * 0.7)
    cv = v[cy0:cy1, cx0:cx1]
    bright = cv >= np.percentile(cv, 60)
    if bright.sum() < 50:
        return None
    pv = float(np.median(cv[bright]))
    ps = float(np.median(s[cy0:cy1, cx0:cx1][bright]))
    pr = float(np.median(cr[cy0:cy1, cx0:cx1][bright]))
    pg = float(np.median(cg[cy0:cy1, cx0:cx1][bright]))
    if pv < 90:  # 가운데가 너무 어두우면 종이 사진이 아님
        return None

    # 종이와 다른 정도: 색(채도·색 성분) 차이 + 종이보다 어두운 정도
    chroma = np.hypot(cr - pr, cg - pg) * 6.0 + np.abs(s - ps) * 1.5
    ys_, xs_ = np.mgrid[0:h, 0:w]
    xn, yn = xs_ / w - 0.5, ys_ / h - 0.5
    expected_v = np.full((h, w), pv, dtype=np.float64)
    region = None
    thr = 0.3
    score = chroma
    for it in range(2):
        dark = np.clip((expected_v - v) / np.maximum(expected_v, 1.0), 0.0, 1.0) * 2.5
        score = chroma + dark
        thr = _otsu(np.clip(score, 0, 2.0))
        thr = min(max(thr, 0.18), 0.6)
        region = _paper_region(score < thr, (cy0, cy1, cx0, cx1))
        if it == 0:
            # 조명 기울기(한쪽이 어두운 사진) 보정: 종이 영역의 밝은 픽셀로 밝기 평면 a + b·x + c·y 를 맞춤
            sel = region & (v >= 0.8 * pv)
            if sel.sum() < 200:
                break
            A = np.stack([np.ones(int(sel.sum())), xn[sel], yn[sel]], axis=1)
            coef, *_ = np.linalg.lstsq(A, v[sel].astype(np.float64), rcond=None)
            if abs(coef[1]) + abs(coef[2]) < 0.05 * pv:
                break  # 조명이 고르면 다시 할 필요 없음
            expected_v = np.clip(coef[0] + coef[1] * xn + coef[2] * yn, pv * 0.5, 255.0)

    area_frac = float(region.mean())
    if area_frac < 0.08:
        return None

    # 경계 픽셀
    edge = region & ~_erode(region, 1)
    ys, xs = np.nonzero(edge)
    if len(xs) < 40:
        return None
    boundary = np.stack([xs, ys], axis=1).astype(np.float64) + 0.5

    hull = _convex_hull(boundary)
    quad = _reduce_to_quad(hull)
    if quad is None:
        return None
    quad = _order_corners(quad)
    quad = _refine_quad(quad, boundary)
    quad = _snap_to_edges(quad, v / 255.0 - chroma)
    quad = _expand_for_bulges(quad, boundary)
    quad[:, 0] = np.clip(quad[:, 0], 0, w)
    quad[:, 1] = np.clip(quad[:, 1], 0, h)

    q_area = _poly_area(quad)
    img_area = float(w * h)
    # 거의 사진 전체가 종이면(이미 스캔처럼 잘린 사진) 손댈 필요 없음
    if q_area > 0.93 * img_area or q_area < 0.08 * img_area:
        return None
    if not _quad_angles_ok(quad):
        return None
    # 찾은 영역이 사각형을 대부분 채워야 함 (모양이 사각형이 아니면 종이가 아님)
    if region.sum() < 0.85 * q_area or region.sum() > 1.08 * q_area:
        return None
    # 바깥 배경이 종이와 충분히 달라야 함
    outside = ~_dilate(region, 3)
    if outside.sum() < 0.03 * img_area:
        return None
    if float(np.median(score[outside])) < thr * 1.3:
        return None
    return quad


# ---------------------------------------------------------------- 경계선으로 종이 찾기 (흰 책상 위 흰 책)

_HOUGH_NTH = 720


def _edge_points(rgb: np.ndarray):
    """가는 밝기 경계 점(방향 극대)과 밝아지는 쪽 각도"""
    h, w = rgb.shape[:2]
    a = rgb.astype(np.float32)
    g = _box_mean(a.mean(axis=2), 1)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) * 0.5
    gy[1:-1] = (g[2:] - g[:-2]) * 0.5
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)
    q = (np.round(ang / (np.pi / 4)).astype(int)) % 4
    keep = mag > 2.5
    for k, (dy, dx) in {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}.items():
        m = q == k
        fwd = np.roll(np.roll(mag, -dy, 0), -dx, 1)
        bwd = np.roll(np.roll(mag, dy, 0), dx, 1)
        keep &= ~m | ((mag >= fwd) & (mag >= bwd))
    keep[:3] = keep[-3:] = False; keep[:, :3] = keep[:, -3:] = False
    ey, ex = np.nonzero(keep)
    return ex.astype(np.float64), ey.astype(np.float64), ang[ey, ex]


def _ink_xy(rgb: np.ndarray):
    """주변 종이보다 30% 넘게 어두운 점(글자) 좌표"""
    h, w = rgb.shape[:2]
    v = rgb.astype(np.float32).max(axis=2)
    r = max(2, int(round(max(h, w) * 0.015)))
    bg = _box_mean(_max_filter(v, r), r * 2)
    ink = (bg - v) / np.maximum(bg, 1.0) > 0.3
    ink[:3] = ink[-3:] = False; ink[:, :3] = ink[:, -3:] = False
    iy, ix = np.nonzero(ink)
    return ix.astype(np.float64), iy.astype(np.float64)


def _clip_len(th, rho, box):
    """선 x cos + y sin = rho 가 box(x0,y0,x1,y1) 안에 걸친 길이"""
    x0, y0, x1, y1 = box
    c, s = math.cos(th), math.sin(th)
    pts = []
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        d0 = ax * c + ay * s - rho; d1 = bx * c + by * s - rho
        if d0 * d1 <= 0 and d0 != d1:
            t = d0 / (d0 - d1)
            pts.append((ax + t * (bx - ax), ay + t * (by - ay)))
    if len(pts) < 2:
        return 0.0
    return max(math.hypot(p[0] - q[0], p[1] - q[1]) for p in pts for q in pts)


def _best_edge_line(ex, ey, eth, ix, iy, box, od, dim):
    """box 안의 경계점으로 '바깥 방향 법선이 od 근처'인 가장 뚜렷한 직선 (바깥쪽에 글자가 없어야 함)"""
    x0, y0, x1, y1 = box
    m = (ex >= x0) & (ex < x1) & (ey >= y0) & (ey < y1)
    ex, ey, eth = ex[m], ey[m], eth[m]
    mi = (ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1)
    ix, iy = ix[mi], iy[mi]
    if len(ex) < 20:
        return None
    thetas = np.arange(_HOUGH_NTH) * (2 * np.pi / _HOUGH_NTH)
    best = None
    for flip in (0.0, np.pi):
        center = od + flip
        dd = (eth - center + np.pi) % (2 * np.pi) - np.pi
        sel = np.abs(dd) < math.radians(33)
        if sel.sum() < 20:
            continue
        sx, sy, st = ex[sel], ey[sel], eth[sel]
        diag = int(math.hypot(x1, y1)) + 2
        acc = np.zeros((_HOUGH_NTH, 2 * diag + 1), np.int32)
        base = np.round(st / (2 * np.pi / _HOUGH_NTH)).astype(int)
        for off in range(-6, 7):
            ti = (base + off) % _HOUGH_NTH
            rho = np.round(sx * np.cos(thetas[ti]) + sy * np.sin(thetas[ti])).astype(int) + diag
            np.add.at(acc, (ti, rho), 1)
        for fi in np.argsort(acc, axis=None)[::-1][:40]:
            ti, ri = np.unravel_index(fi, acc.shape)
            votes = acc[ti, ri]
            if votes < 0.1 * dim:
                break
            th = thetas[ti]; rho = ri - diag
            L = _clip_len(th, rho, box)
            if L < 0.2 * dim:
                continue
            support = votes / L
            if support < 0.2:
                continue
            c, s = math.cos(th), math.sin(th)
            sign_out = 1.0 if math.cos(th - od) > 0 else -1.0
            if len(ix) and ((ix * c + iy * s - rho) * sign_out > 2.0).mean() > 0.01:
                continue
            if best is None or votes > best[0]:
                best = (votes, th, rho, support)
    return best


def _to_line(th, rho):
    c, s = math.cos(th), math.sin(th)
    return (np.array([rho * c, rho * s]), np.array([-s, c]))


def detect_paper_quad_edges(rgb: np.ndarray) -> Optional[np.ndarray]:
    """
    종이와 책상 색이 거의 같아(흰 책상 위 흰 책) 색으로 종이를 못 찾을 때, 밝기가 바뀌는 곧은 경계선으로 찾음.
    위·아래·왼·오른 변을 반쪽씩 따로 찾아(펼친 책은 제본선에서 꺾임) 바깥 네 모서리를 이음.
    못 찾은 변은 사진 테두리. 두 변 이상 찾아야 함.
    """
    h, w = rgb.shape[:2]
    ex, ey, eth = _edge_points(rgb)
    ix, iy = _ink_xy(rgb)
    if len(ix) < 200:
        return None
    hw, hh = w / 2.0, h / 2.0
    od = {"top": -np.pi / 2, "bottom": np.pi / 2, "left": np.pi, "right": 0.0}
    boxes = {
        ("top", 0): (0, 0, hw, hh), ("top", 1): (hw, 0, w, hh),
        ("bottom", 0): (0, hh, hw, h), ("bottom", 1): (hw, hh, w, h),
        ("left", 0): (0, 0, hw, hh), ("left", 1): (0, hh, hw, h),
        ("right", 0): (hw, 0, w, hh), ("right", 1): (hw, hh, w, h),
    }
    found = {}
    for key, box in boxes.items():
        dim = (box[2] - box[0]) if key[0] in ("top", "bottom") else (box[3] - box[1])
        b = _best_edge_line(ex, ey, eth, ix, iy, box, od[key[0]], dim)
        if b is not None:
            found[key] = b
    frame = {"top": _to_line(-np.pi / 2, 0.0), "bottom": _to_line(np.pi / 2, float(h)),
             "left": _to_line(np.pi, 0.0), "right": _to_line(0.0, float(w))}
    nsides = len({k[0] for k in found})
    if nsides < 2:
        return None

    def line(side, half):
        b = found.get((side, half)) or found.get((side, 1 - half))
        return frame[side] if b is None else _to_line(b[1], b[2])

    cs = [_intersect(line("left", 0), line("top", 0)), _intersect(line("top", 1), line("right", 0)),
          _intersect(line("right", 1), line("bottom", 1)), _intersect(line("bottom", 0), line("left", 1))]
    if any(c is None for c in cs):
        return None
    q = np.array(cs)
    if not _quad_angles_ok(q):
        return None
    if _poly_area(q) < 0.25 * w * h:
        return None
    return q


# ---------------------------------------------------------------- 펴기 (원근 변환)

def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """dst(출력 좌표) -> src(원본 좌표)로 보내는 3x3 행렬"""
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    hvec = np.linalg.solve(np.array(A, dtype=np.float64), np.array(b, dtype=np.float64))
    return np.append(hvec, 1.0).reshape(3, 3)


def _cubic_weights(t: np.ndarray) -> List[np.ndarray]:
    """Catmull-Rom 3차 보간 가중치 (이웃 4점: -1, 0, 1, 2)"""
    t2, t3 = t * t, t * t * t
    return [(-t3 + 2 * t2 - t) * 0.5, (3 * t3 - 5 * t2 + 2) * 0.5,
            (-3 * t3 + 4 * t2 + t) * 0.5, (t3 - t2) * 0.5]


def _warp(img: np.ndarray, quad: np.ndarray, out_w: int, out_h: int, fill=None, cubic: bool = False) -> np.ndarray:
    """img(H,W,C uint8)의 quad 영역을 out_w x out_h 직사각형으로 펴서 반환 (양선형, cubic이면 3차 보간)"""
    H, W, C = img.shape
    dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float64)
    M = _homography(quad, dst)
    out = np.empty((out_h, out_w, C), dtype=np.uint8)
    xs = np.arange(out_w, dtype=np.float64) + 0.5
    src = img
    for r0 in range(0, out_h, _STRIP):
        r1 = min(out_h, r0 + _STRIP)
        ys = np.arange(r0, r1, dtype=np.float64)[:, None] + 0.5
        X = M[0, 0] * xs + M[0, 1] * ys + M[0, 2]
        Y = M[1, 0] * xs + M[1, 1] * ys + M[1, 2]
        Z = M[2, 0] * xs + M[2, 1] * ys + M[2, 2]
        sx = (X / Z - 0.5).astype(np.float32)
        sy = (Y / Z - 0.5).astype(np.float32)
        x0 = np.floor(sx)
        y0 = np.floor(sy)
        if cubic:
            # 확대할 때 양선형보다 덜 흐려짐 (글자 테두리가 또렷하게)
            wx = _cubic_weights((sx - x0)[:, :, None])
            wy = _cubic_weights((sy - y0)[:, :, None])
            xi = x0.astype(np.int64); yi = y0.astype(np.int64)
            acc = np.zeros(sx.shape + (C,), np.float32)
            for j in range(4):
                yy = np.clip(yi + j - 1, 0, H - 1)
                row = np.zeros_like(acc)
                for i in range(4):
                    row += src[yy, np.clip(xi + i - 1, 0, W - 1)] * wx[i]
                acc += row * wy[j]
            out[r0:r1] = np.clip(acc + 0.5, 0, 255).astype(np.uint8)
        else:
            fx = (sx - x0)[:, :, None]
            fy = (sy - y0)[:, :, None]
            x0 = np.clip(x0.astype(np.int64), 0, W - 1)
            y0 = np.clip(y0.astype(np.int64), 0, H - 1)
            x1 = np.minimum(x0 + 1, W - 1)
            y1 = np.minimum(y0 + 1, H - 1)
            top = src[y0, x0] * (1 - fx) + src[y0, x1] * fx
            bot = src[y1, x0] * (1 - fx) + src[y1, x1] * fx
            out[r0:r1] = np.clip(top * (1 - fy) + bot * fy + 0.5, 0, 255).astype(np.uint8)
        if fill is not None:
            outside = (sx < -0.5) | (sx > W - 0.5) | (sy < -0.5) | (sy > H - 0.5)
            if outside.any():
                out[r0:r1][outside] = np.clip(np.asarray(fill, dtype=np.float64)[:C] + 0.5, 0, 255).astype(np.uint8)
    return out


def _pixmap_to_array(pix: pymupdf.Pixmap) -> np.ndarray:
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return a[:, :, :3] if pix.n >= 3 else a[:, :, :1]


def find_paper_in_page(page: pymupdf.Page) -> Optional[np.ndarray]:
    """페이지(사진 한 장)에서 종이 모서리를 페이지 좌표(pt)로 반환"""
    return _find_paper(page)[0]


def _find_paper(page: pymupdf.Page) -> Tuple[Optional[np.ndarray], bool]:
    """(종이 모서리(pt) 또는 None, 색이 아니라 경계선으로 찾았는지)"""
    r = page.rect
    zoom = _DETECT_SIDE / max(r.width, r.height)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
    rgb = _pixmap_to_array(pix)
    quad = detect_paper_quad(rgb)
    by_edges = False
    if quad is None:
        quad = detect_paper_quad_edges(rgb)
        by_edges = quad is not None
    if quad is None:
        return None, False
    return quad / zoom + np.array([r.x0, r.y0]), by_edges


def _render_page_array(page: pymupdf.Page) -> Tuple[np.ndarray, float]:
    """페이지 안 사진의 실제 해상도로 렌더링. 반환: (RGB 배열, pt당 픽셀 수)"""
    r = page.rect
    px_per_pt = 1.0
    for img in page.get_images(full=True):
        try:
            ir = page.get_image_rects(img[0])
        except Exception:
            ir = []
        if ir and ir[0].width > 0:
            px_per_pt = max(px_per_pt, max(img[2], img[3]) / max(ir[0].width, ir[0].height))
    long_pt = max(r.width, r.height)
    px_per_pt = min(px_per_pt, 8000.0 / long_pt)  # 렌더링 크기 상한
    pix = page.get_pixmap(matrix=pymupdf.Matrix(px_per_pt, px_per_pt), colorspace=pymupdf.csRGB, alpha=False)
    return np.ascontiguousarray(_pixmap_to_array(pix)), px_per_pt


def _warp_quad(img: np.ndarray, q: np.ndarray, max_side_px: int = 4200) -> np.ndarray:
    top = np.hypot(*(q[1] - q[0])); bottom = np.hypot(*(q[2] - q[3]))
    left = np.hypot(*(q[3] - q[0])); right = np.hypot(*(q[2] - q[1]))
    out_w = max(top, bottom)
    out_h = max(left, right)
    # 해상도가 낮은 사진(메신저로 줄어든 사진 등)은 처음 펼 때 키워 둠: 뒤의 휘어짐·글줄 보정에서 덜 흐려짐
    s = min(_upscale_factor(out_w, out_h), max_side_px / max(out_w, out_h))
    out_w = max(16, int(round(out_w * s)))
    out_h = max(16, int(round(out_h * s)))
    return np.ascontiguousarray(_warp(img, q, out_w, out_h, cubic=True))


def _upscale_factor(w: float, h: float) -> float:
    """긴 변이 2400px보다 작으면 최대 2배까지 키울 배율"""
    return float(min(2.0, max(1.0, _UPSCALE_TARGET / max(w, h, 1.0))))


def _encode_jpeg(arr: np.ndarray) -> bytes:
    h, w = arr.shape[:2]
    pix = pymupdf.Pixmap(pymupdf.csRGB, w, h, np.ascontiguousarray(arr).tobytes(), False)
    return pix.tobytes("jpeg", jpg_quality=_JPEG_QUALITY)


def flatten_paper(page: pymupdf.Page, quad_pt: np.ndarray, max_side_px: int = 4200) -> Tuple[bytes, int, int]:
    """페이지의 quad(pt) 영역을 원래 사진 해상도로 펴서 JPEG로 반환: (jpeg bytes, 폭 px, 높이 px)"""
    img, k = _render_page_array(page)
    q = (quad_pt - np.array([page.rect.x0, page.rect.y0])) * k
    arr = _warp_quad(img, q, max_side_px)
    return _encode_jpeg(arr), arr.shape[1], arr.shape[0]


# ---------------------------------------------------------------- 펴진 종이 다듬기 (책 휘어짐·손가락)

def _downsample(arr: np.ndarray, side: int = 600) -> Tuple[np.ndarray, int]:
    """블록 평균으로 축소. 반환: (float32 작은 배열, 축소 배율 f)"""
    H, W = arr.shape[:2]
    f = max(1, int(math.ceil(max(H, W) / side)))
    h, w = H // f, W // f
    small = arr[:h * f, :w * f].reshape(h, f, w, f, -1).mean(axis=(1, 3), dtype=np.float32)
    return small, f


def _box_mean(a: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    p = np.pad(a.astype(np.float64), r, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    return ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)).astype(np.float32)


def _max_filter(a: np.ndarray, r: int) -> np.ndarray:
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


def _analyze_flat(small: np.ndarray) -> dict:
    """펴진 종이(작은 배열)에서 종이다운 픽셀·색이 다른 픽셀 지도 계산"""
    a = small[:, :, :3]
    h, w = a.shape[:2]
    v = a.max(axis=2)
    mn = a.min(axis=2)
    s = (v - mn) / np.maximum(v, 1.0)
    tot = np.maximum(a.sum(axis=2), 1.0)
    cr, cg = a[:, :, 0] / tot, a[:, :, 1] / tot
    bright = v >= np.percentile(v, 70)
    pr, pg, ps = (float(np.median(x[bright])) for x in (cr, cg, s))
    chroma = np.hypot(cr - pr, cg - pg) * 6.0 + np.abs(s - ps) * 1.5
    # 종이 밝기: 글자를 지운 국소 최대값을 부드럽게 (조명·휘어짐 그림자 반영)
    r = max(2, int(round(max(h, w) * 0.015)))
    bg = _box_mean(_max_filter(v, r), r * 2)
    dark = np.clip((bg - v) / np.maximum(bg, 1.0), 0.0, 1.0)
    # 그림자 진 큰 영역은 bg도 같이 어두워지므로, 전체 종이 밝기 대비 어두움도 함께 봄
    pv = float(np.median(v[bright]))
    gdark = np.clip((pv - bg) / max(pv, 1.0), 0.0, 1.0)
    paper = (chroma < 0.3) & (gdark < 0.45)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    skin_like = (chroma > 0.35) & (R > G) & (G > B) & (R - B > 25) & (v > 50)
    return {"paper": paper, "colored": skin_like, "dark": dark, "v": v, "pv": pv}


def _running_median(x: np.ndarray, valid: np.ndarray, win: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    half = max(1, win // 2)
    for i in range(n):
        seg = x[max(0, i - half):i + half + 1][valid[max(0, i - half):i + half + 1]]
        if len(seg) >= max(3, half // 2):
            out[i] = np.median(seg)
    idx = np.arange(n)
    ok = ~np.isnan(out)
    if ok.sum() < 2:
        return out
    return np.interp(idx, idx[ok], out[ok])


def _gauss_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def _edge_curves(paper: np.ndarray, framed: bool) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """종이 영역의 위·아래 경계선(열마다 y)과 거울 모양 정도(-상관계수). 휘어짐이 뚜렷하지 않으면 None"""
    h, w = paper.shape
    # 글자·표 구멍 채우기: 가장자리에서 이어지는 '종이 아님'만 배경
    region = _paper_region(paper, (int(h * .3), int(h * .7), int(w * .3), int(w * .7)))
    col = region.sum(axis=0)
    valid = col > 0.5 * h
    if valid.mean() < 0.6:
        return None
    top = np.where(valid, region.argmax(axis=0), 0).astype(np.float64)
    bot = np.where(valid, h - 1 - region[::-1].argmax(axis=0), h - 1).astype(np.float64)
    win = max(5, int(w * 0.07))
    top = _running_median(top, valid, win)
    bot = _running_median(bot, valid, win)
    if np.isnan(top).any() or np.isnan(bot).any():
        return None
    # 작은 해상도의 계단 모양 오차가 글줄 물결로 옮겨지지 않도록 가우시안으로 매끈하게
    top = _gauss_smooth(top, max(2.0, w * 0.025))
    bot = _gauss_smooth(bot, max(2.0, w * 0.025))
    xs = np.arange(w)

    def detrend(c):
        return c - np.polyval(np.polyfit(xs[valid], c[valid], 1), xs)

    dt, db = detrend(top)[valid], detrend(bot)[valid]
    bt, bb = float(np.max(np.abs(dt))), float(np.max(np.abs(db)))
    amount = max(bt, bb) / h
    if amount < 0.012 or min(bt, bb) < 0.4 * max(bt, bb):
        return None
    # 책이 휘면 위 경계가 올라가는 곳에서 아래 경계는 내려감(거울 모양).
    # 손가락이 가장자리를 가린 자국은 한쪽에만 생기므로 이 조건으로 걸러짐
    if np.std(dt) < 1e-6 or np.std(db) < 1e-6:
        return None
    corr = float(np.corrcoef(dt, db)[0, 1])
    if corr > -0.7:
        return None
    # 종이를 찾아 편 사진(framed)은 테두리가 가장자리에 닿는 게 정상.
    # 사진 전체를 쓰는 경우에는 경계가 대부분 사진 가장자리에 붙어 있으면(잘려서 안 보임) 믿을 수 없음
    if not framed:
        inside = ((top > 1) & (bot < h - 2))[valid].mean()
        if inside < 0.6:
            return None
    return top, bot + 1.0, -corr


def dewarp_curl(arr: np.ndarray, framed: bool = True) -> Optional[Tuple[np.ndarray, bool]]:
    """
    책 사진의 휘어진 위·아래 경계를 곧게: 열마다 위 경계->0, 아래 경계->높이로 세로 방향만 늘림.
    반환: (펴진 배열, 옆으로 누운 사진이라 가로·세로를 바꿔 폈는지) 또는 None
    """
    small, f = _downsample(arr)
    paper = _analyze_flat(small)["paper"]
    # 위·아래 경계가 휜 경우(보통)와 옆으로 누운 사진이라 좌·우 경계가 휜 경우 중 더 뚜렷한 쪽
    horiz = _edge_curves(paper, framed)
    vert = _edge_curves(np.ascontiguousarray(paper.T), framed)
    if horiz is None and vert is None:
        return None
    if vert is not None and (horiz is None or vert[2] > horiz[2]):
        out = _dewarp_rows(np.ascontiguousarray(arr.transpose(1, 0, 2)), vert[0], vert[1], f)
        return None if out is None else (np.ascontiguousarray(out.transpose(1, 0, 2)), True)
    out = _dewarp_rows(arr, horiz[0], horiz[1], f)
    return None if out is None else (out, False)


def straighten_text_lines(arr: np.ndarray, sideways: Optional[bool], min_bend: float = 0.0) -> Optional[np.ndarray]:
    """
    글줄 기준 보정 (sideways면 가로·세로를 바꿔서, None이면 글줄 방향을 보고 정함).
    바뀐 게 없으면 None
    """
    if sideways is None:
        sideways = not _lines_horizontal(arr)
    if sideways:
        t = _refine_if_lines(np.ascontiguousarray(arr.transpose(1, 0, 2)), min_bend)
        return None if t is None else np.ascontiguousarray(t.transpose(1, 0, 2))
    return _refine_if_lines(arr, min_bend)


def _periodicity(profile: np.ndarray) -> float:
    """단면이 얼마나 규칙적으로 반복되는지 (자기상관 첫 봉우리 높이, 0~1)"""
    p = profile - _gauss_smooth(profile, max(3.0, len(profile) / 40))
    n = len(p)
    if n < 40 or not np.any(p):
        return 0.0
    ac = np.correlate(p, p, mode="full")[n - 1:]
    ac = ac / max(ac[0], 1e-9)
    seg = ac[3:min(n // 3, 200)]
    peaks = [seg[i] for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1]]
    return float(max(peaks)) if peaks else 0.0


def _lines_horizontal(arr: np.ndarray) -> bool:
    """글줄이 가로로 놓였는지: 가로 글줄이면 위아래 방향 단면이 '글줄-줄 사이'로 규칙적으로 반복됨"""
    small, _ = _downsample(arr, 900)
    d = 255.0 - small[:, :, :3].mean(axis=2)
    h, w = d.shape
    c = d[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
    rows = _periodicity(c.mean(axis=1))
    cols = _periodicity(c.mean(axis=0))
    return rows >= cols


def _refine_if_lines(arr: np.ndarray, min_bend: float = 0.0) -> Optional[np.ndarray]:
    """글줄이 가로로 놓여 있으면 글줄 기준 보정 (아니면 None)"""
    if not _lines_horizontal(arr):
        return None
    out = None
    for i in range(2):  # 두 번째는 첫 번째가 덜 맞춘 부분을 마저 맞춤
        r = refine_by_text_lines(arr if out is None else out, min_bend if i == 0 else 0.0)
        if r is None:
            break
        out = r
    return out


def _dewarp_rows(arr: np.ndarray, top: np.ndarray, bot: np.ndarray, f: int) -> Optional[np.ndarray]:
    """열마다 top->0, bot->높이가 되도록 세로로만 다시 샘플링"""
    H, W = arr.shape[:2]
    w = len(top)
    # 작은 배열 열 -> 원래 열로 보간
    xs_small = (np.arange(w) + 0.5) * f
    xs_full = np.arange(W) + 0.5
    top_f = np.interp(xs_full, xs_small, top * f)
    bot_f = np.interp(xs_full, xs_small, bot * f)
    # 경계선 바로 바깥의 책상이 맨 윗줄·아랫줄에 섞여 들지 않도록 살짝 안쪽으로
    inset = max(2.0, 0.005 * H)
    top_f = top_f + inset
    bot_f = bot_f - inset
    # 들뜬 부분은 원근 때문에 커 보이므로, 가장 덜 들뜬 쪽(바닥에 붙은 부분) 높이를 실제 높이로 봄
    out_h = int(round(float(np.percentile(bot_f - top_f, 15))))
    if out_h < 16:
        return None
    out = np.empty((out_h, W, arr.shape[2]), dtype=np.uint8)
    cols = np.arange(W)
    for r0 in range(0, out_h, _STRIP):
        r1 = min(out_h, r0 + _STRIP)
        t = (np.arange(r0, r1, dtype=np.float64)[:, None] + 0.5) / out_h
        sy = top_f[None, :] + t * (bot_f - top_f)[None, :] - 0.5
        y0 = np.floor(sy)
        fy = (sy - y0).astype(np.float32)[:, :, None]
        y0 = np.clip(y0.astype(np.int64), 0, H - 1)
        y1 = np.minimum(y0 + 1, H - 1)
        out[r0:r1] = np.clip(arr[y0, cols] * (1 - fy) + arr[y1, cols] * fy + 0.5, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- 글자로 기울기·원근 바로잡기 (테두리가 안 보일 때)

def _ink_points(arr: np.ndarray, side: int = 1000) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, Tuple[int, int], np.ndarray]]:
    """축소 이미지에서 글자(잉크) 픽셀 좌표·진하기. 반환: (xs, ys, ws, 축소배율, (h, w), 종이색)"""
    small, f = _downsample(arr, side)
    rgb = small[:, :, :3]
    g = rgb.mean(axis=2)
    h, w = g.shape
    bg = _box_mean(_max_filter(g, max(2, int(max(h, w) * 0.012))), max(2, int(max(h, w) * 0.02)))
    D = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    ink = (D > 0.25) & (bg > 90)
    ys, xs = np.nonzero(ink)
    if len(xs) < 2000:
        return None
    if len(xs) > 250000:
        sel = np.random.default_rng(0).choice(len(xs), 250000, replace=False)
        ys, xs = ys[sel], xs[sel]
    paper = np.median(rgb[bg > np.percentile(bg, 60)].reshape(-1, 3), axis=0) if np.any(bg > 0) else np.array([255.0] * 3)
    return xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5, D[ys, xs].astype(np.float64), float(f), (h, w), paper


def _band_slope(xs, ys, ws, xc, y0, y1) -> Optional[Tuple[float, float]]:
    """가로 띠 안 글자들의 글줄 기울기(tan): 투영 단면이 가장 날카로운 각도. 반환: (기울기, 날카로움 비)"""
    m = (ys >= y0) & (ys < y1)
    if m.sum() < 300:
        return None
    x, y, wt = xs[m] - xc, ys[m], ws[m]
    pad = int(abs(x).max() * 0.4) + 2
    base = int(y0) - pad

    def score(t):
        yp = (y - t * x - base).astype(np.int64)
        ok = (yp >= 0)
        hist = np.bincount(yp[ok], weights=wt[ok])
        return float(np.sum(hist ** 2))

    angles = np.radians(np.arange(-20.0, 20.01, 0.5))
    sc = np.array([score(math.tan(a)) for a in angles])
    i = int(np.argmax(sc))
    fine = angles[i] + np.radians(np.arange(-0.5, 0.51, 0.05))
    sf = np.array([score(math.tan(a)) for a in fine])
    j = int(np.argmax(sf))
    ratio = sf[j] / max(1e-9, float(np.median(sc)))
    return math.tan(fine[j]), ratio


def _ransac_line(px: np.ndarray, py: np.ndarray, tol: float, min_inl: int,
                 b_expect: float = 0.0, max_dev_deg: float = 10.0) -> Optional[Tuple[float, float, int]]:
    """
    x = a + b*y 꼴 직선 (거의 세로인 여백선). 반환: (a, b, 인라이어 수)
    기울기 b는 글줄에 수직인 방향(b_expect)에서 max_dev_deg 이내만 후보로 봄
    """
    n = len(px)
    if n < min_inl:
        return None
    rng = np.random.default_rng(1)
    best = None
    lo = math.atan(b_expect) - math.radians(max_dev_deg)
    hi = math.atan(b_expect) + math.radians(max_dev_deg)
    for _ in range(400):
        i, j = rng.choice(n, 2, replace=False)
        if abs(py[i] - py[j]) < 1e-6:
            continue
        b = (px[i] - px[j]) / (py[i] - py[j])
        if not (lo <= math.atan(b) <= hi):
            continue
        a = px[i] - b * py[i]
        inl = np.abs(px - (a + b * py)) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_inl:
        return None
    b, a = np.polyfit(py[best], px[best], 1)
    if not (lo <= math.atan(b) <= hi):
        return None
    return float(a), float(b), int(best.sum())


def _line_from_point_dir(p, d):
    d = np.asarray(d, float)
    return np.asarray(p, float), d / max(1e-12, float(np.hypot(*d)))


def estimate_text_quad(arr: np.ndarray) -> Optional[Tuple[np.ndarray, Tuple[float, float, float, float], float, np.ndarray]]:
    """
    글줄 방향(위·아래로 달라지면 좌우 원근)과 문단 왼쪽·오른쪽 끝선(모이면 위아래 원근)으로
    '원래 직사각형이던 글자 영역'의 네 모서리를 찾음.
    반환: (모서리 4개(원본 픽셀), 펴진 글자 영역 크기 (w, h) + 여유, 축소배율, 종이색) 또는 None
    """
    pts = _ink_points(arr)
    if pts is None:
        return None
    xs, ys, ws, f, (h, w), paper = pts
    xc = w / 2.0
    # 1) 위아래 여러 띠의 글줄 기울기
    nb = 8
    ylo, yhi = np.percentile(ys, 2), np.percentile(ys, 98)
    edges = np.linspace(ylo, yhi, nb + 1)
    yc_list, s_list = [], []
    for k in range(nb):
        r = _band_slope(xs, ys, ws, xc, edges[k], edges[k + 1])
        if r is not None and r[1] > 1.6:
            yc_list.append((edges[k] + edges[k + 1]) / 2)
            s_list.append(r[0])
    if len(s_list) < 4:
        return None  # 글줄이 뚜렷하지 않음 (사진·그림 등)
    yc_arr, s_arr = np.array(yc_list), np.array(s_list)
    # 기울기 s(y) = a + b*y (글줄들이 한 점으로 모이면 b != 0). 튀는 띠는 빼고 다시 맞춤
    keep = np.ones(len(s_arr), bool)
    for _ in range(3):
        b_, a_ = np.polyfit(yc_arr[keep], s_arr[keep], 1)
        res = np.abs(s_arr - (a_ + b_ * yc_arr))
        new_keep = res < max(math.tan(math.radians(0.4)), 2.5 * np.median(res[keep]))
        if new_keep.sum() < 4 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    if keep.sum() < 4:
        return None
    b_, a_ = np.polyfit(yc_arr[keep], s_arr[keep], 1)
    if abs(b_) * (yhi - ylo) < math.tan(math.radians(0.25)):
        b_ = 0.0
        a_ = float(np.median(s_arr[keep]))

    # 2) 각 잉크 점이 속한 글줄의 '가운데 열에서의 높이' y0
    dx = xs - xc
    y0 = (ys - a_ * dx) / (1.0 + b_ * dx)
    # 글줄 높이 단위로 묶어 줄마다 시작·끝 x
    nbin = int(max(20, (yhi - ylo) / max(4.0, h * 0.008)))
    bins = np.clip(((y0 - ylo) / max(1e-6, yhi - ylo) * nbin).astype(int), 0, nbin - 1)
    lx, ly, rx, ry = [], [], [], []
    counts = np.bincount(bins, minlength=nbin)
    thr = max(15, np.percentile(counts[counts > 0], 30) if np.any(counts > 0) else 15)
    for k in range(nbin):
        m = bins == k
        if counts[k] < thr:
            continue
        xk = xs[m]
        xl, xr = np.percentile(xk, 0.5), np.percentile(xk, 99.5)
        yk0 = ylo + (k + 0.5) / nbin * (yhi - ylo)
        sl = a_ + b_ * yk0
        # 사진 가장자리에 닿은 줄 끝은 화면 밖으로 잘린 것이라 여백선 후보에서 뺌
        if xl > w * 0.015:
            lx.append(xl); ly.append(yk0 + sl * (xl - xc))
        if xr < w * 0.985:
            rx.append(xr); ry.append(yk0 + sl * (xr - xc))
    lx, ly, rx, ry = map(np.array, (lx, ly, rx, ry))
    tol = max(2.0, w * 0.006)
    min_inl = max(6, int(len(lx) * 0.3))  # 들여쓴 문단·화면 밖으로 잘린 줄이 있어도 찾도록
    b_perp = -(a_ + b_ * (ylo + yhi) / 2)   # 글줄에 수직인 방향의 x = a + b*y 기울기
    L = _ransac_line(lx, ly, tol, min_inl, b_perp)
    R = _ransac_line(rx, ry, tol, min_inl, b_perp)
    # 여백선이 글자 영역 높이의 40% 이상을 덮어야 믿음
    def span_ok(line, px, py):
        if line is None:
            return False
        inl = np.abs(px - (line[0] + line[1] * py)) < tol
        return (py[inl].max() - py[inl].min()) > 0.4 * (yhi - ylo)
    L = L if span_ok(L, lx, ly) else None
    R = R if span_ok(R, rx, ry) else None

    # 3) 네 변: 위·아래 = 글줄 가족에서 맨 위·맨 아래 줄, 왼·오른 = 여백선 (없으면 다른 쪽과 평행 / 글줄에 수직)
    t0, t1 = np.percentile(y0, 1), np.percentile(y0, 99)
    top = _line_from_point_dir((xc, t0), (1.0, a_ + b_ * t0))
    bot = _line_from_point_dir((xc, t1), (1.0, a_ + b_ * t1))
    perp_d = (-(a_ + b_ * (t0 + t1) / 2), 1.0)
    xl_c, xr_c = np.percentile(xs, 0.5), np.percentile(xs, 99.5)
    ymid = (t0 + t1) / 2
    if L is not None and R is not None:
        left = _line_from_point_dir((L[0] + L[1] * ymid, ymid), (L[1], 1.0))
        right = _line_from_point_dir((R[0] + R[1] * ymid, ymid), (R[1], 1.0))
    elif L is not None or R is not None:
        Q = L if L is not None else R
        d = (Q[1], 1.0)
        left = _line_from_point_dir((L[0] + L[1] * ymid, ymid) if L is not None else (xl_c, ymid), d)
        right = _line_from_point_dir((R[0] + R[1] * ymid, ymid) if R is not None else (xr_c, ymid), d)
    else:
        left = _line_from_point_dir((xl_c, ymid), perp_d)
        right = _line_from_point_dir((xr_c, ymid), perp_d)
    corners = [_intersect(left, top), _intersect(top, right), _intersect(right, bot), _intersect(bot, left)]
    if any(c is None for c in corners):
        return None
    quad = np.array(corners)
    if not _quad_angles_ok(quad, 60.0, 120.0):
        return None
    tw = 0.5 * (np.hypot(*(quad[1] - quad[0])) + np.hypot(*(quad[2] - quad[3])))
    th = 0.5 * (np.hypot(*(quad[3] - quad[0])) + np.hypot(*(quad[2] - quad[1])))
    if tw < w * 0.2 or th < h * 0.2:
        return None
    return quad * f, (tw * f, th * f, 0.0, 0.0), f, paper


def rectify_by_text(arr: np.ndarray, max_tilt: float = 90.0, upscale: float = 1.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    테두리가 안 보이게 꽉 차게(또는 비스듬히) 찍은 평평한 인쇄물을, 글줄·문단 끝선으로 원근을 재서
    똑바로 위에서 찍은 것처럼 폄. 사진 밖이라 비게 되는 곳은 종이색. 거의 똑바르면 None.
    max_tilt: 글자 영역 네 변이 가로·세로에서 이 각도(도)보다 많이 틀어졌다고 나오면 믿지 않음.
    반환: (펴진 배열, 사진 밖이라 종이색으로 채운 곳 표시)
    """
    est = estimate_text_quad(arr)
    if est is None:
        return None
    quad, (tw, th, _, _), f, paper = est
    for k in range(4):
        d = quad[(k + 1) % 4] - quad[k]
        a = math.degrees(math.atan2(d[1], d[0])) % 90.0
        if min(a, 90.0 - a) > max_tilt:
            return None
    tw, th = tw * upscale, th * upscale
    H, W = arr.shape[:2]
    rect = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], dtype=np.float64)
    M = _homography(quad, rect)                 # 펴진 좌표 -> 원본 좌표
    Minv = np.linalg.inv(M)
    img_c = np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype=np.float64)
    hc = np.c_[img_c, np.ones(4)] @ Minv.T
    tc = hc[:, :2] / hc[:, 2:3]
    # 거의 똑바르면(사진 모서리가 2px 이내로만 움직임) 손대지 않음
    rect_ident = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    scale_ok = max(float(np.ptp(tc[:, 0])) / W, 1e-6)
    off = (tc - tc.mean(axis=0)) / scale_ok - (rect_ident - rect_ident.mean(axis=0))
    if float(np.max(np.abs(off))) < max(4.0, 0.008 * max(W, H)):
        return None
    # 펴진 사진 전체가 들어가는 범위 (글자 영역의 1.5배까지로 제한)
    x0 = max(float(tc[:, 0].min()), -0.25 * tw)
    x1 = min(float(tc[:, 0].max()), 1.25 * tw)
    y0 = max(float(tc[:, 1].min()), -0.25 * th)
    y1 = min(float(tc[:, 1].max()), 1.25 * th)
    out_w, out_h = int(round(x1 - x0)), int(round(y1 - y0))
    if out_w < 50 or out_h < 50 or out_w * out_h > 60e6:
        return None
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    hb = np.c_[box, np.ones(4)] @ M.T
    q = hb[:, :2] / hb[:, 2:3]
    out = np.ascontiguousarray(_warp(arr, q, out_w, out_h, fill=paper, cubic=upscale > 1.0))
    inside = _warp(np.full((H, W, 1), 255, np.uint8), q, out_w, out_h, fill=(0,))
    return out, inside[:, :, 0] < 128


# ---------------------------------------------------------------- 글줄 기준 미세 보정

def _line_spacing(profile: np.ndarray) -> Optional[float]:
    """글줄 밝기 단면(고주파)의 자기상관으로 줄 간격(px) 추정"""
    p = profile - profile.mean()
    n = len(p)
    if n < 40 or not np.any(p):
        return None
    ac = np.correlate(p, p, mode="full")[n - 1:]
    ac = ac / max(ac[0], 1e-9)
    lo = 4
    hi = min(n // 3, 200)
    if hi <= lo + 2:
        return None
    seg = ac[lo:hi]
    # 첫 번째 뚜렷한 봉우리
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] > seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.2]
    if not peaks:
        return None
    return float(peaks[0] + lo)


def _best_shift(ref: np.ndarray, prof: np.ndarray, M: int) -> Tuple[float, float]:
    """prof를 위아래로 k만큼 옮겼을 때 ref와 가장 잘 맞는 k (소수점, 상관값)"""
    n = len(ref) - 2 * M
    r = ref[M:M + n]
    rn = np.linalg.norm(r)
    scores = np.empty(2 * M + 1)
    for i, k in enumerate(range(-M, M + 1)):
        q = prof[M + k:M + k + n]
        scores[i] = float(np.dot(r, q)) / max(1e-9, rn * np.linalg.norm(q))
    i = int(np.argmax(scores))
    k = float(i - M)
    if 0 < i < len(scores) - 1:  # 포물선으로 소수점 위치
        a, b, c = scores[i - 1], scores[i], scores[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            k += 0.5 * (a - c) / den
    return k, float(scores[i])


def _segment_shifts(D: np.ndarray, x0: int, x1: int, nb: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """
    한 페이지(열 x0:x1) 안에서 세로 띠마다 글줄이 위아래로 어긋난 양을 구함.
    반환: (띠 중심 x 목록, 구간 중심 y 목록, 어긋남[구간, 띠]) 또는 None
    """
    h = D.shape[0]
    seg = D[:, x0:x1]
    sp = _line_spacing(seg.mean(axis=1))
    if sp is None or sp < 5:
        return None
    M = max(2, int(sp * 0.45))
    sw = max(8, int(round(sp * 1.5)))          # 띠 폭: 글자 한두 개
    ns = (x1 - x0) // sw
    if ns < 6:
        return None
    xc = x0 + (np.arange(ns) + 0.5) * sw
    bh = h / nb
    yc = (np.arange(nb) + 0.5) * bh
    shifts = np.full((nb, ns), np.nan)
    for b in range(nb):
        r0 = int(max(0, b * bh - M))
        r1 = int(min(h, (b + 1) * bh + M))
        if r1 - r0 < 4 * sp + 2 * M:
            continue
        profs = np.stack([D[r0:r1, x0 + j * sw:x0 + (j + 1) * sw].mean(axis=1) for j in range(ns)])
        energy = profs.std(axis=1)
        ok = energy > 0.35 * np.median(energy[energy > 0]) if np.any(energy > 0) else np.zeros(ns, bool)
        if ok.sum() < 4:
            continue
        # 1) 이웃 띠끼리 차례로 맞춰 큰 휘어짐도 따라감 (가운데 글자 많은 띠에서 시작)
        cur = np.full(ns, np.nan)
        start = int(np.argmax(np.where(ok, energy, -1)))
        cur[start] = 0.0
        for direction in (1, -1):
            last = start
            j = start + direction
            while 0 <= j < ns:
                if ok[j]:
                    k, sc = _best_shift(profs[last], profs[j], M)
                    if sc > 0.45:
                        cur[j] = cur[last] + k
                        last = j
                j += direction
        # 2) 맞춘 띠들의 평균 단면을 기준으로 다시 한 번씩 정밀하게
        for _ in range(2):
            valid = ~np.isnan(cur)
            if valid.sum() < 4:
                break
            ref = np.zeros(r1 - r0)
            for j in np.nonzero(valid)[0]:
                ref += np.interp(np.arange(r1 - r0) + cur[j], np.arange(r1 - r0), profs[j])
            ref /= valid.sum()
            for j in np.nonzero(valid)[0]:
                k, sc = _best_shift(ref, np.interp(np.arange(r1 - r0) + cur[j], np.arange(r1 - r0), profs[j]), max(2, M // 2))
                if sc > 0.3:
                    cur[j] += k
        valid = ~np.isnan(cur)
        if valid.sum() < 4:
            continue
        # 이웃 띠들과 혼자 크게 다른 값(그림·얼룩·빈 곳에서 잘못 맞춘 것)은 버림
        idx = np.nonzero(valid)[0]
        vals = cur[idx]
        for n_, j in enumerate(idx):
            nb_ = vals[max(0, n_ - 3):n_ + 4]
            if abs(vals[n_] - np.median(nb_)) > max(1.5, 0.15 * sp):
                cur[j] = np.nan
        # 이웃 띠와 값이 갑자기 크게 뛰는 곳에서 무리를 나누고, 가장 큰 무리만 믿음
        idx = np.nonzero(~np.isnan(cur))[0]
        if len(idx) >= 2:
            groups, curg = [], [idx[0]]
            for prev, j in zip(idx[:-1], idx[1:]):
                if abs(cur[j] - cur[prev]) > 0.3 * sp * (j - prev):
                    groups.append(curg)
                    curg = [j]
                else:
                    curg.append(j)
            groups.append(curg)
            keep = set(max(groups, key=len))
            for j in idx:
                if j not in keep:
                    cur[j] = np.nan
        # 한 페이지 안의 휘어짐은 매끈한 곡선: 3차 곡선에서 줄 간격 1/4 넘게 벗어난 띠(옆 줄에 잘못 맞춘 것)는 버림
        while True:
            valid = ~np.isnan(cur)
            if valid.sum() < 6:
                break
            xv = np.nonzero(valid)[0].astype(float)
            resid = np.abs(cur[valid] - np.polyval(np.polyfit(xv, cur[valid], 3), xv))
            if resid.max() <= 0.25 * sp:
                break
            cur[np.nonzero(valid)[0][int(np.argmax(resid))]] = np.nan
        valid = ~np.isnan(cur)
        if valid.sum() < 4:
            continue
        cur -= np.median(cur[valid])
        shifts[b] = cur
    return xc, yc, shifts, sp


def refine_by_text_lines(arr: np.ndarray, min_bend: float = 0.0) -> Optional[np.ndarray]:
    """
    글줄이 물결처럼 출렁이는 것을 펴기: 페이지를 세로 띠로 나눠 띠마다 글줄 위치를 비교하고,
    어긋난 만큼 열을 위아래로 옮겨 글줄을 곧게 맞춤. 글줄이 거의 없으면 None.
    min_bend: 글줄 휘어짐(최고-최저)이 줄 간격의 이 배수보다 작으면 손대지 않음
    """
    H, W = arr.shape[:2]
    f = max(1, int(round(W / 1400)))
    small, f = _downsample(arr, side=max(H, W) // f)
    g = small[:, :, :3].mean(axis=2)
    h, w = g.shape
    bg = _box_mean(_max_filter(g, max(2, int(max(h, w) * 0.01))), max(2, int(max(h, w) * 0.02)))
    D = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    D[:, :2] = 0
    D[:, -2:] = 0
    # 펼친 책이면 가운데 제본선에서 두 페이지로 나눠 따로 맞춤 (두 페이지의 줄 간격이 다르므로)
    segments = [(0, w)]
    if w > h * 1.0:
        # 제본선 = 가운데 부근에서 글자가 없는(위아래로 밝기 변화가 거의 없는) 세로 띠의 한가운데
        texture = np.abs(np.diff(D, axis=0)).mean(axis=0)
        c0, c1 = int(w * 0.35), int(w * 0.65)
        tex = _box_mean(texture[None, :], max(2, w // 200))[0][c0:c1]
        quiet = tex <= np.min(tex) + 0.25 * (np.median(tex) - np.min(tex))
        idx = np.nonzero(quiet)[0]
        # 가장 긴 조용한 구간의 가운데
        runs, start = [], idx[0]
        for a_, b_ in zip(idx[:-1], idx[1:]):
            if b_ != a_ + 1:
                runs.append((start, a_)); start = b_
        runs.append((start, idx[-1]))
        r0_, r1_ = max(runs, key=lambda r: r[1] - r[0])
        gpos = c0 + (r0_ + r1_) // 2
        segments = [(0, gpos), (gpos, w)]
    nb = 5
    xs_all, shifts_all, sps = [], [], []
    for x0, x1 in segments:
        res = _segment_shifts(D, x0, x1, nb)
        if res is None:
            continue
        xc, yc, sh, sp = res
        xs_all.append(xc)
        shifts_all.append(sh)
        sps.append(sp)
    if not xs_all:
        return None
    xc = np.concatenate(xs_all)
    sh = np.concatenate(shifts_all, axis=1)
    yc = (np.arange(nb) + 0.5) * (h / nb)
    # 빈 칸 채우기·부드럽게
    rows = []
    for b in range(nb):
        v = ~np.isnan(sh[b])
        if v.sum() < 4:
            rows.append(None)
            continue
        r = np.interp(xc, xc[v], sh[b][v])
        for _ in range(2):
            r = np.convolve(np.pad(r, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        rows.append(r)
    good = [i for i, r in enumerate(rows) if r is not None]
    if len(good) < 2:
        return None
    for i in range(nb):
        if rows[i] is None:
            j = min(good, key=lambda k: abs(k - i))
            rows[i] = rows[j]
    sh = np.stack(rows)
    if float(np.max(np.abs(sh))) < 0.3:
        return None  # 이미 곧음
    if min_bend > 0 and float(np.max(sh.max(axis=1) - sh.min(axis=1))) < min_bend * float(np.median(sps)):
        return None
    # 원래 해상도로: 열마다(x) 보간 -> 행마다(y) 구간 사이 보간
    xs_full = (np.arange(W) + 0.5) / f
    per_band = np.stack([np.interp(xs_full, xc, sh[b]) for b in range(nb)]) * f   # (nb, W)
    yc_full = yc * f
    out = np.empty_like(arr)
    cols = np.arange(W)
    for r0 in range(0, H, _STRIP):
        r1 = min(H, r0 + _STRIP)
        ys = np.arange(r0, r1, dtype=np.float64) + 0.5
        t = np.clip(np.interp(ys, yc_full, np.arange(nb)), 0, nb - 1)
        i0 = np.floor(t).astype(int)
        i1 = np.minimum(i0 + 1, nb - 1)
        a = (t - i0)[:, None]
        dy = per_band[i0] * (1 - a) + per_band[i1] * a                           # (rows, W)
        sy = ys[:, None] + dy - 0.5
        y0 = np.floor(sy)
        fy = (sy - y0).astype(np.float32)[:, :, None]
        y0 = np.clip(y0.astype(np.int64), 0, H - 1)
        y1 = np.minimum(y0 + 1, H - 1)
        out[r0:r1] = np.clip(arr[y0, cols] * (1 - fy) + arr[y1, cols] * fy + 0.5, 0, 255).astype(np.uint8)
    return out


def _components_from_border(mask: np.ndarray, max_count: int = 60,
                            extra_seed: Optional[np.ndarray] = None) -> List[np.ndarray]:
    """mask 중 사진 가장자리(와 extra_seed)에 닿는 덩어리들"""
    border = np.zeros_like(mask)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    if extra_seed is not None:
        border |= extra_seed
    remaining = mask & border
    comps = []
    while remaining.any() and len(comps) < max_count:
        ys, xs = np.nonzero(remaining)
        seed = np.zeros_like(mask)
        seed[ys[0], xs[0]] = True
        comp = _reconstruct(seed, mask)
        comps.append(comp)
        remaining &= ~comp
    return comps


def _push_pull_fill(img: np.ndarray, known: np.ndarray) -> np.ndarray:
    """known=False인 곳을 주변 known 값으로 매끈하게 채움 (피라미드 방식)"""
    img = img.astype(np.float32)
    wgt = known.astype(np.float32)
    levels = []
    cur_i, cur_w = img * wgt[..., None], wgt
    while min(cur_w.shape) > 2:
        levels.append((cur_i, cur_w))
        h, w = cur_w.shape
        h2, w2 = h // 2 * 2, w // 2 * 2
        ci = cur_i[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, -1).sum(axis=(1, 3))
        cw = cur_w[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).sum(axis=(1, 3))
        cur_i, cur_w = ci, cw
    filled = cur_i / np.maximum(cur_w, 1e-6)[..., None]
    if (cur_w <= 0).any():
        filled[cur_w <= 0] = img[known].mean(axis=0) if known.any() else 255.0
    for li, lw in reversed(levels):
        h, w = lw.shape
        up = np.repeat(np.repeat(filled, 2, axis=0), 2, axis=1)
        up = np.pad(up, ((0, max(0, h - up.shape[0])), (0, max(0, w - up.shape[1])), (0, 0)), mode="edge")[:h, :w]
        own = li / np.maximum(lw, 1e-6)[..., None]
        a = np.clip(lw, 0, 1)[..., None]
        filled = own * a + up * (1 - a)
    return filled


def remove_edge_objects(arr: np.ndarray, outside: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], int]:
    """
    종이 가장자리에 걸친 손가락·손·책상 조각(살색·나무색 등 색 있는 덩어리)을 주변 종이색으로 칠해 지움.
    가장자리에서 안쪽으로 30% 넘게 들어오거나 너무 큰 덩어리(삽화·컬러 사진)는 건드리지 않음.
    outside: 기울기를 바로잡느라 사진 밖이 되어 종이색으로 채운 곳. 그 경계도 사진 가장자리처럼 봄.
    반환: (새 배열 또는 None, 지운 덩어리 수). 채운 곳만 다듬고 지운 게 없으면 수는 -1
    """
    small, f = _downsample(arr)
    info = _analyze_flat(small)
    h, w = info["paper"].shape
    colored = _erode(_dilate(info["colored"], 1), 1)
    junk = np.zeros((h, w), dtype=bool)
    count = 0
    seed_ext = None
    if outside is not None:
        out_s = outside[:h * f, :w * f].reshape(h, f, w, f).any(axis=(1, 3))
        if out_s.any():
            # 좁은 어두운 띠(종이 밖 책상)는 국소 밝기 기준으로는 종이로 보이므로 절대 밝기로도 거름
            info["paper"] = (info["paper"] & (info["v"] >= 0.5 * info["pv"])) | out_s
            colored &= ~out_s
            seed_ext = _dilate(out_s, 2)
            edge = seed_ext.copy()
            edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
            side = max(h, w)
            near = {0.07: _dilate(edge, max(1, int(0.07 * side)))}
            near[0.12] = _dilate(near[0.07], int(0.05 * side))
            near[0.3] = _dilate(near[0.12], int(0.18 * side))

    def depth_of(comp):
        if seed_ext is not None:
            # 채운 곳 경계에서 잰 깊이: 정해진 깊이 안에 다 들어오면 그 값으로
            for lim in (0.07, 0.12, 0.3):
                if not (comp & ~near[lim]).any():
                    return lim
            return 9
        ys, xs = np.nonzero(comp)
        return min(
            xs.max() / w if xs.min() == 0 else 9,
            (w - 1 - xs.min()) / w if xs.max() == w - 1 else 9,
            ys.max() / h if ys.min() == 0 else 9,
            (h - 1 - ys.min()) / h if ys.max() == h - 1 else 9,
        )

    # 손가락·손·나무 책상 조각 (색 있는 덩어리)
    for comp in _components_from_border(colored, extra_seed=seed_ext):
        area = comp.sum()
        if area < 0.00003 * h * w or area > 0.12 * h * w or depth_of(comp) > 0.3:
            continue
        junk |= comp
        if area >= 0.0004 * h * w:
            count += 1
    # 모서리·가장자리에 붙은 작은 어두운 조각 (어두운 책상·종이 밖 그림자). 흑백 변환 때 검은 얼룩이 됨
    band = np.zeros((h, w), dtype=bool)
    bh, bw = max(1, int(h * 0.07)), max(1, int(w * 0.07))
    band[:bh, :] = band[-bh:, :] = band[:, :bw] = band[:, -bw:] = True
    for comp in _components_from_border(~info["paper"] & ~junk, extra_seed=seed_ext):
        if seed_ext is not None and (comp & seed_ext).any():
            # 채운 곳에 닿은 덩어리: 두툼한 부분(책상·그림자)만. 가는 획(잘린 글자)은 남김
            core = _erode(comp, 2)
            if not core.any():
                continue
            comp = (_dilate(core, 3) | _dilate(out_s, 4)) & comp
            # 기울여 찍어 드러난 책상 쐐기는 채운 곳을 따라 길게 붙어 있어 조금 더 크고 깊어도 지움
            if comp.sum() <= 0.06 * h * w and depth_of(comp) <= 0.12:
                junk |= comp
                count += 1
                continue
        area = comp.sum()
        if area <= 0.01 * h * w and depth_of(comp) <= 0.07:
            junk |= comp
            if area >= 0.0004 * h * w:
                count += 1
            continue
        # 책등 그림자처럼 가늘고 길게 가로지르는 어두운 띠: 끝부분(책상이 보이는 곳)만 지움
        ys, xs = np.nonzero(comp)
        thin_v = (xs.max() - xs.min()) <= 0.15 * w and (ys.max() - ys.min()) >= 0.5 * h
        thin_h = (ys.max() - ys.min()) <= 0.15 * h and (xs.max() - xs.min()) >= 0.5 * w
        if thin_v or thin_h:
            part = comp & band
            if part.sum() <= 0.01 * h * w:
                junk |= part
    if not junk.any():
        if seed_ext is None:
            return None, 0
        count = -1
    junk = _dilate(junk, 2)  # 손가락 테두리·그림자까지
    known = info["paper"] & ~junk
    if seed_ext is not None:
        # 채운 곳은 단색 대신 주변 종이색을 부드럽게 이어 칠함 (흑백 변환 때 경계선이 안 생기게)
        known &= ~out_s
        junk = junk | out_s
    fill_small = _push_pull_fill(small[:, :, :3], known)
    out = arr.copy()
    H, W = arr.shape[:2]
    # 가장자리 자투리(작은 배열 크기에 안 맞는 부분)까지 덮도록 늘림
    mask_full = np.repeat(np.repeat(junk, f, axis=0), f, axis=1)
    fill_full = np.repeat(np.repeat(np.clip(fill_small + 0.5, 0, 255).astype(np.uint8), f, axis=0), f, axis=1)
    mask_full = np.pad(mask_full, ((0, H - h * f), (0, W - w * f)), mode="edge")
    fill_full = np.pad(fill_full, ((0, H - h * f), (0, W - w * f), (0, 0)), mode="edge")
    if seed_ext is not None:
        mask_full |= outside
    out[mask_full] = fill_full[mask_full]
    return out, count


def _mostly_paper(arr: np.ndarray) -> bool:
    small, _ = _downsample(arr, 300)
    return float(_analyze_flat(small)["paper"].mean()) >= 0.55


def process_photo_page(page: pymupdf.Page, find_quad: bool = True) -> Optional[Tuple[List[Tuple[bytes, int, int]], List[str]]]:
    """
    사진 한 장짜리 페이지를 정리: 종이 찾아 펴기 -> 책 휘어짐 펴기 -> 가장자리 손가락 지우기.
    흰 책상 위 펼친 책처럼 경계선으로 찾은 경우는 두 쪽으로 나눠 쪽마다 따로 바로잡고 글자 둘레로 자름.
    바뀐 것이 없으면 None. 반환: ([(jpeg, 폭, 높이), ...], 한 일 목록)
    """
    quad, by_edges = _find_paper(page) if find_quad else (None, False)
    img, k = _render_page_array(page)
    notes: List[str] = []
    if quad is not None:
        q = (quad - np.array([page.rect.x0, page.rect.y0])) * k
        arr = _warp_quad(img, q)
        notes.append("종이 찾아 펴기")
    else:
        if not _mostly_paper(img):
            return None
        arr = img
    del img
    outside = None
    d = dewarp_curl(arr, framed=quad is not None)
    if d is not None:
        arr = d[0]
        notes.append("휘어진 면 펴기")
    elif quad is None:
        # 종이 테두리가 안 보이게 꽉 차게(또는 비스듬히) 찍은 평평한 인쇄물: 글줄·문단 끝선으로 바로잡기
        r = rectify_by_text(arr, upscale=_upscale_factor(arr.shape[1], arr.shape[0]))
        if r is not None:
            arr, outside = r
            notes.append("글자 기준 기울기·원근 바로잡기")
    # 손가락을 먼저 지워야 글줄 미세 보정이 손가락 그림자를 글줄로 착각하지 않음
    cleaned, n = remove_edge_objects(arr, outside)
    if cleaned is not None:
        arr = cleaned
    if cleaned is not None and n >= 0:
        notes.append(f"손가락·배경 {n}곳 지우기" if n else "가장자리 얼룩 지우기")
    if d is not None:
        r = straighten_text_lines(arr, d[1])
        if r is not None:
            arr = r
    elif quad is not None:
        # 테두리가 사진 밖으로 잘려 휘어짐을 잴 수 없는 책 사진: 글줄이 줄 간격의 30% 이상 휘었을 때만 글줄로 폄
        r = straighten_text_lines(arr, None, min_bend=0.3)
        if r is not None:
            arr = r
            notes.append("휘어진 글줄 펴기")
    if not notes:
        return None
    pages = [arr]
    if by_edges:
        # 펼친 책의 두 쪽은 서로 다른 각도로 놓여 있어 한 번에 펴면 쪽마다 비스듬함이 남음
        gx = _spread_gutter(arr)
        if gx is not None:
            pages = [np.ascontiguousarray(arr[:, :gx]), np.ascontiguousarray(arr[:, gx:])]
            notes.append("두 쪽으로 나누기")
        fixed = False
        for i, pg in enumerate(pages):
            # 글자 기준으로 바로잡은 것이 실제로 글줄을 더 반듯하게 만들 때만 씀
            score0, ang0 = _skew_score(pg)
            r = rectify_by_text(pg, max_tilt=8.0)
            if r is not None:
                score1, ang1 = _skew_score(r[0])
                if score1 < score0 - 0.1:
                    pg, ang0 = r[0], ang1
                    fixed = True
            # 남은 전체 기울기는 돌려서 맞춤
            if ang0 is not None and abs(ang0) >= 0.25:
                pg = _rotate(pg, ang0)
                fixed = True
            pages[i] = _crop_to_content(pg)
        if fixed:
            notes.append("쪽마다 기울기 바로잡기")
    return [(_encode_jpeg(a), a.shape[1], a.shape[0]) for a in pages], notes


def _cell_angles(arr: np.ndarray) -> np.ndarray:
    """쪽을 3x3 칸으로 나눠 칸마다 글줄 기울기(도, 시계 방향 +). 글자가 적은 칸은 뺌"""
    small, _ = _downsample(arr, 900)
    g = small[:, :, :3].mean(axis=2)
    h, w = g.shape
    bg = _box_mean(_max_filter(g, max(2, int(max(h, w) * 0.01))), max(2, int(max(h, w) * 0.02)))
    D = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    angs = []
    cand = np.arange(-8.0, 8.001, 0.2)
    tans = np.tan(np.radians(cand))
    for i in range(3):
        for j in range(3):
            c = D[int(h * (0.05 + 0.3 * i)):int(h * (0.35 + 0.3 * i)), int(w * (0.05 + 0.3 * j)):int(w * (0.35 + 0.3 * j))]
            ch, cw = c.shape
            ys, xs = np.nonzero(c > 0.3)
            if len(xs) < 0.01 * ch * cw:
                continue
            best, ba = -1.0, 0.0
            for a, t in zip(cand, tans):
                yy = np.round(ys - (xs - cw / 2) * t).astype(np.int64)
                ok = (yy >= 0) & (yy < ch)
                prof = np.bincount(yy[ok], minlength=ch).astype(np.float64)
                sc = float((np.diff(prof) ** 2).sum())
                if sc > best:
                    best, ba = sc, float(a)
            angs.append(ba)
    return np.array(angs)


def _skew_score(arr: np.ndarray) -> Tuple[float, Optional[float]]:
    """(글줄이 얼마나 비뚤어졌나: 칸별 기울기 절댓값 중앙값, 전체 기울기 중앙값). 글자가 없으면 (0, None)"""
    a = _cell_angles(arr)
    if len(a) < 3:
        return 0.0, None
    return float(np.median(np.abs(a))), float(np.median(a))


def _rotate(arr: np.ndarray, deg: float) -> np.ndarray:
    """deg만큼 기운 글줄이 수평이 되도록 돌림 (크기 유지, 빈 곳은 종이색)"""
    H, W = arr.shape[:2]
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    cx, cy = W / 2.0, H / 2.0
    # 출력 (x, y) -> 원본: 글줄 기울기만큼 되돌려 읽음
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float) - [cx, cy]
    src = np.stack([corners[:, 0] * c - corners[:, 1] * s, corners[:, 0] * s + corners[:, 1] * c], axis=1) + [cx, cy]
    small, _ = _downsample(arr, 300)
    v = small[:, :, :3].reshape(-1, 3)
    paper = np.median(v[v.max(axis=1) >= np.percentile(v.max(axis=1), 70)], axis=0)
    return np.ascontiguousarray(_warp(arr, src, W, H, fill=paper))


def _spread_gutter(arr: np.ndarray) -> Optional[int]:
    """가로로 긴 사진이 펼친 두 쪽이면 제본선 x (가운데 부근에서 글자 없이 조용한 세로 띠), 아니면 None"""
    H, W = arr.shape[:2]
    if W < 1.05 * H:
        return None
    small, f = _downsample(arr, 1000)
    g = small[:, :, :3].mean(axis=2)
    h, w = g.shape
    bg = _box_mean(_max_filter(g, max(2, int(max(h, w) * 0.01))), max(2, int(max(h, w) * 0.02)))
    D = np.clip(1.0 - g / np.maximum(bg, 1.0), 0.0, 1.0)
    texture = np.abs(np.diff(D, axis=0)).mean(axis=0)
    tex = _box_mean(texture[None, :], max(2, w // 200))[0]
    c0, c1 = int(w * 0.35), int(w * 0.65)
    mid = tex[c0:c1]
    med = float(np.median(tex[int(w * 0.1):int(w * 0.9)]))
    if med <= 0 or float(mid.min()) > 0.35 * med:
        return None  # 가운데에 글자 없는 띠가 없으면 한 쪽짜리
    quiet = mid <= mid.min() + 0.25 * (med - mid.min())
    idx = np.nonzero(quiet)[0]
    runs, start = [], idx[0]
    for a_, b_ in zip(idx[:-1], idx[1:]):
        if b_ != a_ + 1:
            runs.append((start, a_)); start = b_
    runs.append((start, idx[-1]))
    r0, r1 = max(runs, key=lambda r: r[1] - r[0])
    gx = c0 + (r0 + r1) // 2
    # 양쪽 모두 글자가 충분해야 두 쪽
    if texture[:gx].mean() < 0.3 * med or texture[gx:].mean() < 0.3 * med:
        return None
    return int(gx * f)


def _crop_to_content(arr: np.ndarray) -> np.ndarray:
    """
    글자·그림이 있는 본문 덩어리 둘레(+여백)만 남김. 가장자리에 걸친 책상·옆 쪽 조각·책 두께가 빠짐.
    본문과 넓은 빈 틈으로 떨어진 왼쪽·오른쪽 가장자리의 좁은 글자 띠(옆 쪽 글자)도 뺌.
    """
    small, f = _downsample(arr, 800)
    a = small[:, :, :3]
    h, w = a.shape[:2]
    v = a.max(axis=2); mn = a.min(axis=2)
    bg = _box_mean(_max_filter(v, max(2, int(max(h, w) * 0.012))), max(2, int(max(h, w) * 0.02)))
    dark = (bg - v) / np.maximum(bg, 1.0) > 0.25
    colored = ((v - mn) / np.maximum(v, 1.0) > 0.25) & (v > 60)
    m = dark | colored
    bh, bw = max(2, int(h * 0.012)), max(2, int(w * 0.012))
    m[:bh] = m[-bh:] = False
    m[:, :bw] = m[:, -bw:] = False
    if m.sum() < 0.002 * h * w:
        return arr

    def main_span(prof, n, across, drop_edge_strips=True):
        on = prof > max(1, 0.004 * across)
        idx = np.nonzero(on)[0]
        if len(idx) == 0:
            return 0, n
        gap = max(3, int(n * 0.04))
        groups = np.split(idx, np.nonzero(np.diff(idx) > gap)[0] + 1)
        weights = [prof[g].sum() for g in groups]
        tot = sum(weights)
        keep = [g for g, wt in zip(groups, weights)
                if not (drop_edge_strips and (g[-1] - g[0]) < 0.12 * n
                        and (g[0] < 0.15 * n or g[-1] > 0.85 * n) and wt < 0.08 * tot)]
        if not keep:
            keep = groups
        return int(keep[0][0]), int(keep[-1][-1]) + 1

    rows_p = m.sum(axis=1)
    cols_p = m.sum(axis=0)
    y0, y1 = main_span(rows_p, h, w, drop_edge_strips=False)  # 위아래 쪽번호·머리말은 남김
    x0, x1 = main_span(cols_p, w, h)
    pad = int(0.03 * max(h, w))
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    if (x1 - x0) * (y1 - y0) > 0.97 * h * w or (x1 - x0) < 0.3 * w or (y1 - y0) < 0.3 * h:
        return arr
    H, W = arr.shape[:2]
    X0, Y0 = x0 * f, y0 * f
    X1 = W if x1 >= w else x1 * f
    Y1 = H if y1 >= h else y1 * f
    return np.ascontiguousarray(arr[Y0:Y1, X0:X1])


# ---------------------------------------------------------------- 사진 페이지 판정

def page_is_single_photo(page: pymupdf.Page) -> bool:
    """텍스트 없이 사진 한 장이 페이지 전체를 덮는 페이지인지"""
    if page.get_text("text").strip():
        return False
    imgs = page.get_images(full=True)
    if len(imgs) != 1:
        return False
    try:
        rects = page.get_image_rects(imgs[0][0])
    except Exception:
        return False
    if len(rects) != 1:
        return False
    return rects[0].get_area() >= 0.9 * page.rect.get_area()


def page_size_for_pixels(w_px: int, h_px: int, long_side_pt: float = 841.89) -> Tuple[float, float]:
    """사진 픽셀 크기를 종이 크기로 환산 (긴 변을 A4 긴 변으로 보고 해상도를 추정)"""
    k = long_side_pt / max(w_px, h_px)
    return w_px * k, h_px * k


# ---------------------------------------------------------------- 입력 준비

def _heic_to_jpeg_sips(path) -> Optional[bytes]:
    """맥 내장 sips로 HEIC -> JPEG (실패하면 None)"""
    import os
    import subprocess
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        subprocess.run(["sips", "-s", "format", "jpeg", str(path), "--out", tmp], check=True, capture_output=True)
        with open(tmp, "rb") as f:
            return f.read()
    except (OSError, subprocess.CalledProcessError):
        return None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _heic_to_jpeg_pillow(path) -> bytes:
    """pillow-heif로 HEIC -> JPEG (윈도우·리눅스. 사진 회전 정보는 pillow-heif가 반영)"""
    import io

    try:
        from pillow_heif import register_heif_opener
        from PIL import Image
    except ImportError:
        raise ValueError(
            "HEIC 사진을 열려면 pillow-heif 패키지가 필요합니다. 아래 명령으로 pdfnorm을 다시 설치하세요:\n"
            "  uv tool install --force git+https://github.com/Imodzeodo/pdf-normalizer.git"
        ) from None
    register_heif_opener()
    with Image.open(str(path)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _load_image_doc(path) -> pymupdf.Document:
    """이미지 파일을 열기. HEIC는 JPEG로 바꿔서 엶 (맥: 내장 sips, 그 외: pillow-heif)"""
    import os
    import sys

    ext = os.path.splitext(str(path))[1].lower()
    if ext in (".heic", ".heif"):
        data = _heic_to_jpeg_sips(path) if sys.platform == "darwin" else None
        if data is None:
            data = _heic_to_jpeg_pillow(path)
        return pymupdf.open(stream=data, filetype="jpg")
    return pymupdf.open(str(path))


def images_to_pdf(paths, detect_paper: bool = True, verbose: bool = True) -> Tuple[pymupdf.Document, List[int]]:
    """
    이미지 파일들을 한 PDF로 묶음 (사진 방향 정보(EXIF) 반영).
    detect_paper=True면 사진 속 종이를 찾아 반듯하게 펴고, 책 휘어짐·가장자리 손가락을 정리.
    각 쪽 크기는 긴 변을 A4 긴 변으로 보고 정함 (해상도 추정이 정상 범위가 되도록).
    반환: (PDF, 정리된 쪽 번호 목록)
    """
    out = pymupdf.open()
    processed: List[int] = []
    for path in paths:
        img_doc = _load_image_doc(path)
        try:
            for page in img_doc:
                pdf_bytes = img_doc.convert_to_pdf(page.number, page.number)
                tmp = pymupdf.open("pdf", pdf_bytes)
                tpage = tmp[0]
                res = process_photo_page(tpage) if detect_paper else None
                if res is not None:
                    parts, notes = res
                    for jpg, w, h in parts:
                        pw, ph = page_size_for_pixels(w, h)
                        np_ = out.new_page(width=pw, height=ph)
                        np_.insert_image(np_.rect, stream=jpg)
                        processed.append(len(out) - 1)
                    if verbose:
                        sizes = ", ".join(f"{w}x{h}px" for _, w, h in parts)
                        print(f"  · {_name(path)}: {', '.join(notes)} ({sizes})")
                else:
                    pw, ph = page_size_for_pixels(int(tpage.rect.width), int(tpage.rect.height))
                    np_ = out.new_page(width=pw, height=ph)
                    np_.show_pdf_page(np_.rect, tmp, 0)
                    if verbose and detect_paper:
                        print(f"  · {_name(path)}: 종이 테두리를 찾지 못해 사진 전체를 사용합니다")
                tmp.close()
        finally:
            img_doc.close()
    return out, processed


def flatten_photo_pages(doc: pymupdf.Document, page_indices, verbose: bool = True) -> Tuple[List[int], List[int]]:
    """
    PDF 안의 '사진 한 장짜리' 페이지를 사진 입력과 같은 방식으로 정리해서 교체.
    휴대폰 사진을 그대로 PDF로 만든 경우(페이지가 사진 픽셀 크기라 매우 큼)만 대상.
    펼친 책 사진은 두 쪽으로 나뉘어 쪽 수가 늘 수 있음.
    반환: (바뀐 쪽 번호 목록, 쪽 수가 바뀐 뒤의 대상 쪽 번호 목록)
    """
    selected = sorted(page_indices)
    results = {}
    for i in selected:
        page = doc[i]
        if max(page.rect.width, page.rect.height) < 1500 or not page_is_single_photo(page):
            continue
        res = process_photo_page(page)
        if res is not None:
            results[i] = res
    # 뒤쪽부터 바꿔야 앞쪽 번호가 밀리지 않음
    for i in sorted(results, reverse=True):
        parts, notes = results[i]
        for j, (jpg, w, h) in enumerate(parts):
            pw, ph = page_size_for_pixels(w, h)
            new = doc.new_page(pno=i + j, width=pw, height=ph)
            new.insert_image(new.rect, stream=jpg)
        doc.delete_page(i + len(parts))
    changed: List[int] = []
    new_selected: List[int] = []
    shift = 0
    for i in selected:
        n = len(results[i][0]) if i in results else 1
        for j in range(n):
            new_selected.append(i + shift + j)
            if i in results:
                changed.append(i + shift + j)
        if verbose and i in results:
            parts, notes = results[i]
            sizes = ", ".join(f"{w}x{h}px" for _, w, h in parts)
            print(f"  · {i + 1}쪽: {', '.join(notes)} ({sizes})")
        shift += n - 1
    return changed, new_selected


def _name(path) -> str:
    import os
    return os.path.basename(str(path))
