"""
ocr_engine.py — macOS Apple Vision (우선) / Tesseract (폴백) OCR 엔진 및 투명 PDF 텍스트 레이어 삽입 모듈
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pymupdf

_VISION_AVAILABLE: Optional[bool] = None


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


_TESS_CMD: Optional[str] = None
_TESS_CMD_SEARCHED = False


def find_tesseract_cmd() -> Optional[str]:
    """
    tesseract 실행 파일 경로 탐색: 환경변수 TESSERACT_CMD -> PATH -> 윈도우 기본 설치 위치.
    (윈도우용 설치 프로그램은 기본적으로 PATH에 등록하지 않으므로 기본 위치도 확인)
    """
    global _TESS_CMD, _TESS_CMD_SEARCHED
    if _TESS_CMD_SEARCHED:
        return _TESS_CMD
    _TESS_CMD_SEARCHED = True
    candidates = []
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        candidates.append(env_cmd)
    found = shutil.which("tesseract")
    if found:
        candidates.append(found)
    if sys.platform == "win32":
        for base in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs"),
        ):
            if base:
                candidates.append(os.path.join(base, "Tesseract-OCR", "tesseract.exe"))
    for c in candidates:
        if c and os.path.isfile(c):
            _TESS_CMD = c
            break
    return _TESS_CMD


def is_tesseract_available() -> bool:
    """시스템 tesseract CLI 사용 가능 여부"""
    return find_tesseract_cmd() is not None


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
    import objc

    # PyObjC 객체는 autorelease pool 안에서 만들어야 수백 쪽 처리 시 메모리가 계속 쌓이지 않음
    with objc.autorelease_pool():
        return _ocr_with_apple_vision_inner(png_bytes, target_rect, langs)


def _ocr_with_apple_vision_inner(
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
        cand = cands[0]
        raw_txt = str(cand.string())
        txt = raw_txt.strip()
        if not txt:
            continue

        def to_page_box(nb):
            # Vision 좌표계: 좌하단 원점 [0..1] -> PyMuPDF 좌표계: 좌상단 원점
            return (
                x_off + float(nb.origin.x) * w,
                y_off + (1.0 - float(nb.origin.y + nb.size.height)) * h,
                x_off + float(nb.origin.x + nb.size.width) * w,
                y_off + (1.0 - float(nb.origin.y)) * h,
            )

        x0, y0, x1, y1 = to_page_box(obs.boundingBox())
        box_h = max(4.0, y1 - y0)
        n_ch = len(txt.replace(" ", ""))
        if n_ch == 0:
            continue
        est_fsize = box_h * 0.85
        # 글줄 진행 방향(topLeft -> topRight)을 PyMuPDF 좌표계(y 아래 방향) 단위 벡터로 변환.
        # Vision은 누운(90/270도)·뒤집힌(180도) 글자도 읽어내므로 회전 감지에 그대로 쓸 수 있음.
        try:
            tl, tr = obs.topLeft(), obs.topRight()
            vx = (float(tr.x) - float(tl.x)) * w
            vy = -(float(tr.y) - float(tl.y)) * h
            norm = math.hypot(vx, vy)
            line_dir = (vx / norm, vy / norm) if norm > 0 else (1.0, 0.0)
        except Exception:
            line_dir = (1.0, 0.0)
        line = {
            "text": txt,
            "n_chars": n_ch,
            "bbox": (x0, y0, x1, y1),
            "sizes": [est_fsize] * n_ch,
            "dir": line_dir,
        }
        words = _vision_word_boxes(cand, raw_txt, to_page_box)
        if words:
            line["words"] = words
        lines.append(line)

    # 위->아래, 좌->우 읽기 순서 정렬
    lines.sort(key=lambda ln: (round(ln["bbox"][1] / 6.0), ln["bbox"][0]))
    return lines


_TESS_LANGS: Optional[set] = None
_TESS_WARNED = False


def _tesseract_installed_langs() -> set:
    """설치된 tesseract 언어 목록 (페이지마다 프로세스를 띄우지 않도록 캐시)"""
    global _TESS_LANGS
    if _TESS_LANGS is None:
        res = subprocess.run(
            [find_tesseract_cmd() or "tesseract", "--list-langs"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        out = (res.stdout or "") + (res.stderr or "")
        langs = {ln.strip() for ln in out.splitlines()[1:] if ln.strip()}
        _TESS_LANGS = langs if (res.returncode == 0 and langs) else {"eng"}
    return _TESS_LANGS


def _vision_word_boxes(cand, raw_txt: str, to_page_box) -> Optional[List[Tuple[str, Tuple[float, float, float, float]]]]:
    """
    Vision 인식 결과에서 단어(공백 구분)별 위치를 얻음.
    줄 전체를 한 덩어리로 늘려 깔면 줄 중간으로 갈수록 글자 위치가 밀려 드래그 선택이 어긋나므로,
    투명 텍스트 레이어를 단어 단위로 배치하는 데 사용.
    """
    from Foundation import NSMakeRange

    words = []
    pos = 0
    for word in raw_txt.split():
        idx = raw_txt.find(word, pos)
        if idx < 0:
            return None
        pos = idx + len(word)
        # NSString 범위는 UTF-16 코드 단위 기준
        u_start = len(raw_txt[:idx].encode("utf-16-le")) // 2
        u_len = len(word.encode("utf-16-le")) // 2
        try:
            res = cand.boundingBoxForRange_error_(NSMakeRange(u_start, u_len), None)
            rect_obs = res[0] if isinstance(res, tuple) else res
            if rect_obs is None:
                return None
            words.append((word, to_page_box(rect_obs.boundingBox())))
        except Exception:
            return None
    return words or None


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
    installed = _tesseract_installed_langs()
    selected = []
    for code in langs:
        prefix = code.split("-")[0].lower()
        t_code = mapping.get(prefix, prefix)
        if t_code in installed and t_code not in selected:
            selected.append(t_code)
    missing = sorted({mapping.get(c.split("-")[0].lower(), c.split("-")[0].lower()) for c in langs} - installed)
    global _TESS_WARNED
    if missing and not _TESS_WARNED:
        _TESS_WARNED = True
        print(
            f"경고: tesseract 언어 데이터가 없습니다: {', '.join(missing)} "
            f"(예: brew install tesseract-lang / apt install tesseract-ocr-kor). 해당 언어 인식 품질이 크게 떨어집니다.",
            file=sys.stderr,
        )
    if not selected:
        selected = ["eng"] if "eng" in installed else sorted(installed)[:1]
    return "+".join(selected)


def _run_tesseract_tsv(png_bytes: bytes, lang_str: str, psm: int = 3) -> Optional[str]:
    """PNG 이미지를 tesseract로 인식해 TSV 문자열 반환 (실패 시 None)"""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tf.write(png_bytes)
        tmp_path = Path(tf.name)
    try:
        res = subprocess.run(
            [find_tesseract_cmd() or "tesseract", str(tmp_path), "stdout", "-l", lang_str, "--psm", str(psm), "tsv"],
            capture_output=True,
            # tesseract는 항상 UTF-8로 출력하므로 명시 (한국어 윈도우 기본 cp949로 읽으면 한글이 깨지거나 오류)
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    if res.returncode != 0:
        return None
    return res.stdout


def _parse_tsv_words(tsv: str):
    """TSV에서 (block, par, line) 키, 텍스트, 신뢰도, (left, top, width, height) 를 차례로 돌려줌"""
    for row in tsv.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12:
            continue
        txt = parts[11].strip()
        if not txt:
            continue
        try:
            conf = float(parts[10])
            box = (int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9]))
        except ValueError:
            continue
        if box[2] <= 0 or box[3] <= 0:
            continue
        yield (parts[2], parts[3], parts[4]), txt, conf, box


def _has_hangul(t: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" for ch in t)


def _ocr_with_tesseract(
    png_bytes: bytes,
    img_w: int,
    img_h: int,
    target_rect: pymupdf.Rect,
    langs: Sequence[str],
) -> List[Dict]:
    lang_str = _map_lang_to_tesseract(langs)
    tsv = _run_tesseract_tsv(png_bytes, lang_str, psm=3)
    if tsv is None:
        return []

    sx = target_rect.width / max(1, img_w)
    sy = target_rect.height / max(1, img_h)

    grouped: Dict[Tuple[str, str, str], List[dict]] = {}
    for key, txt, conf, (left, top, width, height) in _parse_tsv_words(tsv):
        if conf < 20:
            continue
        grouped.setdefault(key, []).append({
            "text": txt,
            "conf": conf,
            "x0": target_rect.x0 + left * sx,
            "y0": target_rect.y0 + top * sy,
            "x1": target_rect.x0 + (left + width) * sx,
            "y1": target_rect.y0 + (top + height) * sy,
        })

    lines: List[Dict] = []
    for words in grouped.values():
        words.sort(key=lambda item: item["x0"])
        # tesseract 한국어 모델은 음절마다 단어를 따로 내는 경우가 많음("하 나 님 은").
        # 줄 안의 간격을 "음절 사이"와 "띄어쓰기"로 나눠(정렬된 간격에서 가장 크게 벌어지는 지점),
        # 음절 사이 간격으로 붙어 있는 한글 조각은 합쳐 실제 띄어쓰기만 남김.
        heights = sorted(w["y1"] - w["y0"] for w in words)
        line_h = max(1e-6, heights[len(heights) // 2])
        # 겹친 박스(음수 간격)는 경계 찾기에서 제외 (항상 붙임 대상)
        gaps = sorted(max(0.0, words[i + 1]["x0"] - words[i]["x1"]) for i in range(len(words) - 1))
        join_thresh = line_h * 0.25
        if len(gaps) >= 2:
            jumps = [(gaps[i + 1] - gaps[i], i) for i in range(len(gaps) - 1)]
            jump, idx = max(jumps)
            if jump >= line_h * 0.2:
                join_thresh = (gaps[idx] + gaps[idx + 1]) / 2.0
            elif gaps[len(gaps) // 2] < line_h * 0.45:
                # 간격이 모두 비슷하게 좁음 -> 전부 한 단어 안의 음절 간격
                join_thresh = gaps[-1] + 1e-6
        join_thresh = min(join_thresh, line_h * 1.0)
        merged: List[dict] = []
        for w in words:
            if merged:
                prev = merged[-1]
                gap = w["x0"] - prev["x1"]
                if gap < join_thresh and (_has_hangul(prev["text"]) or _has_hangul(w["text"])):
                    n_prev = len(prev["text"])
                    n_cur = len(w["text"])
                    prev["conf"] = (prev["conf"] * n_prev + w["conf"] * n_cur) / (n_prev + n_cur)
                    prev["text"] += w["text"]
                    prev["x1"] = max(prev["x1"], w["x1"])
                    prev["y0"] = min(prev["y0"], w["y0"])
                    prev["y1"] = max(prev["y1"], w["y1"])
                    continue
            merged.append(dict(w))
        words = merged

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
            "words": [(w["text"], (w["x0"], w["y0"], w["x1"], w["y1"])) for w in words],
            # 신뢰도 60 이상 글자 비율 (회전·뒤집힘 의심 판단용)
            "good_ratio": sum(len(w["text"]) for w in words if w["conf"] >= 60) / max(1, n_ch),
        })
    lines.sort(key=lambda ln: (round(ln["bbox"][1] / 6.0), ln["bbox"][0]))
    return lines


def ocr_lines_look_unreliable(lines: Optional[List[Dict]]) -> bool:
    """tesseract 결과 중 신뢰도 높은 글자 비율이 낮으면(회전·뒤집힌 페이지 의심) True"""
    if not lines:
        return False
    tot = sum(ln["n_chars"] for ln in lines if "good_ratio" in ln)
    if tot < 20:
        return False
    good = sum(ln["n_chars"] * ln["good_ratio"] for ln in lines if "good_ratio" in ln)
    return good / tot < 0.6


def detect_rotation_tesseract(
    page: pymupdf.Page,
    langs: Sequence[str],
    candidates: Sequence[int] = (0, 90, 180, 270),
    dpi: int = 100,
) -> int:
    """
    tesseract용 회전 감지 (Apple Vision이 없는 윈도우·리눅스).
    tesseract의 OSD(--psm 0)는 한글 방향을 잘못 판정하고, 기본 모드(--psm 3)는 세로쓰기까지 읽어버려
    누운 페이지와 정방향을 구분하지 못함. 세로쓰기 판정을 하지 않는 --psm 6으로 각 방향을 인식해
    신뢰도 높은 글자 수가 가장 많은 방향을 고름.
    반환: PyMuPDF show_pdf_page(rotate=...) 값 (0, 90, 180, 270)
    """
    if not is_tesseract_available():
        return 0
    lang_str = _map_lang_to_tesseract(langs)
    doc = page.parent
    r = page.rect
    scores: Dict[int, int] = {}
    for rot in candidates:
        tmp = pymupdf.open()
        if rot in (90, 270):
            tp = tmp.new_page(width=r.height, height=r.width)
        else:
            tp = tmp.new_page(width=r.width, height=r.height)
        tp.show_pdf_page(tp.rect, doc, page.number, rotate=rot)
        png = tp.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY).tobytes("png")
        tmp.close()
        tsv = _run_tesseract_tsv(png, lang_str, psm=6)
        if tsv is None:
            return 0
        scores[rot] = sum(len(t) for _, t, conf, _ in _parse_tsv_words(tsv) if conf >= 60)
    best = max(scores, key=lambda k: scores[k])
    base = scores.get(0, 0)
    # 확실히 더 잘 읽히는 방향일 때만 회전 (오탐 방지)
    if best != 0 and scores[best] >= 40 and scores[best] >= base * 1.6:
        return best
    return 0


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
    OCR 라인 좌표(원본 페이지 또는 회전된 임시 페이지 기준)를 src_clip -> dest_rect 변환에 맞춰 매핑
    (재-OCR 없이 즉시 출력 페이지에 삽입용). 단어 박스가 있으면 단어별로 변환하고,
    clip 밖(예: 양면 분할 시 반대쪽 페이지)에 중심이 있는 단어는 버림.
    """
    if src_clip.width <= 0 or src_clip.height <= 0:
        return []
    scale_x = dest_rect.width / src_clip.width
    scale_y = dest_rect.height / src_clip.height

    def inside(box) -> bool:
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        return src_clip.x0 <= cx <= src_clip.x1 and src_clip.y0 <= cy <= src_clip.y1

    def map_box(box):
        x0, y0, x1, y1 = box
        return (
            dest_rect.x0 + max(0.0, x0 - src_clip.x0) * scale_x,
            dest_rect.y0 + max(0.0, y0 - src_clip.y0) * scale_y,
            dest_rect.x0 + min(src_clip.width, x1 - src_clip.x0) * scale_x,
            dest_rect.y0 + min(src_clip.height, y1 - src_clip.y0) * scale_y,
        )

    transformed: List[Dict] = []
    for ln in ocr_lines:
        words = ln.get("words")
        if words:
            kept = [(t, map_box(b)) for t, b in words if inside(b)]
            kept = [(t, b) for t, b in kept if b[2] > b[0] + 0.5 and b[3] > b[1] + 0.5]
            if not kept:
                continue
            text = " ".join(t for t, _ in kept)
            nx0 = min(b[0] for _, b in kept)
            ny0 = min(b[1] for _, b in kept)
            nx1 = max(b[2] for _, b in kept)
            ny1 = max(b[3] for _, b in kept)
        else:
            if not inside(ln["bbox"]):
                continue
            kept = None
            text = ln["text"]
            nx0, ny0, nx1, ny1 = map_box(ln["bbox"])
        if nx1 <= nx0 + 1.0 or ny1 <= ny0 + 1.0:
            continue
        n_ch = len(text.replace(" ", ""))
        est_fsize = max(4.0, (ny1 - ny0) * 0.85)
        item = {
            "text": text,
            "n_chars": n_ch,
            "bbox": (nx0, ny0, nx1, ny1),
            "sizes": [est_fsize] * n_ch,
        }
        if kept:
            item["words"] = kept
        if "dir" in ln:
            item["dir"] = ln["dir"]
        transformed.append(item)
    return transformed


def _line_angle(ln: Dict) -> int:
    """글줄 진행 방향(dir)을 insert_text의 rotate 값으로: 0=→, 90=↑, 180=←, 270=↓"""
    dx, dy = ln.get("dir", (1.0, 0.0))
    if abs(dx) >= abs(dy):
        return 0 if dx >= 0 else 180
    return 90 if dy < 0 else 270


def _run_span(box, angle: int) -> Tuple[float, float]:
    """상자를 글줄 진행 방향 축으로 본 (시작, 끝) 좌표"""
    x0, y0, x1, y1 = box
    return {0: (x0, x1), 90: (y1, y0), 180: (x1, x0), 270: (y0, y1)}[angle]


def _insert_invisible_text(
    shape: "pymupdf.Shape",
    txt: str,
    run_start: float,
    run_end: float,
    line_box,
    angle: int = 0,
) -> bool:
    """
    txt를 글줄 진행 방향(angle)으로 run_start~run_end 길이에 정확히 맞춰 투명 텍스트로 삽입.
    line_box는 줄 전체 상자 (글자 높이·기준선 계산용). 누운 페이지를 그대로 둘 때도 글자 방향대로 들어감.
    """
    x0, y0, x1, y1 = line_box
    thick = (y1 - y0) if angle in (0, 180) else (x1 - x0)
    thick = max(4.0, thick)
    length = max(1.0, abs(run_end - run_start))
    fsize = max(3.5, thick * 0.85)
    # 폭은 실제로 PDF에 들어가는 글꼴 기준으로 계산해야 함: 예약 CJK 글꼴 "korea"는 PDF에서
    # 공백·영문·숫자까지 모두 1em 고정폭으로 그려지므로, 비례폭 Font("korea").text_length를 쓰면
    # 공백/영문이 나올 때마다 위치가 밀림
    tw = pymupdf.get_text_length(txt, fontname="korea", fontsize=fsize)
    if tw <= 0:
        return False
    # 극단적 왜곡 방지 (예: 1글자 박스 노이즈)
    k = max(0.25, min(3.0, length / tw))
    base = thick * 0.12
    if angle == 0:
        pt, m = pymupdf.Point(run_start, y1 - base), pymupdf.Matrix(k, 1.0)
    elif angle == 180:
        pt, m = pymupdf.Point(run_start, y0 + base), pymupdf.Matrix(k, 1.0)
    elif angle == 90:
        pt, m = pymupdf.Point(x1 - base, run_start), pymupdf.Matrix(1.0, k)
    else:
        pt, m = pymupdf.Point(x0 + base, run_start), pymupdf.Matrix(1.0, k)
    shape.insert_text(
        pt,
        txt,
        fontname="korea",
        fontsize=fsize,
        rotate=angle,
        render_mode=3,  # invisible searchable text
        morph=(pt, m),
    )
    return True


def embed_ocr_text_layer(page: pymupdf.Page, ocr_lines: List[Dict]) -> int:
    """
    출력 PDF 페이지에 검색·복사 가능한 투명(render_mode=3) 한글/영문 OCR 텍스트 레이어를 삽입.
    단어 박스가 있으면 단어마다 실제 위치·폭에 맞춰 넣어(줄 높이는 통일) 드래그 선택이 글자와 어긋나지 않게 하고,
    없으면 줄 전체를 morph 행렬로 bounding box 폭에 맞춤. 세로·거꾸로 놓인 글줄은 그 방향대로 넣음.
    """
    if not ocr_lines:
        return 0

    # 예약 CJK 글꼴(비임베드 CID 글꼴)이라 파일 크기가 거의 늘지 않음. 투명 텍스트라 표시 글꼴은 무관.
    page.insert_font(fontname="korea")
    # 한 페이지의 모든 글자를 Shape 하나에 모아 한 번에 기록
    # (insert_text를 단어마다 부르면 호출마다 콘텐츠 스트림이 추가되어 파일이 크게 불어남)
    shape = page.new_shape()

    inserted = 0
    for ln in ocr_lines:
        txt = ln["text"].strip()
        if not txt:
            continue
        box = ln["bbox"]
        angle = _line_angle(ln)
        words = ln.get("words")
        if words:
            ok = False
            words = [(t.strip(), b) for t, b in words if t.strip()]
            spans = [_run_span(b, angle) for _, b in words]
            forward = angle in (0, 270)  # 진행 방향으로 좌표가 커지는지
            for i, (wtxt, _b) in enumerate(words):
                st, en = spans[i]
                nxt = spans[i + 1][0] if i + 1 < len(words) else None
                if nxt is not None and ((nxt > st + 1.0) if forward else (nxt < st - 1.0)):
                    # "단어+공백"을 다음 단어 시작점까지 채움: 띄어쓰기가 복사되고, 글자 진행이 끊기지 않아
                    # 한 줄로 인식됨 (공백이 다음 단어를 넘어가면 뷰어가 단어마다 줄을 바꿔버림)
                    ok = _insert_invisible_text(shape, wtxt + " ", st, nxt, box, angle) or ok
                else:
                    ok = _insert_invisible_text(shape, wtxt, st, en, box, angle) or ok
            if ok:
                inserted += 1
        else:
            st, en = _run_span(box, angle)
            if _insert_invisible_text(shape, txt, st, en, box, angle):
                inserted += 1
    shape.commit()
    return inserted
