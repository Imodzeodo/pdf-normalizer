# pdf-normalizer (`pdfnorm`)

vFlat 등 스마트폰·북스캔 PDF의 들쭉날쭉한 페이지 크기, 글자 크기(확대/축소 비율), 여백, 손가락/책 두께, 양면 스프레드, 회전 페이지를 자동으로 정리하고, **OCR이 안 된 페이지에는 자동으로 한글·영어 OCR까지 입혀주는** CLI 도구입니다.

원본 JPEG 이미지를 재압축하지 않고 무손실 PDF 좌표 변환(`PyMuPDF`)으로 처리하므로 **화질 저하가 없고, 기존 OCR이 있으면 그대로 보존, 없으면 macOS Apple Vision(Neural Engine)으로 투명 검색/복사 텍스트 레이어를 자동 삽입**합니다.

## 주요 기능

- **자동 OCR (`--ocr auto`, 기본값)**:
  - 이미 OCR 텍스트가 있는 페이지는 기존 텍스트를 그대로 재사용 (추가 시간 0초)
  - OCR이 없는 순수 이미지 스캔 페이지는 macOS 내장 **Apple Vision OCR** (타 OS는 `tesseract` 자동 폴백)으로 한국어+영어 인식 후 **검색·드래그 복사 가능한 투명 텍스트 레이어** 삽입
  - OCR 결과를 분석 파이프라인에도 바로 투입하므로, **OCR이 전혀 없는 순수 이미지 PDF에서도 양면 분할·회전 교정·손가락 제거·글자 크기 통일이 똑같이 정밀하게 작동**
- **출력 규격 통일**: A4 세로(`595.28 × 841.89 pt`), Letter, B5, A5 지원
- **양면 자동 분할**: 펼쳐진 양면 스캔 페이지를 제본선 기준으로 2페이지 분할
- **회전 자동 교정**: 90도 옆으로 누운 페이지 및 180도 거꾸로 뒤집힌 페이지 자동 정방향 회전 (OCR이 없는 이미지 PDF는 Apple Vision이 알려주는 글줄 방향으로 판정)
- **손가락·책 두께·검은 테두리 자동 제거**: 책등 세로 경계선 및 외곽 스캔 테두리 제거
- **페이지 배치 선택 (`--layout`)**: 전체 정리 / 회전만 바로잡기 / 그대로 두기(자르기·확대 없이 OCR·색상만) 중 선택
  - 그대로 두기에서 누운 페이지도 OCR 텍스트가 글자 방향대로 들어가 검색·복사됨
- **흑백·대비 보정 (`--color`)**: 실행하면 원본 유지 / 흑백 / 컬러 유지+대비 보정 / 회색조 중에서 고르는 메뉴가 뜸
  - 조명 얼룩·책등 그림자·누런 종이를 균일한 흰 배경으로 평탄화
  - 흑백은 1비트로 저장해 파일 크기가 크게 줄고, 저해상도 스캔은 확대 후 변환해 글자 테두리가 매끈함
  - 사진·컬러 화보가 넓은 페이지는 자동으로 원본 유지, 기존 OCR 텍스트 레이어도 그대로 유지
- **사진 바로 넣기**: `jpg`·`png`·`heic`(맥) 등 사진 파일이나 사진이 든 폴더를 그대로 넣으면 한 PDF로 묶어 처리
  - 책상 위에 놓고 찍은 문서 사진에서 **종이만 찾아 비스듬한 각도(원근)까지 반듯하게 펴고** 책상·바닥 배경을 잘라냄 (전체 정리 모드)
  - **펼친 책을 두 쪽 한 번에 찍은 사진**: 휘어진 면을 곧게 펴고(위·아래 테두리로 크게 편 뒤 글줄을 보고 출렁임까지 맞춤), 제본선에서 두 페이지로 나눔
    - 찍는 요령: 책 전체가 다 나오게, 둘레에 책상이 조금 보이도록. 테두리가 사진 밖으로 잘리면 휘어짐을 잴 수 없어 덜 펴짐
  - 종이 가장자리를 잡은 **손가락·손**, 모서리에 남은 책상 조각은 주변 종이색으로 칠해 지움
  - 사진의 회전 정보(EXIF)를 반영하고, 폴더는 파일 이름 순서(`p2` → `p10`)대로 묶음
  - 휴대폰 사진을 그대로 PDF로 만든 파일도 같은 방식으로 종이를 찾아 폄
  - **종이 테두리가 안 보이게 화면에 꽉 차게 찍었거나 살짝 기울여·비스듬히 찍은 평평한 인쇄물**: 글줄 방향과 문단 왼쪽·오른쪽 끝선을 보고 기울기와 원근(사다리꼴)을 바로잡아 위에서 똑바로 찍은 것처럼 폄. 사진 밖이라 비게 되는 모서리는 주변 종이색으로 채움
    - 글자가 거의 없는 사진(그림·사진만 있는 면)이나 이미 똑바른 사진은 건드리지 않음
  - 흰 책상 위 흰 종이·책처럼 색으로 구분이 안 되면 종이 가장자리의 곧은 경계선으로 찾아 폄(펼친 책은 제본선에서 꺾인 위·아래 경계를 반쪽씩 따로 봄). 경계선도 안 보이면 위처럼 글줄 기준으로 바로잡음
    - 이렇게 찾은 펼친 책은 제본선에서 두 쪽으로 나눈 뒤, 쪽마다 글줄을 재서 남은 기울기를 바로잡고 글자 둘레로 잘라 책상·옆 쪽 조각을 없앰 (두 쪽이 V자로 서로 다른 각도로 놓여 있어서)
  - 메신저로 보내며 줄어든 사진(긴 변 2400px 미만)은 처음 펼 때 최대 2배로 키워(3차 보간) 뒤 보정 단계에서 글자가 덜 흐려지게 함. 원본 화질 사진이 가장 좋음
  - HEIC(아이폰 사진)는 맥에서는 내장 기능으로, 윈도우에서는 함께 설치되는 `pillow-heif`로 자동 변환
- **목차(책갈피) 유지**: 양면 분할·페이지 선택으로 바뀐 쪽 번호에 맞춰 자동으로 다시 연결
- **본문 글자 크기(배율) 및 가로 정렬 통일**: 페이지마다 다른 촬영 배율을 본문 컬럼 폭 기준으로 통일 (표지·목차·판권·빈 페이지는 비율 왜곡 없이 종이 맞춤)

## 설치 및 업그레이드

### macOS / Linux: `uv` 사용 (권장)

```bash
# 최초 설치 (macOS에서는 Apple Vision 의존성까지 자동 설치)
uv tool install git+https://github.com/Imodzeodo/pdf-normalizer.git

# 최신 버전으로 업그레이드
uv tool upgrade pdf-normalizer
```

### `pip` 사용

```bash
pip3 install --upgrade git+https://github.com/Imodzeodo/pdf-normalizer.git
```

### Windows

Windows에는 Apple Vision이 없으므로 OCR은 [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)를 사용합니다.

1. `uv tool install git+https://github.com/Imodzeodo/pdf-normalizer.git`
2. Tesseract 설치: UB Mannheim 설치 프로그램에서 **Additional language data → Korean** 체크
   (이미 설치했다면 [kor.traineddata](https://github.com/tesseract-ocr/tessdata_fast/raw/main/kor.traineddata)를 `C:\Program Files\Tesseract-OCR\tessdata`에 복사)
3. PATH 등록은 필요 없습니다. 기본 설치 위치(`C:\Program Files\Tesseract-OCR`)는 자동으로 찾고,
   다른 곳에 설치했다면 환경변수 `TESSERACT_CMD`에 `tesseract.exe` 경로를 지정하세요.

> Tesseract는 Apple Vision보다 느리고(쪽당 약 2~3초) 인식률이 낮습니다. 누운·뒤집힌 페이지는 가로형 페이지와
> 인식 신뢰도가 낮은 페이지만 4방향으로 다시 인식해 판정합니다. Tesseract가 없으면 OCR 없이 나머지 정리만 수행합니다.

## 사용 방법

```bash
# 기본 실행 (A4 세로 통일 + 양면 분할 + 회전 교정 + 손가락/책등 제거 + 글자 배율 통일 + 자동 OCR)
# 실행하면 페이지 배치(전체 정리·회전만·그대로), OCR 방식(자동·전체 새로·끄기), 색상 처리 방식(원본·흑백·컬러 보정·회색조)을
# 차례로 고르는 메뉴가 뜹니다. OCR 메뉴에는 이미 텍스트가 있는 쪽 수와 예상 소요 시간이 표시되고, Enter만 누르면 1번이 선택됩니다.
# 결과 파일은 원본과 같은 폴더에 '<원본파일명>_정리본.pdf'로 저장됩니다.
pdfnorm "스캔책.pdf"

# 사진 한 장 / 여러 장 / 폴더 -> PDF 한 개 (결과: <첫 사진>_정리본.pdf, <첫 사진>_외N장_정리본.pdf, <폴더이름>_정리본.pdf)
pdfnorm "문서사진.jpg" --color bw
pdfnorm "1쪽.jpg" "2쪽.jpg" "3쪽.heic"
pdfnorm "펼친책_12-13쪽.jpg"     # 두 쪽을 한 번에 찍은 사진 -> 휘어짐 펴고 2페이지로
pdfnorm "사진폴더"

# 자르기·확대 없이 원본 페이지 그대로 OCR + 흑백만 (결과: <원본>_원본크기_흑백.pdf)
pdfnorm "스캔책.pdf" --layout keep --ocr auto --color bw

# 배치·색상 처리·OCR을 미리 지정하면 해당 메뉴 없이 바로 실행
#   결과 파일 이름: <원본>_정리본_흑백.pdf / _정리본_보정.pdf / _정리본_회색.pdf
pdfnorm "스캔책.pdf" --color bw        # 흑백
pdfnorm "스캔책.pdf" --color enhance   # 컬러 유지 + 대비 보정
pdfnorm "스캔책.pdf" --color original  # 원본 유지

# 기존 OCR이 있더라도 무시하고 Apple Vision으로 전체 새로 OCR
pdfnorm "스캔책.pdf" --ocr force

# OCR 완전 끄기
pdfnorm "스캔책.pdf" --ocr off

# 출력 파일 경로 및 용지 지정
pdfnorm "스캔책.pdf" -o "정리본.pdf" --page-size a4

# 일부 페이지만 테스트 ("5-"는 5쪽부터 끝까지)
pdfnorm "스캔책.pdf" --pages "1,6,40-45,127" -o "테스트.pdf"

# 특정 페이지 회전 수동 지정 (예: 6쪽 시계90도=270, 382쪽 180도)
pdfnorm "스캔책.pdf" --rotate-pages "6:270,382:180"

# 저장 없이 분석 리포트만 확인
pdfnorm "스캔책.pdf" --dry-run
```

## 주요 옵션

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `입력` | (필수) | PDF 하나, 또는 사진 파일 여러 개, 또는 사진이 든 폴더 |
| `-o, --output` | `<원본>_정리본.pdf` | 출력 PDF 경로 (원본과 같은 경로는 거부) |
| `--page-size` | `a4` | 출력 용지 규격 (`a4`, `letter`, `b5`, `a5`) |
| `--layout` | 실행 시 선택 | 페이지 배치 (`normalize`: 전체 정리, `rotate`: 회전만 바로잡기, `keep`: 그대로 두기). 스크립트·파이프 실행 시에는 `normalize`. `rotate`/`keep`은 `--page-size`·자르기·배율 옵션 무시 |
| `--color` | 실행 시 선택 | 색상 처리 (`original`, `bw`, `enhance`, `gray`). 지정하지 않으면 메뉴가 뜨고, 스크립트·파이프 실행 시에는 `original` |
| `--ocr` | 실행 시 선택 | OCR 모드 (`auto`: 텍스트 없는 페이지만 OCR, `force`: 전체 재OCR, `off`: 끔). 지정하지 않으면 메뉴가 뜨고, 스크립트·파이프 실행 시에는 `auto` |
| `--ocr-lang` | `ko-KR,en-US` | OCR 인식 언어 (쉼표 구분) |
| `--ocr-dpi` | `200` | OCR 렌더링 해상도 (DPI) |
| `--split-spreads` / `--no-split-spreads` | 켜짐 | 양면 페이지 자동 분할 |
| `--auto-rotate` / `--no-auto-rotate` | 켜짐 | 90도·180도 회전 페이지 자동 교정 |
| `--crop-artifacts` / `--no-crop-artifacts` | 켜짐 | 손가락·책등·외곽 검은 테두리 제거, 사진 속 종이 찾아 펴기 |
| `--normalize-scale` / `--no-normalize-scale` | 켜짐 | 본문 글자 크기(배율) 통일 |
| `--margin-mm` | `8.0` | 최소 안전 여백 (mm) |
| `--target-text-width-ratio` | `0.70` | 출력 용지 폭 대비 목표 본문 폭 비율 |
| `--pages` | 전체 | 특정 페이지 범위만 처리 (예: `1,40-45`, `100-`) |
| `--rotate-pages` | 없음 | 특정 페이지 회전 수동 지정 (예: `6:270,382:180`, 각도는 0/90/180/270) |
| `--dry-run` | 꺼짐 | 파일 생성 없이 분석 계획만 출력 |
| `--report` | 없음 | 상세 변환 리포트 JSON 저장 경로 |

## 라이선스

이 프로젝트는 [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) 하에 배포됩니다.
