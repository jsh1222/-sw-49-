# ⚽ Soccer Team Classifier — 유니폼 색으로 팀 구분하기

> 오픈소스SW 텀프로젝트 · 곽가현 (202236904)

## 1. 프로젝트 개요

축구 중계 화면(이미지·영상)에서 **선수를 찾고, 유니폼 색을 분석해 팀 A / 팀 B / 기타(심판 등)로 자동 구분**하는 프로그램입니다.
딥러닝 모델 없이 **OpenCV의 영상처리 기법만으로** 동작하기 때문에 GPU가 필요 없고 설치가 간단합니다.

### 동작 원리

| 단계 | 내용 | 사용한 OpenCV 기능 |
|------|------|------|
| ① 잔디 검출 | HSV 색공간에서 초록색 범위를 잔디로 판단 | `cvtColor`, `inRange` |
| ② 경기장 영역 | 큰 잔디 조각들을 합친 볼록 껍질 → 관중석 제외 | `findContours`, `convexHull` |
| ③ 선수 후보 | 경기장 안의 '잔디가 아닌' 덩어리 중 사람 크기·비율인 것 | `morphologyEx`, `boundingRect` |
| ④ 유니폼 색 | 박스 상체 부분에서 잔디를 뺀 픽셀의 중앙값(Lab 색공간) | `cvtColor(LAB)` |
| ⑤ 팀 분류 | 유니폼 색을 K-means로 2개 군집 → 팀 A/B, 너무 먼 색은 Other | `kmeans` |
| ⑥ 시각화 | 팀 색으로 박스·라벨·인원수 표시 | `rectangle`, `putText` |

영상에서는 첫 프레임에서 팀 색(군집 중심)을 정해 두고 이후 프레임은 가장 가까운 팀으로 배정하기 때문에, 프레임마다 팀 이름이 뒤바뀌지 않습니다.

## 2. 데모

왼쪽은 입력, 오른쪽은 결과입니다. 빨강·파랑 팀이 각각 6명씩 구분되고, 노란 옷의 심판은 `Other`로 분류됩니다.

![demo](assets/compare.jpg)

> `assets/sample.jpg`는 `scripts/make_sample.py`로 직접 그린 가상 중계 화면입니다.

## 3. 사용한 패키지와 버전

| 패키지 | 버전 | 용도 |
|--------|------|------|
| Python | 3.9 이상 (3.13에서 테스트) | |
| opencv-python | 4.8 이상 (5.0.0에서 테스트) | 영상처리, K-means |
| numpy | 1.24 이상 (2.5.3에서 테스트) | 배열 연산 |

### 설치

```bash
pip install -r requirements.txt
```

## 4. 실행 방법

```bash
# (선택) 테스트용 샘플 이미지 만들기
python scripts/make_sample.py

# 이미지 → 결과 저장
python main.py --input assets/sample.jpg --output assets/result.jpg

# 원본과 결과를 나란히 저장
python main.py --input assets/sample.jpg --output assets/compare.jpg --compare

# 영상 → 결과 영상 저장
python main.py --input match.mp4 --output result.mp4

# 영상을 창으로 보기 (q 키로 종료)
python main.py --input match.mp4 --show
```

| 옵션 | 설명 |
|------|------|
| `--input` | 이미지 또는 영상 경로 (웹캠은 `0`) |
| `--output` | 결과 저장 경로 |
| `--show` | 결과를 창으로 표시 |
| `--compare` | (이미지) 원본과 결과를 나란히 저장 |
| `--outlier` | 팀 색과의 거리가 이 값보다 크면 Other로 분류 (기본 45) |

### 패키지로 사용하기

```python
import cv2
from team_classifier import TeamClassifier, classify_frame, draw_results

frame = cv2.imread("assets/sample.jpg")
clf = TeamClassifier()
results = classify_frame(frame, clf)      # [((x, y, w, h), team), ...]
cv2.imwrite("out.jpg", draw_results(frame, results, clf))
```

## 5. 폴더 구조

```
kahyun/
├── README.md
├── requirements.txt
├── main.py                  # 실행 진입점 (CLI)
├── team_classifier/         # 직접 만든 패키지
│   ├── __init__.py
│   ├── field.py             # 잔디 / 경기장 영역 검출
│   ├── detector.py          # 선수 검출, 유니폼 색 추출
│   ├── classifier.py        # K-means 팀 분류
│   └── visualize.py         # 결과 그리기
├── scripts/
│   └── make_sample.py       # 테스트용 샘플 이미지 생성
└── assets/
    ├── sample.jpg
    ├── result.jpg
    └── compare.jpg
```

## 6. 한계와 개선 방향

- 선수끼리 겹쳐 있으면 하나의 박스로 잡힐 수 있습니다.
- 한 팀 유니폼이 초록색이면 잔디와 구분이 어렵습니다.
- 골키퍼는 유니폼 색이 달라 `Other`로 분류됩니다.
- 개선 방향: YOLO 같은 딥러닝 검출기로 선수 검출을 바꾸고, 지금의 색 기반 팀 분류 모듈은 그대로 붙여 쓰는 구조로 확장할 수 있습니다.

## 7. 참고 자료

- OpenCV 공식 문서 — Changing Colorspaces: https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
- OpenCV 공식 문서 — K-Means Clustering in OpenCV: https://docs.opencv.org/4.x/d1/d5c/tutorial_py_kmeans_opencv.html
- OpenCV 공식 문서 — Contours: https://docs.opencv.org/4.x/d3/d05/tutorial_py_table_of_contents_contours.html
- OpenCV 공식 문서 — Morphological Transformations: https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html
