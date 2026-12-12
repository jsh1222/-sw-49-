"""잔디가 아닌 덩어리를 선수 후보로 찾는 모듈."""
import cv2
import numpy as np

from .field import grass_mask, field_mask


def _line_mask(frame_bgr):
    """경기장의 흰색 라인(채도 낮고 밝은 픽셀) 마스크."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 180), (179, 50, 255))


def detect_players(frame_bgr, min_area_ratio=0.0002, max_area_ratio=0.03):
    """선수로 보이는 영역의 바운딩 박스 목록 [(x, y, w, h), ...] 을 반환한다.

    1) 경기장 안에서 잔디가 아닌 픽셀을 모은다.
    2) 가는 흰색 라인은 열림(opening) 연산으로 지운다.
    3) 크기와 세로/가로 비율이 사람 같은 덩어리만 남긴다.
    """
    h_img, w_img = frame_bgr.shape[:2]
    img_area = h_img * w_img

    grass = grass_mask(frame_bgr)
    field = field_mask(frame_bgr, grass)

    candidates = cv2.bitwise_and(cv2.bitwise_not(grass), field)

    # 라인은 가늘기 때문에 열림 연산으로 대부분 사라진다.
    lines = _line_mask(frame_bgr)
    thin_lines = cv2.subtract(lines, cv2.morphologyEx(
        lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))))
    candidates = cv2.subtract(candidates, thin_lines)

    candidates = cv2.morphologyEx(
        candidates, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    candidates = cv2.morphologyEx(
        candidates, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 15)))

    contours, _ = cv2.findContours(candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if not (min_area_ratio * img_area <= area <= max_area_ratio * img_area):
            continue
        if h < w * 1.0:          # 사람은 보통 세로로 길다
            continue
        boxes.append((x, y, w, h))
    return boxes


def jersey_color(frame_bgr, box):
    """박스 상단(상의 부분)에서 잔디를 뺀 픽셀들의 대표 색(Lab)을 반환한다."""
    x, y, w, h = box
    # 머리를 빼고 상체 부분만: 위에서 20%~55%
    y0, y1 = y + int(h * 0.20), y + int(h * 0.55)
    x0, x1 = x + int(w * 0.15), x + int(w * 0.85)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    keep = cv2.bitwise_not(grass_mask(roi)) > 0
    pixels = roi[keep]
    if len(pixels) < 5:
        return None
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0).astype(np.float32)
