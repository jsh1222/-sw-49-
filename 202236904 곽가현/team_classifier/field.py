"""경기장(잔디) 영역을 찾는 모듈."""
import cv2
import numpy as np

# HSV 기준 잔디 초록색 범위 (OpenCV의 H는 0~179)
GRASS_LOWER = np.array([35, 40, 40], dtype=np.uint8)
GRASS_UPPER = np.array([85, 255, 255], dtype=np.uint8)


def grass_mask(frame_bgr):
    """잔디(초록색) 픽셀이면 255, 아니면 0인 마스크를 반환한다."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GRASS_LOWER, GRASS_UPPER)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def field_mask(frame_bgr, grass=None):
    """관중석 등을 제외한 '경기장 전체' 영역 마스크.

    가장 큰 잔디 덩어리의 볼록 껍질(convex hull)을 경기장으로 본다.
    그래서 경기장 안에 서 있는 선수들도 마스크 안에 포함된다.
    """
    if grass is None:
        grass = grass_mask(frame_bgr)
    contours, _ = cv2.findContours(grass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(grass.shape, dtype=np.uint8)
    if not contours:
        return mask
    # 흰 라인 때문에 잔디가 여러 조각으로 나뉠 수 있으므로
    # 일정 크기 이상인 잔디 조각을 모두 합쳐서 볼록 껍질을 만든다.
    min_area = 0.01 * grass.shape[0] * grass.shape[1]
    big = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not big:
        big = [max(contours, key=cv2.contourArea)]
    hull = cv2.convexHull(np.vstack(big))
    cv2.fillConvexPoly(mask, hull, 255)
    return mask
