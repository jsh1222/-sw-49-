"""유니폼 색을 K-means로 묶어 팀을 나누는 모듈."""
import cv2
import numpy as np

from .detector import detect_players, jersey_color


class TeamClassifier:
    """유니폼 색(Lab)을 2개 팀으로 군집화한다.

    영상에서는 처음 몇 프레임으로 팀 색(중심)을 정해 두고,
    이후 프레임은 가장 가까운 중심으로 배정해서 팀 번호가 바뀌지 않게 한다.
    중심에서 너무 먼 색은 심판/기타(-1)로 처리한다.
    """

    def __init__(self, n_teams=2, outlier_dist=45.0):
        self.n_teams = n_teams
        self.outlier_dist = outlier_dist
        self.centers = None  # (n_teams, 3) Lab

    @property
    def fitted(self):
        return self.centers is not None

    def fit(self, colors):
        data = np.array(colors, dtype=np.float32)
        if len(data) < self.n_teams:
            raise ValueError("선수 수가 너무 적어서 팀을 나눌 수 없습니다.")
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, _, centers = cv2.kmeans(data, self.n_teams, None, criteria, 10,
                                   cv2.KMEANS_PP_CENTERS)
        # 밝기(L) 순으로 정렬해서 팀 번호를 일정하게 유지
        self.centers = centers[np.argsort(centers[:, 0])]
        return self

    def predict(self, color):
        if color is None:
            return -1
        d = np.linalg.norm(self.centers - color, axis=1)
        idx = int(np.argmin(d))
        return idx if d[idx] <= self.outlier_dist else -1

    def team_bgr(self, team):
        """팀 중심 색을 BGR로 변환(박스 색으로 사용)."""
        lab = self.centers[team].reshape(1, 1, 3).astype(np.uint8)
        return tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])


def classify_frame(frame_bgr, clf):
    """한 프레임에서 선수를 찾고 팀을 배정한다. [(box, team), ...] 반환."""
    boxes = detect_players(frame_bgr)
    colors = [jersey_color(frame_bgr, b) for b in boxes]
    if not clf.fitted:
        valid = [c for c in colors if c is not None]
        if len(valid) >= clf.n_teams:
            clf.fit(valid)
        else:
            return [(b, -1) for b in boxes]
    return [(b, clf.predict(c)) for b, c in zip(boxes, colors)]
