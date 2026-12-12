"""결과를 화면에 그리는 모듈."""
import cv2

OTHER_COLOR = (180, 180, 180)  # 심판/미분류


def _contrast_text(bgr):
    b, g, r = bgr
    return (0, 0, 0) if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else (255, 255, 255)


def draw_results(frame_bgr, results, clf):
    out = frame_bgr.copy()
    counts = {}
    for (x, y, w, h), team in results:
        counts[team] = counts.get(team, 0) + 1
        color = clf.team_bgr(team) if (team >= 0 and clf.fitted) else OTHER_COLOR
        label = f"Team {'AB'[team]}" if team >= 0 else "Other"
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 6, y), color, -1)
        cv2.putText(out, label, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    _contrast_text(color), 1, cv2.LINE_AA)

    # 왼쪽 위에 팀별 인원 표시
    lines = []
    if clf.fitted:
        for t in range(clf.n_teams):
            lines.append((f"Team {'AB'[t]}: {counts.get(t, 0)}", clf.team_bgr(t)))
    lines.append((f"Other: {counts.get(-1, 0)}", OTHER_COLOR))
    cv2.rectangle(out, (8, 8), (170, 16 + 24 * len(lines)), (0, 0, 0), -1)
    for i, (text, color) in enumerate(lines):
        y = 30 + 24 * i
        cv2.rectangle(out, (16, y - 12), (30, y + 2), color, -1)
        cv2.putText(out, text, (38, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
