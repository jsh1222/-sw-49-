"""테스트용 가상 축구 중계 화면(assets/sample.jpg)을 만드는 스크립트.

실제 중계 영상이 없어도 프로그램을 바로 돌려볼 수 있도록
잔디·라인·관중석·두 팀 선수·심판을 그림으로 그린다.

    python scripts/make_sample.py
"""
import os

import cv2
import numpy as np

W, H = 1280, 720
rng = np.random.default_rng(7)


def draw_player(img, cx, foot_y, height, jersey, shorts, socks):
    s = height / 100.0
    skin = (140, 175, 215)
    head_r = int(7 * s)
    # 다리
    for dx in (-5, 5):
        cv2.line(img, (int(cx + dx * s), int(foot_y - 38 * s)), (int(cx + dx * 1.3 * s), int(foot_y - 12 * s)),
                 skin, max(2, int(6 * s)), cv2.LINE_AA)
        cv2.line(img, (int(cx + dx * 1.3 * s), int(foot_y - 14 * s)), (int(cx + dx * 1.4 * s), foot_y),
                 socks, max(2, int(6 * s)), cv2.LINE_AA)
    # 반바지
    cv2.rectangle(img, (int(cx - 10 * s), int(foot_y - 52 * s)), (int(cx + 10 * s), int(foot_y - 36 * s)),
                  shorts, -1, cv2.LINE_AA)
    # 상의 + 팔
    cv2.rectangle(img, (int(cx - 11 * s), int(foot_y - 84 * s)), (int(cx + 11 * s), int(foot_y - 52 * s)),
                  jersey, -1, cv2.LINE_AA)
    for dx in (-1, 1):
        cv2.line(img, (int(cx + dx * 11 * s), int(foot_y - 82 * s)), (int(cx + dx * 16 * s), int(foot_y - 58 * s)),
                 jersey, max(2, int(5 * s)), cv2.LINE_AA)
    # 머리
    cv2.circle(img, (int(cx), int(foot_y - 84 * s - head_r)), head_r, skin, -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(foot_y - 84 * s - head_r * 1.3)), int(head_r * 0.8), (30, 35, 45), -1, cv2.LINE_AA)


def main():
    img = np.zeros((H, W, 3), np.uint8)

    # 관중석 (위쪽)
    stand_h = 150
    crowd = rng.integers(20, 200, size=(stand_h // 6, W // 6, 3), dtype=np.uint8)
    img[:stand_h] = cv2.resize(crowd, (W, stand_h), interpolation=cv2.INTER_NEAREST)
    img[:stand_h] = (img[:stand_h] * 0.55).astype(np.uint8)
    cv2.rectangle(img, (0, stand_h - 22), (W, stand_h), (40, 40, 160), -1)  # 광고판

    # 잔디 (줄무늬)
    for i, x in enumerate(range(-200, W + 200, 120)):
        color = (45, 140, 60) if i % 2 == 0 else (55, 160, 75)
        pts = np.array([[x, stand_h], [x + 120, stand_h], [x + 160, H], [x + 40, H]], np.int32)
        cv2.fillConvexPoly(img, pts, color, cv2.LINE_AA)

    # 라인
    white = (235, 235, 235)
    cv2.line(img, (0, stand_h + 25), (W, stand_h + 25), white, 3, cv2.LINE_AA)
    cv2.line(img, (W // 2 - 20, stand_h + 25), (W // 2 + 60, H), white, 3, cv2.LINE_AA)
    cv2.ellipse(img, (W // 2 + 20, 450), (190, 85), 0, 0, 360, white, 3, cv2.LINE_AA)
    cv2.circle(img, (W // 2 + 20, 450), 5, white, -1, cv2.LINE_AA)

    # 선수 배치 (x, 발 y)
    red = ((40, 40, 205), (245, 245, 245), (40, 40, 205))     # 빨강 상의, 흰 바지
    blue = ((180, 90, 30), (60, 30, 20), (180, 90, 30))       # 파랑 상의, 남색 바지
    ref = ((20, 220, 240), (20, 20, 20), (20, 20, 20))        # 심판: 노랑
    players = [
        (150, 300, red), (330, 420, red), (470, 260, red), (560, 560, red), (820, 340, red),
        (1050, 600, red), (260, 640, blue), (640, 330, blue), (760, 520, blue),
        (930, 250, blue), (1110, 400, blue), (1200, 280, blue), (700, 640, ref),
    ]
    for x, fy, kit in sorted(players, key=lambda p: p[1]):
        height = 55 + (fy - stand_h) * 0.18     # 원근감: 아래쪽일수록 크게
        draw_player(img, x, fy, height, *kit)

    # 공
    cv2.circle(img, (600, 575), 7, (250, 250, 250), -1, cv2.LINE_AA)

    # 약간의 노이즈와 블러로 실제 화면 느낌
    noise = rng.normal(0, 4, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    os.makedirs("assets", exist_ok=True)
    cv2.imwrite("assets/sample.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("저장 완료: assets/sample.jpg")


if __name__ == "__main__":
    main()
