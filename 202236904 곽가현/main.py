"""축구 중계 화면에서 유니폼 색으로 팀을 구분하는 프로그램.

사용 예:
    python main.py --input assets/sample.jpg --output assets/result.jpg
    python main.py --input match.mp4 --output result.mp4
    python main.py --input match.mp4 --show
"""
import argparse
import os
import sys

import cv2

from team_classifier import TeamClassifier, classify_frame, draw_results

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_image(args):
    frame = cv2.imread(args.input)
    if frame is None:
        sys.exit(f"이미지를 열 수 없습니다: {args.input}")
    clf = TeamClassifier(outlier_dist=args.outlier)
    results = classify_frame(frame, clf)
    out = draw_results(frame, results, clf)
    if args.compare:
        out = cv2.hconcat([frame, out])
    if args.output:
        cv2.imwrite(args.output, out)
        print(f"저장 완료: {args.output} (검출 {len(results)}명)")
    if args.show:
        cv2.imshow("Team Classifier", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(args):
    cap = cv2.VideoCapture(0 if args.input == "0" else args.input)
    if not cap.isOpened():
        sys.exit(f"영상을 열 수 없습니다: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = None
    clf = TeamClassifier(outlier_dist=args.outlier)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = draw_results(frame, classify_frame(frame, clf), clf)
        if args.output:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
            writer.write(out)
        if args.show:
            cv2.imshow("Team Classifier (q: quit)", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    cap.release()
    if writer:
        writer.release()
        print(f"저장 완료: {args.output} ({n} 프레임)")
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="유니폼 색으로 축구 선수 팀 구분")
    p.add_argument("--input", required=True, help="이미지/영상 경로 (웹캠은 0)")
    p.add_argument("--output", help="결과 저장 경로")
    p.add_argument("--show", action="store_true", help="결과 창 띄우기")
    p.add_argument("--compare", action="store_true", help="(이미지) 원본과 결과를 나란히 저장")
    p.add_argument("--outlier", type=float, default=45.0,
                   help="팀 색과 이 거리(Lab)보다 멀면 Other로 분류 (기본 45)")
    args = p.parse_args()

    if not args.output and not args.show:
        p.error("--output 또는 --show 중 하나는 지정해 주세요.")

    ext = os.path.splitext(args.input)[1].lower()
    if ext in IMAGE_EXT:
        run_image(args)
    else:
        run_video(args)


if __name__ == "__main__":
    main()
