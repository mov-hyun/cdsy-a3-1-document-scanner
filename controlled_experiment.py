"""원근 기울기와 모서리를 정확히 아는 합성 문서 5종으로 조건별 대조 실험을 한다."""

import csv
from pathlib import Path

import cv2
import numpy as np

from evaluate import score
from scanner import scan_document


ROOT = Path(__file__).resolve().parent
FRAME_W, FRAME_H = 900, 680
PAPERS = [
    ("RECEIPT", 245, 485),
    ("INSPECTION LOG", 365, 480),
    ("DELIVERY NOTE", 435, 350),
    ("LIBRARY CARD", 430, 270),
    ("CHECKLIST", 355, 475),
]
CONDITIONS = ("easy", "shadow", "tilt", "complex")


def make_paper(title, w, h):
    paper = np.full((h, w, 3), (237, 244, 245), dtype=np.uint8)
    cv2.putText(paper, "CODYSSEY  /  A3-1", (18, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.49, (81, 82, 40), 1, cv2.LINE_AA)
    cv2.putText(paper, title, (17, 74), cv2.FONT_HERSHEY_DUPLEX,
                0.82, (38, 48, 34), 2, cv2.LINE_AA)
    cv2.line(paper, (18, 91), (w - 18, 91), (58, 82, 62), 2)
    for index, y in enumerate(range(129, h - 33, 41), start=1):
        cv2.putText(paper, f"Item {index:02d}", (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.54, (65, 68, 58), 1, cv2.LINE_AA)
        cv2.rectangle(paper, (w - 45, y - 14), (w - 31, y), (70, 79, 72), 1)
        cv2.line(paper, (18, y + 9), (w - 18, y + 9), (185, 194, 186), 1)
    return paper


def project(paper, angle):
    # 종이 평면 중심에서 Y축 회전. 가상 초점거리와 평면 중심 깊이는 모두 650.
    h, w = paper.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    x, y = (src - [(w - 1) / 2, (h - 1) / 2]).T
    theta = np.radians(angle)
    z = 650 - x * np.sin(theta)
    # 깊이 z로 나누면 카메라에 가까운 쪽이 더 크게 보인다. dst는 합성 사진에서의 실제 네 모서리다.
    dst = np.column_stack((FRAME_W / 2 + 650 * x * np.cos(theta) / z,
                           FRAME_H / 2 + 650 * y / z)).astype(np.float32)
    return src, dst


def render(paper, index, condition):
    angle = 45 + 5 * index if condition == "tilt" else 0
    src, dst = project(paper, angle)
    transform = cv2.getPerspectiveTransform(src, dst)
    frame = np.full((FRAME_H, FRAME_W, 3), (77, 86, 91), np.uint8)
    if condition == "complex":
        for x in range(-FRAME_H, FRAME_W, 23):
            cv2.line(frame, (x, 0), (x + FRAME_H, FRAME_H), (117, 110, 107), 3)
        # 문서보다 넓은 사각 프레임이 배경에 함께 놓인 조건.
        cv2.rectangle(frame, (74, 44), (FRAME_W - 73, FRAME_H - 53), (157, 168, 179), 8)
    size = (FRAME_W, FRAME_H)
    # 종이와 같은 방식으로 마스크를 투영해 종이 안쪽에는 문서를, 바깥에는 배경을 남긴다.
    mask = cv2.warpPerspective(np.full(paper.shape[:2], 255, np.uint8), transform, size)
    content = cv2.warpPerspective(paper, transform, size, borderMode=cv2.BORDER_REPLICATE)
    alpha = mask[:, :, None].astype(np.float32) / 255
    frame = np.rint(frame * (1 - alpha) + content * alpha).astype(np.uint8)
    if condition == "shadow":
        yy, xx = np.ogrid[:FRAME_H, :FRAME_W]
        stripe = np.abs(xx - 0.7 * yy - (135 + 10 * index)) < 100
        light = cv2.GaussianBlur(np.where(stripe, 0.32, 1.0), (0, 0), 5)
        frame = np.rint(frame * light[:, :, None]).astype(np.uint8)
    return frame, dst, angle


def demo_montage(image, result):
    panels = []
    for name, stage in zip(("Original", "Gaussian blur", "Canny edges", "Outline", "Scan"),
                           (image, result.preprocessed, result.edges, result.overlay, result.scanned)):
        tile = np.full((222, 242, 3), 246, np.uint8)
        if stage is not None:
            if stage.ndim == 2:
                stage = cv2.cvtColor(stage, cv2.COLOR_GRAY2BGR)
            h, w = stage.shape[:2]
            scale = min(232 / w, 176 / h)
            thumb = cv2.resize(stage, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            dh, dw = thumb.shape[:2]
            x, y = (242 - dw) // 2, (178 - dh) // 2 + 4
            tile[y:y + dh, x:x + dw] = thumb
        cv2.putText(tile, name, (10, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (42, 48, 45), 1, cv2.LINE_AA)
        panels.append(tile)
    return np.hstack(panels)


def main():
    examples = ROOT / "examples"
    results = ROOT / "results"
    examples.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    trials = []
    for index, (title, width, height) in enumerate(PAPERS):
        paper = make_paper(title, width, height)
        for condition in CONDITIONS:
            image, reference, angle = render(paper, index, condition)
            # 스캐너에는 사진만 넣고, 생성할 때 얻은 기준 좌표는 검출이 끝난 뒤 채점에만 쓴다.
            result = scan_document(image)
            outcome, error = score(result, reference)
            ratio_error = ""
            distance_error = ""
            if result.scanned is not None:
                h, w = result.scanned.shape
                # 원본 종이의 가로/세로 비율을 알고 있어, 같은 네 점에서 보정한 결과와 변 길이만 쓴 결과를 비교할 수 있다.
                ratio_error = round(100 * abs((w / h) / (width / height) - 1), 2)
                sides = np.linalg.norm(np.roll(result.corners, -1, axis=0) - result.corners, axis=1)
                old_w = round(float(max(sides[0], sides[2]))) + 1
                old_h = round(float(max(sides[1], sides[3]))) + 1
                distance_error = round(100 * abs((old_w / old_h) / (width / height) - 1), 2)
            trials.append(dict(document=title, condition=condition, angle_deg=angle,
                               outcome=outcome, max_corner_error_pct=error,
                               aspect_error_pct=ratio_error, distance_only_aspect_error_pct=distance_error))
            if title == "INSPECTION LOG" and condition == "tilt":
                for path, pixels in [(examples / "inspection.png", image),
                                     (examples / "stages.jpg", demo_montage(image, result))]:
                    if not cv2.imwrite(str(path), pixels):
                        raise OSError(f"이미지 저장 실패: {path}")
    with (results / "controlled.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=trials[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)
    for condition in CONDITIONS:
        group = [row for row in trials if row["condition"] == condition]
        print(condition, sum(row["outcome"] == "success" for row in group), "/", len(group))


if __name__ == "__main__":
    main()
