"""코디세이 A3-1 문서 스캐너. 이미지 배열은 OpenCV의 BGR 순서를 사용한다."""

# 사진 한 장의 전체 처리 순서는 scan_document에서 볼 수 있다.
# 사진 파일과 웹캠 프레임 모두 이 함수를 거치며, GUI는 각 단계의 결과를 별도 창에 표시한다.

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


MAX_DETECTION_SIDE = 1200
MIN_AREA_FRACTION = 0.05
BLUR_DEFAULT = 5
LOW_DEFAULT = 50
HIGH_DEFAULT = 150
OUTPUT_FORMATS = ('.png', '.jpg', '.jpeg', '.pdf')


@dataclass
class ScanResult:
    """전처리·엣지는 검출 해상도, 윤곽선·꼭짓점은 원본 해상도다."""

    preprocessed: np.ndarray
    edges: np.ndarray
    overlay: np.ndarray
    corners: Optional[np.ndarray] = None
    warped: Optional[np.ndarray] = None
    scanned: Optional[np.ndarray] = None


def order_corners(points):
    """서로 다른 볼록 사각형의 점을 좌상, 우상, 우하, 좌하 순으로 정렬한다."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != 4:
        raise ValueError('꼭짓점 네 개는 서로 다른 유한 좌표여야 합니다.')
    # 중심에서 본 편각은 화면 좌표계(y가 아래로 증가)에서 시계 방향으로 증가한다.
    offsets = points - points.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    ring = points[np.argsort(angles)]
    sides = np.roll(ring, -1, axis=0) - ring
    following = np.roll(sides, -1, axis=0)
    cross = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
    if np.any(cross <= 0):
        raise ValueError('네 점이 볼록한 사각형을 이루지 않습니다.')
    # 네 변의 단위 방향벡터가 오른쪽·아래·왼쪽·위와 가장 잘 맞는 시작점을 고른다.
    # 한 꼭짓점의 x+y에만 의존하면 원근이 큰 명함은 90도 돌아갈 수 있다.
    unit = sides / np.linalg.norm(sides, axis=1, keepdims=True)
    axes = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    alignment = [float((np.roll(unit, -i, axis=0) * axes).sum()) for i in range(4)]
    tied = np.flatnonzero(np.isclose(alignment, max(alignment), atol=1e-6, rtol=0))
    first = min(tied, key=lambda i: (ring[i, 1], ring[i, 0]))
    return np.roll(ring, -first, axis=0)


def _validate_blur(blur):
    if isinstance(blur, bool) or not isinstance(blur, (int, np.integer)) or blur not in range(1, 32, 2):
        raise ValueError('블러 커널은 1~31 사이의 홀수여야 합니다.')


def _validate_thresholds(low, high):
    if not 0 <= low < high <= 255:
        raise ValueError('Canny 임계값은 0 ≤ low < high ≤ 255여야 합니다.')


def validate_parameters(blur, low, high):
    _validate_blur(blur)
    _validate_thresholds(low, high)


def _validate_bgr(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2):
        raise ValueError('가로·세로 2픽셀 이상의 BGR uint8 이미지가 필요합니다.')


def preprocess_image(image: np.ndarray, blur: int = BLUR_DEFAULT) -> np.ndarray:
    """BGR uint8 사진을 회색조로 바꾸고 홀수 커널로 블러 처리한다. 높이와 너비는 유지한다."""
    _validate_bgr(image)
    _validate_blur(blur)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 종이 표면의 잔무늬를 부드럽게 하면 다음 단계에서 불필요한 경계가 줄어든다.
    return cv2.GaussianBlur(gray, (blur, blur), 0)


def detect_edges(preprocessed: np.ndarray, low: float = LOW_DEFAULT,
                 high: float = HIGH_DEFAULT) -> np.ndarray:
    """회색조 uint8 영상에 Canny를 적용해 같은 크기의 엣지 맵(0 또는 255)을 반환한다."""
    if (not isinstance(preprocessed, np.ndarray) or preprocessed.dtype != np.uint8
            or preprocessed.ndim != 2 or preprocessed.size == 0):
        raise ValueError('엣지 검출에는 비어 있지 않은 2차원 uint8 회색조 영상이 필요합니다.')
    _validate_thresholds(low, high)
    # Canny는 밝기 변화가 강한 경계를 찾고, 두 임계값 사이의 약한 경계는 강한 경계에 연결될 때 남긴다.
    return cv2.Canny(preprocessed, low, high)


def candidate_maps(edges, small, edge_only):
    # 종이 테두리에 난 작은 틈은 닫기 연산으로 이어질 수 있다. 원래 엣지와 연결한 엣지를 모두 검사한다.
    yield edges
    yield cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if edge_only:
        return
    # 밝은 무채색 종이는 B, G, R 값이 모두 높다. 가장 낮은 채널로도 후보를 찾는다.
    short = min(edges.shape)
    brightness = cv2.GaussianBlur(small.min(axis=2), (0, 0), max(1, short / 330))
    otsu, _ = cv2.threshold(brightness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = 2 * max(1, round(short / 160)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # Otsu가 사진의 밝기 분포에서 고른 값 주변도 시도해 불균일한 조명에서 후보를 더 얻는다.
    for threshold in (otsu - 20, otsu, otsu + 20):
        _, mask = cv2.threshold(brightness, threshold, 255, cv2.THRESH_BINARY)
        yield cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def quadrilaterals(binary, min_area):
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        # 허용오차를 둘레에 비례시켜 크기가 다른 문서에도 같은 기준으로 윤곽을 단순화한다.
        for tolerance in (0.012, 0.02, 0.035):
            quad = cv2.approxPolyDP(contour, tolerance * perimeter, True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            quad_area = cv2.contourArea(quad)
            # fit이 1에 가까울수록 네 점으로 단순화한 뒤에도 원래 윤곽의 면적이 잘 보존된다.
            fit = min(area, quad_area) / max(area, quad_area)
            if quad_area >= min_area and fit >= 0.85:
                yield quad.reshape(4, 2), quad_area * fit
                break


def boundary_evidence(quad, distance, gray):
    """네 변에서 Canny 엣지 지지율, 양쪽 명암 차이, 사진 테두리 중첩을 잰다."""
    height, width = gray.shape
    short = min(height, width)
    sides = np.roll(quad, -1, axis=0) - quad
    fractions = np.linspace(0.06, 0.94, 65).reshape(-1, 1, 1)
    samples = np.rint(quad + fractions * sides).astype(np.int32)
    xs, ys = samples[:, :, 0], samples[:, :, 1]
    # 네 변을 따라 찍은 점 중 실제 Canny 경계 가까이에 있는 점의 비율을 구한다.
    support = np.mean(distance[ys, xs] < max(3, short * 0.006))
    if support < 0.10:
        return 0.0
    normals = np.column_stack((-sides[:, 1], sides[:, 0]))
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    offset = normals * max(3, short * 0.009)

    def side_values(positions):
        px, py = np.rint(positions).astype(np.int32).transpose(2, 0, 1)
        return gray[py.clip(0, height - 1), px.clip(0, width - 1)].astype(np.int16)

    # 변에 수직인 방향으로 조금씩 들어가고 나와서 종이 안팎의 밝기 차를 잰다.
    difference = np.abs(side_values(samples + offset) - side_values(samples - offset))
    contrast = np.mean(difference > 10)
    on_frame = (xs <= 2) | (xs >= width - 3) | (ys <= 2) | (ys >= height - 3)
    # 한 변이 사진 가장자리와 길게 겹치면 화면 테두리를 문서로 오인했을 가능성이 커진다.
    frame_penalty = 1.0 - on_frame.mean(axis=0).max()
    return (0.25 + 0.75 * support) * (0.1 + 0.9 * contrast) * frame_penalty


def find_document(edges, small, gray, edge_only):
    min_area = edges.size * MIN_AREA_FRACTION
    # 거리 맵의 각 픽셀에는 가장 가까운 Canny 경계까지의 거리가 들어간다. 모든 후보가 이 맵을 공유한다.
    distance = None if edge_only else cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    best_score = 0.0
    best_quad = None
    for binary in candidate_maps(edges, small, edge_only):
        for quad, score in quadrilaterals(binary, min_area):
            # 기본 점수는 면적 × 면적 일치도다. 실제 스캔은 네 변이 영상 경계선과 맞는 정도까지 반영하고,
            # 평가용 edge_only는 기본 점수만 사용해 추가 규칙이 가져온 차이를 측정한다.
            if not edge_only:
                score *= boundary_evidence(quad, distance, gray)
            if score > best_score:
                best_quad, best_score = quad, score
    return best_quad


def rectangle_ratio(corners, image_shape, distance_ratio):
    """단위 정사각형을 촬영면으로 보내는 H에서 직사각형의 실제 종횡비를 추정한다."""
    height, width = image_shape[:2]
    diagonal = np.hypot(width, height)
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    centered = ((corners - center) / diagonal).astype(np.float32)
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    homography = cv2.getPerspectiveTransform(square, centered)
    # H의 첫 두 열은 문서의 가로·세로 방향이다. 중심에서의 깊이를 1로 잡는다.
    depth = 1 + homography[2, :2].sum() / 2
    if depth <= 0:
        return distance_ratio
    x_axis, y_axis = homography[:, :2].T.copy() / depth
    dx, dy = x_axis[2], y_axis[2]
    if max(abs(dx), abs(dy)) < 0.055 or (abs(dx) + abs(dy)) / 2 > 0.9:
        return distance_ratio

    if min(abs(dx), abs(dy)) > 0.035:
        # 직사각형 종이의 가로·세로 변은 공간에서 직각이다. 주점이 화면 중앙이고 픽셀이 정사각형이라고
        # 가정하면, 두 방향벡터의 내적이 0이 되도록 초점거리를 구할 수 있다.
        focal_sq = -np.dot(x_axis[:2], y_axis[:2]) / (dx * dy)
        if not 0.45 ** 2 < focal_sq < 1.4 ** 2:
            return distance_ratio
        focal = np.sqrt(focal_sq)
    else:
        # 한 쌍의 변이 평행하면 두 소실점으로 f를 풀 수 없다.
        # 풀프레임(36×24mm) 환산 26mm 메인 카메라를 가정한다.
        focal = 26 / np.hypot(36, 24)

    x_axis[2] *= focal
    y_axis[2] *= focal
    x_length = np.linalg.norm(x_axis)
    y_length = np.linalg.norm(y_axis)
    if min(x_length, y_length) <= 0 or abs(x_axis @ y_axis) > 0.15 * x_length * y_length:
        return distance_ratio
    ratio = x_length / y_length
    change = max(ratio / distance_ratio, distance_ratio / ratio)
    if not 1.018 < change <= 3:
        return distance_ratio
    return ratio


def output_size(corners, image_shape):
    tl, tr, br, bl = corners
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    ratio = rectangle_ratio(corners, image_shape, width / height)
    # 거리법의 샘플 수를 유지하면서 폭과 높이를 함께 바꾼다. 원본 면적을 넘지 않는다.
    area = min(width * height, float(image_shape[0]) * image_shape[1])
    w, h = np.sqrt(area * ratio), np.sqrt(area / ratio)
    limit = min(2 * max(image_shape[:2]), 32766)
    scale = min(1.0, (limit - 1) / max(w, h))
    # 꼭짓점은 픽셀 중심을 가리킨다. 양 끝을 모두 포함하도록 한 픽셀을 더한다.
    w = max(2, round(float(w * scale)) + 1)
    h = max(2, round(float(h * scale)) + 1)
    pixel_limit = int(image_shape[0]) * int(image_shape[1])
    if w * h > pixel_limit:
        # 반올림과 끝점 한 픽셀까지 합한 뒤의 메모리 사용량도 제한한다.
        shrink = np.sqrt(pixel_limit / (w * h))
        w = min(pixel_limit // 2, max(2, int(w * shrink)))
        h = min(pixel_limit // w, max(2, int(h * shrink)))
    return w, h


def rectify(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """원본과 좌상·우상·우하·좌하 순서의 float32 좌표 (4, 2)를 받아 정면 영상을 반환한다.

    output_size가 네 변에서 출력 크기를 추정하고 총 픽셀 수를 원본 면적으로 제한한다.
    """
    w, h = output_size(corners, image.shape)
    # 기울어진 종이의 네 점을 출력 직사각형의 같은 모서리끼리 짝지어 변환 행렬을 구한다.
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    # 픽셀 사이의 색은 선형 보간하고, 영상 경계에 걸린 샘플에는 가장자리 색을 쓴다.
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def scan_document(image, blur=BLUR_DEFAULT, low=LOW_DEFAULT, high=HIGH_DEFAULT, *, edge_only=False):
    """BGR uint8 영상을 스캔한다. 문서 후보가 없으면 corners와 결과는 None이다."""
    _validate_bgr(image)
    height, width = image.shape[:2]
    # 모서리 탐색은 긴 변 1,200픽셀 이내에서 수행한다. 작은 글씨를 살릴 수 있도록 변환에는 원본을 쓴다.
    scale = min(1.0, MAX_DETECTION_SIDE / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    small = image if size == (width, height) else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    preprocessed = preprocess_image(small, blur)
    edges = detect_edges(preprocessed, low, high)
    result = ScanResult(preprocessed, edges, image.copy())
    quad = find_document(edges, small, preprocessed, edge_only)
    if quad is None:
        # 검출이 실패해도 중간 영상을 돌려주므로 사용자는 어느 단계에서 경계가 끊겼는지 볼 수 있다.
        return result

    # 축소 영상에서 찾은 네 점을 원본 좌표로 되돌린다. ±0.5는 두 영상의 픽셀 중심을 맞춘다.
    ratios = np.float32([width / size[0], height / size[1]])
    result.corners = order_corners((quad.astype(np.float32) + 0.5) * ratios - 0.5)
    line = max(2, round(max(height, width) / 400))
    drawing_points = np.rint(result.corners).astype(np.int32)
    cv2.polylines(result.overlay, [drawing_points], True, (0, 0, 255), line, cv2.LINE_AA)
    for point in drawing_points:
        cv2.circle(result.overlay, tuple(point), 2 * line, (40, 220, 255), -1, cv2.LINE_AA)
    result.warped = rectify(image, result.corners)
    warped_gray = cv2.cvtColor(result.warped, cv2.COLOR_BGR2GRAY)
    # 주변 31×31 픽셀의 가우시안 가중평균에서 9를 뺀 값을 문턱값으로 써서 부분적인 그림자에 대응한다.
    result.scanned = cv2.adaptiveThreshold(warped_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, 31, 9)
    return result


def save_scan(path, image) -> Path:
    """저장이 끝난 경로를 반환한다. 인코딩 또는 파일 쓰기에 실패하면 예외를 전파한다."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in OUTPUT_FORMATS:
        raise ValueError('출력 파일의 확장자는 .png, .jpg, .jpeg 또는 .pdf여야 합니다.')
    path.parent.mkdir(parents=True, exist_ok=True)
    # 같은 폴더의 임시 파일에 먼저 기록한다. 인코딩과 쓰기가 끝나야 최종 경로의 파일을 교체한다.
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, suffix=suffix, delete=False)
    try:
        with temporary:
            if suffix == '.pdf':
                from PIL import Image
                Image.fromarray(image).convert('1').save(temporary.file, format='PDF',
                                                          resolution=150.0, title=path.stem)
            else:
                success, encoded = cv2.imencode(suffix, image)
                if not success:
                    raise OSError('결과 이미지를 인코딩할 수 없습니다.')
                temporary.write(encoded.tobytes())
        os.replace(temporary.name, path)
    finally:
        if os.path.exists(temporary.name):
            os.unlink(temporary.name)
    print('스캔본 저장:', path)
    return path


STAGES = ('1 Original', '2 Preprocessed', '3 Edges', '4 Contours', '5 Result')
CONTROLS = '6 Controls'
BLUR_CONTROL = 'Blur (2*n+1)'
LOW_CONTROL = 'Canny low'
HIGH_CONTROL = 'Canny high'


def preview(image):
    if image is None:
        canvas = np.full((240, 340, 3), 35, dtype=np.uint8)
        cv2.putText(canvas, 'No document detected', (18, 125), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (235, 235, 235), 1, cv2.LINE_AA)
        return canvas
    height, width = image.shape[:2]
    scale = min(1.0, 350 / width, 240 / height)
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def open_windows(blur, low, high):
    for index, title in enumerate(STAGES + (CONTROLS,)):
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(title, 15 + index % 3 * 370, 40 + index // 3 * 330)
    for label, value, maximum in ((BLUR_CONTROL, (blur - 1) // 2, 15),
                                  (LOW_CONTROL, low, 255), (HIGH_CONTROL, high, 255)):
        cv2.createTrackbar(label, CONTROLS, value, maximum, lambda _: None)


def read_controls(previous):
    # 트랙바의 한 칸은 커널 한 단계다. 0, 1, 2칸을 홀수 크기 1, 3, 5로 바꾼다.
    blur = 2 * cv2.getTrackbarPos(BLUR_CONTROL, CONTROLS) + 1
    low = cv2.getTrackbarPos(LOW_CONTROL, CONTROLS)
    high = cv2.getTrackbarPos(HIGH_CONTROL, CONTROLS)
    if low >= high:
        # 직전 하한과 현재 하한을 비교해 사용자가 움직인 쪽을 파악하고 두 문턱값의 순서를 복구한다.
        if low != previous[1]:
            low = min(low, 254)
            high = low + 1
        else:
            high = max(high, 1)
            low = high - 1
        cv2.setTrackbarPos(LOW_CONTROL, CONTROLS, low)
        cv2.setTrackbarPos(HIGH_CONTROL, CONTROLS, high)
    return blur, low, high


def display(image, result, params):
    for name, stage in zip(STAGES, (image, result.preprocessed, result.edges,
                                    result.overlay, result.scanned)):
        cv2.imshow(name, preview(stage))
    panel = np.full((65, 350, 3), 35, np.uint8)
    for y, text in ((21, 'Blur {}   Canny {} / {}'.format(*params)),
                    (49, 'S: save    Q / Esc: quit')):
        cv2.putText(panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (240, 240, 240), 1, cv2.LINE_AA)
    cv2.imshow(CONTROLS, panel)


def interactive(image, output, params, camera=None):
    if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise ValueError('GUI 디스플레이가 없습니다. 이미지 경로와 --headless를 사용하세요.')
    last_params = None
    try:
        open_windows(*params)
        while True:
            if camera is not None:
                ok, image = camera.read()
                if not ok:
                    raise OSError('웹캠 프레임을 읽을 수 없습니다. 카메라 연결과 다른 앱의 사용 여부를 확인하세요.')
            params = read_controls(params)
            # 사진은 처음 열거나 설정을 바꿀 때만 다시 스캔한다. 웹캠은 매번 새로운 프레임을 스캔한다.
            if camera is not None or params != last_params:
                result = scan_document(image, *params)
                display(image, result, params)
                last_params = params
            # 영상 처리 후 키를 기다리므로 웹캠 갱신 주기에는 처리 시간도 포함된다.
            key = cv2.waitKey(30) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('s'), ord('S')):
                if result.scanned is None:
                    print('검출된 문서가 없습니다. 트랙바를 조정하세요.')
                else:
                    path = output or Path(datetime.now().strftime('webcam_%Y%m%d_%H%M%S_%f.png'))
                    save_scan(path, result.scanned)
            if any(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1 for name in STAGES + (CONTROLS,)):
                break
    finally:
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description='사진에서 문서를 찾아 정면 스캔본으로 저장합니다.')
    parser.add_argument('image', nargs='?', type=Path, help='문서 사진 경로')
    parser.add_argument('--output', '-o', type=Path, help='출력 .png, .jpg 또는 .pdf 경로')
    parser.add_argument('--headless', action='store_true', help='창 없이 자동 검출하고 저장')
    parser.add_argument('--webcam', action='store_true', help='기본 웹캠에서 실시간 검출')
    parser.add_argument('--blur', type=int, default=BLUR_DEFAULT, help='가우시안 커널 (홀수 1~31)')
    parser.add_argument('--low', type=int, default=LOW_DEFAULT, help='Canny 하한')
    parser.add_argument('--high', type=int, default=HIGH_DEFAULT, help='Canny 상한')
    args = parser.parse_args(argv)
    if args.webcam == bool(args.image) or (args.webcam and args.headless):
        parser.error('사진 경로 또는 --webcam 중 하나를 지정하세요. --headless는 사진에 사용합니다.')
    params = (args.blur, args.low, args.high)
    try:
        validate_parameters(*params)
        if args.output and args.output.suffix.lower() not in OUTPUT_FORMATS:
            raise ValueError('출력 파일의 확장자는 .png, .jpg, .jpeg 또는 .pdf여야 합니다.')
        if args.webcam:
            camera = cv2.VideoCapture(0)
            try:
                if not camera.isOpened():
                    raise OSError('기본 웹캠을 열 수 없습니다. 카메라 연결과 권한을 확인하세요.')
                interactive(None, args.output, params, camera)
            finally:
                camera.release()
            return 0
        if not args.image.is_file():
            raise ValueError('입력 파일을 찾을 수 없습니다: {}. 경로와 파일명을 확인하세요.'.format(args.image))
        output = args.output or args.image.with_name(args.image.stem + '_scanned.png')
        if output.resolve() == args.image.resolve() or (output.exists() and output.samefile(args.image)):
            raise ValueError('원본과 출력 경로가 같습니다. 다른 출력 경로를 선택하세요.')
        image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('이미지를 해석할 수 없습니다: {}. 사진을 열 수 있는지 확인하거나 PNG/JPG로 저장해 보세요.'.format(args.image))
        if args.headless:
            result = scan_document(image, *params)
            if result.scanned is None:
                print('문서의 네 꼭짓점을 검출하지 못했습니다. --blur, --low, --high 값을 조정해 보세요.', file=sys.stderr)
                return 2
            save_scan(output, result.scanned)
        else:
            interactive(image, output, params)
    except (ValueError, OSError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
