"""같은 입력과 커널에서 NumPy 가우시안 블러 두 구현을 비교한다."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def gaussian_kernel(size, sigma):
    axis = np.arange(size, dtype=np.float64) - size // 2
    weights = np.exp(-(axis ** 2) / (2 * sigma ** 2))
    # 가중치 합을 1로 맞추면 균일한 밝기가 유지된다. 가로·세로 가중치를 곱해 2차원 커널을 만든다.
    weights /= weights.sum()
    return np.outer(weights, weights)


def blur_loop(gray, kernel):
    size = len(kernel)
    padded = np.pad(gray, size // 2, mode="reflect")
    result = np.empty(gray.shape, dtype=np.float64)
    for y in range(gray.shape[0]):
        for x in range(gray.shape[1]):
            result[y, x] = np.sum(padded[y:y + size, x:x + size] * kernel)
    return result


def blur_vectorized(gray, kernel):
    padded = np.pad(gray, len(kernel) // 2, mode="reflect")
    # patches[y, x]는 한 픽셀 주변의 창이다. einsum은 모든 창에서 커널과 곱한 값을 i, j 두 축으로 합한다.
    patches = sliding_window_view(padded, kernel.shape)
    return np.einsum("yxij,ij->yx", patches, kernel)


def measure(function, gray, kernel, repeats):
    # 첫 호출은 예열에 쓰고, 이후 반복 측정의 중앙값으로 두 구현의 속도를 비교한다.
    function(gray, kernel)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = function(gray, kernel)
        times.append(perf_counter() - start)
    return result, median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=Path(__file__).resolve().parent
                        / "data" / "images" / "깔끔한 서비스 이용 신청서-1.png")
    args = parser.parse_args()
    source = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if source is None:
        parser.error("입력 사진을 열 수 없습니다. 먼저 python prepare_data.py 를 실행하세요.")
    # 반복문의 측정 시간을 제한하고 가장자리 처리까지 같은 입력으로 비교한다.
    size = min(256, *source.shape)
    y = (source.shape[0] - size) // 2
    x = (source.shape[1] - size) // 2
    gray = source[y:y + size, x:x + size].astype(np.float64)
    kernel = gaussian_kernel(5, 1.2)
    loop, loop_time = measure(blur_loop, gray, kernel, 5)
    vector, vector_time = measure(blur_vectorized, gray, kernel, 5)
    reference = cv2.GaussianBlur(gray, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101)
    np.testing.assert_allclose(vector, loop, rtol=0, atol=1e-10)
    np.testing.assert_allclose(vector, reference, rtol=0, atol=1e-10)
    print(f"중심 {size}×{size}, 커널 5×5, σ=1.2, 5회 중앙값")
    print(f"이중 반복문 {loop_time * 1000:.3f} ms, 벡터화 {vector_time * 1000:.3f} ms, "
          f"속도비 {loop_time / vector_time:.1f}배")
    print(f"최대 절대오차 |반복문−벡터| {np.abs(loop - vector).max():.3e}, "
          f"|OpenCV−벡터| {np.abs(reference - vector).max():.3e}")


if __name__ == "__main__":
    main()
