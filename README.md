# 휴대폰으로 찍은 종이를 똑바르게 펴서 스캔하기

코디세이 A3-1 · 컴퓨터 비전 · `cdsy-a3-1-document-scanner`

사진 한 장에서 종이의 네 꼭짓점을 찾아 정면 스캔본을 만든다. 트랙바로 블러와 Canny 임계값을 바꾸면 어느 단계에서 문서 경계를 잃었는지 화면에서 바로 확인할 수 있다. [20장 분석 보고서](REPORT.md) · [이미지별 판독 근거](data/README.md)

![가상의 점검표를 50도 기울인 입력, 블러, 엣지, 검출 윤곽, 최종 스캔](examples/stages.jpg)

## 바로 실행하기

Python 3.8 이상이 필요하다. 다음은 macOS·Linux에서의 예시다. Windows에서는 가상환경을 만든 뒤 PowerShell에서 `.venv\Scripts\Activate.ps1`로 활성화한다.

```sh
git clone https://github.com/mov-hyun/cdsy-a3-1-document-scanner.git
cd cdsy-a3-1-document-scanner
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scanner.py examples/inspection.png
```

예제 대신 휴대폰 사진 경로를 넣어도 된다. 창 제목의 번호 순서대로 원본, 블러를 적용한 회색조, Canny 엣지, 원본에 빨간 테두리를 그린 윤곽선, 최종 이진 스캔을 보여 준다. 각 미리보기는 가로 350·세로 240픽셀 안에 비율을 유지해 표시하며, 저장할 때는 계산된 스캔 해상도를 사용한다.

기본값은 `--blur 5 --low 50 --high 150`이다. 블러 커널은 1~31의 홀수이며, 화면에서 슬라이더 값 `n`을 옮기면 조절 패널에 실제 크기 `2n+1`이 표시된다. Canny의 상한은 강한 경계를, 하한은 그 경계에 연결해 남길 약한 경계를 정한다(`0 ≤ low < high ≤ 255`). 08번 영수증에서 50/150을 5/15로 낮추자 엣지 픽셀은 2.15%에서 16.17%로 늘었지만 종이 외곽은 여전히 끊겨 있었다. [설정별 측정값](results/parameter_trials.csv)

| 조작 | 동작 |
|---|---|
| 트랙바 이동 | 현재 사진을 다시 처리하고 다섯 창을 갱신 |
| S | 현재 검출 결과를 입력 사진 옆의 `원본이름_scanned.png`에 저장. `--output`으로 경로·형식 지정 가능 |
| Q 또는 Esc | 창을 닫고 종료 |

### GUI 없이 저장하거나 웹캠으로 촬영하기

```sh
python scanner.py examples/inspection.png --headless --output scan.png
python scanner.py examples/inspection.png --headless --blur 7 --low 40 --high 120 --output scan.pdf
python scanner.py --webcam
```

JPG·PNG·단일 페이지 PDF를 저장할 수 있다. 웹캠은 기본 카메라를 열어 프레임마다 처리하므로 기기 성능과 입력 해상도에 따라 화면 갱신이 늦어질 수 있다. S를 누르면 현재 프레임의 스캔을 저장하고 Q 또는 Esc로 카메라와 창을 닫는다.

| 종료 코드 | 의미와 대응 |
|---|---|
| 0 | 자동 저장 성공 또는 사진·웹캠 창 정상 종료 |
| 1 | 입력·설정·실행 오류. 파일 읽기 오류면 경로와 사진 형식을, 카메라 오류면 연결과 운영체제의 카메라 권한을 확인 |
| 2 | 자동 실행 중 문서 미검출이면 GUI로 열어 트랙바 조정. 명령줄 인수 구문 오류면 `python scanner.py --help`로 사용법 확인 |

## 전처리·엣지·변환 함수

| 공개 함수 | 입력과 반환값 |
|---|---|
| `preprocess_image(image, blur=5)` | BGR `uint8` 배열 `(H, W, 3)`에 회색조 변환과 가우시안 블러를 적용한다. 반환값은 같은 높이·너비의 `uint8` 배열 `(H, W)`다. |
| `detect_edges(preprocessed, low=50, high=150)` | 전처리한 2차원 `uint8` 영상에 Canny를 적용한다. 같은 크기의 배열에서 경계는 255, 나머지는 0이다. |
| `rectify(image, corners)` | 원본 BGR 영상과 좌상·우상·우하·좌하 순서의 원본 픽셀 좌표 `float32 (4, 2)`를 받는다. 반환값은 정면 직사각형으로 변환한 BGR 영상이다. |

아래 예제는 작은 점검표 사진을 원본 크기로 처리해 단계별 결과를 직접 확인한다.

```python
import cv2
from scanner import detect_edges, find_document, order_corners, preprocess_image, rectify

image = cv2.imread("examples/inspection.png")
preprocessed = preprocess_image(image, blur=5)
edges = detect_edges(preprocessed, low=50, high=150)
quad = find_document(edges, image, preprocessed, edge_only=False)
if quad is not None:
    warped = rectify(image, order_corners(quad))
    print(image.shape, preprocessed.shape, edges.shape, warped.shape)
```

컬러 배열에서 `image[:, :, 0]`은 파란 채널 전체이고, `image[:50, :100]`은 왼쪽 위 50행·100열의 세 채널이다. `order_corners`는 중심에서 본 각도로 네 점을 시계 방향 정렬하고, 변들이 오른쪽·아래·왼쪽·위와 가장 잘 맞는 시작점을 고른다. 동률이면 위쪽 점, 높이도 같으면 왼쪽 점을 고른다.

사진 전체를 자동으로 처리하는 `scan_document(image, blur=5, low=50, high=150)`도 위 단계 함수를 호출한다. 반환형 `ScanResult`의 `preprocessed`와 `edges`는 검출 해상도(긴 변 최대 1,200픽셀), `overlay`와 `corners`는 원본 좌표계다. 검출 성공 시 `warped`는 정면 컬러 영상, `scanned`는 적응형 이진화 결과다. 미검출이면 `corners`, `warped`, `scanned`가 모두 `None`이다. `save_scan(path, result.scanned)`은 저장 성공 시 `Path`를 반환하고 저장 실패 시 예외를 전달한다. [구현 코드](scanner.py)

## 평가 재현

```sh
python prepare_data.py
python evaluate.py
python controlled_experiment.py
python gaussian_benchmark.py
python -m unittest discover -s tests
```

- [데이터 준비](prepare_data.py)는 공식 ZIP의 SHA-256을 대조해 표준 이미지 20장을 복원한다. 파일을 이미 받았다면 `python prepare_data.py --zip 경로/cv19_test_images.zip`을 사용한다.
- [공식 이미지 평가](evaluate.py)는 원본과 [독립적으로 판독한 기준점](data/annotations.csv)을 읽어 조건별 성공률, 사진별 오차, 파라미터 실험, 히스토그램과 검토용 그림을 [results](results/)에 저장한다.
- [조건 통제 실험](controlled_experiment.py)은 문서 5종에 같은 네 조건을 적용한다. 이때의 20개 합성 장면은 공식 이미지와 별도로 집계한다. README에서 사용하는 점검표 예시도 이 스크립트가 만든다.
- [가우시안 블러 비교](gaussian_benchmark.py)는 같은 사진에 NumPy 이중 반복문과 벡터화 구현을 적용해 출력 오차와 처리 시간을 측정한다.
- [회귀 테스트](tests/)는 전처리·엣지 결과를 OpenCV와 픽셀 단위로 대조하고, 전체 스캔의 단계 연결, 꼭짓점 정렬, 카메라 시야각에 따른 출력 비율과 크기를 검사한다.

과제 안내와 표준 사진은 코디세이가 제공한다. 이 저장소에는 재현용 코드, 기준 좌표, 측정 결과, 직접 생성한 예시를 담았다. [과제 원문](https://usr.codyssey.kr/learning/learningMap?projectNo=136002) · [공식 표준 ZIP](https://download.codyssey.kr/cv19_test_images.zip)
