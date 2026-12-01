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

인수에 휴대폰으로 찍은 사진 경로를 넣으면 같은 방식으로 실행된다. 원본·전처리·엣지·윤곽선·결과 창과 조절 패널이 열린다. 검출된 종이에는 빨간 선이 그려진다. 블러 슬라이더 값 `n`은 홀수 커널 크기 `2n+1`로 바뀌며 패널에 실제 크기가 표시된다. Canny 슬라이더 두 개는 약한 경계와 강한 경계를 구분하는 하한·상한이다.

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

JPG·PNG·단일 페이지 PDF를 저장할 수 있다. 자동 실행 중 문서 후보가 없으면 종료 코드 2를 반환한다. 사각형이 검출돼도 실제 종이와 일치하는지는 사진과 윤곽선을 함께 확인해야 한다. 웹캠 모드의 S 키는 현재 프레임의 스캔본을 저장한다. 데스크톱의 카메라 접근 권한이 필요할 수 있다.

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
- [회귀 테스트](tests/)는 점 입력 순서, 대칭 사각형, 카메라 시야각, 강한 원근에서의 출력 비율과 크기를 검사한다.

과제 안내와 표준 사진은 코디세이가 제공한다. 이 저장소에는 재현용 코드, 기준 좌표, 측정 결과, 직접 생성한 예시를 담았다. [과제 원문](https://usr.codyssey.kr/learning/learningMap?projectNo=136002) · [공식 표준 ZIP](https://download.codyssey.kr/cv19_test_images.zip)
