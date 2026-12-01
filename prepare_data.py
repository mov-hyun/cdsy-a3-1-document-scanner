"""평가에 사용한 코디세이 표준 ZIP에서 원본 PNG 20장을 복원한다."""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile


URL = "https://download.codyssey.kr/cv19_test_images.zip"
SHA256 = "5a89619ffa06914ed232b7a6f3285954b5dc1c1e1bf6a07906a322c82d1973a6"
IMAGE_DIR = Path(__file__).resolve().parent / "data" / "images"


def extract(archive):
    # 압축을 풀기 전에 ZIP 전체의 지문(SHA-256)을 비교해 보고서와 동일한 데이터로 평가하도록 한다.
    with archive.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError("평가에 사용한 ZIP과 SHA-256이 다릅니다. 다운로드와 데이터 버전을 확인하세요.")
    with ZipFile(archive) as bundle:
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        for name in bundle.namelist():
            if Path(name).name != name or not name.endswith(".png"):
                raise ValueError("예상하지 않은 ZIP 항목: " + name)
            image = bundle.read(name)
            dest = IMAGE_DIR / name
            if dest.is_file():
                if dest.read_bytes() != image:
                    raise ValueError("기존 파일의 내용이 달라 중단합니다: " + str(dest))
            else:
                # PNG를 끝까지 쓴 뒤 최종 파일명을 붙여, 쓰기가 중단돼도 불완전한 사진이 평가에 들어가지 않게 한다.
                with tempfile.NamedTemporaryFile(dir=IMAGE_DIR, delete=False) as tmp:
                    tmp.write(image)
                Path(tmp.name).replace(dest)
        print("공식 PNG {}장을 확인했습니다. {}".format(len(bundle.namelist()), IMAGE_DIR))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="이미 내려받은 cv19_test_images.zip 경로")
    args = parser.parse_args()
    if args.zip:
        extract(args.zip)
    else:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cv19_test_images.zip"
            with urllib.request.urlopen(URL, timeout=60) as response, path.open("wb") as output:
                shutil.copyfileobj(response, output)
            extract(path)
