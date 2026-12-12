"""Загрузка файлов SOP из закреплённой версии стороннего зеркала."""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

REPOSITORY = "pawlo2013/StanfordOnlineProducts"
REVISION = "11cf4cdcd89ac209f05277fcabebf10f47d3467d"
SOURCE_URL = f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}"
DEFAULT_ROOT = Path("data/raw") / f"sop-{REVISION[:12]}"


def image_path(root: Path, relative: str) -> Path:
    """Возвращает абсолютный путь, запрещая выход за пределы root."""
    part = PurePosixPath(relative)
    if (
        not relative
        or part.is_absolute()
        or ".." in part.parts
        or "\\" in relative
        or ":" in relative
    ):
        raise ValueError(f"Unsafe dataset path: {relative!r}")
    result = (root / relative).resolve()
    if not result.is_relative_to(root.resolve()) or result == root.resolve():
        raise ValueError(f"Dataset path escapes root: {relative!r}")
    return result


def download_file(root: Path, relative: str) -> Path:
    """Сохраняет файл в кеше после полной загрузки."""
    target = image_path(root, relative)
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
        f"Stanford_Online_Products/{quote(relative, safe='/')}"
    )
    partial = target.with_name(target.name + ".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
                expected = response.headers.get("Content-Length")
            if expected is not None and partial.stat().st_size != int(expected):
                raise OSError(f"Incomplete download: {relative}")
            partial.replace(target)
            return target
        except (OSError, URLError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def prefetch(root: Path, paths: list[str], workers: int = 8) -> None:
    """Загружает файлы параллельно, не меняя порядок последующего отбора."""
    paths = list(dict.fromkeys(paths))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(
            pool.map(lambda path: download_file(root, path), paths), start=1
        ):
            if index % 100 == 0 or index == len(paths):
                print(f"Files ready: {index}/{len(paths)}", flush=True)
