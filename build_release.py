"""Build a deterministic source release without local datasets or artifacts."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
NAME = "MLBench-1.0.0"
ROOT_FILES = (
    "README.md", "PROJECT_STATUS.md", "LICENSE", "requirements.txt", "requirements-explainability.txt",
    "constraints-tested.txt", "build_release.py",
)
SOURCE_DIRS = ("algorithms", "core", "environments")
STATIC_SUFFIXES = {".html", ".css", ".js", ".mjs", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico"}


def release_files():
    files = [ROOT / name for name in ROOT_FILES]
    files.extend(path for path in ROOT.glob("*.py") if path.is_file())
    for directory in SOURCE_DIRS:
        files.extend(path for path in (ROOT / directory).rglob("*.py") if path.is_file())
    files.extend(path for path in (ROOT / "static").rglob("*") if path.is_file() and path.suffix.lower() in STATIC_SUFFIXES)
    return sorted(set(files), key=lambda path: path.relative_to(ROOT).as_posix())


def build_release():
    output = ROOT / "dist" / f"{NAME}.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in release_files():
            if path.is_symlink():
                raise ValueError(f"Release source must not contain symlinks: {path}")
            relative = path.relative_to(ROOT).as_posix()
            info = ZipInfo(f"{NAME}/{relative}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    return output


if __name__ == "__main__":
    print(build_release())
