"""Package this teaching checkout, excluding machine-specific environments."""

import argparse
import hashlib
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(root):
        parser.error("write the archive outside the source folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    excluded = {".venv", "venv", "__pycache__", ".pytest_cache", "results", "models",
                ".mypy_cache", ".ruff_cache", ".DS_Store"}
    count = 0
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(root.rglob("*")):
            relative = file.relative_to(root)
            if any(part in excluded for part in relative.parts):
                continue
            if relative.parts[:2] in ((".git", "logs"), (".git", "hooks")):
                continue
            if file.is_symlink() or not file.is_file():
                continue
            if file.name.startswith(".env") or file.suffix in (".pem", ".key", ".pyc"):
                continue
            archive.write(file, str(Path(root.name) / relative))
            count += 1
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("archive integrity check failed")
    print(f"Archive: {output}")
    print(f"Files: {count}; bytes: {output.stat().st_size}")
    print(f"SHA256: {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
