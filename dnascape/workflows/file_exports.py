"""Disk-backed exports for downloads that should not occupy the live UI channel."""

from __future__ import annotations

import gzip
import importlib
import lzma
import os
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from dnascape._resources import ensure_capacity

from .export_settings import normalize_compression


@dataclass(frozen=True)
class FileExportArtifact:
    """A prepared file whose owner cleans up after the HTTP transfer."""

    path: Path
    filename: str
    media_type: str
    _temporary: tempfile.TemporaryDirectory = field(repr=False, compare=False)

    def cleanup(self):
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cleanup()


def compress_export_file(path: Path, media_type: str, compression: str, level: int = 6):
    """Stream an optional outer archive, retaining the existing member name."""
    codec = normalize_compression(compression)
    if codec == "none":
        return path, path.name, media_type
    ensure_capacity((128 if codec in {"xz", "7z"} else 4) * 1024**2,
                    "Compressing a download block")
    if codec in {"gzip", "xz"}:
        output = path.with_name(path.name + (".gz" if codec == "gzip" else ".xz"))
        with path.open("rb") as source, output.open("wb") as target:
            archive = (gzip.GzipFile(filename="", fileobj=target, mode="wb", compresslevel=level, mtime=0)
                       if codec == "gzip" else lzma.LZMAFile(target, mode="wb", preset=6))
            with archive:
                shutil.copyfileobj(source, archive, length=1024**2)
        mime = "application/gzip" if codec == "gzip" else "application/x-xz"
    elif codec == "zip":
        output = path.with_suffix(".zip")
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=level) as archive:
            archive.write(path, arcname=path.name)
        mime = "application/zip"
    else:
        output = path.with_suffix(".7z")
        try:
            py7zr = importlib.import_module("py7zr")
        except ImportError:
            executable = shutil.which("7z") or shutil.which("7zz")
            if executable is None:
                windows_7z = Path(r"C:\Program Files\7-Zip\7z.exe")
                executable = str(windows_7z) if windows_7z.is_file() else None
            if executable is None:
                raise RuntimeError("7-Zip compression requires py7zr or a local 7z executable. "
                                   "Install the DNAscape app dependencies and try again.") from None
            completed = subprocess.run(
                [executable, "a", "-t7z", "-mx=5", "-bd", "-y", str(output), path.name],
                cwd=path.parent, capture_output=True, check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if completed.returncode != 0 or not output.is_file():
                raise RuntimeError("7-Zip could not create the raw-data archive.") from None
        else:
            with py7zr.SevenZipFile(output, mode="w") as archive:
                archive.write(path, arcname=path.name)
        mime = "application/x-7z-compressed"
    path.unlink()
    return output, output.name, mime
