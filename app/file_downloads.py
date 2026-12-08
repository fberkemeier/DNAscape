"""Single-use HTTP downloads, independent of the app's interactive connection."""

from __future__ import annotations

import asyncio
import secrets
from urllib.parse import quote

from nicegui import app, context, ui
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse

from dnascape.workflows.file_exports import FileExportArtifact


def download_file(artifact: FileExportArtifact) -> None:
    """Transfer an owned temporary file and remove it on completion or abandon.

    An active HTTP download survives deletion of its interactive browser client.
    Unclaimed links expire after 15 minutes, or when that client is deleted.
    """
    claimed = False
    cleaned = False
    expiry = None
    url = f"/_dnascape/download/{secrets.token_urlsafe(32)}/{quote(artifact.filename)}"

    def cleanup():
        nonlocal cleaned
        if cleaned:
            return
        cleaned = True
        if expiry is not None:
            expiry.cancel()
        app.remove_route(url)
        artifact.cleanup()

    class TemporaryFileResponse(FileResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                cleanup()

    async def transfer():
        nonlocal claimed
        if claimed or cleaned:
            raise HTTPException(404)
        claimed = True
        if expiry is not None:
            expiry.cancel()
        app.remove_route(url)
        return TemporaryFileResponse(
            artifact.path, filename=artifact.filename, media_type=artifact.media_type,
            headers={"Cache-Control": "no-store"},
        )

    def abandon(*_):
        if not claimed:
            cleanup()

    try:
        app.add_api_route(url, transfer, methods=["GET"], include_in_schema=False)
        expiry = asyncio.get_running_loop().call_later(15 * 60, abandon)
        context.client.on_delete(abandon)
        ui.download.from_url(url, filename=artifact.filename, media_type=artifact.media_type)
    except BaseException:
        cleanup()
        raise
