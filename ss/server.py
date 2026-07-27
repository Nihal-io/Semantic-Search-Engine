"""FastAPI app serving the photo grid, search, and face labelling."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .library import Library

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"

# Face crops are padded outward so a labelling thumbnail shows hair and chin
# rather than a tight box that is hard for a human to recognise.
FACE_CROP_PADDING = 0.4


class NameRequest(BaseModel):
    name: str


def create_app(library: Library) -> FastAPI:
    app = FastAPI(title="Semantic Photo Search", docs_url=None, redoc_url=None)

    @app.on_event("startup")
    def _start_indexing() -> None:
        # Returns immediately; the grid streams in as photos are encoded.
        library.start_indexing()

    # ---------------------------------------------------------------- the page

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    # ----------------------------------------------------------------- status

    @app.get("/api/status")
    def status() -> JSONResponse:
        return JSONResponse(library.status())

    @app.post("/api/reindex")
    def reindex() -> JSONResponse:
        library.start_indexing()
        return JSONResponse(library.status())

    # ----------------------------------------------------------------- photos

    @app.get("/api/photos")
    def photos(offset: int = 0, limit: int = Query(120, le=500)) -> JSONResponse:
        return JSONResponse(
            {
                "total": library.catalog.live_photo_count(),
                "offset": offset,
                "photos": library.catalog.list_photos(offset=offset, limit=limit),
            }
        )

    @app.get("/api/search")
    def search(
        q: str,
        k: int = Query(60, le=300),
        dismiss: str = "",
    ) -> JSONResponse:
        dismissed = [d for d in dismiss.split(",") if d.strip()]
        return JSONResponse(library.search(q, limit=k, dismissed=dismissed))

    # ------------------------------------------------------------------ bytes

    @app.get("/thumb/{photo_id}")
    def thumb(photo_id: int):
        path = library.paths.thumb_for(photo_id)
        if not path.is_file():
            raise HTTPException(404, "no thumbnail")
        # Thumbnails are immutable for a given photo id; let the browser keep them.
        return FileResponse(
            path, media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    @app.get("/full/{photo_id}")
    def full(photo_id: int):
        path = _resolve_photo(library, photo_id)
        return FileResponse(path)

    @app.get("/face/{face_id}")
    def face_crop(face_id: int):
        """A padded crop around one face, for the labelling UI."""
        from PIL import Image, ImageOps

        face = library.catalog.face_by_id(face_id)
        if face is None:
            raise HTTPException(404, "no such face")

        path = _safe_join(library, face["relpath"])
        try:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
                x, y, w, h = face["x"], face["y"], face["w"], face["h"]
                pad_x, pad_y = int(w * FACE_CROP_PADDING), int(h * FACE_CROP_PADDING)
                box = (
                    max(0, x - pad_x),
                    max(0, y - pad_y),
                    min(image.width, x + w + pad_x),
                    min(image.height, y + h + pad_y),
                )
                crop = image.crop(box)
                crop.thumbnail((160, 160), Image.LANCZOS)
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=85)
        except OSError as exc:
            raise HTTPException(404, f"unreadable: {exc}") from exc

        return Response(
            buf.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=604800"},
        )

    # ----------------------------------------------------------------- people

    @app.get("/api/people")
    def people() -> JSONResponse:
        counts = library.catalog.person_photo_counts()
        return JSONResponse(
            {
                "people": [
                    {"id": p.id, "name": p.name, "photo_count": counts.get(p.id, 0)}
                    for p in library.catalog.people()
                ]
            }
        )

    @app.get("/api/clusters/unnamed")
    def unnamed_clusters(limit: int = Query(40, le=200)) -> JSONResponse:
        return JSONResponse({"clusters": library.catalog.unnamed_clusters(limit=limit)})

    @app.post("/api/clusters/{cluster_id}/name")
    def set_cluster_name(cluster_id: int, body: NameRequest) -> JSONResponse:
        name = body.name.strip()
        if not name:
            raise HTTPException(400, "name cannot be empty")
        try:
            person_id = library.name_face_cluster(cluster_id, name)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return JSONResponse({"person_id": person_id, "name": name})

    return app


def _safe_join(library: Library, relpath: str) -> Path:
    """Resolve a catalogued relpath, refusing anything outside the library root.

    The catalog is trusted, but this endpoint takes an id that maps to a path,
    and a traversal bug here would serve arbitrary files off the user's disk.
    """
    root = library.paths.root.resolve()
    candidate = (root / relpath).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(403, "outside library")
    if not candidate.is_file():
        raise HTTPException(404, "file is gone")
    return candidate


def _resolve_photo(library: Library, photo_id: int) -> Path:
    relpath = library.catalog.photo_path(photo_id)
    if relpath is None:
        raise HTTPException(404, "no such photo")
    return _safe_join(library, relpath)
