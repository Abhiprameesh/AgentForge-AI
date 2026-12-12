"""Private, server-named document storage with persistent owner lookup."""

import os
import re
import tempfile
import uuid
from pathlib import Path

from fastapi import HTTPException

from security.ownership import RequestOwnershipRegistry, get_ownership_db_path, validate_owner_id


MAX_DOCUMENT_BYTES = 10 * 1024 * 1024


def get_upload_root() -> str:
    configured = os.getenv("AGENTFORGE_UPLOAD_ROOT")
    return os.path.abspath(configured or (Path(__file__).resolve().parent / "uploads"))


class UserDocumentStore:
    def __init__(self, root: str | os.PathLike[str] | None = None, *, ownership: RequestOwnershipRegistry | None = None):
        self.root = os.path.abspath(os.fspath(root or get_upload_root()))
        self.ownership = ownership or RequestOwnershipRegistry(get_ownership_db_path())

    def save(self, user_id: str, content: bytes, original_name: str) -> str:
        owner = validate_owner_id(user_id)
        if not content or len(content) > MAX_DOCUMENT_BYTES:
            raise HTTPException(status_code=413, detail="Document is empty or exceeds the 10 MB limit.")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Only valid PDF documents are accepted.")
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(str(original_name or "document.pdf")))[:255]
        document_id = str(uuid.uuid4())
        user_dir = os.path.realpath(os.path.join(self.root, owner))
        os.makedirs(user_dir, mode=0o700, exist_ok=True)
        if os.path.commonpath([self.root, user_dir]) != self.root:
            raise HTTPException(status_code=400, detail="Invalid document storage path.")
        storage_name = os.path.join(owner, f"{document_id}.pdf")
        final_path = os.path.realpath(os.path.join(self.root, storage_name))
        if os.path.commonpath([self.root, final_path]) != self.root:
            raise HTTPException(status_code=400, detail="Invalid document storage path.")
        fd, temp_path = tempfile.mkstemp(prefix=".upload_", suffix=".tmp", dir=user_dir)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, final_path)
            self.ownership.register_document(document_id, owner, storage_name, safe_name)
        except Exception:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            try:
                os.unlink(final_path)
            except OSError:
                pass
            raise
        return document_id

    def resolve(self, user_id: str, document_id: str) -> str:
        owner = validate_owner_id(user_id)
        try:
            document_id = str(uuid.UUID(str(document_id)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=404, detail="Document not found.") from exc
        relative = self.ownership.resolve_document(document_id, owner)
        path = os.path.realpath(os.path.join(self.root, relative))
        if os.path.commonpath([self.root, path]) != self.root:
            raise HTTPException(status_code=404, detail="Document not found.")
        if not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Document not found.")
        return path

    def delete(self, user_id: str, document_id: str) -> None:
        path = self.resolve(user_id, document_id)
        owner = validate_owner_id(user_id)
        stored_name = self.ownership.delete_document_record(document_id, owner)
        confirmed = os.path.realpath(os.path.join(self.root, stored_name))
        if os.path.commonpath([self.root, confirmed]) != self.root or confirmed != path:
            raise HTTPException(status_code=404, detail="Document not found.")
        os.remove(confirmed)

    def delete_all(self, user_id: str) -> int:
        owner = validate_owner_id(user_id)
        ids = self.ownership.list_document_ids(owner)
        deleted = 0
        for document_id in ids:
            self.delete(owner, document_id)
            deleted += 1
        return deleted


def get_document_store() -> UserDocumentStore:
    return UserDocumentStore()
