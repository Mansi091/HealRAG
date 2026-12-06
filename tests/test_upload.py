from unittest.mock import patch

from fastapi.testclient import TestClient

import api.main as api_module


client = TestClient(api_module.app)


def test_upload_saves_supported_documents_and_indexes_them(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module.settings, "DOCS_DIR", str(tmp_path))
    result = {
        "status": "success",
        "documents_loaded": 3,
        "chunks_indexed": 5,
    }

    with patch.object(api_module, "index_documents", return_value=result) as index_documents:
        response = client.post(
            "/documents/upload",
            files=[
                ("files", ("../meeting-notes.md", b"# Notes", "text/markdown")),
                ("files", ("summary.txt", b"Summary", "text/plain")),
            ],
        )

    assert response.status_code == 200
    assert response.json() == {
        **result,
        "uploaded_files": ["meeting-notes.md", "summary.txt"],
    }
    assert (tmp_path / "meeting-notes.md").read_text() == "# Notes"
    assert (tmp_path / "summary.txt").read_text() == "Summary"
    index_documents.assert_called_once_with(docs_dir=str(tmp_path))


def test_upload_rejects_unsupported_files_without_saving_or_indexing(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module.settings, "DOCS_DIR", str(tmp_path))

    with patch.object(api_module, "index_documents") as index_documents:
        response = client.post(
            "/documents/upload",
            files=[("files", ("script.exe", b"not a document", "application/octet-stream"))],
        )

    assert response.status_code == 400
    assert list(tmp_path.iterdir()) == []
    index_documents.assert_not_called()


def test_upload_does_not_overwrite_existing_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module.settings, "DOCS_DIR", str(tmp_path))
    existing_file = tmp_path / "notes.txt"
    existing_file.write_text("keep this")

    with patch.object(api_module, "index_documents") as index_documents:
        response = client.post(
            "/documents/upload",
            files=[("files", ("notes.txt", b"replacement", "text/plain"))],
        )

    assert response.status_code == 409
    assert existing_file.read_text() == "keep this"
    index_documents.assert_not_called()
