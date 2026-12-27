import pytest

from lore_agent.schemas import ImageSearchInput
from lore_agent.tools import search_images


class Response:
    def __init__(self, payload=None, chunks=(), content_type="image/png"):
        self.payload = payload
        self.chunks = chunks
        self.status_code = 200
        self.headers = {"Content-Type": content_type}

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, size):
        return iter(self.chunks)


def api_result(url):
    return {"query": {"pages": {"1": {"title": "File:Example.png", "imageinfo": [{
        "url": url, "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.png",
        "mime": "image/png", "extmetadata": {"LicenseShortName": {"value": "CC-BY"}}
    }]}}}}


def test_image_search_downloads_only_allowed_url(monkeypatch):
    calls = []
    def get(url, **kwargs):
        calls.append((url, kwargs))
        if len(calls) == 1:
            return Response(api_result("https://upload.wikimedia.org/example.png"))
        return Response(chunks=[b"image"])
    monkeypatch.setattr("lore_agent.tools.requests.get", get)
    result = search_images(ImageSearchInput(entity="Horus"))
    assert result.data_base64 == "aW1hZ2U="
    assert calls[1][1]["allow_redirects"] is False
    assert result.license == "CC-BY"


def test_image_search_rejects_untrusted_download_host(monkeypatch):
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        return Response(api_result("https://example.com/image.png"))
    monkeypatch.setattr("lore_agent.tools.requests.get", get)
    with pytest.raises(ValueError, match="No suitable image"):
        search_images(ImageSearchInput(entity="Horus"))
    assert len(calls) == 1


def test_image_search_rejects_oversize_download(monkeypatch):
    responses = iter([Response(api_result("https://upload.wikimedia.org/example.png")),
                      Response(chunks=[b"x" * 5_000_001])])
    monkeypatch.setattr("lore_agent.tools.requests.get", lambda *args, **kwargs: next(responses))
    with pytest.raises(ValueError, match="5 MB"):
        search_images(ImageSearchInput(entity="Horus"))
