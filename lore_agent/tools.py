import base64
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse

import requests
from pydantic import BaseModel

from .knowledge import KnowledgeGraph
from .schemas import GraphSearchInput, GraphSearchOutput, ImageSearchInput, ImageSearchOutput


def search_images(request: ImageSearchInput) -> ImageSearchOutput:
    response = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={"action": "query", "generator": "search", "gsrsearch": request.entity + " Warhammer 40k",
                "gsrnamespace": 6, "gsrlimit": 5, "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime", "format": "json"},
        headers={"User-Agent": "WarhammerLoreAgent/1.0 (local research assistant)"},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise ValueError(f"Wikimedia API error: {payload['error'].get('info', 'unknown error')}")
    pages = payload.get("query", {}).get("pages", {})
    for page in pages.values():
        info = page.get("imageinfo", [{}])[0]
        url = info.get("thumburl") or info.get("url", "")
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.hostname != "upload.wikimedia.org":
            continue
        if info.get("mime") not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
            continue
        data = bytearray()
        with requests.get(url, headers={"User-Agent": "WarhammerLoreAgent/1.0"},
                          timeout=15, stream=True, allow_redirects=False) as image:
            image.raise_for_status()
            if image.status_code != 200 or image.headers.get("Content-Type", "").split(";")[0] not in {
                "image/jpeg", "image/png", "image/webp", "image/gif"
            }:
                raise ValueError("The image server returned an unexpected response.")
            for chunk in image.iter_content(65536):
                data.extend(chunk)
                if len(data) > 5_000_000:
                    raise ValueError("Image exceeds the 5 MB download limit.")
        meta = info.get("extmetadata", {})
        return ImageSearchOutput(title=page["title"], url=url,
                                 page_url=info.get("descriptionurl", ""),
                                 license=meta.get("LicenseShortName", {}).get("value", "Unknown"),
                                 attribution=meta.get("Artist", {}).get("value", "Unknown"),
                                 data_base64=base64.b64encode(data).decode("ascii"))
    raise ValueError("No suitable image was found on Wikimedia Commons.")


@dataclass(frozen=True)
class Tool:
    name: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    run: Callable


def build_tools(graph: KnowledgeGraph) -> dict[str, Tool]:
    return {
        "graph_search": Tool("graph_search", GraphSearchInput, GraphSearchOutput, graph.search),
        "image_search": Tool("image_search", ImageSearchInput, ImageSearchOutput, search_images),
    }
