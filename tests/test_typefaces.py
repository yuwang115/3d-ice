"""Every page draws its text with typefaces and stylesheets this site serves itself.

A browser paints nothing until the stylesheets in a page's head have answered. The explorer
pages used to take theirs from Google Fonts, which can be slow or out of reach from mainland
China, and stayed blank there until the request timed out.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
PAGES = sorted(STATIC_DIR.rglob("*.html"))
SHIPPED_TEXT = [path for path in sorted(STATIC_DIR.rglob("*")) if path.suffix in {".html", ".css", ".js"}]
FONT_HOSTS = re.compile(r"fonts\.(googleapis|gstatic)\.com")
LINK_TAG = re.compile(r"<link\b[^>]*>")
# What a browser fetches or connects to for a <link>, as opposed to canonical and hreflang.
FETCHED_REL = re.compile(r'rel="[^"]*\b(stylesheet|preload|preconnect|dns-prefetch|modulepreload)\b[^"]*"')
OTHER_HOST = re.compile(r'href="(https?:)?//')


def name(path: Path) -> str:
    return path.relative_to(STATIC_DIR).as_posix()


def test_nothing_the_site_ships_names_a_google_font_host():
    assert len(PAGES) > 4, "static/ should hold the site's pages"
    assert [name(path) for path in SHIPPED_TEXT if FONT_HOSTS.search(path.read_text(encoding="utf-8"))] == []


@pytest.mark.parametrize("path", PAGES, ids=name)
def test_no_page_links_a_stylesheet_or_font_from_another_host(path):
    links = LINK_TAG.findall(path.read_text(encoding="utf-8"))
    assert [link for link in links if FETCHED_REL.search(link) and OTHER_HOST.search(link)] == []
