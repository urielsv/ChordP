"""The link checker, without the network: a fake `fetch` returns what the real sites answered."""

import importlib.util
import io
import json
import ssl
import sys
import urllib.error
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from types import ModuleType

import pytest


def _load() -> ModuleType:
    path = Path(__file__).parent.parent / "scripts" / "check_links.py"
    spec = importlib.util.spec_from_file_location("check_links", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_links"] = module  # dataclasses look their own module up
    spec.loader.exec_module(module)
    return module


links = _load()


def answers(status: int, body: str = "", final_url: str = "") -> Callable[[str, str], object]:
    return lambda url, accept: links.Response(status, final_url or url, body)


def test_finds_the_links_of_a_markdown_page_with_their_lines() -> None:
    text = "\n".join(
        [
            "See [Smith](https://ccrma.stanford.edu/~jos/mdft/) and [ch. 04](../04-x/README.md).",
            "Bare https://example.org/a. And <https://example.org/b>, twice: https://example.org/a",
            '[Paper](https://doi.org/10.1109/PROC.1978.10837 "Harris")',
        ]
    )
    assert links.extract_links(text) == [
        (1, "https://ccrma.stanford.edu/~jos/mdft/"),
        (2, "https://example.org/a"),
        (2, "https://example.org/b"),
        (2, "https://example.org/a"),
        (3, "https://doi.org/10.1109/PROC.1978.10837"),
    ]


def test_keeps_balanced_parentheses_and_drops_the_closing_one() -> None:
    text = "[w](https://en.wikipedia.org/wiki/Bin_(maths)) (see https://example.org/c)"
    assert [url for _, url in links.extract_links(text)] == [
        "https://en.wikipedia.org/wiki/Bin_(maths)",
        "https://example.org/c",
    ]


def test_keeps_an_apostrophe_inside_a_url_and_drops_a_closing_quote() -> None:
    text = (
        "[e](https://en.wikipedia.org/wiki/Euler's_formula) <a href='https://example.org/d'>d</a>"
    )
    assert [url for _, url in links.extract_links(text)] == [
        "https://en.wikipedia.org/wiki/Euler's_formula",
        "https://example.org/d",
    ]


def test_skips_code_and_local_servers() -> None:
    text = "\n".join(
        [
            "Open <http://localhost:8000> or http://127.0.0.1:8050/?show-helix=off.",
            "The URL `https://example.org/inline` is code.",
            "```bash",
            "curl https://example.org/fenced",
            "```",
            "https://example.org/after",
        ]
    )
    assert links.extract_links(text) == [(6, "https://example.org/after")]


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=spUNpyF58BY",
        "https://youtu.be/spUNpyF58BY?t=30",
        "https://www.youtube.com/playlist?list=PL-wATfeyAMNqIee7cH3q1bh4QJFAaeNv0",
    ],
)
def test_youtube_links_are_asked_to_oembed(url: str) -> None:
    asked: list[str] = []

    def fetch(target: str, accept: str) -> object:
        asked.append(target)
        body = {"title": "But what is the Fourier Transform?", "author_name": "3Blue1Brown"}
        return links.Response(200, target, json.dumps(body))

    result = links.check(url, fetch)
    assert result.status == "ok"
    assert result.detail == "But what is the Fourier Transform? | 3Blue1Brown"
    assert asked[0].startswith("https://www.youtube.com/oembed?")


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (400, "dead"),  # no such id
        (404, "dead"),  # removed
        (403, "dead"),  # private
        (401, "blocked"),  # it plays on YouTube, but embedding is disabled
        (503, "unreachable"),
    ],
)
def test_youtube_errors(code: int, status: str) -> None:
    # The watch page answers 200 even for a removed video, so only oembed can tell.
    url = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
    assert links.check(url, answers(code, "Bad Request")).status == status


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (200, "ok"),
        (202, "blocked"),  # an empty page for bots, as IEEE Xplore answers
        (404, "dead"),
        (410, "dead"),
        (403, "blocked"),
        (418, "blocked"),
        (429, "unreachable"),  # too many requests: temporary
        (500, "unreachable"),
        (503, "unreachable"),
    ],
)
def test_http_status_of_a_page(code: int, status: str) -> None:
    assert links.check("https://example.org/x", answers(code)).status == status


def test_a_doi_is_asked_for_its_metadata() -> None:
    # Publishers block automated requests, but doi.org tells anyone what a DOI stands for.
    asked: list[tuple[str, str]] = []

    def fetch(url: str, accept: str) -> object:
        asked.append((url, accept))
        paper = {
            "title": "Splitting the unit delay [FIR/all pass filters design]",
            "author": [{"given": "T.I.", "family": "Laakso"}, {"family": "Valimaki"}],
            "issued": {"date-parts": [[1996]]},
        }
        return links.Response(200, "https://api.crossref.org/x", json.dumps(paper))

    result = links.check("https://doi.org/10.1109/79.482137", fetch)
    assert result.status == "ok"
    assert result.detail == (
        "Splitting the unit delay [FIR/all pass filters design] | Laakso, Valimaki | 1996"
    )
    assert asked == [
        ("https://doi.org/10.1109/79.482137", "application/vnd.citationstyles.csl+json")
    ]


def test_doi_metadata_may_lack_authors_and_year() -> None:
    result = links.check("https://doi.org/10.1/x", answers(200, '{"title": "A book"}'))
    assert result.detail == "A book"


def test_an_unknown_doi_is_dead() -> None:
    assert links.check("https://doi.org/10.9999/nope", answers(404)).status == "dead"


def test_a_service_that_answers_with_something_else_is_unreachable() -> None:
    for url in ("https://doi.org/10.1/x", "https://youtu.be/spUNpyF58BY"):
        assert links.check(url, answers(200, "<html>maintenance</html>")).status == "unreachable"


@pytest.mark.parametrize("error", [TimeoutError("timed out"), OSError("no such host")])
def test_a_network_error_is_unreachable_not_dead(error: Exception) -> None:
    def fetch(url: str, accept: str) -> object:
        raise error

    result = links.check("https://example.org/x", fetch)
    assert result.status == "unreachable"
    assert str(error) in result.detail


def test_reports_the_page_title_and_where_a_redirect_ended() -> None:
    html = "<html><head><title>\n  Aliasing of Sampled\n Signals &amp; more</title></head>"
    result = links.check("https://a.org/x", answers(200, html, "https://b.org/y"))
    assert result.detail == "Aliasing of Sampled Signals & more -> https://b.org/y"


def test_a_page_that_redirects_to_the_home_page_is_dead() -> None:
    result = links.check("https://a.org/old/paper.html", answers(200, "", "https://a.org/"))
    assert result.status == "dead"
    assert "home page" in result.detail


@pytest.mark.parametrize(("code", "exit_code"), [(200, 0), (403, 0), (404, 1), (500, 1)])
def test_command_lists_every_link_and_fails_on_dead_or_unreachable(
    code: int, exit_code: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chapter = tmp_path / "01-x"
    chapter.mkdir()
    (chapter / "README.md").write_text("\n[a](https://example.org/a)\n", encoding="utf-8")
    (chapter / "more.md").write_text("https://example.org/a\n", encoding="utf-8")
    assert links.main([str(tmp_path)], fetch=answers(code), delay=0) == exit_code
    out = capsys.readouterr().out
    assert out.count("https://example.org/a") == 1  # asked once, both places listed
    assert "README.md:2" in out
    assert "more.md:1" in out


def test_command_refuses_a_path_that_does_not_exist(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        links.main([str(tmp_path / "typo")], fetch=answers(200), delay=0)


class FakeReply(io.BytesIO):
    status = 200
    url = "https://example.org/x"

    def __init__(self, body: bytes, content_type: str) -> None:
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type


def certificate_error(verify_code: int) -> urllib.error.URLError:
    error = ssl.SSLCertVerificationError("certificate verify failed")
    error.verify_code = verify_code
    return urllib.error.URLError(error)


def bad_certificate(
    monkeypatch: pytest.MonkeyPatch, verify_code: int, reply: FakeReply | Exception
) -> None:
    """A site that fails verification with this code, and answers if nothing is verified."""

    def urlopen(*args: object, context: ssl.SSLContext | None = None, **kwargs: object) -> object:
        if context is None:
            raise certificate_error(verify_code)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("urllib.request.urlopen", urlopen)


SHORT_CHAIN_URL = "https://ccrma.stanford.edu/~jos/x"


def short_chain_reply(body: bytes, content_type: str, url: str = SHORT_CHAIN_URL) -> FakeReply:
    reply = FakeReply(body, content_type)
    reply.url = url
    return reply


def test_a_site_known_to_send_a_short_chain_is_read_and_marked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_certificate(monkeypatch, 20, short_chain_reply(b"<title>Phasor</title>", "text/html"))
    result = links.check(SHORT_CHAIN_URL)
    assert (result.status, result.detail) == ("ok", "Phasor (certificate not verified)")


def test_the_notes_about_the_certificate_and_the_type_are_joined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_certificate(monkeypatch, 20, short_chain_reply(b"%PDF", "application/pdf"))
    detail = links.check(SHORT_CHAIN_URL).detail
    assert detail == "(no title) (application/pdf, certificate not verified)"


@pytest.mark.parametrize(
    ("url", "verify_code"),
    [
        # An expired or wrong-host certificate from an unknown issuer also fails with code 20.
        ("https://example.org/x", 20),
        ("https://example.org/x", 10),  # expired
        (SHORT_CHAIN_URL, 10),
        (SHORT_CHAIN_URL, 62),  # wrong host
    ],
)
def test_any_other_certificate_failure_is_unreachable(
    url: str, verify_code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ending on a listed site must not help either: the site that was asked is what counts.
    reply = short_chain_reply(b"<title>x</title>", "text/html")
    bad_certificate(monkeypatch, verify_code, reply)
    assert links.check(url).status == "unreachable"


def test_a_short_chain_site_does_not_vouch_for_where_it_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = short_chain_reply(b"<title>x</title>", "text/html", "https://example.org/x")
    bad_certificate(monkeypatch, 20, reply)
    assert links.check(SHORT_CHAIN_URL).status == "unreachable"


def test_a_pdf_is_not_downloaded_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = FakeReply(b"%PDF-1.4", "application/pdf")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: reply)
    result = links.check("https://example.org/x")
    assert (result.status, result.detail) == ("ok", "(no title) (application/pdf)")


def test_a_missing_page_on_a_short_chain_site_is_dead(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = urllib.error.HTTPError(SHORT_CHAIN_URL, 404, "", Message(), io.BytesIO())
    bad_certificate(monkeypatch, 20, missing)
    assert links.check(SHORT_CHAIN_URL).status == "dead"
