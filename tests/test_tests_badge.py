# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (C) 2026 Daniel Iwugo <121883945+elementmerc@users.noreply.github.com>
# Author:  Daniel Iwugo
"""`tools/ci/check_tests_badge.py`: the count in the README, and the second place it lives.

WHY THIS FILE EXISTS AT ALL. It did not, until 2026-09-21. The checker ran in CI and nothing
tested the checker, which is how it came to read one of the two places the number appears: the
shield URL, and not the `alt` text beside it.

While the check merely FAILED on a stale badge that gap was survivable, because a human then
opened the line to fix it and saw both numbers. Once CI began correcting the badge automatically,
the URL was rewritten on every run and the alt text never was, so each correction widened the gap
in silence and the guard was blind to the half that was wrong. Two panel reviewers found it
independently, at 4059 against a URL reading 4674.

Collection is never run here. `collected_count` shells out to pytest, and a test that runs the
whole suite to check a regex is a test nobody will keep.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "ci" / "check_tests_badge.py"
REAL_TILES = (ROOT / "assets/readme/stats-light.svg", ROOT / "assets/readme/stats-dark.svg")


def _isolate_tiles(mod, tmp_path, monkeypatch):
    """Point the checker's tile root at copies in a throwaway tree, so a write run cannot touch the real SVGs.

    Tests that call `--write` used to rewrite `assets/readme/stats-*.svg` in the repository. Under
    `pytest -n 2` two of them wrote the same two files at once, and a tile was left with the numerals
    of the other test, which the suite then failed on. The copies are taken from the real files, so the
    layout the checker expects is the real layout.
    """
    tree = tmp_path / "tile-tree"
    for name in mod.TILE_FILES:
        dest = tree / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    monkeypatch.setattr(mod, "ROOT", tree)
    return tree

BADGE_LINE = ('  <a href="https://example.invalid"><img '
              'src="https://img.shields.io/badge/tests-{url}-0A9EDC?logo=pytest" '
              'alt="{alt} tests" /></a>\n')


def _module():
    spec = importlib.util.spec_from_file_location("badge_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def badge(tmp_path, monkeypatch):
    """The checker pointed at a throwaway README, with collection stubbed to a known count."""
    mod = _module()
    _isolate_tiles(mod, tmp_path, monkeypatch)
    readme = tmp_path / "README.md"

    def make(url, alt, collected=100):
        readme.write_text("# Title\n\n" + BADGE_LINE.format(url=url, alt=alt), encoding="utf-8")
        monkeypatch.setattr(mod, "README", readme)
        monkeypatch.setattr(mod, "collected_count", lambda: collected)
        return mod, readme

    return make


def _counts(readme):
    text = readme.read_text(encoding="utf-8")
    return (int(re.search(r"tests-(\d+)-", text).group(1)),
            int(re.search(r'alt="(\d+) tests?"', text).group(1)))


def test_both_places_agreeing_with_the_suite_is_a_pass(badge):
    mod, _ = badge(url=100, alt=100, collected=100)
    assert mod.main([]) == 0


def test_a_stale_alt_text_fails_even_when_the_url_is_right(badge, capsys):
    """THE DEFECT. The URL is correct, the suite agrees with it, and the badge is still wrong for
    anyone who cannot see the image.
    """
    mod, _ = badge(url=100, alt=57, collected=100)
    assert mod.main([]) == 1
    out = capsys.readouterr().out
    assert "57" in out and "alt text" in out, out


def test_write_corrects_both_places(badge):
    """The half that matters most, because CI runs this path unattended on every push. Correcting
    one span and leaving the other is what produced the gap this file exists for.
    """
    mod, readme = badge(url=100, alt=57, collected=212)
    assert mod.main(["--write"]) == 0
    assert _counts(readme) == (212, 212)


def test_write_is_idempotent(badge):
    mod, readme = badge(url=212, alt=212, collected=212)
    assert mod.main(["--write"]) == 0
    assert _counts(readme) == (212, 212)


def test_a_badge_with_no_alt_text_is_refused_rather_than_corrected(badge, tmp_path, monkeypatch):
    """An image with no alt text is a defect in its own right, so this does not quietly invent
    one: it says so and fails, under `--write` as well.
    """
    mod = _module()
    readme = tmp_path / "README.md"
    readme.write_text(
        '# Title\n\n<img src="https://img.shields.io/badge/tests-100-0A9EDC" />\n',
        encoding="utf-8")
    monkeypatch.setattr(mod, "README", readme)
    monkeypatch.setattr(mod, "collected_count", lambda: 100)
    assert mod.main([]) == 1
    assert mod.main(["--write"]) == 1


def test_the_live_readme_agrees_with_itself():
    """The two numbers in the shipped README, read directly. This is the assertion that would
    have caught the live defect on any run, and it needs no collection to make.
    """
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    url = re.search(r"img\.shields\.io/badge/tests-(\d+)-", text)
    alt = re.search(r'alt="(\d+) tests?"', text)
    assert url and alt, "the README's tests badge has lost its URL count or its alt text"
    assert url.group(1) == alt.group(1), (
        f"the README badge says {url.group(1)} in its URL and {alt.group(1)} in its alt text. "
        f"Both are the same claim and a reader meets one or the other, never both.")


# ── the delta the correction reports ──────────────────────────────────────────────────────────
#
# THE DEFECT. The message computed its delta from the URL count alone, so the case this checker
# was extended to catch, a correct URL beside an alt text hundreds behind, printed "corrected ...
# which is 0 fewer" while silently fixing the gap. A report that says nothing changed teaches its
# reader not to read it, which is how the badge drifted to 4059 against 4674 in the first place.

def _badge_markup(url_count, alt_count):
    return (f'<img src="https://img.shields.io/badge/tests-{url_count}-0A9EDC?style=flat" '
            f'alt="{alt_count} tests">\n')


def _run_write(tmp_path, monkeypatch, capsys, *, url, alt, real):
    from tools.ci import check_tests_badge as badge
    _isolate_tiles(badge, tmp_path, monkeypatch)
    readme = tmp_path / "README.md"
    readme.write_text(_badge_markup(url, alt), encoding="utf-8")
    monkeypatch.setattr(badge, "README", readme)
    monkeypatch.setattr(badge, "collected_count", lambda: real)
    code = badge.main(["--write"])
    return code, capsys.readouterr().out, readme.read_text(encoding="utf-8")


def test_a_stale_alt_text_alone_is_reported_as_the_move_it_was(tmp_path, monkeypatch, capsys):
    code, out, written = _run_write(tmp_path, monkeypatch, capsys, url=4674, alt=4059, real=4674)
    assert code == 0
    assert "4674" in written and "4059" not in written
    assert "615 more" in out, out
    assert "already correct" in out, "the URL did not move and the message should say so"
    assert "0 fewer" not in out


def test_both_stale_by_different_amounts_are_reported_separately(tmp_path, monkeypatch, capsys):
    code, out, _ = _run_write(tmp_path, monkeypatch, capsys, url=4600, alt=4000, real=4674)
    assert code == 0
    assert "74 more" in out and "674 more" in out, out


def test_the_failing_path_reports_each_place_too(tmp_path, monkeypatch, capsys):
    from tools.ci import check_tests_badge as badge
    readme = tmp_path / "README.md"
    readme.write_text(_badge_markup(4674, 4059), encoding="utf-8")
    monkeypatch.setattr(badge, "README", readme)
    monkeypatch.setattr(badge, "collected_count", lambda: 4674)
    assert badge.main([]) == 1
    out = capsys.readouterr().out
    assert "already correct" in out and "615 more" in out, out
    assert readme.read_text(encoding="utf-8") == _badge_markup(4674, 4059), "no --write, no write"


def test_a_matching_badge_still_passes_silently_enough(tmp_path, monkeypatch, capsys):
    from tools.ci import check_tests_badge as badge
    readme = tmp_path / "README.md"
    readme.write_text(_badge_markup(4674, 4674), encoding="utf-8")
    monkeypatch.setattr(badge, "README", readme)
    monkeypatch.setattr(badge, "collected_count", lambda: 4674)
    assert badge.main([]) == 0
    assert "4674" in capsys.readouterr().out


# ── the line the count is read off ───────────────────────────────────────────────
#
# THE SECOND BLIND SPOT, and the same shape as the first: the checker read one spelling of the
# thing it measures and reported "collection failed" about the other. pytest prints a different
# final line the moment anything is deselected, the project's addopts started deselecting the
# journeys, and CI exited 2 claiming a broken suite while that suite had just collected 6,641
# tests. These pin both spellings, and that the number taken is the total rather than the
# selected count: a marker filter must not be able to shrink a public figure quietly.
@pytest.mark.parametrize(("line", "expected"), [
    ("6641 tests collected in 3.82s", 6641),
    ("1 test collected in 0.11s", 1),
    ("6626/6641 tests collected (15 deselected) in 3.82s", 6641),
    ("1/6641 tests collected (6640 deselected) in 3.80s", 6641),
])
def test_every_shape_of_the_collection_line_yields_the_total(line, expected):
    m = _module().COLLECTED.search(f"some earlier output\n{line}\n")
    assert m is not None, f"the checker cannot read {line!r}, so it would report a broken suite"
    assert int(m.group("count")) == expected


def test_a_line_that_is_not_a_collection_line_is_not_read_as_one():
    """Exit 2 is the right answer to a genuinely broken collection, so widening the pattern must
    not turn an error into a number.
    """
    for line in ("no tests ran in 0.00s", "ERROR collecting tests/journeys", "collected 0 items"):
        assert _module().COLLECTED.search(f"{line}\n") is None, line


TILE = ('<text x="{x}" y="79" text-anchor="middle" font-size="56" font-weight="800" '
        'fill="#5E2D91">{value}</text>\n')


def _tiles(tmp_path, monkeypatch, mod, tests="15.4k", models="5"):
    """Both tile files in a throwaway tree, with the checker's ROOT pointed at it."""
    for name in mod.TILE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TILE.format(x=101, value=tests) + TILE.format(x=327, value=models),
                        encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    return [tmp_path / name for name in mod.TILE_FILES]


@pytest.mark.parametrize(("count", "figure"), [(15414, "15.4k"), (9999, "9,999"), (10000, "10.0k"),
                                           (0, "0")])
def test_the_tests_tile_shows_thousands_to_one_decimal(count, figure):
    assert _module().tests_figure(count) == figure


def test_the_tiles_take_the_measured_tests_and_the_hub_count(tmp_path, monkeypatch):
    mod = _module()
    paths = _tiles(tmp_path, monkeypatch, mod)
    mod.rewrite_tiles(15414, 7)
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert ">15.4k</text>" in text and ">7</text>" in text


def test_a_tile_whose_numeral_moved_is_refused(tmp_path, monkeypatch):
    mod = _module()
    paths = _tiles(tmp_path, monkeypatch, mod)
    paths[0].write_text("<svg/>\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exit_:
        mod.rewrite_tiles(15414, 7)
    assert exit_.value.code == 2


class _Reply:
    def __init__(self, body, link=""):
        self.body, self.headers = body, {"Link": link} if link else {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize(("body", "link"), [
    (b'[{"id": "a"}, {"id": "b"}]', ""),
    (b"[]", ""),
])
def test_the_hub_count_is_the_listing_length(monkeypatch, body, link):
    mod = _module()
    monkeypatch.setattr(mod.urllib.request, "urlopen", lambda url, timeout: _Reply(body, link))
    assert mod.hub_models("https://example.invalid") == len(ast.literal_eval(body.decode()))


def test_a_listing_with_a_second_page_is_refused(monkeypatch):
    mod = _module()
    link = '<https://example.invalid/next>; rel="next"'
    monkeypatch.setattr(mod.urllib.request, "urlopen",
                        lambda url, timeout: _Reply(b"[]", link))
    with pytest.raises(SystemExit) as exit_:
        mod.hub_models("https://example.invalid")
    assert exit_.value.code == 2


def test_a_reply_that_is_not_a_list_is_refused(monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod.urllib.request, "urlopen",
                        lambda url, timeout: _Reply(b'{"error": "x"}'))
    with pytest.raises(SystemExit) as exit_:
        mod.hub_models("https://example.invalid")
    assert exit_.value.code == 2


def test_an_unreadable_reply_is_refused(monkeypatch):
    mod = _module()

    def broken(url, timeout):
        raise OSError("no route")

    monkeypatch.setattr(mod.urllib.request, "urlopen", broken)
    with pytest.raises(SystemExit) as exit_:
        mod.hub_models("https://example.invalid")
    assert exit_.value.code == 2


def test_write_refreshes_the_tiles_even_when_the_badge_is_already_right(
        badge, tmp_path, monkeypatch):
    mod, readme = badge("100", "100", collected=100)
    paths = _tiles(tmp_path, monkeypatch, mod)
    monkeypatch.setattr(mod, "hub_models", lambda: 9)
    assert mod.main(["--write"]) == 0
    assert ">9</text>" in paths[0].read_text(encoding="utf-8")


def test_a_write_run_leaves_the_real_tiles_alone(badge, monkeypatch):
    """The check that the isolation above holds: the real tiles are byte-identical after a write run."""
    before = [p.read_bytes() for p in REAL_TILES]
    mod, _readme = badge(url=100, alt=57, collected=212)
    monkeypatch.setattr(mod, "hub_models", lambda: 9)
    assert mod.ROOT != ROOT
    assert mod.main(["--write"]) == 0
    assert [p.read_bytes() for p in REAL_TILES] == before


#: What the local stand-in for the Hub listing says, so no unit test reaches the network.
STAND_IN_MODELS = [{"id": "senbonzakura-ai/one"}, {"id": "senbonzakura-ai/two"}, {"id": "senbonzakura-ai/three"}]


class _Listing(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(STAND_IN_MODELS).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def stand_in_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Listing)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api/models"
    server.shutdown()
    server.server_close()
    thread.join(timeout=10)


@pytest.fixture(autouse=True)
def _the_hub_is_local(request, monkeypatch):
    """Send the checker's Hub request to the local server, and refuse any other address, unless the test is live."""
    if request.node.get_closest_marker("live"):
        return
    url = request.getfixturevalue("stand_in_url")
    listing = _module().HUB_LISTING
    real_urlopen = urllib.request.urlopen

    def local_only(target, timeout):
        assert target == listing, f"a unit test asked for {target!r}"
        return real_urlopen(url, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", local_only)


def test_a_write_run_takes_its_model_count_from_the_listing(badge, tmp_path, monkeypatch):
    mod, _readme = badge("100", "100", collected=100)
    paths = _tiles(tmp_path, monkeypatch, mod)
    assert mod.main(["--write"]) == 0
    assert f">{len(STAND_IN_MODELS)}</text>" in paths[0].read_text(encoding="utf-8")


@pytest.mark.live
def test_the_live_hub_listing_can_be_counted():
    """Opt in with `pytest -m live`: it needs the network."""
    assert _module().hub_models() > 0
