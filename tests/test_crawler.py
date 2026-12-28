"""Offline tests for URL canonicalisation, extraction, robots, arXiv seeding and the swarm."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from omega_core.swarm.crawler import ArxivSeeder, SwarmDevourer
from omega_core.swarm.extract_web import (
    RobotsPolicy,
    canonicalize_url,
    extract_content,
    extract_html,
    is_binary_url,
    parse_robots,
)

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>Retrieval Augmented Generation for Grounded QA</title>
    <summary>We study grounding of answers in retrieved evidence.</summary>
    <published>2024-01-01T00:00:00Z</published>
    <author><name>Ada Lovelace</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2402.00002v2</id>
    <title>Bitwise Kernels on CPUs</title>
    <summary>XNOR popcount kernels.</summary>
    <published>2024-02-02T00:00:00Z</published>
    <author><name>Grace Hopper</name></author>
    <author><name>Alan Turing</name></author>
  </entry>
</feed>
"""


def test_canonicalize_url_normalises_and_rejects_unsafe_urls():
    assert canonicalize_url("HTTPS://Example.COM:443/a/./b/../c/?utm_source=x&b=2&a=1#frag") == \
        "https://example.com/a/c?a=1&b=2"
    assert canonicalize_url("http://example.com:80") == "http://example.com/"
    assert canonicalize_url("http://example.com:8080/path/") == "http://example.com:8080/path"
    assert canonicalize_url("/page", base="https://example.com/dir/index.html") == "https://example.com/page"
    assert canonicalize_url("http://user:pass@example.com/") is None
    assert canonicalize_url("javascript:alert(1)") is None
    assert canonicalize_url("ftp://example.com/file") is None
    assert canonicalize_url("http://localhost:8000/x") == "http://localhost:8000/x"
    assert canonicalize_url("http://intranet/page") is None  # no dot, not localhost
    assert is_binary_url("https://example.com/paper.pdf") and is_binary_url("https://example.com/a.PNG?x=1")
    assert not is_binary_url("https://example.com/article")


def test_extract_html_keeps_main_text_links_and_removes_boilerplate():
    html = """<!doctype html><html><head><title> Test  Page </title>
    <style>.x{color:red}</style><script>alert('x')</script></head>
    <body><nav>Navigation</nav><article>
    <h1>Heat and pressure</h1>
    <p>Heat increases temperature. Temperature increases pressure.</p>
    <a href="/next?utm_source=feed">Next</a><a href="mailto:a@b.c">Mail</a>
    <a href="/file.pdf">PDF</a></article><footer>Footer</footer></body></html>"""
    out = extract_html(html, url="https://example.com/start")
    assert out["kind"] == "html"
    assert out["title"] == "Test Page"
    assert "Heat increases temperature" in out["text"]
    assert "alert" not in out["text"] and "color:red" not in out["text"]
    assert out["links"] == ["https://example.com/next"]
    assert max(len(link) for link in out["links"]) < 100
    empty = extract_html("<html><body></body></html>")
    assert empty["text"] == "" and empty["links"] == []


def test_extract_content_dispatches_on_type():
    pdf = extract_content(b"%PDF-1.4 ...", "application/pdf", url="https://x.test/a")
    assert pdf["kind"] == "binary" and pdf["text"] == ""
    js = extract_content(b'{"title": "Paper", "abstract": "A short abstract.", "extract": "Body text."}',
                         "application/json")
    assert js["kind"] == "json" and js["title"] == "Paper"
    assert "A short abstract." in js["text"] and "Body text." in js["text"]
    txt = extract_content(b"  Plain   text\n\n\n\nmore text  ", "text/plain; charset=utf-8")
    assert txt["kind"] == "text" and txt["text"] == "Plain text\n\nmore text"
    binary = extract_content(b"\x89PNG\r\n", "image/png")
    assert binary["kind"] == "unsupported"
    xml = extract_content(b"<?xml version='1.0'?><feed><title>Feed</title><entry>Hello</entry></feed>",
                          "application/atom+xml")
    assert xml["kind"] == "xml" and xml["title"] == "Feed" and "Hello" in xml["text"]


def test_robots_longest_match_allow_exceptions_and_user_agent_groups():
    policy = parse_robots(
        "User-agent: *\nDisallow: /private\nAllow: /private/public\nCrawl-delay: 1.5\n\n"
        "User-agent: OtherBot\nDisallow: /\n\n"
        "User-agent: OmegaCore\nDisallow: /secret\n",
        user_agent="OmegaCore/1.0 (local research)",
    )
    assert policy.crawl_delay == 0.0
    assert policy.allowed("https://example.com/") is True
    assert policy.allowed("https://example.com/secret/x") is False
    assert policy.allowed("https://example.com/private/x") is True  # wildcard group not selected

    wildcard = parse_robots(
        "User-agent: *\nDisallow: /private\nAllow: /private/public\nCrawl-delay: 1.5\n",
        user_agent="OmegaCore/1.0",
    )
    assert wildcard.crawl_delay == 1.5
    assert wildcard.allowed("https://example.com/") is True
    assert wildcard.allowed("https://example.com/private") is False
    assert wildcard.allowed("https://example.com/private/secret") is False
    assert wildcard.allowed("https://example.com/private/public/page") is True

    blocked = RobotsPolicy()
    blocked.disallow_all = True
    assert blocked.allowed("https://example.com/") is False
    opened = RobotsPolicy(rules=[{"allow": False, "path": "/"}])
    opened.allow_all = True
    assert opened.allowed("https://example.com/anything") is True


def test_arxiv_feed_parsing_and_query_building():
    entries = ArxivSeeder.parse_feed(ATOM_FEED, max_results=5)
    assert len(entries) == 2
    first = entries[0]
    assert first["url"] == "https://arxiv.org/abs/2401.00001v1"
    assert first["title"] == "Retrieval Augmented Generation for Grounded QA"
    assert first["authors"] == ["Ada Lovelace"] and first["source"] == "arxiv"
    assert entries[1]["authors"] == ["Grace Hopper", "Alan Turing"]
    assert len(ArxivSeeder.parse_feed(ATOM_FEED, max_results=1)) == 1
    assert ArxivSeeder.parse_feed("not xml") == []

    seeder = ArxivSeeder()
    assert seeder._params("retrieval augmented", 5, "relevance")["search_query"] == "all:retrieval AND all:augmented"
    assert seeder._params("cat:cs.AI", 99, "relevance")["search_query"] == "cat:cs.AI"
    assert seeder._params("", 5, "bogus")["search_query"] == "cat:cs.AI"
    assert seeder._params("x", 99, "submittedDate")["max_results"] == 20
    assert seeder._params("x", 5, "bogus")["sortBy"] == "relevance"


def test_arxiv_seeder_search_with_mock_transport_sync_and_async():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=ATOM_FEED, headers={"content-type": "application/atom+xml"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    seeder = ArxivSeeder(client=client, timeout=3.0)
    results = seeder.search("retrieval augmented generation", 2)
    assert [r["id"] for r in results] == ["http://arxiv.org/abs/2401.00001v1", "http://arxiv.org/abs/2402.00002v2"]
    assert len(requests) == 1
    req = requests[0]
    assert req.url.host == "export.arxiv.org"
    assert req.url.params["search_query"] == "all:retrieval AND all:augmented AND all:generation"
    assert req.url.params["max_results"] == "2"
    assert "OmegaCore" in req.headers["user-agent"]

    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    broken = ArxivSeeder(client=httpx.Client(transport=httpx.MockTransport(failing)))
    with pytest.raises(RuntimeError, match="arXiv query failed"):
        broken.search("anything", 1)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as aclient:
            return await ArxivSeeder().asearch("bitwise kernels", 1, client=aclient)

    async_results = asyncio.run(scenario())
    assert len(async_results) == 1 and async_results[0]["title"].startswith("Retrieval")


def test_swarm_devourer_offline_crawl_respects_robots_redirects_and_limits(local_site):
    devourer = SwarmDevourer(
        max_pages=10, max_depth=1, time_budget=20.0, default_delay=0.0,
        allow_private=True, self_seed=False, follow_links=True,
    )
    report = devourer.crawl_sync([local_site + "/"])
    assert report["ok"] is True
    assert report["pages_fetched"] == 3  # home, research, deep
    urls = [item["url"] for item in report["fetched"]]
    assert urls == [local_site + "/", local_site + "/research", local_site + "/deep"]
    assert not any("/private" in url for url in urls)
    assert report["robots_fetched"] == 1  # one robots.txt per origin
    assert report["truncated"] is False and report["errors"] == []

    reasons = [item["reason"] for item in report["skipped"]]
    assert "robots_disallowed" in reasons
    assert "duplicate_after_redirect" in reasons
    assert "binary_content" in reasons
    assert "too_little_text" in reasons
    assert "http_404" in reasons
    skipped_urls = {item["url"]: item["reason"] for item in report["skipped"]}
    assert skipped_urls[local_site + "/private/secret"] == "robots_disallowed"
    assert skipped_urls[local_site + "/missing"] == "http_404"
    assert skipped_urls[local_site + "/short"] == "too_little_text"

    # Caps: max_pages and max_depth are enforced.
    capped = SwarmDevourer(max_pages=2, max_depth=1, time_budget=20.0, default_delay=0.0,
                           allow_private=True, self_seed=False, follow_links=True)
    rep_cap = capped.crawl_sync([local_site + "/"])
    assert rep_cap["pages_fetched"] == 2
    assert rep_cap["limits"]["max_pages"] == 2

    shallow = SwarmDevourer(max_pages=10, max_depth=0, time_budget=20.0, default_delay=0.0,
                            allow_private=True, self_seed=False, follow_links=True)
    rep_shallow = shallow.crawl_sync([local_site + "/"])
    assert rep_shallow["pages_fetched"] == 1
    assert rep_shallow["fetched"][0]["url"] == local_site + "/"


def test_swarm_blocks_private_hosts_by_default(local_site):
    devourer = SwarmDevourer(max_pages=2, max_depth=0, time_budget=10.0, default_delay=0.0,
                             allow_private=False, self_seed=False)
    report = devourer.crawl_sync([local_site + "/"])
    assert report["pages_fetched"] == 0
    assert report["skipped"] and report["skipped"][0]["reason"] == "non_public_host"


def test_swarm_robots_unavailable_disallows_and_mock_transport_page():
    pages = {
        "http://site.test/robots.txt": ("text/plain", "User-agent: *\nDisallow: /blocked\n"),
        "http://site.test/": ("text/html", "<html><head><title>Mock Home</title></head><body><p>"
                                            "This mock page has plenty of text for the crawler to accept it. "
                                            "Heat increases temperature.</p><a href='/blocked/x'>blocked</a>"
                                            "<a href='/ok'>ok</a></body></html>"),
        "http://site.test/ok": ("text/html", "<html><head><title>OK Page</title></head><body><p>"
                                            "Another mock page with enough text to be accepted by the crawler. "
                                            "Healthy content here.</p></body></html>"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        key = str(request.url)
        if key not in pages:
            return httpx.Response(404, text="missing")
        ctype, body = pages[key]
        return httpx.Response(200, text=body, headers={"content-type": ctype})

    devourer = SwarmDevourer(max_pages=5, max_depth=1, time_budget=10.0, default_delay=0.0,
                             allow_private=True, self_seed=False, transport=httpx.MockTransport(handler))
    report = devourer.crawl_sync(["http://site.test/"])
    assert report["pages_fetched"] == 2
    assert [item["url"] for item in report["fetched"]] == ["http://site.test/", "http://site.test/ok"]
    assert any(item["reason"] == "robots_disallowed" for item in report["skipped"])

    def robots_down(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/robots.txt"):
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, text="<html><body>never fetched</body></html>", headers={"content-type": "text/html"})

    dev2 = SwarmDevourer(max_pages=2, max_depth=0, time_budget=10.0, default_delay=0.0,
                         allow_private=True, self_seed=False, transport=httpx.MockTransport(robots_down))
    report2 = dev2.crawl_sync(["http://site.test/"])
    assert report2["pages_fetched"] == 0
    assert report2["skipped"][0]["reason"] == "robots_unavailable"


def test_swarm_self_seeding_uses_queries_and_respects_budget():
    calls: list[str] = []

    class FakeSeeder:
        async def asearch(self, query: str, max_results: int | None = None, **kwargs):
            calls.append(query)
            return [{"url": "http://site.test/found"}]

    body = ("<html><head><title>Found Paper</title></head><body><p>"
            "A self seeded document about retrieval augmented generation and memory. "
            "Retrieval augmented generation improves grounding.</p></body></html>")

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/robots.txt"):
            return httpx.Response(404, text="")
        if str(request.url) == "http://site.test/found":
            return httpx.Response(200, text=body, headers={"content-type": "text/html"})
        return httpx.Response(404, text="")

    dev = SwarmDevourer(max_pages=2, max_depth=0, time_budget=15.0, default_delay=0.0,
                        allow_private=True, self_seed=True, max_self_seeds=1, max_seeds_per_query=2,
                        seeder=FakeSeeder(), transport=httpx.MockTransport(handler))
    report = dev.crawl_sync([], self_seed_queries=["retrieval augmented generation"])
    assert calls == ["retrieval augmented generation"]
    assert report["pages_fetched"] == 1
    assert report["fetched"][0]["discovered_via"] == "arxiv_self_seed"
    assert report["self_seeds"][0]["queued"] == 1

    # With self-seeding disabled an empty frontier simply ends the crawl.
    calls.clear()
    dev_off = SwarmDevourer(max_pages=2, max_depth=0, time_budget=5.0, default_delay=0.0,
                            allow_private=True, self_seed=False, seeder=FakeSeeder(),
                            transport=httpx.MockTransport(handler))
    report_off = dev_off.crawl_sync([], self_seed_queries=["ignored"])
    assert calls == [] and report_off["pages_fetched"] == 0
