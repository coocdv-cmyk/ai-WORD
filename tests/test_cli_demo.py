"""End-to-end CLI tests (in-process omega.main) and the compact self-demo."""

from __future__ import annotations

import json
from pathlib import Path

import omega
from omega_core.config import APP_NAME, VERSION

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "examples" / "demo_corpus.txt"


def _run_json(capsys, argv: list[str]):
    rc = omega.main(argv)
    cap = capsys.readouterr()
    return rc, json.loads(cap.out), cap.err


def test_cli_flags_before_and_after_command_and_version(tmp_path, capsys):
    home = tmp_path / "home"

    # Global flags before the command.
    rc, data, err = _run_json(capsys, ["--home", str(home), "--json", "init"])
    assert rc == 0 and err == ""
    assert data["home"] == str(home)
    assert data["saved"]["within_budget"] is True
    assert data["status"]["name"] == APP_NAME

    # Global flags after the command.
    rc, status, err = _run_json(capsys, ["status", "--home", str(home), "--json"])
    assert rc == 0 and err == ""
    assert status["name"] == APP_NAME and status["version"] == VERSION
    assert all(status["loaded_from_disk"].values())
    assert status["budget"]["within_budget"] is True

    rc, version, err = _run_json(capsys, ["version", "--json"])
    assert rc == 0 and version == {"name": APP_NAME, "version": VERSION}
    rc = omega.main(["--json", "version"])
    cap = capsys.readouterr()
    assert rc == 0 and json.loads(cap.out)["version"] == VERSION and cap.err == ""

    rc = omega.main([])
    cap = capsys.readouterr()
    assert rc == 0 and "usage:" in cap.out

    # bench without --home uses a throwaway home (no ./omega_data side effect).
    rc, bench, err = _run_json(capsys, ["bench", "--rows", "32", "--cols", "64",
                                        "--iterations", "1", "--json"])
    assert rc == 0 and err == ""
    assert bench["kernel"]["verified"] is True and bench["kernel"]["rows"] == 32
    assert bench["limit_bytes"] == 1024 ** 3


def test_cli_learn_ask_bilingual_and_errors(tmp_path, capsys):
    home = tmp_path / "home"

    rc = omega.main(["--home", str(home), "learn", str(CORPUS)])
    cap = capsys.readouterr()
    assert rc == 0 and cap.err == ""
    assert "learned: demo corpus" in cap.out and "saved:" in cap.out

    rc = omega.main(["ask", "What does heat increase?", "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 0 and cap.err == ""
    assert "A: Heat increases temperature" in cap.out
    assert "mode=claim" in cap.out
    assert "causal chain from" in cap.out

    rc, arabic, err = _run_json(
        capsys, ["ask", "ماذا يحسن النوم؟", "--home", str(home), "--json"]
    )
    assert rc == 0 and err == ""
    assert arabic["mode"] == "claim"
    assert any("النوم" in c["statement"] for c in arabic["claims"])

    rc, unknown, err = _run_json(capsys, ["--home", str(home), "ask", "zzzz qqqq xxxx", "--json"])
    assert rc == 0 and unknown["mode"] == "none" and unknown["confidence"] == 0.0

    # --no-save keeps the home untouched.
    rc = omega.main(["--home", str(home), "learn", "--text", "Water boils at 100 degrees Celsius.",
                     "--title", "Boiling", "--no-save"])
    cap = capsys.readouterr()
    assert rc == 0 and "not saved" in cap.out
    rc, status, _ = _run_json(capsys, ["status", "--home", str(home), "--json"])
    assert status["hypergraph"]["documents"] == 1

    # Error paths return non-zero codes and print an error line on stderr.
    rc = omega.main(["--home", str(home), "ask", "   "])
    cap = capsys.readouterr()
    assert rc == 1 and "error:" in cap.err

    rc = omega.main(["--home", str(home), "learn"])
    cap = capsys.readouterr()
    assert rc == 2 and "error:" in cap.err

    rc = omega.main(["--home", str(home), "learn", str(tmp_path / "missing.txt")])
    cap = capsys.readouterr()
    assert rc == 1 and "file not found" in cap.err


def test_cli_math_logic_and_exit_codes(tmp_path, capsys):
    home = tmp_path / "home"

    rc, solved, err = _run_json(capsys, ["math", "solve x^2 - 5*x + 6 = 0", "--json"])
    assert rc == 0 and err == ""
    assert solved["ok"] and solved["verified"] and solved["result"] == "x = 2, 3"
    assert [s["x"] for s in solved["solutions"]] == ["2", "3"]

    rc, derivative, _ = _run_json(capsys, ["diff", "x^3", "--order", "2", "--json"])
    assert rc == 0 and derivative["result"] == "6*x" and derivative["verified"] is True

    rc = omega.main(["diff", "sin(x) * x^2"])
    cap = capsys.readouterr()
    assert rc == 0 and "result: x**2*cos(x) + 2*x*sin(x)" in cap.out and "verified: True" in cap.out

    rc, integral, _ = _run_json(
        capsys, ["integrate", "x^2", "--lower", "0", "--upper", "1", "--json"]
    )
    assert rc == 0 and integral["result"] == "1/3" and integral["verified"] is True

    rc = omega.main(["integrate", "x^2", "--lower", "0"])
    cap = capsys.readouterr()
    assert rc == 2 and "both --lower and --upper" in cap.err

    rc = omega.main(["--home", str(home), "logic", "fact", "rain"])
    cap = capsys.readouterr()
    assert rc == 0 and "fact added: rain" in cap.out
    assert omega.main(["--home", str(home), "logic", "fact", "cold"]) == 0
    rc = omega.main(["--home", str(home), "logic", "rule", "rain & cold -> slippery_road"])
    cap = capsys.readouterr()
    assert rc == 0 and "rain & cold -> slippery_road" in cap.out
    assert omega.main(["--home", str(home), "logic", "rule",
                       "if slippery_road then drive_slowly"]) == 0

    rc = omega.main(["--home", str(home), "logic", "query", "drive_slowly"])
    cap = capsys.readouterr()
    assert rc == 0 and "proved: drive_slowly (confidence=1.0)" in cap.out
    assert "rain & cold -> slippery_road" in cap.out
    assert "slippery_road -> drive_slowly" in cap.out

    rc = omega.main(["--home", str(home), "logic", "query", "sunny"])
    cap = capsys.readouterr()
    assert rc == 0 and "not proved: sunny" in cap.out

    # A fresh CLI process sees the persisted asserted facts; derived facts are recomputed by query.
    rc, listed, _ = _run_json(capsys, ["logic", "list", "--home", str(home), "--json"])
    assert rc == 0 and len(listed["facts"]) == 2 and len(listed["rules"]) == 2
    assert {f["prop"] for f in listed["facts"]} == {"rain", "cold"}

    rc = omega.main(["--home", str(home), "logic", "reset"])
    cap = capsys.readouterr()
    assert rc == 0 and "reset" in cap.out
    rc, cleared, _ = _run_json(capsys, ["logic", "list", "--home", str(home), "--json"])
    assert rc == 0 and cleared["facts"] == [] and cleared["rules"] == []


def test_cli_parse_value_helper():
    assert omega._parse_cli_value("5") == 5
    assert omega._parse_cli_value("true") is True
    assert omega._parse_cli_value("[1, 2, 3]") == [1, 2, 3]
    assert omega._parse_cli_value("hello") == "hello"
    assert omega._parse_cli_value('"quoted"') == "quoted"


def test_cli_invent_skill_run_show_and_failures(tmp_path, capsys):
    home = tmp_path / "home"

    rc = omega.main(["invent", "--list-examples"])
    cap = capsys.readouterr()
    assert rc == 0 and "sum_even_squares" in cap.out

    rc = omega.main(["--home", str(home), "invent", "--example", "sum_even_squares"])
    cap = capsys.readouterr()
    assert rc == 0 and cap.err == ""
    assert "status: success" in cap.out
    assert "bounded verification: passed=True" in cap.out
    assert "kind=bounded_examples_plus_adversarial_probes" in cap.out
    assert "installed skill: sum_even_squares v1" in cap.out

    rc, skills, _ = _run_json(capsys, ["skill", "list", "--home", str(home), "--json"])
    assert rc == 0 and [s["name"] for s in skills] == ["sum_even_squares"]

    # Global flags may precede nested subcommands; arguments are parsed as JSON when possible.
    rc, run, err = _run_json(
        capsys,
        ["--home", str(home), "skill", "run", "sum_even_squares", "[2, 4, 6]", "--json"],
    )
    assert rc == 0 and err == ""
    assert run["ok"] is True and run["value"] == 56 and run["args"] == [[2, 4, 6]]
    assert run["saved_total_bytes"] > 0

    rc = omega.main(["skill", "run", "sum_even_squares", "[1, 2, 3, 4]", "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 0 and "sum_even_squares([1, 2, 3, 4]) = 20" in cap.out

    rc = omega.main(["skill", "run", "sum_even_squares", "\"not-a-list\"", "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 1 and "error:" in cap.err and "failed" in cap.err

    # --raw forces the argument to stay text, so the list program rejects it.
    rc = omega.main(["skill", "run", "sum_even_squares", "[2, 4, 6]", "--raw",
                     "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 1 and "failed" in cap.err

    rc, shown, _ = _run_json(capsys, ["skill", "show", "sum_even_squares", "--json",
                                      "--home", str(home)])
    assert rc == 0 and shown["record"]["name"] == "sum_even_squares"
    assert "def sum_even_squares(" in shown["code"]

    rc = omega.main(["skill", "show", "missing", "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 1 and "skill not found" in cap.err

    rc = omega.main(["invent", "--example", "no_such_task", "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 1 and "unknown example task" in cap.err

    impossible = json.dumps({
        "name": "impossible", "examples": [
            {"args": [1], "expected": "one"}, {"args": [2], "expected": "two"},
        ],
    })
    rc = omega.main(["invent", "--task-json", impossible, "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 1 and "status: no_candidate" in cap.out

    rc, skills_after, _ = _run_json(capsys, ["skill", "list", "--home", str(home), "--json"])
    assert [s["name"] for s in skills_after] == ["sum_even_squares"]


def test_cli_train_generate_and_untrained_warning(tmp_path, capsys):
    home = tmp_path / "home"
    corpus_bytes = len(CORPUS.read_text(encoding="utf-8").strip().encode("utf-8"))

    rc, report, err = _run_json(capsys, [
        "train", "--file", str(CORPUS), "--home", str(home), "--steps", "30",
        "--batch-size", "16", "--eval-every", "10", "--max-bytes", "6000", "--quiet", "--json",
    ])
    assert rc == 0 and err == ""
    assert report["corpus_bytes"] == corpus_bytes
    assert report["sources"] == [str(CORPUS)]
    assert len(report["history"]) == 3  # CLI history logs evaluations at steps 10, 20 and 30
    assert report["final"]["val_loss"] < report["baseline"]["val_loss"]
    assert report["model"]["virtual_binary_weights"] == 524_288
    assert report["saved"]["within_budget"] is True

    rc, gen, err = _run_json(capsys, [
        "generate", "Heat increases ", "--home", str(home), "--max-new-tokens", "16",
        "--temperature", "0.5", "--top-k", "8", "--seed", "7", "--json",
    ])
    assert rc == 0 and err == ""
    assert gen["trained"] is True and gen["prompt"] == "Heat increases "
    assert 0 < len(gen["text"]) <= 16

    rc = omega.main(["train", "--file", str(tmp_path / "missing.txt"), "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 1 and "corpus file not found" in cap.err

    fresh = tmp_path / "fresh"
    rc = omega.main(["train", "--home", str(fresh), "--steps", "5"])
    cap = capsys.readouterr()
    assert rc == 1 and "no corpus available" in cap.err

    rc = omega.main(["generate", "abc", "--max-new-tokens", "6", "--seed", "1",
                     "--home", str(fresh)])
    cap = capsys.readouterr()
    assert rc == 0 and "untrained" in cap.err
    assert len(cap.out.strip()) == 6


def test_cli_crawl_local_site_and_verify(tmp_path, local_site, capsys):
    home = tmp_path / "home"

    rc, crawl, err = _run_json(capsys, [
        "crawl", local_site + "/", "--home", str(home), "--allow-private", "--delay", "0",
        "--no-self-seed", "--max-pages", "8", "--max-depth", "1", "--time-budget", "15",
        "--json",
    ])
    assert rc == 0 and err == ""
    assert crawl["pages_fetched"] == 3
    assert len(crawl["learned"]) == 3 and crawl["learn_errors"] == []
    assert crawl["saved"] and crawl["saved"]["within_budget"] is True
    reasons = {item["reason"] for item in crawl["skipped"]}
    assert {"robots_disallowed", "duplicate_after_redirect", "binary_content",
            "too_little_text", "http_404"} <= reasons

    rc, answer, _ = _run_json(capsys, ["ask", "What does heat increase?", "--home", str(home),
                                       "--json"])
    assert rc == 0 and answer["mode"] == "claim"
    assert answer["answer"] == "Heat increases temperature"
    assert any(src["url"].startswith(local_site) for src in answer["sources"])

    rc = omega.main(["--home", str(tmp_path / "empty"), "crawl", "--no-self-seed"])
    cap = capsys.readouterr()
    assert rc == 1 and "error:" in cap.err

    rc = omega.main(["verify", "--home", str(home)])
    cap = capsys.readouterr()
    assert rc == 0 and "[PASS] xnor_kernel_equivalence" in cap.out
    assert "verify: passed=True (9/9 checks)" in cap.out

    rc, verification, err = _run_json(capsys, ["verify", "--home", str(home), "--json"])
    assert rc == 0 and err == ""
    assert verification["passed"] is True and len(verification["checks"]) == 9
    assert verification["counts"]["documents"] == 3


def test_cli_demo_small_json(tmp_path, capsys):
    rc, report, err = _run_json(capsys, [
        "--json", "demo", "--steps", "16", "--task-limit", "1", "--timeout-each", "4",
    ])
    assert rc == 0 and err == ""
    assert report["ok"] is True
    names = [s["step"] for s in report["steps"]]
    for required in ("xnor_kernel", "learn_corpus", "persist", "ask_english", "ask_arabic",
                     "symbolic_math", "horn_logic", "invention", "fractal_bitnet_training",
                     "fractal_bitnet_generation", "verify"):
        assert required in names
    assert report["verify"]["passed"] is True
    assert len(report["inventions"]) == 1 and report["inventions"][0]["status"] == "success"
    assert report["inventions"][0]["verification_kind"] == "bounded_examples_plus_adversarial_probes"
    assert report["skill_runs"][0]["match"] is True
    assert report["logic"]["proved"] is True
    assert all(m["verified"] for m in report["symbolic_math"])
    assert report["training"]["final"]["val_loss"] < report["training"]["baseline"]["val_loss"]
    assert report["generation"]["trained"] is True
    assert report["status"]["budget"]["within_budget"] is True
    assert report["elapsed_s"] > 0
