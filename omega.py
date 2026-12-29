#!/usr/bin/env python3
"""OMEGA-SINGULARITY CORE command line interface.

Usage examples::

    python omega.py init
    python omega.py learn examples/demo_corpus.txt
    python omega.py ask "What does heat increase?"
    python omega.py math "solve x^2 - 5*x + 6 = 0"
    python omega.py invent --example sum_even_squares
    python omega.py harvest-skills
    python omega.py skill list
    python omega.py skill run factorial 5
    python omega.py train --steps 260
    python omega.py generate "Heat increases " --max-new-tokens 48
    python omega.py verify
    python omega.py demo
"""

from __future__ import annotations

import argparse
import os
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Windows consoles default to a legacy code page; force UTF-8 for Arabic output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # pragma: no cover - exotic stream wrappers
            pass

from omega_core.config import APP_NAME, VERSION  # noqa: E402
from omega_core.runtime.demo import load_example_tasks, run_demo  # noqa: E402
from omega_core.runtime.engine import BudgetExceeded, OmegaEngine  # noqa: E402
from omega_core.reasoning.math_solver import MathSolver  # noqa: E402
from omega_core.utils import human_bytes  # noqa: E402


# --------------------------------------------------------------------------- output helpers
def _json_dump(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _err(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)


def _print_status(st: dict[str, Any]) -> None:
    b = st["budget"]
    hg = st["hypergraph"]
    hb = st["hebbian"]
    bn = st["bitnet"]
    sk = st["skills"]
    lg = st["logic"]
    print(f"{st['name']} {st['version']}")
    print(f"home: {st['home']}")
    print(
        f"footprint: {b['used_human']} / {b['limit_human']} "
        f"({b['used_fraction'] * 100:.3f}% of limit, within_budget={b['within_budget']})"
    )
    print(
        f"hypergraph: nodes={hg['nodes']} edges={hg['edges']} documents={hg['documents']} "
        f"claims={hg['claims']} languages={hg['languages']}"
    )
    print(
        f"hebbian: observations={hb['observations']} tokens_seen={hb['tokens_seen']} "
        f"nonzero_weights={hb['nonzero_weights']} dim={hb['dim']}x{hb['dim']}"
    )
    print(
        f"bitnet: trained={bn['trained']} virtual_weights={bn['virtual_binary_weights']} "
        f"stored_sign_bits={bn['stored_sign_bits']} ratio={bn['fractal_compression_ratio']}x"
    )
    tm = bn.get("training_meta")
    if tm:
        print(
            f"  last train: steps={tm.get('steps')} best_step={tm.get('best_step')} "
            f"val_loss={tm.get('baseline_val_loss')}->{tm.get('final_val_loss')} "
            f"val_acc={tm.get('final_val_accuracy')} elapsed={tm.get('elapsed_s')}s"
        )
    print(f"skills: {sk['skills']}" + (f" {sk['names']}" if sk["skills"] else ""))
    print(f"logic: facts={lg['facts']} rules={lg['rules']} derived={lg['derived_facts']}")
    print(f"kernel: device={st['kernel']['device']} numba={st['kernel']['numba']}")
    print(f"loaded_from_disk: { {k: v for k, v in st['loaded_from_disk'].items() if v} or 'nothing yet'}")


def _print_math_result(res: dict[str, Any]) -> None:
    if not res.get("ok"):
        print(f"operation: {res.get('operation')}")
        print(f"input: {res.get('input')}")
        print(f"error: {res.get('error')}")
        return
    print(f"operation: {res.get('operation')}")
    print(f"input: {res.get('input')}")
    print(f"result: {res.get('result')}")
    if res.get("approx"):
        print(f"approx: {res.get('approx')}")
    print(f"verified: {res.get('verified')}")
    for step in res.get("steps") or []:
        print(f"  - {step}")


# --------------------------------------------------------------------------- engine commands
def cmd_init(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    saved = engine.save()
    if args.json:
        _json_dump({"home": str(engine.home), "saved": saved, "status": engine.status()})
        return 0
    _print_status(engine.status())
    print(f"initialized: {human_bytes(saved['total_bytes'])} written to {engine.home}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    st = engine.status()
    if args.json:
        _json_dump(st)
    else:
        _print_status(st)
    return 0


def cmd_learn(args: argparse.Namespace) -> int:
    if not args.files and args.text is None:
        _err("learn requires at least one FILE or --text")
        return 2
    engine = OmegaEngine(args.home)
    results: list[dict[str, Any]] = []
    for raw in args.files:
        title = args.title if (args.title and len(args.files) == 1 and args.text is None) else None
        results.append(engine.learn_file(raw, title=title, source=args.source))
    if args.text is not None:
        results.append(engine.learn_text(args.text, title=args.title or "", source=args.source))
    saved = None if args.no_save else engine.save()
    if args.json:
        _json_dump({"learned": results, "saved": saved})
        return 0
    for res in results:
        print(
            f"learned: {res['title']} (doc_id={res['doc_id']}, {res['chars']} chars, {res['tokens']} tokens, "
            f"lang={res['language']}, claims={res['claims_extracted']}, hebbian_updates={res['hebbian_updates']})"
        )
    if saved:
        print(f"saved: {human_bytes(saved['total_bytes'])} total ({human_bytes(saved['limit_bytes'])} limit)")
    else:
        print("not saved (--no-save); run 'omega.py learn' without --no-save or call save() to persist")
    return 0


def cmd_crawl(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    kwargs = dict(
        seeds=args.seeds or None,
        query=args.query,
        max_pages=args.max_pages,
        max_depth=args.max_depth,
        time_budget=args.time_budget,
        self_seed=not args.no_self_seed,
        self_seed_queries=args.self_seed_query or None,
        follow=not args.no_follow,
        save=not args.no_save,
        allow_private=args.allow_private,
        default_delay=args.delay,
        max_self_seeds=args.max_self_seeds,
        max_bytes=args.max_bytes,
        same_domain=args.same_domain,
    )
    report = asyncio.run(engine.crawl(**kwargs))
    if args.json:
        _json_dump(report)
        return 0
    print(
        f"crawl: fetched={report['pages_fetched']} skipped={report['pages_skipped']} "
        f"learned={len(report['learned'])} errors={len(report['errors'])} "
        f"bytes={report['bytes_fetched']} elapsed={report['elapsed_s']}s truncated={report['truncated']}"
    )
    for item in report["fetched"]:
        print(f"  + [{item['source']}] {item['title'][:90]} <{item['url']}> ({item['chars']} chars)")
    for item in report["skipped"][:10]:
        print(f"  - skipped {item.get('url')}: {item.get('reason')}")
    for item in report["errors"][:10]:
        print(f"  ! error {item}")
    for item in report["learn_errors"][:10]:
        print(f"  ! learn error {item}")
    if report.get("saved"):
        print(f"saved: {human_bytes(report['saved']['total_bytes'])} total")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    res = engine.ask(args.question, limit=args.limit, include_associations=not args.no_associations)
    if args.json:
        _json_dump(res)
        return 0
    print(f"Q: {res['question']}")
    print(f"A: {res['answer']}")
    print(f"mode={res['mode']} confidence={res['confidence']} scope={res['answer_scope']}")
    if res["claims"]:
        print("claims:")
        for c in res["claims"][:5]:
            print(f"  - {c['statement']} (confidence={c['confidence']}, score={c['score']})")
    if res["causal_chain"]:
        chain = " -> ".join(f"{s['label']} ({s['confidence']})" for s in res["causal_chain"][:6])
        print(f"causal chain from '{res['causal_root']}': {chain}")
    if res["skills_mentioned"]:
        print("skills mentioned: " + ", ".join(res["skills_mentioned"]))
    if res["associations"]:
        assoc = ", ".join(f"{a['token']} ({a['score']:.3f})" for a in res["associations"][:6])
        print(f"associations: {assoc}")
    for src in res["sources"][:3]:
        bits = [f"[{src.get('source') or 'source'}]", src.get("title") or "untitled"]
        if src.get("url"):
            bits.append(f"<{src['url']}>")
        print("source: " + " ".join(bits))
    return 0


# --------------------------------------------------------------------------- math
def _math_query(args: argparse.Namespace) -> str:
    return " ".join(args.text).strip()


def cmd_math(args: argparse.Namespace) -> int:
    solver = MathSolver()
    res = solver.solve(_math_query(args))
    if args.json:
        _json_dump(res)
    else:
        _print_math_result(res)
    return 0 if res.get("ok") else 1


def cmd_diff(args: argparse.Namespace) -> int:
    solver = MathSolver()
    query = f"diff {args.expression}" + (f" for {args.var}" if args.var else "")
    if args.order > 1:
        query += f" order {args.order}"
    res = solver.solve(query)
    if args.json:
        _json_dump(res)
    else:
        _print_math_result(res)
    return 0 if res.get("ok") else 1


def cmd_integrate(args: argparse.Namespace) -> int:
    solver = MathSolver()
    query = f"integrate {args.expression}"
    if args.var:
        query += f" for {args.var}"
    if args.lower is not None or args.upper is not None:
        if args.lower is None or args.upper is None:
            _err("integrate needs both --lower and --upper for a definite integral")
            return 2
        query += f" from {args.lower} to {args.upper}"
    res = solver.solve(query)
    if args.json:
        _json_dump(res)
    else:
        _print_math_result(res)
    return 0 if res.get("ok") else 1


# --------------------------------------------------------------------------- logic
def cmd_logic(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    action = args.logic_action
    if action == "fact":
        res = engine.logic_add_fact(args.prop, confidence=args.confidence)
        payload: Any = res
        text = f"fact added: {res['added']} (facts={res['facts']})"
        rc = 0
    elif action == "rule":
        res = engine.logic_add_rule(args.text, confidence=args.confidence)
        payload = res
        rule = res["rule"]
        text = (
            f"rule added: {' & '.join(rule['antecedents'])} -> {rule['consequent']} "
            f"(rules={res['rules']})"
        )
        rc = 0
    elif action == "load":
        res = engine.logic_add_file(args.path)
        payload = res
        text = (
            f"loaded {res['file']}: +{res['facts_added']} facts, +{res['rules_added']} rules "
            f"(total facts={res['facts']} rules={res['rules']})"
        )
        rc = 0
    elif action == "query":
        res = engine.logic_query(args.goal)
        payload = res
        if res["proved"]:
            lines = [f"proved: {res['goal']} (confidence={res['confidence']})"]
            lines.extend(f"  - {step}" for step in res["proof"])
            text = "\n".join(lines)
            rc = 0
        else:
            text = f"not proved: {res['goal']} (known facts={res['fact_count']})"
            rc = 0
    elif action == "list":
        res = engine.logic_list()
        payload = res
        lines = [f"facts ({len(res['facts'])}):"]
        for f in res["facts"]:
            tag = "derived" if f["derived"] else f.get("source", "given")
            lines.append(f"  - {f['prop']} (confidence={f['confidence']}, {tag})")
        lines.append(f"rules ({len(res['rules'])}):")
        for r in res["rules"]:
            lines.append(f"  - {' & '.join(r['antecedents'])} -> {r['consequent']} (confidence={r['confidence']})")
        text = "\n".join(lines)
        rc = 0
    elif action == "reset":
        res = engine.logic_reset()
        payload = res
        text = "logic store reset"
        rc = 0
    else:  # pragma: no cover - argparse enforces choices
        _err(f"unknown logic action: {action}")
        return 2
    if args.json:
        _json_dump(payload)
    else:
        print(text)
    return rc


# --------------------------------------------------------------------------- invention & skills
def _find_example_task(name: str) -> dict[str, Any]:
    tasks = load_example_tasks()
    for task in tasks:
        if task.get("name") == name:
            return task
    lowered = name.lower()
    for task in tasks:
        if str(task.get("name", "")).lower() == lowered:
            return task
    available = ", ".join(str(t.get("name")) for t in tasks)
    raise ValueError(f"unknown example task {name!r}; available: {available}")


def cmd_invent(args: argparse.Namespace) -> int:
    if args.list_examples:
        for task in load_example_tasks():
            print(f"{task.get('name')}: {task.get('description', '')}")
        return 0
    if args.task_json:
        spec = json.loads(args.task_json)
    elif args.task_file:
        path = Path(args.task_file)
        if not path.exists():
            _err(f"task file not found: {path}")
            return 1
        spec = json.loads(path.read_text(encoding="utf-8-sig"))
    elif args.example:
        spec = _find_example_task(args.example)
    else:
        _err("invent needs one of --example NAME, --task-file FILE, --task-json JSON (or --list-examples)")
        return 2
    if not isinstance(spec, dict):
        _err("task specification must be a JSON object")
        return 2

    engine = OmegaEngine(args.home)
    res = engine.invent(
        spec, register=not args.no_register, timeout=args.timeout,
        max_probes=args.max_probes, save=not (args.no_save or args.no_register),
    )
    if args.json:
        _json_dump(res)
        return 0 if res["status"] == "success" else 1

    print(f"status: {res['status']}")
    print(f"elapsed: {res['elapsed_s']}s  candidates_tested={len(res['candidates'])}")
    selected = res.get("selected")
    if selected:
        cand = selected["candidate"]
        ver = selected["verification"]
        print(f"selected expression: {cand['expression']}")
        print(f"complexity: {cand['complexity']}  strategy: {cand['strategy']}")
        print(
            f"bounded verification: passed={ver['passed']} score={ver['score']} "
            f"examples={ver['examples']['passed']}/{ver['examples']['total']} "
            f"kind={ver['verification_kind']}"
        )
        print("code:")
        for line in cand["code"].splitlines():
            print(f"  {line}")
    skill = res.get("skill")
    if skill:
        print(f"installed skill: {skill['name']} v{skill['version']} (source={skill['source']})")
    for note in res.get("notes") or []:
        print(f"note: {note}")
    return 0 if res["status"] == "success" else 1


def cmd_harvest_skills(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    report = engine.harvest_skills(
        limit=args.limit, timeout=args.timeout, max_probes=args.max_probes,
        save=not getattr(args, "no_save", False),
    )
    if getattr(args, "json", False):
        _json_dump(report)
        return 0
    extracted = report.get("extracted") or {}
    print(
        f"harvest-skills: ok={report.get('ok')} installed={report.get('count', 0)} "
        f"available={report.get('available_count', 0)} attempted={report.get('attempted_count', 0)} "
        f"failed={len(report.get('failed') or [])} "
        f"skipped_existing={len(report.get('skipped_existing') or [])} "
        f"elapsed={report.get('elapsed_s')}s"
    )
    print(
        f"extracted: functions={len(extracted.get('functions') or [])} "
        f"algorithms={len(extracted.get('algorithms') or [])} "
        f"code_patterns={extracted.get('code_patterns', 0)} "
        f"documents_scanned={extracted.get('documents_scanned', 0)}"
    )
    if report.get("installed"):
        print("installed: " + ", ".join(report["installed"]))
    if report.get("skipped_existing"):
        print("already installed: " + ", ".join(report["skipped_existing"]))
    for fail in (report.get("failed") or [])[:10]:
        print(f"  ! {fail.get('name')}: {fail.get('status')}")
    hb = report.get("homeostasis") or {}
    if hb.get("ok"):
        print(
            f"hebbian homeostasis: density {float(hb.get('density_before', 0.0)):.4f} -> "
            f"{float(hb.get('density_after', 0.0)):.4f} pruned={hb.get('pruned', 0)}"
        )
    if report.get("saved"):
        saved = report["saved"]
        print(f"saved: {human_bytes(saved['total_bytes'])} total ({human_bytes(saved['limit_bytes'])} limit)")
    return 0


def cmd_skill(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    action = args.skill_action
    if action == "list":
        records = engine.skills.list()
        if args.json:
            _json_dump(records)
            return 0
        if not records:
            print("no skills installed yet; run 'omega.py invent --example sum_even_squares'")
            return 0
        for rec in records:
            print(
                f"{rec['name']} v{rec['version']}  uses={rec.get('uses', 0)}  "
                f"signature={rec.get('signature')}  score={(rec.get('verification') or {}).get('score')}"
            )
            if rec.get("description"):
                print(f"    {rec['description']}")
        return 0
    if action == "show":
        rec = engine.skills.get(args.name)
        if rec is None:
            _err(f"skill not found: {args.name}")
            return 1
        code = engine.skills.load_code(args.name) or ""
        if args.json:
            _json_dump({"record": rec, "code": code})
            return 0
        for key, value in rec.items():
            if key == "verification" and isinstance(value, dict):
                print(f"verification: passed={value.get('passed')} score={value.get('score')} kind={value.get('kind')}")
                print(f"  examples={value.get('examples')} checks={value.get('checks')}")
                print(f"  properties={value.get('properties')} probes={value.get('probes_total')}")
            else:
                print(f"{key}: {value}")
        print("code:")
        for line in code.splitlines():
            print(f"  {line}")
        return 0
    if action == "run":
        parsed_args = [a if args.raw else _parse_cli_value(a) for a in args.args]
        res = engine.run_skill(args.name, list(parsed_args))
        saved = None
        if res.get("ok"):
            try:
                saved = engine.save()
            except BudgetExceeded:
                saved = None
        payload = {"skill": args.name, "args": list(parsed_args), **res}
        if saved:
            payload["saved_total_bytes"] = saved["total_bytes"]
        if args.json:
            _json_dump(payload)
        elif res.get("ok"):
            rendered = ", ".join(repr(a) for a in parsed_args)
            print(f"{args.name}({rendered}) = {res.get('value')!r}")
        else:
            _err(f"skill {args.name} failed: {res.get('error')}")
        return 0 if res.get("ok") else 1
    _err(f"unknown skill action: {action}")  # pragma: no cover
    return 2


def _parse_cli_value(token: str) -> Any:
    """Interpret a CLI token as JSON when possible, otherwise keep it as text."""
    try:
        return json.loads(token)
    except (ValueError, TypeError):
        return token


# --------------------------------------------------------------------------- BitNet LM
def cmd_train(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    history: list[dict[str, Any]] = []

    def progress(entry: dict[str, Any]) -> None:
        history.append(entry)
        if not args.json and not args.quiet:
            print(
                f"  step {entry['step']}: train_loss={entry.get('train_loss')} "
                f"val_loss={entry['val_loss']} val_acc={entry['val_accuracy']} elapsed={entry.get('elapsed_s')}s",
                file=sys.stderr,
            )

    report = engine.train_lm(
        text=args.text, files=args.file or None, steps=args.steps, batch_size=args.batch_size,
        lr=args.lr, eval_every=args.eval_every, seed=args.seed, val_fraction=args.val_fraction,
        max_bytes=args.max_bytes, fresh=not args.no_fresh, progress=progress,
    )
    saved = None if args.no_save else engine.save()
    payload = {
        "corpus_bytes": report["corpus_bytes"], "corpus_chars": report["corpus_chars"],
        "sources": report["sources"], "baseline": report["baseline"], "final": report["final"],
        "best_step": report["best_step"], "training_meta": report["training_meta"],
        "history": history, "model": report["model"], "saved": saved,
    }
    if args.json:
        _json_dump(payload)
        return 0
    b, f, tm = report["baseline"], report["final"], report["training_meta"]
    print(f"corpus: {report['corpus_bytes']} bytes from {', '.join(report['sources'])}")
    print(
        f"val_loss: {b['val_loss']:.4f} -> {f['val_loss']:.4f} nats "
        f"({b['val_bpb']:.4f} -> {f['val_bpb']:.4f} bpb)"
    )
    print(f"val_accuracy: {b['val_accuracy']:.4f} -> {f['val_accuracy']:.4f}")
    print(f"best_step={report['best_step']} steps={tm['steps']} elapsed={tm['elapsed_s']}s")
    model = report["model"]
    print(
        f"model: virtual_weights={model['virtual_binary_weights']} stored_sign_bits={model['stored_sign_bits']} "
        f"ratio={model['fractal_compression_ratio']}x checkpoint={model['checkpoint_bytes']} bytes"
    )
    if saved:
        print(f"saved: {human_bytes(saved['total_bytes'])} total ({human_bytes(saved['limit_bytes'])} limit)")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    prompt = " ".join(args.prompt) if args.prompt else ""
    res = engine.generate(
        prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_k=args.top_k, seed=args.seed, repetition_penalty=args.repetition_penalty,
    )
    if args.json:
        _json_dump(res)
        return 0
    if not res["trained"]:
        print("note: the BitNet model is untrained; output is random. Run 'omega.py train' first.", file=sys.stderr)
    print(res["text"])
    return 0


# --------------------------------------------------------------------------- metrics
def cmd_bench(args: argparse.Namespace) -> int:
    # Benchmarking is read-only: without an explicit --home use a throwaway home
    # so a fresh checkout is not polluted with ./omega_data.
    if args.home:
        report = OmegaEngine(args.home).bench(rows=args.rows, cols=args.cols, iterations=args.iterations)
    else:
        with tempfile.TemporaryDirectory(prefix="omega_bench_") as tmp:
            report = OmegaEngine(tmp).bench(rows=args.rows, cols=args.cols, iterations=args.iterations)
    if args.json:
        _json_dump(report)
        return 0
    k = report["kernel"]
    print(
        f"XNOR-popcount kernel: rows={k['rows']} cols={k['cols']} iterations={k['iterations']} "
        f"elapsed={k['elapsed_s']}s effective={k['effective_gops']} GOP/s "
        f"({k['gbytes_per_s']} GB/s packed) numba={k['numba']} verified={k['verified']} "
        f"max_abs_diff_vs_numpy={k['max_abs_diff_vs_numpy']}"
    )
    print(f"platform: {report['platform']}  python={report['python']} numpy={report['numpy']} cpus={report['cpu_count']}")
    bn = report["bitnet"]
    print(
        f"bitnet: context={bn['context']} embed_bits={bn['embed_bits']} hidden={bn['hidden']} "
        f"layers={bn['layers']} vocab={bn['vocab']} in_dim={bn['in_dim']} "
        f"virtual_weights={bn['virtual_binary_weights']} stored_sign_bits={bn['stored_sign_bits']} "
        f"ratio={bn['fractal_compression_ratio']}x"
    )
    print(f"footprint: {human_bytes(report['footprint_bytes'])} / {human_bytes(report['limit_bytes'])}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    engine = OmegaEngine(args.home)
    report = engine.verify()
    if args.json:
        _json_dump(report)
    else:
        for check in report["checks"]:
            mark = "PASS" if check["passed"] else "FAIL"
            print(f"[{mark}] {check['name']}: {check['detail']}")
        counts = report["counts"]
        print(
            f"verify: passed={report['passed']} "
            f"({sum(1 for c in report['checks'] if c['passed'])}/{len(report['checks'])} checks) "
            f"documents={counts['documents']} claims={counts['claims']} skills={counts['skills']} "
            f"hebbian_observations={counts['hebbian_observations']} bitnet_trained={counts['bitnet_trained']}"
        )
    return 0 if report["passed"] else 1


def cmd_demo(args: argparse.Namespace) -> int:
    report = run_demo(
        workdir=args.workdir, live=args.live, steps=args.steps,
        task_limit=args.task_limit, timeout_each=args.timeout_each,
    )
    if args.json:
        _json_dump(report)
        return 0 if report["ok"] else 1
    print(f"{APP_NAME} demo  (live={args.live}, steps={args.steps}, home={report['home']})")
    for i, step in enumerate(report["steps"], 1):
        print(f"{i:2d}. {step['step']}: {step['summary']}")
    status = report["status"]
    print(f"footprint after demo: {status['budget']['used_human']} / {status['budget']['limit_human']}")
    print(f"demo ok={report['ok']} elapsed={report['elapsed_s']}s")
    return 0 if report["ok"] else 1


def cmd_version(args: argparse.Namespace) -> int:
    if args.json:
        _json_dump({"name": APP_NAME, "version": VERSION})
    else:
        print(f"{APP_NAME} {VERSION}")
    return 0


# --------------------------------------------------------------------------- parser

def cmd_night_devour(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    from omega_core.swarm.nightly_devourer import NightlyDevourerDaemon
    daemon = NightlyDevourerDaemon(engine, hours=args.hours, checkpoint_mins=args.checkpoint_mins,
                                   wiki_base_url=getattr(args, "wiki_base_url", None))
    def on_progress(info):
        if not getattr(args, "json", False):
            err = info.get("last_error")
            err_part = f" last_error={err!r}" if err else ""
            print(f"[night] run={info.get('run')} topic={info.get('topic')!r} lang={info.get('lang')} fetched={info.get('fetched',0)} docs_total={info.get('learned_docs')} errors={info.get('errors')} source={info.get('source','')}{err_part}")
    try:
        result = daemon.run(max_hours=args.hours, max_runs=getattr(args, "max_runs", None), on_progress=on_progress)
    except KeyboardInterrupt:
        saved = None
        save_err = None
        try:
            saved = engine.save()
        except Exception as exc:
            save_err = str(exc)
        msg = {"ok": False, "interrupted": True, "saved": saved, "save_error": save_err}
        if getattr(args, "json", False):
            _json_dump(msg)
        else:
            print(f"night-devour: interrupted; saved={bool(saved)} save_error={save_err}")
        return 130
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        print(f"night-devour: runs={result.get('runs')} docs={result.get('learned_docs')} checkpoints={result.get('checkpoint_count')} errors={len(result.get('errors',[]))}")
    return 0


def cmd_write_article(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    result = engine.write_article(args.topic, lang=args.lang, style=args.style, max_paragraphs=args.max_paragraphs)
    if not args.no_save:
        engine.save()
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        print(result.get("text", ""))
    return 0


def cmd_deep_ask(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    result = engine.deep_ask(args.question, save=not args.no_save)
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        syn = result.get("synthesis", {})
        print(syn.get("answer") or "")
    return 0


def cmd_dissect_site(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    result = engine.dissect_site(args.url, learn=not args.no_learn, install_skills=not args.no_install_skills, max_assets=args.max_assets)
    if not args.no_save:
        engine.save()
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        print(json.dumps({"ok": result.get("ok"), "url": result.get("url"), "stats": result.get("stats"), "stored": result.get("stored"), "error": result.get("error")}, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 2


def cmd_ui(args: argparse.Namespace) -> int:
    import uvicorn
    from omega_core.runtime.web_ui import create_app
    app = create_app(getattr(args, "home", None))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0

def cmd_learn_lang(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    text = args.text
    if not text:
        if not args.path:
            _err("learn-lang needs a path or --text")
            return 1
        p = Path(args.path)
        if not p.exists():
            _err(f"file not found: {p}")
            return 1
        result = engine.learn_language_file(p, lang=args.lang, topic=args.topic, title=args.title or p.name, save=not args.no_save)
    else:
        result = engine.learn_language_text(text, lang=args.lang, topic=args.topic, title=args.title or "inline", save=not args.no_save)
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        print(f"language learned: lang={result.get('lang')} vocab={result.get('vocab')} aligned={result.get('aligned', 0)}")
        if result.get("saved"):
            print(f"saved: {result['saved']['total_bytes']} bytes")
    return 0


def cmd_devour_repo(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    result = engine.devour_repo(args.source, max_files=args.max_files, max_file_bytes=args.max_file_bytes, save=not args.no_save)
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        print(f"repo devoured: files={result.get('files_scanned')} skills_installed={result.get('skills_installed')} patterns={result.get('patterns_recorded')} docs={result.get('documents')}")
        if result.get("errors"):
            print(f"errors: {len(result['errors'])}")
    return 0


def cmd_auto_learn(args: argparse.Namespace) -> int:
    engine = OmegaEngine(getattr(args, "home", None))
    result = engine.auto_learn(topics=args.topics, languages=args.languages, max_runs=args.max_runs,
                               pages_per_run=args.pages_per_run, include_langlinks=not args.no_langlinks,
                               wiki_base_url=args.wiki_base_url, save=not args.no_save)
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        print(f"auto-learn: runs={result.get('runs_count', 0)} topics={len(result.get('topics_seen', []))} langs={len(result.get('languages_seen', []))}")
    return 0


def cmd_build_project(args: argparse.Namespace) -> int:
    spec = None
    if args.spec:
        s = args.spec
        if s.startswith("@"):
            spec = json.loads(Path(s[1:]).read_text(encoding="utf-8"))
        else:
            spec = json.loads(s)
    prompt = getattr(args, "prompt", None)
    # per spec: no --home => use ProjectArchitect directly without creating omega_data
    home = getattr(args, "home", None)
    if not home:
        from omega_core.reasoning.project_architect import ProjectArchitect
        spec2 = dict(spec or {})
        if prompt:
            spec2["prompt"] = prompt
        result = ProjectArchitect().build(args.project_type, out_dir=args.out_dir, name=args.name, spec=spec2)
    else:
        engine = OmegaEngine(getattr(args, "home", None))
        result = engine.build_project(args.project_type, out_dir=args.out_dir, name=args.name, spec=spec, save=not args.no_save, prompt=prompt)
    if getattr(args, "json", False):
        _json_dump(result)
    else:
        scan = result.get("scan", {})
        print(f"project built: {result.get('name')} files={result.get('file_count')} bytes={result.get('total_bytes')} ok={result.get('ok')}")
        print(f"scan: high={scan.get('summary',{}).get('high',0)} medium={scan.get('summary',{}).get('medium',0)} verification={result.get('verification_kind')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", default=argparse.SUPPRESS,
                        help="engine home directory (default: ./omega_data or $OMEGA_HOME)")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="emit machine-readable JSON")

    parser = argparse.ArgumentParser(
        prog="omega.py",
        description="OMEGA-SINGULARITY CORE: compact CPU-only neuro-symbolic reasoning stack.",
        epilog="All state lives in --home (default ./omega_data) and is capped at 1 GiB.",
    )
    parser.add_argument("--home", default=None,
                        help="engine home directory (default: ./omega_data or $OMEGA_HOME)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {VERSION}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("init", parents=[common], help="initialize an empty engine home")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("status", parents=[common], help="show engine state and footprint")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("learn", parents=[common], help="learn text files and/or --text into memory")
    p.add_argument("files", nargs="*", metavar="FILE", help="UTF-8 text/markdown files to learn")
    p.add_argument("--text", default=None, help="literal text to learn")
    p.add_argument("--title", default=None, help="document title")
    p.add_argument("--source", default="file", help="source label (default: file)")
    p.add_argument("--no-save", action="store_true", help="do not persist after learning")
    p.set_defaults(func=cmd_learn)

    p = sub.add_parser("crawl", parents=[common], help="polite robots-aware crawl + learn + save")
    p.add_argument("seeds", nargs="*", metavar="URL", help="seed URLs")
    p.add_argument("--query", default=None, help="arXiv query used to discover seed papers")
    p.add_argument("--self-seed-query", action="append", default=[],
                   help="self-seed keyword query (repeatable, used when the frontier is empty)")
    p.add_argument("--max-pages", type=int, default=5)
    p.add_argument("--max-depth", type=int, default=1)
    p.add_argument("--time-budget", type=float, default=30.0)
    p.add_argument("--delay", type=float, default=1.0, help="per-host politeness delay in seconds")
    p.add_argument("--max-bytes", type=int, default=1_500_000, help="max response bytes per page")
    p.add_argument("--max-self-seeds", type=int, default=1)
    p.add_argument("--no-self-seed", action="store_true", help="disable keyword self-seeding")
    p.add_argument("--no-follow", action="store_true", help="do not follow links from fetched pages")
    p.add_argument("--same-domain", action="store_true", help="restrict link following to the page's site")
    p.add_argument("--allow-private", action="store_true",
                   help="permit private/loopback hosts (tests only; blocks SSRF by default)")
    p.add_argument("--no-save", action="store_true", help="do not persist learned documents")
    p.set_defaults(func=cmd_crawl)

    p = sub.add_parser("ask", parents=[common], help="grounded question answering over memory")
    p.add_argument("question", help="question in English or Arabic")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--no-associations", action="store_true", help="skip Hebbian association recall")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("math", parents=[common], help="symbolic math (solve/diff/integrate/simplify/...)")
    p.add_argument("text", nargs="+", help="math instruction, e.g. \"solve x^2 - 5*x + 6 = 0\"")
    p.set_defaults(func=cmd_math)

    p = sub.add_parser("diff", parents=[common], help="differentiate an expression")
    p.add_argument("expression", help="expression in x (and other symbols)")
    p.add_argument("--var", default=None, help="differentiation variable (default: inferred)")
    p.add_argument("--order", type=int, default=1, help="derivative order")
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("integrate", parents=[common], help="indefinite or definite integral")
    p.add_argument("expression")
    p.add_argument("--var", default=None, help="integration variable (default: inferred)")
    p.add_argument("--lower", default=None, help="definite integral lower limit")
    p.add_argument("--upper", default=None, help="definite integral upper limit")
    p.set_defaults(func=cmd_integrate)

    p = sub.add_parser("logic", parents=[common], help="Horn-clause logic with proof traces")
    logic_sub = p.add_subparsers(dest="logic_action", metavar="<action>", required=True)
    q = logic_sub.add_parser("fact", parents=[common], help="assert a fact")
    q.add_argument("prop")
    q.add_argument("--confidence", type=float, default=1.0)
    q = logic_sub.add_parser("rule", parents=[common], help="add a rule, e.g. \"rain & cold -> slippery\"")
    q.add_argument("text")
    q.add_argument("--confidence", type=float, default=1.0)
    q = logic_sub.add_parser("load", parents=[common], help="load facts/rules from a text file")
    q.add_argument("path")
    q = logic_sub.add_parser("query", parents=[common], help="prove a goal and print its proof")
    q.add_argument("goal")
    q = logic_sub.add_parser("list", parents=[common], help="list facts and rules")
    q = logic_sub.add_parser("reset", parents=[common], help="clear facts and rules")
    p.set_defaults(func=cmd_logic)

    p = sub.add_parser("invent", parents=[common],
                       help="synthesize a program from examples/invariants, verify (bounded), install as skill")
    p.add_argument("--example", default=None, help="name of a task from examples/synthesis_tasks.json")
    p.add_argument("--list-examples", action="store_true", help="list available example tasks")
    p.add_argument("--task-file", default=None, help="JSON file with a task specification")
    p.add_argument("--task-json", default=None, help="inline JSON task specification")
    p.add_argument("--timeout", type=float, default=5.0, help="per-sandbox-run timeout in seconds")
    p.add_argument("--max-probes", type=int, default=16, help="max adversarial probes per candidate")
    p.add_argument("--no-register", action="store_true", help="verify but do not install a skill")
    p.add_argument("--no-save", action="store_true", help="do not persist after a successful invention")
    p.set_defaults(func=cmd_invent)

    p = sub.add_parser("harvest-skills", parents=[common],
                       help="harvest software functions/algorithms and synthesize verified skills")
    p.add_argument("--limit", type=int, default=12, help="max new skills to synthesize and install")
    p.add_argument("--max-probes", type=int, default=6, help="max adversarial probes per candidate")
    p.add_argument("--timeout", type=float, default=3.0, help="per-sandbox-run timeout in seconds")
    p.add_argument("--no-save", action="store_true", help="do not persist engine state")
    p.set_defaults(func=cmd_harvest_skills)

    # learn-lang
    p_learn_lang = sub.add_parser("learn-lang", parents=[common], help="Learn a language from raw text/file (no hardcoded grammar)")
    p_learn_lang.add_argument("path", nargs="?", help="Text file path (omit with --text)")
    p_learn_lang.add_argument("--text", help="Inline text to learn")
    p_learn_lang.add_argument("--lang", help="Language hint/code (e.g. en, ar, zh)")
    p_learn_lang.add_argument("--topic", help="Topic label used for cross-lingual alignment")
    p_learn_lang.add_argument("--title", default="", help="Optional title")
    p_learn_lang.add_argument("--no-save", action="store_true", help="Do not persist")

    # devour-repo
    p_devour_repo = sub.add_parser("devour-repo", parents=[common], help="Ingest local/GitHub repo into skills/patterns/memory")
    p_devour_repo.add_argument("source", help="Local directory/file or GitHub repo URL")
    p_devour_repo.add_argument("--max-files", type=int, default=200)
    p_devour_repo.add_argument("--max-file-bytes", type=int, default=200000)
    p_devour_repo.add_argument("--no-save", action="store_true", help="Do not persist")

    # auto-learn
    p_auto = sub.add_parser("auto-learn", parents=[common], help="Autonomous curiosity loop: Wikipedia/topics/languages")
    p_auto.add_argument("--topics", nargs="*", default=None, help="Seed topics")
    p_auto.add_argument("--languages", nargs="*", default=None, help="Seed languages (e.g. en ar zh)")
    p_auto.add_argument("--max-runs", type=int, default=1)
    p_auto.add_argument("--pages-per-run", type=int, default=2)
    p_auto.add_argument("--no-langlinks", action="store_true")
    p_auto.add_argument("--wiki-base-url", default=None, help="Optional Wikipedia base URL / mock server")
    p_auto.add_argument("--no-save", action="store_true", help="Do not persist")

    # build-project
    p_build = sub.add_parser("build-project", parents=[common], help="Build a multi-file project (finance audit etc.)")
    p_build.add_argument("project_type", nargs="?", default="finance_audit")
    p_build.add_argument("--out", dest="out_dir", required=True, help="Output directory")
    p_build.add_argument("--name", default=None, help="Project name")
    p_build.add_argument("--spec", default=None, help="JSON spec string or @path.json")
    p_build.add_argument("--prompt", default=None, help="Free-form project description for compositional custom build")
    p_build.add_argument("--no-save", action="store_true", help="Do not persist engine state")

    # night-devour
    p_night = sub.add_parser("night-devour", parents=[common], help="Run nightly devourer daemon (long-running, checkpointed)")
    p_night.add_argument("--hours", type=float, default=12.0)
    p_night.add_argument("--checkpoint-mins", type=float, default=5.0)
    p_night.add_argument("--max-runs", type=int, default=None)
    p_night.add_argument("--wiki-base-url", default=None)

    # write-article
    p_article = sub.add_parser("write-article", parents=[common], help="Write a multi-paragraph article from learned memory")
    p_article.add_argument("--topic", required=True)
    p_article.add_argument("--style", default="formal", choices=["formal", "egyptian", "technical"])
    p_article.add_argument("--lang", default=None, help="Language code (e.g. en, ar, zh). Auto-detected from topic when omitted.")
    p_article.add_argument("--max-paragraphs", type=int, default=4)
    p_article.add_argument("--no-save", action="store_true")

    # deep-ask
    p_deep = sub.add_parser("deep-ask", parents=[common], help="System-2 deep reasoning (decompose/evidence/critic/synthesize)")
    p_deep.add_argument("question")
    p_deep.add_argument("--no-save", action="store_true", help="Do not persist engine state")

    # dissect-site
    p_dissect = sub.add_parser("dissect-site", parents=[common], help="Dissect a website into design/code/API/knowledge layers")
    p_dissect.add_argument("--url", required=True)
    p_dissect.add_argument("--max-assets", type=int, default=8)
    p_dissect.add_argument("--no-learn", action="store_true")
    p_dissect.add_argument("--no-install-skills", action="store_true")
    p_dissect.add_argument("--no-save", action="store_true")

    # ui
    p_ui = sub.add_parser("ui", parents=[common], help="Launch local web UI (FastAPI)")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8000)

    p_learn_lang.set_defaults(func=cmd_learn_lang)
    p_devour_repo.set_defaults(func=cmd_devour_repo)
    p_auto.set_defaults(func=cmd_auto_learn)
    p_build.set_defaults(func=cmd_build_project)
    p_night.set_defaults(func=cmd_night_devour)
    p_article.set_defaults(func=cmd_write_article)
    p_deep.set_defaults(func=cmd_deep_ask)
    p_dissect.set_defaults(func=cmd_dissect_site)
    p_ui.set_defaults(func=cmd_ui)

    p = sub.add_parser("skill", parents=[common], help="list/show/run permanently installed skills")
    skill_sub = p.add_subparsers(dest="skill_action", metavar="<action>", required=True)
    q = skill_sub.add_parser("list", parents=[common], help="list installed skills")
    q = skill_sub.add_parser("show", parents=[common], help="show a skill record and its code")
    q.add_argument("name")
    q = skill_sub.add_parser("run", parents=[common], help="execute a skill in the sandbox")
    q.add_argument("name")
    q.add_argument("args", nargs="*", help="arguments; parsed as JSON when possible (e.g. 5 '[1,2,3]')")
    q.add_argument("--raw", action="store_true", help="treat every argument as a raw string")
    p.set_defaults(func=cmd_skill)

    p = sub.add_parser("train", parents=[common], help="train the FractalBitNet byte LM from scratch (CPU)")
    p.add_argument("--file", action="append", default=[], help="corpus file (repeatable)")
    p.add_argument("--text", default=None, help="literal training corpus")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--max-bytes", type=int, default=200_000)
    p.add_argument("--no-fresh", action="store_true", help="continue from an existing trained model")
    p.add_argument("--no-save", action="store_true", help="do not persist the trained model")
    p.add_argument("--quiet", action="store_true", help="suppress progress output")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("generate", parents=[common], help="sample text from the FractalBitNet LM")
    p.add_argument("prompt", nargs="*", help="prompt text")
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("bench", parents=[common], help="benchmark the 1-bit XNOR-popcount kernel")
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--cols", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=50)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("verify", parents=[common],
                       help="artifact integrity invariants (round-trips, kernel equivalence, sandbox, skills)")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("demo", parents=[common], help="self-contained end-to-end demo in a temporary home")
    p.add_argument("--live", action="store_true", help="also run a small live arXiv crawl")
    p.add_argument("--steps", type=int, default=260, help="BitNet training steps in the demo")
    p.add_argument("--task-limit", type=int, default=3, help="number of invention tasks to run")
    p.add_argument("--timeout-each", type=float, default=5.0)
    p.add_argument("--workdir", default=None, help="use this directory instead of a temporary home")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("version", parents=[common], help="print version")
    p.set_defaults(func=cmd_version)

    return parser


def _configure_utf8_output() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleOutputCP(65001)
            kernel32.SetConsoleCP(65001)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        _err("interrupted")
        return 130
    except (BudgetExceeded, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        _err(str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _err(f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
