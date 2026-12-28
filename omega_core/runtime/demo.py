"""Self-contained end-to-end demonstration of OMEGA-SINGULARITY CORE.

Runs in a temporary directory by default so the demo never pollutes the user's
persistent ``omega_data`` home.  Every reported number is measured live on the
current CPU; nothing is cached from previous sessions.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT
from .engine import OmegaEngine


def load_example_tasks() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "examples" / "synthesis_tasks.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        tasks = data.get("tasks", [])
    else:
        tasks = data
    if not isinstance(tasks, list):
        raise ValueError("examples/synthesis_tasks.json has an unexpected format")
    return list(tasks)


def run_demo(workdir: str | Path | None = None, live: bool = False, steps: int = 260,
             task_limit: int = 3, timeout_each: float = 5.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    steps_report: list[dict[str, Any]] = []

    def note(name: str, summary: str, **details: Any) -> None:
        steps_report.append({"step": name, "summary": summary, **details})

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if workdir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="omega_demo_")
        home = Path(tmp_ctx.name)
        home_label = "temporary directory"
    else:
        home = Path(workdir)
        home.mkdir(parents=True, exist_ok=True)
        home_label = str(home)
    try:
        engine = OmegaEngine(home)

        # 1. XNOR-popcount kernel.
        bench = engine.bench(rows=2048, cols=2048, iterations=20)
        kernel = bench["kernel"]
        note("xnor_kernel", f"{kernel['effective_gops']} effective GOP/s, {kernel['gbytes_per_s']} GB/s, "
                            f"verified={kernel['verified']}, numba={kernel['numba']}", **kernel)

        # 2. Learn demo corpus.
        corpus = (PROJECT_ROOT / "examples" / "demo_corpus.txt").read_text(encoding="utf-8")
        learn = engine.learn_text(corpus, title="Omega Demo Corpus", source="demo")
        note("learn_corpus", f"{learn['chars']} chars, {learn['tokens']} tokens, "
                             f"{learn['claims_extracted']} causal/taxonomic claims, "
                             f"{learn['hebbian_updates']} Hebbian windows", **learn)
        saved = engine.save()
        note("persist", f"{saved['total_bytes']} bytes on disk (limit {saved['limit_bytes']} bytes)",
             **{k: saved[k] for k in ("hypergraph_bytes", "hebbian_bytes", "bitnet_bytes", "total_bytes")})

        # 3. Grounded questions in English and Arabic.
        qa_en = engine.ask("What does heat increase?")
        qa_ar = engine.ask("ماذا يحسن النوم؟")
        note("ask_english", qa_en["answer"],
             mode=qa_en["mode"], confidence=qa_en["confidence"],
             top_claims=[c["statement"] for c in qa_en["claims"][:3]],
             causal_chain=[s["label"] for s in qa_en["causal_chain"][:4]],
             associations=[a["token"] for a in qa_en["associations"][:6]])
        note("ask_arabic", qa_ar["answer"],
             mode=qa_ar["mode"], confidence=qa_ar["confidence"],
             top_claims=[c["statement"] for c in qa_ar["claims"][:3]],
             causal_chain=[s["label"] for s in qa_ar["causal_chain"][:4]],
             associations=[a["token"] for a in qa_ar["associations"][:6]])

        # 4. Symbolic math.
        m1 = engine.solve_math("solve x^2 - 5*x + 6 = 0")
        m2 = engine.solve_math("diff sin(x) * x^2 for x")
        m3 = engine.solve_math("integrate x^2 for x from 0 to 1")
        m_ok = all(m.get("ok") and m.get("verified") for m in (m1, m2, m3))
        note("symbolic_math", " | ".join(f"{m['operation']}: {m.get('result')}" for m in (m1, m2, m3)),
             checks=[{k: m.get(k) for k in ("operation", "input", "result", "verified")} for m in (m1, m2, m3)])
        math_ok = bool(m_ok)

        # 5. Horn logic with proof traces.
        engine.logic_add_fact("rain")
        engine.logic_add_fact("cold")
        engine.logic_add_rule("rain & cold -> slippery_road")
        engine.logic_add_rule("slippery_road -> drive_slowly")
        logic_result = engine.logic_query("drive_slowly")
        note("horn_logic", f"proved={logic_result['proved']} confidence={logic_result['confidence']}",
             proof=logic_result["proof"])

        # 6. Invention -> verification -> permanent skills -> reuse.
        specs = load_example_tasks()[: max(1, int(task_limit))]
        inventions: list[dict[str, Any]] = []
        skill_runs: list[dict[str, Any]] = []
        for spec in specs:
            res = engine.invent(spec, timeout=timeout_each)
            selected = res.get("selected") or {}
            cand = selected.get("candidate") or {}
            verification = selected.get("verification") or {}
            inventions.append({
                "task": spec["name"], "status": res["status"],
                "expression": cand.get("expression"), "code": cand.get("code"),
                "score": verification.get("score"), "verified": verification.get("passed"),
                "verification_kind": verification.get("verification_kind"),
                "candidates": len(res.get("candidates", [])),
                "skill_version": (res.get("skill") or {}).get("version"),
                "elapsed_s": res["elapsed_s"],
            })
            if res["status"] == "success":
                example = spec["examples"][0]
                run = engine.run_skill(spec["name"], example["args"])
                skill_runs.append({
                    "skill": spec["name"], "args": example["args"], "expected": example["expected"],
                    "result": run, "match": bool(run.get("ok") and run.get("value") == example["expected"]),
                })
        inv_ok = all(i["status"] == "success" for i in inventions)
        note("invention", f"{sum(1 for i in inventions if i['status'] == 'success')}/{len(inventions)} "
                          f"specifications verified and installed as sandboxed skills",
             inventions=inventions, skill_runs=skill_runs)

        # 7. Train FractalBitNet byte LM from scratch and sample text.
        history: list[dict[str, Any]] = []
        train = engine.train_lm(
            steps=max(10, int(steps)), eval_every=max(5, int(steps) // 4), max_bytes=6000,
            fresh=True, progress=history.append,
        )
        tm = train["training_meta"]
        note("fractal_bitnet_training",
             f"val_loss {train['baseline']['val_loss']:.3f} -> {train['final']['val_loss']:.3f} nats "
             f"(val_acc {train['baseline']['val_accuracy']:.3f} -> {train['final']['val_accuracy']:.3f}) "
             f"in {tm['elapsed_s']}s on {train['corpus_bytes']} bytes",
             baseline=train["baseline"], final=train["final"], best_step=train["best_step"],
             training_meta=tm, history=history,
             model={k: train["model"][k] for k in (
                 "virtual_binary_weights", "stored_sign_bits", "fractal_compression_ratio", "checkpoint_bytes")})
        gen = engine.generate("Heat increases ", max_new_tokens=48, temperature=0.5, top_k=8, seed=7)
        note("fractal_bitnet_generation", repr(gen["text"][:120]), prompt=gen["prompt"],
             text=gen["text"][:300], trained=gen["trained"])

        # 8. Optional live crawl (network dependent).
        crawl_report: dict[str, Any] | None = None
        if live:
            try:
                crawl_report = asyncio.run(engine.crawl(
                    query="retrieval augmented generation", max_pages=2, max_depth=0, time_budget=40.0,
                    self_seed=False, follow=False, default_delay=1.0,
                ))
                note("live_crawl", f"fetched {crawl_report['pages_fetched']} arXiv pages, "
                                   f"learned {len(crawl_report['learned'])} documents",
                     pages=crawl_report["fetched"], errors=crawl_report["errors"],
                     seed_queries=crawl_report["seed_queries"], elapsed_s=crawl_report["elapsed_s"])
            except Exception as exc:  # noqa: BLE001
                note("live_crawl", f"live crawl skipped/failed: {type(exc).__name__}: {exc}")

        saved = engine.save()
        verify = engine.verify()
        status = engine.status()
        note("verify", f"passed={verify['passed']} "
                       f"({sum(1 for c in verify['checks'] if c['passed'])}/{len(verify['checks'])} checks)",
             checks=verify["checks"])
        report = {
            "ok": bool(verify["passed"] and inv_ok and math_ok),
            "home": home_label,
            "steps": steps_report,
            "status": status,
            "verify": verify,
            "inventions": inventions,
            "skill_runs": skill_runs,
            "symbolic_math": [m1, m2, m3],
            "logic": logic_result,
            "training": {"baseline": train["baseline"], "final": train["final"],
                         "best_step": train["best_step"], "training_meta": tm, "history": history},
            "generation": gen,
            "crawl": crawl_report,
            "final_save": saved,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
