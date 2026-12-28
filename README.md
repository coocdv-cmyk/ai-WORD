# OMEGA-SINGULARITY CORE

نواة استدلال **neuro-symbolic** محلية تعمل على CPU فقط، بدون GPU وبدون أي API مدفوع، وكل حالتها الدائمة داخل مجلد واحد (`--home`) لا يتجاوز **1 GiB**. المشروع هجين حقيقي: نموذج لغوي بايتي صغير يُدرَّب من الصفر، ذاكرة سببية + HDC + تعلم Hebbian حي، مُركِّب برامج مع Sandbox وVerifier، ونواة ضرب ثنائية XNOR-popcount.

> **بصراحة:** هذا ليس LLM بمستوى النماذج frontier ولا يدّعي هزيمتها أو «سيادة 20 عامًا». التوليد اللغوي من BitNet الحالي شبه عشوائي (انظر القياسات)، وقيمة النظام في طبقة الاسترجاع/الاستدلال الرمزي/الاختراع القابلة للتحقق.

---

## التشغيل السريع

```powershell
python -m pip install -r requirements.txt
python -X utf8 omega.py demo          # عرض شامل في مجلد مؤقت (لا يلوّث omega_data)
python -X utf8 omega.py bench         # قياس نواة XNOR-popcount
python -X utf8 -m pytest -q           # 71 اختبارًا
```

يتطلب Python 3.11+ (مُختبر على 3.13.15). الحالة الافتراضية تُحفظ في `./omega_data` ويمكن تغييرها بـ `--home DIR` أو `OMEGA_HOME`. الخياران `--home` و`--json` مقبولان قبل الأمر أو بعده:

```powershell
python -X utf8 omega.py --home D:\omega_state init
python -X utf8 omega.py learn examples\demo_corpus.txt --home D:\omega_state
python -X utf8 omega.py ask "What does heat increase?" --home D:\omega_state
python -X utf8 omega.py ask "ماذا يحسن النوم؟" --home D:\omega_state --json
python -X utf8 omega.py math "solve x^2 - 5*x + 6 = 0"
python -X utf8 omega.py diff "x^3" --order 2
python -X utf8 omega.py integrate "x^2" --lower 0 --upper 1
python -X utf8 omega.py logic fact rain
python -X utf8 omega.py logic rule "rain & cold -> slippery_road"
python -X utf8 omega.py logic query slippery_road
python -X utf8 omega.py invent --example sum_even_squares
python -X utf8 omega.py skill list
python -X utf8 omega.py skill run sum_even_squares "[2, 4, 6]"
python -X utf8 omega.py train --file examples\demo_corpus.txt --steps 260
python -X utf8 omega.py generate "Heat increases " --max-new-tokens 48 --seed 7
python -X utf8 omega.py crawl --query "retrieval augmented generation" --max-pages 2 --max-depth 0 --no-self-seed --no-follow
python -X utf8 omega.py verify
python -X utf8 omega.py status
```

كل أمر يدعم `--json` (ما عدا `invent --list-examples`). الزحف الحي يحتاج إنترنت؛ `crawl` يحفظ تلقائيًا عند تعلم مستندات، و`invent` يحفظ تلقائيًا عند نجاح التسجيل، بينما `ask` لا يحفظ (عدّادات الأسئلة تُحفظ مع أول `save` لاحق). لإيقاف الحفظ: `--no-save` (في `learn`/`train`/`invent`/`crawl`) و`--no-register` (في `invent`).

---

## الطبقات الخمس

| الطبقة | الملفات | ما تفعله |
|---|---|---|
| 1. BitNet | `omega_core/neural/fractal_bitnet.py` | نموذج بايتي (`context=8`, `embed_bits=32`, `hidden=512`, `layers=2`, `vocab=256`) بأوزان ثنائية مولّدة من بذرة إشارة: **12,288 بت إشارة → 524,288 وزنًا افتراضيًا (42.67x)**، تدريب من الصفر بـ NumPy. |
| 2. الزاحف | `omega_core/swarm/crawler.py`, `extract_web.py` | `SwarmDevourer`: يحترم `robots.txt` (أطول مطابقة)، يحظر العناوين الخاصة/loopback افتراضيًا (حماية SSRF)، حدود صفحات/عمق/بايت/وقت، تأخير لكل مضيف، arXiv seeder اختياري، وتخطي binary/القصير/المكرر بعد التحويل. |
| 3. الذاكرة | `omega_core/memory/{hdc,text,hypergraph}.py`, `omega_core/learning/hebbian.py` | HDC 4096 بت (XOR للربط، majority للضم، إزاحة دورية للتبديل، Hamming عبر popcount)؛ رسم بياني سببي مضغوط بـ Zstandard مع أدلة ومصادر وسلسلة سببية (`causal_closure`)؛ ذاكرة Hebbian حية 2048×2048 متقطعة (`k=24`) بتكميم int8 متكيّف. |
| 4. الاستدلال والاختراع | `omega_core/reasoning/*`, `omega_core/skills/registry.py` | `MathSolver` (SymPy + تحقق)، `LogicEngine` (Horn forward chaining + إسناد + ثقة noisy-AND)، `ProgramSynthesizer` (توليد مرشحين من أمثلة/أنماط)، `Sandbox` (فحص AST + عامل معزول بـ timeout)، `Verifier` (bounded verification)، ثم تسجيل البرنامج كمهارة دائمة في `skills/`. |
| 5. النواة | `omega_core/runtime/kernel.py` | GEMV ثنائي بتقنية XNOR-popcount مع Numba `@njit(parallel=True)` وبديل NumPy مطابق؛ لا ضرب عائم داخل النواة. |

المنسّق `OmegaEngine` في `omega_core/runtime/engine.py`، والعرض الذاتي في `omega_core/runtime/demo.py`، وواجهة الأوامر في `omega.py` (~6,300 سطر للنواة، ~710 للـ CLI، ~1,660 للاختبارات).

---

## قياسات مقاسة فعليًا (آخر تشغيل)

البيئة: Windows 11، Python 3.13.15، NumPy 2.5.3، Numba 0.68.0، 8 CPUs، **بدون GPU**.

| الاختبار | النتيجة المقاسة |
|---|---|
| `python -X utf8 -m pytest -q` | **71 passed** في 29.40s |
| `omega.py bench` (4096×4096×50) | **19.029 GOP/s** فعالة (عمليات 1-bit MAC)، 2.379 GB/s محزومة، 0.04408s، Numba=True، `max_abs_diff_vs_numpy=0.0` (قياس سابق: 16.732 GOP/s) |
| `omega.py demo` (260 خطوة) | `ok=True` في **9.42s**؛ نواة 18.508 GOP/s و2.313 GB/s (2048×2048×20)؛ تعلم 1829 حرفًا/230 توكن/50 claim/7 نوافذ Hebbian؛ الحفظ 13,873 بايت؛ بعد اختراع المهارات **36.70 KB** من 1 GiB (0.0035%) |
| إجابات العرض | EN: `Heat increases temperature` (mode=claim)؛ AR: `الذاكرة depends on النوم. Evidence: الذاكرة تعتمد على النوم.` |
| الرياضيات والمنطق | `solve x^2-5x+6=0 → x = 2, 3`، `diff sin(x)*x^2 → x**2*cos(x) + 2*x*sin(x)`، `∫x² من 0 إلى 1 = 1/3` (كلها verified=True)؛ Horn `proved=True confidence=1.0` |
| الاختراع | **3/3** مواصفات تحققت وسُجلت كمهارات معزولة (`bounded_examples_plus_adversarial_probes`)، واستُدعيت لاحقًا بنجاح |
| تدريب BitNet في العرض | `val_loss` ‏6.135 → **4.343 nats**، `val_acc` ‏0.000 → **0.135**، في 4.82s على 2078 بايت (260 خطوة) |
| التوليد من BitNet | نص شبه عشوائي (مثال: `'eeaeis tren eersusrt  o aci ieo  e� edrae�rrel i'`) — نعرضه كما هو |
| `verify` | **9/9 PASS** (ميزانية، round-trips للرسم البياني/Hebbian/BitNet، طوبولوجيا BitNet، تكافؤ XNOR kernel، سياسة وتنفيذ Sandbox، سلامة المهارات) |
| زحف حي إلى arXiv (اختياري، شبكة) | صفحتان (83,609 بايت) في 11.317s، 0 أخطاء، حفظ 27.74 KB؛ سؤال لاحق أعاد snippet من مستند (`mode=document`) لأن الورقتين لا تحويان claim مباشرًا؛ `verify` ‏9/9 |
| تدريب CLI 30 خطوة (للمقارنة) | `val_loss` ‏6.1353 → 5.2681، `val_acc` ‏0.0386 في 0.62s |

أرقام الأداء (GOP/s) تتغير حسب الآلة والحمل؛ وحدة «GOP/s الفعالة» تعني عدد عمليات 1-bit MAC المنجزة في الثانية، وليست FLOPs عائمة.

---

## حدود صادقة

- **التوليد اللغوي ضعيف:** BitNet صغير جدًا ويُدرَّب من الصفر على كوربوس صغير؛ الخسارة تنخفض لكن النص المولَّد يبقى شبه عشوائي وغير سليم لغويًا. تجارب 600–1600 خطوة خفّضت `val_loss` (3.53 → 3.00) دون حل المشكلة، لذا بقي افتراضي العرض 260 خطوة. النظام لا يقارن نفسه بـ Claude Opus 5.6 أو Astra 6.3 ولا يزعم التفوق عليها.
- **الفهم سطحي:** استخراج الـ claims يعتمد على أنماط إنجليزية/عربية شفافة (`increases`, `causes`, `تعتمد على`, ...) وليس فهمًا دلاليًا عميقًا. السلسلة السببية تربط أيضًا عبر «اسم الرأس» (مثل `pressure` داخل `pressure in a closed gas`) بخصم ثقة 0.85، وهي حيلة عملية وليست استدلالًا لغويًا كاملًا.
- **الإجابات «مؤرَّضة» فقط:** `ask` يعيد claim أو مستندًا أو سلسلة سببية أو نتيجة مهارة أو associations من الذاكرة، وإلا `mode=none`. لا توليد حر من النموذج اللغوي في الإجابة.
- **التحقق محدود (bounded verification):** نجاح المهارة يعني اجتياز الأمثلة المعلنة + probes عدائية مولّدة + الثوابت المعلنة داخل Sandbox، وليس برهانًا غير محدود لصحة البرنامج. تقرير التحقق يحمل `verification_kind="bounded_examples_plus_adversarial_probes"` وتنبيهًا صريحًا بذلك. `verify` يفحص 9 ثوابت/جولات ذهاب وإياب، وليس إثباتًا شاملًا.
- **حد الـ 1 GiB** يُفرض على حجم مجلد الحالة على القرص عند `save()` (يرمي `BudgetExceeded` عند التجاوز)، وليس على ذاكرة العمل (RAM) أثناء التشغيل؛ مصفوفة Hebbian الكثيفة مثلًا 2048×2048 float32 ≈ 16 MiB في الذاكرة وتُخزن مضغوطة ومكمّمة.
- **CPU فقط:** النواة تعمل عبر Numba على أي x86-64 (وتسريع تلقائي إن توفرت AVX2) مع بديل NumPy؛ لم نجرِ تحققًا منفصلًا لمسار AVX2 يدوي، وgcc/cl غير مطلوبين.
- **الاختبارات معزولة عن الشبكة:** `pytest` يستخدم خادم loopback و`MockTransport`؛ الزحف الحي إلى arXiv اختياري وقد يتعطل بتغير الشبكة أو الموقع.
- **حدود الاستخراج:** `solve "hello world ???"` قد يعيد تعبيرًا رمزيًا غريبًا (SymPy)؛ الأسئلة غير المدعومة قد تعيد claim غير مباشر بدل `none`؛ التوليد في العرض غير مُرشَّح لغويًا.

---

## بنية المشروع

```
omega.py                      واجهة CLI كاملة (argparse + JSON)
omega_core/
  config.py, utils.py         الإعدادات، JSON، ضغط Zstandard، الكتابة الذرية
  memory/   hdc.py, text.py, hypergraph.py
  learning/ hebbian.py
  neural/   fractal_bitnet.py
  reasoning/ sandbox.py, sandbox_worker.py, synthesizer.py, verifier.py,
             first_principles.py, math_solver.py, logic.py
  skills/   registry.py
  swarm/    crawler.py, extract_web.py
  runtime/  kernel.py, engine.py, demo.py
examples/
  demo_corpus.txt             50 claim إنجليزي/عربي
  synthesis_tasks.json        15 مهمة اختراع
tests/                        71 اختبارًا (memory, hebbian, kernel, bitnet,
                              sandbox/verifier, reasoning, crawler, engine, cli/demo)
requirements.txt, pyproject.toml, README.md
```

## الاختبارات

`python -X utf8 -m pytest -q` يغطي: HDC والنصوص واستخراج الـ claims والرسم البياني، Hebbian وتكميمه وround-trip، تطابق نواة XNOR لعروض غير محاذية، BitNet (forward/grads/تدريب/توليد/حفظ)، Sandbox (سياسة AST، timeout، عزل) والـ Verifier (probes، ثوابت، determinism)، المُركِّب والرياضيات والمنطق، الزاحف (robots، SSRF، redirects، المحتوى الثنائي، arXiv MockTransport)، تكامل المحرك (حفظ/إعادة تحميل، ميزانية، تدريب، اختراع، زحف محلي)، وCLI كاملًا داخل العملية بما في ذلك `demo` مصغّر.

> التنبيه الظاهر في تقرير `verify`: «bounded verification does not constitute an unbounded proof of correctness».

## Phase 2 (Universal Genesis) ? implemented (bounded)

Added on top of Phase 1 without external LLM weights (no GGUF / no pretrained language model weights):

- omega_core/language/universal_learner.py
  - **Entropy segmentation (no hardcoded grammar):** learns vocabulary pieces from raw text using substring frequency + branching-entropy statistics and Viterbi tokenization (works for spaced and no-space scripts such as Chinese/Japanese at character/subword level).
  - **Cross-lingual HDC alignment:** builds 4096-bit context vectors per token (context window + relative-position + topic code), aligns mutual-best similar words across languages, stores lexeme nodes and equivalent_to edges in the causal hypergraph, and reinforces links in Hebbian memory.
  - **Graph-guided composition:** MarkovBitNetComposer orders semantic slots (S/R/O + learned connectors) using learned per-language Markov/class statistics; optional FractalBitNet byte score is used only as a bounded tie-breaker when trained.
  - Persistence: language.omlg (zstd + JSON), separate from the 5 legacy loaded components.

- omega_core/swarm/universal_devourer.py
  - WikipediaClient (REST summary + Action API extract/search/langlinks), injectable httpx.MockTransport / custom base URL.
  - Local/GitHub repo ingestion: extracts Python top-level functions (st + static sandbox check + independence heuristic + zero-arg sandbox run) as installable skills; records JS/HTML/SQL/Python patterns as code_pattern graph nodes.
  - uto-learn curiosity loop over topics/languages (Wikipedia/langlinks-driven).

- omega_core/reasoning/project_architect.py
  - Generates a runnable multi-file finance-audit project (FastAPI + SQLite + HTML/CSS/JS + tests) with declarative custom rules (no eval).
  - Bounded static scan before delivery: st.parse + dangerous-call/secret/dynamic-SQL/JS/HTML checks (erification_kind="static_analysis_bounded").

- Engine/CLI integration
  - OmegaEngine: learn_language_text/file, compose, language_answer, ingest_stream/ingest_book, devour_repo, uto_learn, uild_project; learn_text can also update the language model.
  - New CLI commands: learn-lang, devour-repo, uto-learn, uild-project.
  - status includes language stats; save/load includes language.omlg.

### Phase 2 tests/verification (honest, bounded)

- New tests: 	ests/test_universal_genesis.py covers segmentation (zh/ja), language learning+alignment+composition, repo devour (safe skill install + patterns + unsafe excluded), streaming ingestion with 	racemalloc, Wikipedia mock/auto-learn, project generation + static scan + generated API/audit runtime test, and CLI commands.
- Full suite: **78 passed** (pytest -q -p no:cacheprovider, Python 3.13.15, Windows, CPU-only). Phase-1 verify remains **9/9 checks**.
- Limits: segmentation/alignment are statistical heuristics (small corpora can over/under-segment), composition is Markov/class slot ordering (not human-level NLU), static scan is bounded (not a security proof), auto-learn depends on reachable sources/mock transport, and the core remains CPU-only / no frontier-model claims.
