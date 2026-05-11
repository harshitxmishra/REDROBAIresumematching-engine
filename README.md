# 🧠 REDROB-AIresumematching-engine

> *"Resumes are just vibes encoded in PDF. We decode the vibes."*

---

```
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   10 resumes walked into a bar.                              ║
║   3 Korean tech companies were hiring.                       ║
║   Math decided who got the job.                              ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
```

---

## what even is this

A resume matching engine that was **cooked from scratch** — no numpy, no sklearn, no shortcuts, no mercy. Just raw Python, a dictionary the size of a small country, and enough linear algebra to make your professor cry happy tears.

It takes **10 student resumes** full of typos, weird casing, and chaotic formatting — and matches them against **3 job descriptions from Korean tech giants** — using math so clean it should be illegal.

---

## the pipeline (aka the lore)

```
RAW RESUME CHAOS
      │
      ▼
┌─────────────────────────────────┐
│  STAGE 1 — NORMALIZATION        │
│                                 │
│  "Pyhton" → python  ✓           │
│  "kubernates" → kubernetes ✓    │
│  "JavaScrpit" → javascript ✓    │
│  "MachineLearning" → machine_   │
│                     learning ✓  │
│                                 │
│  longest-match-first traversal  │
│  insertion-order deduplication  │
│  silent token drop with audit   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  STAGE 2 — TF-IDF               │
│                                 │
│  TF  = 1 / N                    │
│  IDF = ln(10 / df)              │
│  NO smoothing. NO libraries.    │
│  NO compromises.                │
│                                 │
│  just math.log() and suffering  │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  STAGE 3 — COSINE SIMILARITY    │
│                                 │
│  dot(A,B) / (‖A‖ × ‖B‖)        │
│                                 │
│  zero-norm guard ✓              │
│  lexicographic tie-break ✓      │
│  top 3 per JD ✓                 │
└────────────────┬────────────────┘
                 │
                 ▼
          RANKINGS DROP
```

---

## the verdict

```
JD1 — Kakao (Seoul) — ML Engineer
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)

JD2 — Naver (Seongnam) — Backend Engineer
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD3 — Line (Seoul) — Frontend Engineer
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```

Rahul Gupta hit **0.81** for the backend role and honestly it shows. The man listed Spring Boot, Docker, Kubernetes, Microservices and MySQL. Rahul was built for this.

---

## formulas (the holy trinity)

| Formula | Expression | Vibe |
|---------|-----------|------|
| TF | `1 / N` | humble. equal. fair. |
| IDF | `ln(10 / df)` | punishes the common, rewards the rare |
| TF-IDF | `TF × IDF` | the final form |
| Cosine | `dot(A,B) / (‖A‖ × ‖B‖)` | geometry said hire this person |

---

## files in this repo

| File | Purpose | Vibe |
|------|---------|------|
| `resume_matching_complete.py` | full pipeline, one file, zero dependencies | the main character |
| `stage1_normalization.py` | normalization only | the origin story |
| `stage2_tfidf.py` | TF-IDF only | the character development |
| `stage3_similarity.py` | cosine similarity only | the final boss |

---

## how to run

```bash
# no pip install. no setup.py. no venv. nothing.
# just python. as god intended.

python resume_matching_complete.py
```

---

## rules followed like a religion

- ✅ Standard library only (`math`. that's it. that's the whole list.)
- ✅ SKILL_ALIASES used exactly as provided — not touched, not modified, not breathed on
- ✅ Multi-word phrases matched before single tokens (longest-key-first)
- ✅ Natural logarithm. No smoothing. No +1 correction. No safety net.
- ✅ Tie-break: lexicographic. Because chaos needs order.
- ✅ Scores rounded to 2dp in final output
- ✅ Zero-norm edge case handled explicitly because dividing by zero is a crime

---

## what was NOT used

```python
import numpy        # ❌ too easy
import pandas       # ❌ too comfortable  
import sklearn      # ❌ too convenient
import tensorflow   # ❌ ironic given the dataset
import torch        # ❌ we are not worthy
import scipy        # ❌ never heard of her
```

---

## built with

- Python 3
- `math.log()`
- A concerning amount of focus
- Redrob AI as the coding assistant
- The belief that cosine similarity can fix everything

---

> *"Any sufficiently advanced resume parser is indistinguishable from magic."*
> — Arthur C. Clarke (probably)

---

**Redrob AI Campus Hackathon · Powered by McKinley Rice**
