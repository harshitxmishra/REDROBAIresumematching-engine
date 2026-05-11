"""
============================================================
Redrob AI Campus Hackathon — Resume Matching Engine
Complete Pipeline: Stage 1 + Stage 2 + Stage 3
============================================================
"""

import math

# ============================================================
# SKILL_ALIASES — Exact as provided in problem sheet
# ============================================================
SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r", "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css",
    "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# ============================================================
# DATASET
# ============================================================
RESUMES = [
    {"id": "01", "name": "Arjun Sharma",    "raw": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair",      "raw": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta",     "raw": "Java, Spring Boot, MySql, Microservices, Docker, kubernates"},
    {"id": "04", "name": "Sneha Patel",     "raw": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh",    "raw": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "raw": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta",     "raw": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao",     "raw": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar",    "raw": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer",      "raw": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

JDS = [
    {
        "id": "JD1", "company": "Kakao (Seoul)", "role": "ML Engineer",
        "raw_skills": ["python", "machine learning", "deep learning", "tensorflow",
                       "pytorch", "sql", "data visualization", "nlp", "bert",
                       "feature engineering", "statistics"]
    },
    {
        "id": "JD2", "company": "Naver (Seongnam)", "role": "Backend Engineer",
        "raw_skills": ["java", "spring boot", "mysql", "postgresql", "microservices",
                       "docker", "kubernetes", "rest api", "ci/cd", "redis"]
    },
    {
        "id": "JD3", "company": "Line (Seoul)", "role": "Frontend Engineer",
        "raw_skills": ["javascript", "react", "vue", "typescript", "rest api",
                       "html/css", "node.js", "graphql", "redux", "jest", "aws"]
    },
]

# ============================================================
# STAGE 1 — SKILL NORMALIZATION + DEDUPLICATION
# ============================================================
def normalize_skills(raw_string: str) -> tuple:
    """
    Normalize raw comma-separated skill string.
    Longest-match-first alias traversal.
    Deduplicates via insertion-order-preserving seen set.
    Returns (canonical_skills, dropped_tokens).
    """
    tokens = [t.strip() for t in raw_string.lower().split(",")]
    sorted_keys = sorted(SKILL_ALIASES.keys(), key=len, reverse=True)

    canonical = []
    seen = set()
    dropped = []

    for token in tokens:
        resolved = None
        if token in SKILL_ALIASES:
            resolved = SKILL_ALIASES[token]
        else:
            for alias_key in sorted_keys:
                if alias_key in token:
                    resolved = SKILL_ALIASES[alias_key]
                    break
        if resolved:
            if resolved not in seen:
                canonical.append(resolved)
                seen.add(resolved)
        else:
            dropped.append(token)

    return canonical, dropped


# ============================================================
# STAGE 2 — TF-IDF VECTORIZATION
# ============================================================
def build_vocabulary(corpus: list) -> list:
    """Sorted union of all canonical skill sets across corpus."""
    return sorted({skill for doc in corpus for skill in doc["skills"]})


def compute_document_frequency(corpus: list, vocabulary: list) -> dict:
    """df[skill] = number of resumes containing that skill."""
    df = {skill: 0 for skill in vocabulary}
    for doc in corpus:
        for skill in doc["skills"]:
            if skill in df:
                df[skill] += 1
    return df


def compute_tfidf_vectors(corpus: list, vocabulary: list, df: dict) -> dict:
    """
    TF  = 1/N  (N = total unique skills post-dedup)
    IDF = ln(10 / df[skill]) — natural log, no smoothing
    TF-IDF = TF * IDF
    Returns dict: candidate name -> dense float vector
    """
    tfidf_matrix = {}
    for doc in corpus:
        N  = len(doc["skills"])
        tf = 1.0 / N
        vec = []
        for skill in vocabulary:
            if skill in doc["skills"]:
                idf = math.log(10 / df[skill])
                vec.append(tf * idf)
            else:
                vec.append(0.0)
        tfidf_matrix[doc["name"]] = vec
    return tfidf_matrix


# ============================================================
# STAGE 3 — COSINE SIMILARITY + RANKING
# ============================================================
def normalize_jd_skills(raw_skills: list) -> set:
    """Resolve JD skills through SKILL_ALIASES, return canonical set."""
    sorted_keys = sorted(SKILL_ALIASES.keys(), key=len, reverse=True)
    resolved = set()
    for skill in raw_skills:
        token = skill.lower().strip()
        if token in SKILL_ALIASES:
            resolved.add(SKILL_ALIASES[token])
        else:
            for alias_key in sorted_keys:
                if alias_key in token:
                    resolved.add(SKILL_ALIASES[alias_key])
                    break
    return resolved


def build_jd_binary_vector(canonical_skills: set, vocabulary: list) -> list:
    """Binary vector aligned to vocabulary index."""
    return [1 if skill in canonical_skills else 0 for skill in vocabulary]


def l2_norm(vector: list) -> float:
    """Euclidean (L2) norm."""
    return math.sqrt(sum(x ** 2 for x in vector))


def cosine_similarity(a: list, b: list) -> float:
    """
    Cosine(A, B) = dot(A, B) / (l2_norm(A) * l2_norm(B))
    Zero-norm guard to avoid division by zero.
    """
    dot    = sum(x * y for x, y in zip(a, b))
    norm_a = l2_norm(a)
    norm_b = l2_norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ============================================================
# MAIN PIPELINE
# ============================================================
def run():
    sep = "=" * 65

    # ── Stage 1 ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STAGE 1 — SKILL NORMALIZATION + DEDUPLICATION")
    print(sep)

    normalized_resumes = []
    for r in RESUMES:
        skills, dropped = normalize_skills(r["raw"])
        normalized_resumes.append({**r, "skills": skills})
        print(f"\n[{r['id']}] {r['name']}")
        print(f"  raw      : {r['raw']}")
        print(f"  canonical: {skills}")
        if dropped:
            print(f"  DROPPED  : {dropped}")

    print(f"\n[✓] Stage 1 complete")

    # ── Stage 2 ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STAGE 2 — TF-IDF VECTORIZATION")
    print(sep)

    vocabulary   = build_vocabulary(normalized_resumes)
    df           = compute_document_frequency(normalized_resumes, vocabulary)
    tfidf_matrix = compute_tfidf_vectors(normalized_resumes, vocabulary, df)

    print(f"\nVocabulary size: {len(vocabulary)} skills\n")
    print(f"{'Skill':<30} {'df':>4}  {'IDF':>10}")
    print("-" * 48)
    for skill in vocabulary:
        idf = math.log(10 / df[skill])
        print(f"  {skill:<28} {df[skill]:>4}  {idf:>10.6f}")

    print("\nNon-zero TF-IDF entries per candidate:")
    for doc in normalized_resumes:
        N  = len(doc["skills"])
        tf = 1.0 / N
        print(f"\n  [{doc['id']}] {doc['name']}  (N={N}, TF=1/{N}={tf:.6f})")
        vec = tfidf_matrix[doc["name"]]
        for i, skill in enumerate(vocabulary):
            if vec[i] > 0:
                print(f"      {skill:<30} {vec[i]:.6f}")

    print(f"\n[✓] Stage 2 complete")

    # ── Stage 3 ────────────────────────────────────────────────
    print(f"\n{sep}")
    print("STAGE 3 — COSINE SIMILARITY + RANKING")
    print(sep)

    candidates = [r["name"] for r in normalized_resumes]

    for jd in JDS:
        canonical_jd = normalize_jd_skills(jd["raw_skills"])
        jd_vec       = build_jd_binary_vector(canonical_jd, vocabulary)
        active       = [vocabulary[i] for i, v in enumerate(jd_vec) if v == 1]

        scores = [
            (name, cosine_similarity(tfidf_matrix[name], jd_vec))
            for name in candidates
        ]
        scores.sort(key=lambda x: (-x[1], x[0]))

        print(f"\n{jd['id']} — {jd['company']} ({jd['role']})")
        print(f"  Active JD skills: {active}")
        print(f"\n  {'Candidate':<22} {'Score':>10}")
        print(f"  {'─'*34}")
        for rank, (name, score) in enumerate(scores, 1):
            marker = "  ◀ TOP 3" if rank <= 3 else ""
            print(f"  {name:<22} {score:>10.6f}{marker}")

    # ── Final Output ───────────────────────────────────────────
    print(f"\n{sep}")
    print("FINAL OUTPUT — TOP 3 CANDIDATES PER JD")
    print(sep)
    for jd in JDS:
        canonical_jd = normalize_jd_skills(jd["raw_skills"])
        jd_vec       = build_jd_binary_vector(canonical_jd, vocabulary)
        scores = sorted(
            [(name, cosine_similarity(tfidf_matrix[name], jd_vec)) for name in candidates],
            key=lambda x: (-x[1], x[0])
        )
        top3 = ", ".join(f"{name}({score:.2f})" for name, score in scores[:3])
        print(f"\n{jd['id']} — {jd['company']} ({jd['role']})")
        print(f"  {top3}")
    print()


if __name__ == "__main__":
    run()
