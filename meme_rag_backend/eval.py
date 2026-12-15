import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline import (  # noqa: E402
    BASE_MODEL_NAME,
    FINETUNED_MODEL_DIR,
    TRAINING_PAIRS_PATH,
    get_collection,
)

EVAL_PAIRS_PATH = os.path.join(BASE_DIR, "eval_pairs.jsonl")


def keyword_rank(query: str, corpus_ids: list[str], corpus_docs: list[str]) -> list[str]:
    """傳統關鍵字比對基準（模擬空白切詞與字詞子字串精確比對）。"""
    q_clean = query.strip().lower()
    raw_terms = [t for t in re.split(r"[\s,，。！？!?\-#]+", q_clean) if t]
    # 亦嘗試抽取 2-gram 中文詞塊作為基本詞彙比對（不含單字拆分）
    cjk_runs = re.findall(r"[\u4e00-\u9fff]{2,}", q_clean)
    terms = list(dict.fromkeys(raw_terms + cjk_runs))
    if not terms:
        return corpus_ids

    scores = []
    for idx, (mid, doc) in enumerate(zip(corpus_ids, corpus_docs)):
        doc_lower = doc.lower()
        score = 0.0
        if q_clean and q_clean in doc_lower:
            score += 10.0
        for term in terms:
            if term in doc_lower:
                score += float(len(term))
        # 以負索引作為穩定次序（無命中時維持原始順序，不靠字元猜測）
        scores.append((score, -idx, mid))

    scores.sort(reverse=True)
    return [mid for _, _, mid in scores]


def dense_rank(
    model: SentenceTransformer,
    corpus_ids: list[str],
    corpus_docs: list[str],
    queries: list[str],
) -> list[list[str]]:
    doc_embs = model.encode(corpus_docs, normalize_embeddings=True, convert_to_numpy=True)
    q_embs = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)
    sim_matrix = np.matmul(q_embs, doc_embs.T)

    ranked_lists = []
    for row in sim_matrix:
        order = np.argsort(-row)
        ranked_lists.append([corpus_ids[idx] for idx in order])
    return ranked_lists


def load_eval_pairs() -> tuple[list[dict], str]:
    target_path = EVAL_PAIRS_PATH if os.path.exists(EVAL_PAIRS_PATH) else TRAINING_PAIRS_PATH
    if not os.path.exists(target_path):
        raise FileNotFoundError(
            f"找不到評估資料檔：{EVAL_PAIRS_PATH} 或 {TRAINING_PAIRS_PATH}"
        )

    pairs = []
    seen = set()
    with open(target_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = str(obj.get("query", "")).strip()
            mid = str(obj.get("meme_id", "")).strip()
            if q and mid and (q, mid) not in seen:
                seen.add((q, mid))
                pairs.append({"query": q, "meme_id": mid})
    return pairs, os.path.basename(target_path)


def compute_recalls(
    ranked_ids_per_query: list[list[str]],
    gold_ids: list[str],
    path_by_id: dict[str, str],
) -> tuple[float, float, int, int]:
    r1_hits = 0
    r5_hits = 0
    total = len(gold_ids)

    for ranked, gold in zip(ranked_ids_per_query, gold_ids):
        gold_path = path_by_id.get(gold, gold)
        top1_paths = [path_by_id.get(x, x) for x in ranked[:1]]
        top5_paths = [path_by_id.get(x, x) for x in ranked[:5]]
        if gold in ranked[:1] or gold_path in top1_paths:
            r1_hits += 1
        if gold in ranked[:5] or gold_path in top5_paths:
            r5_hits += 1

    r1 = (r1_hits / total) if total else 0.0
    r5 = (r5_hits / total) if total else 0.0
    return r1, r5, r1_hits, r5_hits


def main():
    collection = get_collection()
    db_data = collection.get(include=["documents", "metadatas"])
    corpus_ids = db_data.get("ids") or []
    corpus_docs = [d or "" for d in (db_data.get("documents") or [])]
    corpus_metas = db_data.get("metadatas") or []

    if not corpus_ids:
        print("[eval] ChromaDB 目前沒有資料，無法進行評估。")
        return

    path_by_id = {
        mid: os.path.normcase((meta or {}).get("file_path", mid))
        for mid, meta in zip(corpus_ids, corpus_metas)
    }

    eval_pairs, source_file = load_eval_pairs()
    queries = [p["query"] for p in eval_pairs]
    gold_ids = [p["meme_id"] for p in eval_pairs]
    total = len(eval_pairs)

    print(f"[eval] 評估資料來源：{source_file}（共 {total} 筆查詢，資料庫共 {len(corpus_ids)} 張梗圖）")

    # 1. 傳統關鍵字比對
    kw_rankings = [keyword_rank(q, corpus_ids, corpus_docs) for q in queries]
    kw_r1, kw_r5, kw_h1, kw_h5 = compute_recalls(kw_rankings, gold_ids, path_by_id)

    # 2. 未微調 BAAI/bge-small-zh-v1.5
    print(f"[eval] 載入未微調模型：{BASE_MODEL_NAME}")
    try:
        base_model = SentenceTransformer(BASE_MODEL_NAME, local_files_only=True)
    except Exception:
        base_model = SentenceTransformer(BASE_MODEL_NAME)
    base_rankings = dense_rank(base_model, corpus_ids, corpus_docs, queries)
    base_r1, base_r5, base_h1, base_h5 = compute_recalls(base_rankings, gold_ids, path_by_id)

    # 3. 微調後 memerag-bge-zh
    has_finetuned = os.path.isdir(FINETUNED_MODEL_DIR) and os.path.exists(
        os.path.join(FINETUNED_MODEL_DIR, "config.json")
    )
    if has_finetuned:
        print(f"[eval] 載入微調模型：{FINETUNED_MODEL_DIR}")
        ft_model = SentenceTransformer(FINETUNED_MODEL_DIR)
        ft_rankings = dense_rank(ft_model, corpus_ids, corpus_docs, queries)
        ft_r1, ft_r5, ft_h1, ft_h5 = compute_recalls(ft_rankings, gold_ids, path_by_id)
    else:
        ft_r1 = ft_r5 = 0.0
        ft_h1 = ft_h5 = 0

    print("\n" + "=" * 72)
    print(f"{'檢索方法':<30} | {'Recall@1':<18} | {'Recall@5':<18}")
    print("-" * 72)
    print(
        f"{'1. 傳統關鍵字比對 (Keyword)':<27} | {kw_r1 * 100:6.2f}% ({kw_h1}/{total})   | {kw_r5 * 100:6.2f}% ({kw_h5}/{total})"
    )
    print(
        f"{'2. 未微調 bge-small-zh':<27} | {base_r1 * 100:6.2f}% ({base_h1}/{total})   | {base_r5 * 100:6.2f}% ({base_h5}/{total})"
    )
    if has_finetuned:
        print(
            f"{'3. 微調後 memerag-bge-zh':<26} | {ft_r1 * 100:6.2f}% ({ft_h1}/{total})   | {ft_r5 * 100:6.2f}% ({ft_h5}/{total})"
        )
    else:
        print(f"{'3. 微調後 memerag-bge-zh':<26} | {'(尚未訓練)':<18} | {'(尚未訓練)':<18}")
    print("=" * 72)


if __name__ == "__main__":
    main()
