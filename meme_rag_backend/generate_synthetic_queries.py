import argparse
import json
import os
import sys
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline import (  # noqa: E402
    TRAINING_PAIRS_PATH,
    _parse_json_response,
    call_gemini_rest,
    get_collection,
)

QUERY_GEN_SCHEMA = {
    "type": "ARRAY",
    "items": {"type": "STRING"},
    "description": "5 句台灣網友常用的模糊口語搜尋查詢",
}


def load_existing_pairs(path: str) -> tuple[set[tuple[str, str]], dict[str, int]]:
    existing_keys: set[tuple[str, str]] = set()
    synthetic_counts: dict[str, int] = {}
    if not os.path.exists(path):
        return existing_keys, synthetic_counts

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                q = str(obj.get("query", "")).strip()
                mid = str(obj.get("meme_id", "")).strip()
                if q and mid:
                    existing_keys.add((q, mid))
                    if obj.get("source") == "synthetic_gemini":
                        synthetic_counts[mid] = synthetic_counts.get(mid, 0) + 1
            except json.JSONDecodeError:
                continue
    return existing_keys, synthetic_counts


def generate_queries_for_meme(doc: str, meta: dict, num_queries: int = 5) -> list[str]:
    prompt = (
        "你是一個熟悉台灣 PTT、Dcard、巴哈姆特、Threads 與 Discord 聊天的資深網友。\n"
        "以下是一張梗圖的語意資料：\n"
        f"{doc}\n\n"
        f"請模擬真實台灣網友在找這張梗圖卻一時想不起正確名字時的輸入習慣，為這張圖生成 {num_queries} 句不同的搜尋查詢：\n"
        "1. 必須是口語、簡短、模糊的搜尋詞（約 4~18 字）。\n"
        "2. 至少包含：情緒或聊天使用情境（例如什麼場合想丟這張圖）、畫面模糊印象、角色外號或台灣網路諧音梗／空耳／黑話。\n"
        "3. 盡量不要直接照抄原圖完整字幕，要能考驗模型的「語意理解與諧音聯想」能力。\n"
        f"請只回傳包含 {num_queries} 個字串的 JSON 陣列。"
    )
    raw = call_gemini_rest(
        parts=[{"text": prompt}],
        generation_config={
            "responseMimeType": "application/json",
            "responseSchema": QUERY_GEN_SCHEMA,
            "temperature": 0.7,
        },
        timeout=25,
    )
    parsed = _parse_json_response(raw)
    if not isinstance(parsed, list):
        raise ValueError(f"Gemini 回傳非陣列格式：{parsed}")
    cleaned = [str(item).strip() for item in parsed if str(item).strip()]
    return cleaned[:num_queries]


def main():
    parser = argparse.ArgumentParser(
        description="從 ChromaDB 讀取梗圖語意描述，呼叫 Gemini 生成台灣網友口語查詢寫入 training_pairs.jsonl"
    )
    parser.add_argument("--num-queries", type=int, default=5, help="每張圖生成的查詢句數（預設 5）")
    parser.add_argument("--force", action="store_true", help="即使該圖已有生成紀錄仍重新生成")
    args = parser.parse_args()

    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []

    if not ids:
        print("[generate_synthetic_queries] ChromaDB 目前沒有任何梗圖資料，請先上傳梗圖。")
        return

    existing_keys, synthetic_counts = load_existing_pairs(TRAINING_PAIRS_PATH)
    added_count = 0

    print(f"[generate_synthetic_queries] 共讀取 {len(ids)} 筆梗圖資料，開始生成口語訓練查詢...")
    with open(TRAINING_PAIRS_PATH, "a", encoding="utf-8") as out_f:
        for idx, (meme_id, doc, meta) in enumerate(zip(ids, docs, metas), start=1):
            meta_dict = meta or {}
            filename = os.path.basename(meta_dict.get("file_path", meme_id))

            if not args.force and synthetic_counts.get(meme_id, 0) >= args.num_queries:
                print(f"  [{idx}/{len(ids)}] {filename} 已有 {synthetic_counts[meme_id]} 筆合成查詢，略過。")
                continue

            try:
                queries = generate_queries_for_meme(doc or "", meta_dict, num_queries=args.num_queries)
            except Exception as exc:
                print(f"  [{idx}/{len(ids)}] {filename} 生成失敗：{exc}")
                continue

            print(f"  [{idx}/{len(ids)}] {filename} -> {queries}")
            for q in queries:
                if (q, meme_id) in existing_keys:
                    continue
                record = {
                    "query": q,
                    "meme_id": meme_id,
                    "positive_doc": doc or "",
                    "file_path": meta_dict.get("file_path", ""),
                    "source": "synthetic_gemini",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                existing_keys.add((q, meme_id))
                added_count += 1

    print(f"[generate_synthetic_queries] 完成！本次新增 {added_count} 筆訓練樣本至 {TRAINING_PAIRS_PATH}")


if __name__ == "__main__":
    main()
