import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

load_dotenv(os.path.join(BASE_DIR, ".env"))

from pipeline import (  # noqa: E402
    TRAINING_PAIRS_PATH,
    _parse_json_response,
    call_gemini_rest,
    get_gemini_api_key,
)

ALIAS_MAP_PATH = os.path.join(BASE_DIR, "alias_map.json")

SEED_BATCH_THEMES = [
    ("PTT / 八卦版與台灣網路經典黑話", "例如：我全都要、大人時代變了、這我、破防、急了、笑死、確實、太神啦、在座各位都是垃圾、我就爛"),
    ("Dcard / Threads / 聊天室日常情緒與敷衍表情", "例如：眼神死、表面微笑、已讀不回、我沒事、好喔、敷衍鼓掌、靈魂出竅、微笑面對、尷尬而不失禮貌的微笑"),
    ("《海綿寶寶》經典中配台詞與截圖迷因", "例如：神奇海螺、慶功派對結束了、派大星我們去抓水母、章魚哥厭世臉、蟹老闆數錢、太酷了"),
    ("《JOJO的奇妙冒險》名場面與經典台詞", "例如：我拒絕、這就是我的逃跑路線、歐拉歐拉、木大木大、DIO我不做人了、這味道是說謊的味道、覺悟"),
    ("湯姆貓與傑利鼠 / 動物反應迷因", "例如：湯姆貓打電話、湯姆貓熬夜黑眼圈、黑貓拍手、尷尬狗、悲傷貓咪、震驚貓咪、貓咪比讚哭泣"),
    ("台灣實況主與網紅經典梗", "例如：統神端火鍋、國動、杰哥不要、超負荷、太神啦、滑起來、沒料"),
    ("柴犬 / Cheems / Doge 迷因家族", "例如：我的刀盾、肌肉柴犬 vs 小廢柴、Bonk 敲頭色色柴犬、大無語柴犬、球狀柴犬"),
    ("動漫與二遊圈熱門迷因", "例如：明日方舟、Ave Mujica、MyGO!!!!! 為什麼要演奏春日影、咒術迴戰 2.5條悟會贏喔、孤獨搖滾波奇醬崩潰、芙莉蓮"),
    ("台灣上班族 / 社畜 / 學生期末厭世迷因", "例如：不想上班、早八、禮拜一症候群、薪水小偷、被甲方氣死、下班衝刺、教授我錯了、趕報告"),
    ("台灣諧音梗 / 流行語 / 抽象文化迷因", "例如：芭比Q了、尊嘟假嘟、穩了、太苦了、贏麻了、這波在第五層、真香定律、小朋友才做選擇"),
]

SEED_BATCH_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "query": {"type": "STRING"},
                    "positive": {"type": "STRING"},
                    "aliases": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["query", "positive", "aliases"],
            },
        }
    },
    "required": ["items"],
}


def _load_existing_pairs(path: str) -> set[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    if not os.path.exists(path):
        return seen
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            q = str(obj.get("query") or "").strip()
            pos = str(obj.get("positive") or obj.get("positive_doc") or "").strip()
            if q and pos:
                seen.add((q, pos))
    return seen


def _append_pairs(path: str, rows: list[dict]) -> int:
    if not rows:
        return 0
    seen = _load_existing_pairs(path)
    added = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            q = str(r.get("query") or "").strip()
            pos = str(r.get("positive") or "").strip()
            if not q or not pos or (q, pos) in seen:
                continue
            seen.add((q, pos))
            entry = {
                "query": q,
                "positive": pos,
                "positive_doc": pos,
                "source": r.get("source") or "seed_synth",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            added += 1
    return added


def _merge_aliases_safely(entries: list[dict]) -> int:
    """保留既有 alias_map.json 條目不覆蓋，僅補齊不重複的經典梗關鍵字與同義詞。"""
    alias_data: dict = {}
    if os.path.exists(ALIAS_MAP_PATH):
        try:
            with open(ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    alias_data = loaded
        except Exception:
            alias_data = {}

    added_keys = 0
    for item in entries:
        q = str(item.get("query") or "").strip()
        pos = str(item.get("positive") or "").strip()
        raw_aliases = [str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()]
        if q and q not in raw_aliases:
            raw_aliases.insert(0, q)
        if not raw_aliases:
            continue
        canonical = raw_aliases[0]
        for al in raw_aliases[:6]:
            if al not in alias_data:
                alias_data[al] = {
                    "canonical": canonical,
                    "aliases": raw_aliases[:6],
                    "visual_description": pos[:200],
                    "scenarios": [q] if q else [],
                    "scope": "global",
                    "source": "seed_synth",
                }
                added_keys += 1
            else:
                existing = alias_data[al]
                if isinstance(existing, dict):
                    ex_al = list(existing.get("aliases") or [])
                    for extra in raw_aliases[:6]:
                        if extra not in ex_al:
                            ex_al.append(extra)
                    existing["aliases"] = ex_al[:10]

    with open(ALIAS_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(alias_data, f, ensure_ascii=False, indent=2)
    return added_keys


def run_synth_mode(target_count: int = 320) -> None:
    try:
        api_key = get_gemini_api_key()
    except Exception:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[SeedDataset] 錯誤：找不到 GEMINI_API_KEY，請先於 meme_rag_backend/.env 設定 GEMINI_API_KEY 後再執行。")
        sys.exit(1)

    per_batch = max(32, (target_count // len(SEED_BATCH_THEMES)) + 4)
    collected_rows: list[dict] = []
    seen_queries: set[str] = set()

    print(f"[SeedDataset] 啟動 LLM 批量合成模式（目標 >= {target_count} 筆，共 {len(SEED_BATCH_THEMES)} 個主題批次）")

    for idx, (theme_title, theme_examples) in enumerate(SEED_BATCH_THEMES, 1):
        prompt = (
            "你是一位熟悉台灣 PTT、Dcard、Threads、巴哈姆特與華語聊天室文化的迷因資料庫專家。\n"
            f"請針對主題「{theme_title}」（{theme_examples}），生成 {per_batch} 筆彼此不重複的台灣經典梗圖／反應圖語意訓練配對。\n\n"
            "每筆必須包含：\n"
            "1. query：台灣網友在找這張圖時實際會輸入的口語搜尋詞、諧音梗或情境短句（例如「我全都要」、「眼神死」、「這我」、「表面微笑鼓掌」）。\n"
            "2. positive：完整且豐富的語意描述，必須包含：經典台詞/OCR文字、角色或作品出處、具體畫面動作表情，以及聊天室適用情境。\n"
            "3. aliases：2～4 個此梗圖的常用別名與同義搜尋詞陣列。\n"
            "請確保每筆之間主題不重複，且 query 貼近台灣社群真實用語。"
        )
        try:
            raw = call_gemini_rest(
                parts=[{"text": prompt}],
                generation_config={
                    "responseMimeType": "application/json",
                    "responseSchema": SEED_BATCH_SCHEMA,
                    "temperature": 0.7,
                },
                api_key=api_key,
                timeout=45,
            )
            parsed = _parse_json_response(raw)
            items = parsed.get("items") or []
            batch_added = 0
            for it in items:
                q = str(it.get("query") or "").strip()
                pos = str(it.get("positive") or "").strip()
                aliases = [str(a).strip() for a in (it.get("aliases") or []) if str(a).strip()]
                if not q or not pos or q in seen_queries:
                    continue
                seen_queries.add(q)
                collected_rows.append(
                    {
                        "query": q,
                        "positive": pos,
                        "aliases": aliases,
                        "source": "seed_synth",
                    }
                )
                batch_added += 1
            print(f"  [{idx}/{len(SEED_BATCH_THEMES)}] {theme_title} -> 生成 {batch_added} 筆（累計 {len(collected_rows)} 筆）")
        except Exception as exc:
            print(f"  [{idx}/{len(SEED_BATCH_THEMES)}] {theme_title} 失敗：{exc}")
        time.sleep(1.0)

    added_pairs = _append_pairs(TRAINING_PAIRS_PATH, collected_rows)
    added_aliases = _merge_aliases_safely(collected_rows)
    print(
        f"\n[SeedDataset] 完成！本次寫入 training_pairs.jsonl +{added_pairs} 筆（去重後），"
        f"同步合併更新 alias_map.json +{added_aliases} 個新別名鍵。"
    )


def run_hf_mode(dataset_ref: str) -> None:
    if not dataset_ref:
        print("[SeedDataset] 錯誤：使用 --mode hf 時必須指定 --dataset <HuggingFace名稱或本地CSV/JSON路徑>")
        sys.exit(1)

    try:
        from datasets import load_dataset
    except ImportError:
        print("[SeedDataset] 錯誤：缺少 datasets 套件，請先執行 pip install datasets")
        sys.exit(1)

    print(f"[SeedDataset] 正在載入資料集：{dataset_ref}")
    if os.path.isfile(dataset_ref):
        ext = os.path.splitext(dataset_ref)[1].lower()
        if ext == ".csv":
            ds = load_dataset("csv", data_files=dataset_ref, split="train")
        elif ext in (".json", ".jsonl"):
            ds = load_dataset("json", data_files=dataset_ref, split="train")
        else:
            raise ValueError(f"不支援的本地檔案格式：{ext}")
    else:
        ds_obj = load_dataset(dataset_ref)
        split_name = "train" if "train" in ds_obj else list(ds_obj.keys())[0]
        ds = ds_obj[split_name]

    cols = list(ds.column_names)
    print(f"[SeedDataset] 偵測到資料欄位：{cols}（共 {len(ds)} 筆）")

    query_candidates = ["query", "title", "keyword", "ocr", "text", "caption", "name"]
    pos_candidates = ["positive", "positive_doc", "explanation", "description", "meaning", "emotion", "caption", "ocr", "text"]

    q_col = next((c for c in query_candidates if c in cols), cols[0])
    p_cols = [c for c in pos_candidates if c in cols] or [cols[-1]]

    converted: list[dict] = []
    for row in ds:
        q = str(row.get(q_col) or "").strip()
        pos_parts = [
            f"{c}: {str(row.get(c) or '').strip()}"
            for c in p_cols
            if str(row.get(c) or "").strip()
        ]
        pos = " | ".join(pos_parts).strip()
        if not q or not pos:
            continue
        converted.append(
            {
                "query": q[:120],
                "positive": pos[:800],
                "source": f"hf:{os.path.basename(dataset_ref)}",
            }
        )

    added_pairs = _append_pairs(TRAINING_PAIRS_PATH, converted)
    print(f"[SeedDataset] 完成轉換！共寫入 training_pairs.jsonl +{added_pairs} 筆（已去重）。")


def main() -> None:
    parser = argparse.ArgumentParser(description="建置台灣經典梗圖訓練語料集（LLM 合成或 Hugging Face 轉換）")
    parser.add_argument("--mode", choices=["synth", "hf"], default="synth", help="語料來源模式（預設 synth）")
    parser.add_argument("--dataset", type=str, default="", help="HF 資料集名稱或本地 CSV/JSON 路徑（--mode hf 時使用）")
    parser.add_argument("--count", type=int, default=320, help="synth 模式目標生成筆數（預設 320）")
    args = parser.parse_args()

    if args.mode == "synth":
        run_synth_mode(target_count=args.count)
    else:
        run_hf_mode(dataset_ref=args.dataset)


if __name__ == "__main__":
    main()
