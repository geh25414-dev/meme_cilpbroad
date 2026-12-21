import argparse
import asyncio
import hashlib
import json
import os
import sys

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline import (  # noqa: E402
    _parse_json_response,
    call_gemini_rest,
    get_collection,
    get_embeddings_batch,
)

IMGFLIP_TRANSLATE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "zh_name": {"type": "STRING"},
                    "visual_desc": {"type": "STRING"},
                    "scenarios": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["id", "zh_name", "visual_desc", "scenarios"],
            },
        }
    },
    "required": ["items"],
}


def _translate_imgflip_batch(batch: list[dict]) -> dict[str, dict]:
    compact = [{"id": str(m["id"]), "name": str(m["name"])} for m in batch]
    prompt = (
        "你是一位熟悉台灣 PTT、Dcard 與歐美經典迷因文化的專家。\n"
        "以下是一批 Imgflip 經典純梗圖模板的 id 與英文名稱：\n"
        f"{json.dumps(compact, ensure_ascii=False)}\n\n"
        "請為每一張模板輸出對應的繁體中文知識：\n"
        "1. id：原樣保留輸入的 id。\n"
        "2. zh_name：台灣網友常用的中文名稱（例如「德瑞克二選一」、「兩顆紅色按鈕好難選」、「火燒房子一切都好 (This Is Fine)」）。\n"
        "3. visual_desc：簡潔客觀的畫面動作與構圖描述（1 句）。\n"
        "4. scenarios：3～5 句台灣聊天室會發這張圖的情緒或生活情境（例如「面對兩個都很難的選擇陷入糾結」、「明知情況很慘還要假裝沒事」）。"
    )
    try:
        raw = call_gemini_rest(
            parts=[{"text": prompt}],
            generation_config={
                "responseMimeType": "application/json",
                "responseSchema": IMGFLIP_TRANSLATE_SCHEMA,
                "temperature": 0.25,
            },
            timeout=45,
        )
        parsed = _parse_json_response(raw)
        out: dict[str, dict] = {}
        for it in parsed.get("items") or []:
            mid = str(it.get("id") or "").strip()
            if mid:
                out[mid] = it
        return out
    except Exception as exc:
        print(f"[CleanMemes] Gemini 翻譯批次失敗（改用英文原名）：{exc}")
        return {}


def ingest_imgflip(limit: int = 100) -> int:
    print("[CleanMemes] 正在抓取 Imgflip 全球 Top 100 經典純梗圖模板...")
    resp = requests.get(
        "https://api.imgflip.com/get_memes",
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=12,
    )
    resp.raise_for_status()
    memes = (resp.json().get("data") or {}).get("memes") or []
    if limit > 0:
        memes = memes[:limit]

    col = get_collection()
    existing_ids = set((col.get(where={"source_type": "remote_gallery"}, include=[]) or {}).get("ids") or [])

    todo = [m for m in memes if f"clean_imgflip_{m['id']}" not in existing_ids and str(m.get("url") or "").startswith("http")]
    print(f"[CleanMemes] Imgflip 取得 {len(memes)} 筆，需新增索引 {len(todo)} 筆（跳過已存在 {len(memes) - len(todo)} 筆）")
    if not todo:
        return 0

    translated: dict[str, dict] = {}
    batch_size = 20
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        print(f"  -> 正在用 Gemini 補齊繁體中文情境 ({start + 1}~{start + len(chunk)}/{len(todo)})...")
        translated.update(_translate_imgflip_batch(chunk))

    ids: list[str] = []
    docs: list[str] = []
    metas: list[dict] = []
    for m in todo:
        raw_id = str(m["id"])
        doc_id = f"clean_imgflip_{raw_id}"
        en_name = str(m.get("name") or "").strip()
        img_url = str(m.get("url") or "").strip()
        tr = translated.get(raw_id) or {}
        zh_name = str(tr.get("zh_name") or en_name).strip()
        vis = str(tr.get("visual_desc") or "").strip()
        scenarios = [str(s).strip() for s in (tr.get("scenarios") or []) if str(s).strip()]
        scen_str = " / ".join(scenarios)

        doc_text = (
            f"經典迷因模板：{zh_name} ({en_name}) | "
            f"畫面特徵：{vis} | "
            f"適用情緒與情境：{scen_str}"
        )
        ids.append(doc_id)
        docs.append(doc_text)
        metas.append(
            {
                "source_type": "remote_gallery",
                "series": "經典迷因模板",
                "quote": f"{zh_name} | {scen_str}" if scen_str else zh_name,
                "canonical_name": zh_name,
                "en_name": en_name,
                "image_url": img_url,
                "public_url": img_url,
                "community_aliases": f"{zh_name}, {en_name}",
                "visual_description": vis,
                "emotion_tags": scen_str,
            }
        )

    embs = get_embeddings_batch(docs)
    for i in range(0, len(ids), 200):
        col.upsert(
            ids=ids[i : i + 200],
            embeddings=embs[i : i + 200],
            documents=docs[i : i + 200],
            metadatas=metas[i : i + 200],
        )
    print(f"[CleanMemes] Imgflip 成功寫入 {len(ids)} 筆乾淨迷因模板至 ChromaDB！")
    return len(ids)


async def ingest_memestw(limit: int = 50) -> int:
    from google_retriever import ResidentGoogleImagesRetriever

    print("[CleanMemes] 正在透過 Playwright 抓取台灣梗圖倉庫 (memes.tw/wtf/api)...")
    retriever = ResidentGoogleImagesRetriever()
    await retriever.start()
    items: list[dict] = []
    try:
        if retriever._context is None:
            print("[CleanMemes] 警告：Playwright 無法啟動，略過 memes.tw。")
            return 0
        page = await retriever._context.new_page()
        seen_mids: set[str] = set()
        max_pages = max(1, (limit // 20) + 2) if limit > 0 else 10
        try:
            for p_num in range(1, max_pages + 1):
                api_url = "https://memes.tw/wtf/api" if p_num == 1 else f"https://memes.tw/wtf/api?page={p_num}"
                await page.goto(api_url, wait_until="domcontentloaded", timeout=15000)
                raw_text = await page.inner_text("body")
                data = json.loads(raw_text)
                if not isinstance(data, list) or not data:
                    break
                added_in_page = 0
                for row in data:
                    mid = str(row.get("id") or "")
                    if mid and mid not in seen_mids:
                        seen_mids.add(mid)
                        items.append(row)
                        added_in_page += 1
                if added_in_page == 0 or (limit > 0 and len(items) >= limit):
                    break
            if limit > 0:
                items = items[:limit]
        finally:
            await page.close()
    except Exception as exc:
        print(f"[CleanMemes] memes.tw 抓取失敗：{exc}")
    finally:
        await retriever.stop()

    if not items:
        return 0

    col = get_collection()
    existing_ids = set((col.get(where={"source_type": "remote_gallery"}, include=[]) or {}).get("ids") or [])

    ids, docs, metas = [], [], []
    for it in items:
        mid = str(it.get("id") or "")
        src = str(it.get("src") or "").strip()
        title = str(it.get("title") or "").strip()
        hashtag = str(it.get("hashtag") or "").strip()
        contest = str((it.get("contest") or {}).get("name") or "").strip()
        if not mid or not src.startswith("http"):
            continue
        doc_id = f"clean_memestw_{mid}"
        if doc_id in existing_ids:
            continue
        doc_text = f"台灣梗圖：{title} | 分類：{contest} | 標籤：{hashtag}"
        ids.append(doc_id)
        docs.append(doc_text)
        metas.append(
            {
                "source_type": "remote_gallery",
                "series": "台灣梗圖倉庫",
                "quote": f"{title} {hashtag}".strip(),
                "canonical_name": title,
                "image_url": src,
                "public_url": src,
                "community_aliases": f"{title}, {hashtag}".strip(", "),
                "view_count": int(it.get("pageview") or 0),
            }
        )

    if not ids:
        print("[CleanMemes] memes.tw 沒有新的未收錄項目。")
        return 0

    embs = get_embeddings_batch(docs)
    for i in range(0, len(ids), 200):
        col.upsert(
            ids=ids[i : i + 200],
            embeddings=embs[i : i + 200],
            documents=docs[i : i + 200],
            metadatas=metas[i : i + 200],
        )
    print(f"[CleanMemes] memes.tw 成功寫入 {len(ids)} 筆台灣熱門梗圖至 ChromaDB！")
    return len(ids)


def ingest_hf_dataset(dataset_repo: str, limit: int = 200) -> int:
    try:
        from datasets import load_dataset
    except ImportError:
        print("[CleanMemes] 錯誤：請先安裝 datasets 套件。")
        return 0

    print(f"[CleanMemes] 正在載入 Hugging Face 資料集：{dataset_repo}...")
    ds_obj = load_dataset(dataset_repo)
    split_name = "train" if "train" in ds_obj else list(ds_obj.keys())[0]
    ds = ds_obj[split_name]
    cols = list(ds.column_names)
    print(f"[CleanMemes] 偵測欄位：{cols}（總筆數 {len(ds)}）")

    url_col = next((c for c in ("image_url", "url", "src", "img_url", "link") if c in cols), "")
    if not url_col:
        print("[CleanMemes] 提示：此資料集未提供公開圖片 URL 欄位，無法直接無下載索引。")
        return 0

    col = get_collection()
    existing_ids = set((col.get(where={"source_type": "remote_gallery"}, include=[]) or {}).get("ids") or [])
    text_cols = [c for c in cols if c != url_col]

    ids, docs, metas = [], [], []
    for row in ds:
        if limit > 0 and len(ids) >= limit:
            break
        img_url = str(row.get(url_col) or "").strip()
        if not img_url.startswith("http"):
            continue
        url_hash = hashlib.md5(img_url.encode("utf-8")).hexdigest()[:12]
        doc_id = f"clean_hf_{url_hash}"
        if doc_id in existing_ids:
            continue
        existing_ids.add(doc_id)

        parts = [str(row.get(c) or "").strip() for c in text_cols if str(row.get(c) or "").strip()]
        quote = " | ".join(parts)[:350]
        if not quote:
            continue
        ids.append(doc_id)
        docs.append(f"華語反應梗圖：{quote}")
        metas.append(
            {
                "source_type": "remote_gallery",
                "series": "華語梗圖庫",
                "quote": quote,
                "image_url": img_url,
                "public_url": img_url,
            }
        )

    if not ids:
        return 0
    embs = get_embeddings_batch(docs)
    for i in range(0, len(ids), 200):
        col.upsert(
            ids=ids[i : i + 200],
            embeddings=embs[i : i + 200],
            documents=docs[i : i + 200],
            metadatas=metas[i : i + 200],
        )
    print(f"[CleanMemes] Hugging Face ({dataset_repo}) 成功寫入 {len(ids)} 筆！")
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="匯入乾淨自有通用梗圖庫至 ChromaDB")
    parser.add_argument("--source", choices=["imgflip", "memestw", "hf", "all"], default="imgflip")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--dataset", type=str, default="ousyu66/chinese-reaction-meme-usage")
    args = parser.parse_args()

    total = 0
    if args.source in ("imgflip", "all"):
        total += ingest_imgflip(limit=args.limit)
    if args.source in ("memestw", "all"):
        total += asyncio.run(ingest_memestw(limit=args.limit))
    if args.source in ("hf", "all"):
        total += ingest_hf_dataset(args.dataset, limit=args.limit)
    print(f"\n[CleanMemes] 全部完成，本次共新增 {total} 筆乾淨梗圖至 ChromaDB。")


if __name__ == "__main__":
    main()
