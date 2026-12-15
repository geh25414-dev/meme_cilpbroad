import argparse
import hashlib
import os
import re
import sys

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline import get_collection, get_embeddings_batch  # noqa: E402

GALLERY_URL = "https://ave-mujica-images.pages.dev/"
SERIES_NAME_MAP = {
    "ave-mujica": "Ave Mujica",
    "mygo": "MyGO!!!!!",
}


def _extract_items_from_js_bundle(js_text: str, base_origin: str) -> list[dict]:
    """從 Vite 前端 bundle 中解析出 Ave Mujica 與 MyGO!!!!! 的完整台詞與 .webp 直連網址。"""
    var_map = dict(re.findall(r'([A-Za-z0-9_$]+)="/assets/([^"]+\.webp)"', js_text))
    glob_pairs = re.findall(
        r'"\.\./\.\./assets/webp/([^/]+)/([^"]+)\.webp":([A-Za-z0-9_$]+)',
        js_text,
    )

    items: list[dict] = []
    seen_ids: set[str] = set()
    origin = base_origin.rstrip("/")

    for series_slug, raw_quote, var_name in glob_pairs:
        asset_rel = var_map.get(var_name)
        if not asset_rel:
            continue
        series = SERIES_NAME_MAP.get(series_slug.lower(), series_slug)
        quote = raw_quote.strip()
        if not quote:
            continue
        image_url = f"{origin}/assets/{asset_rel}"
        h = hashlib.sha1(f"{series}|{image_url}".encode("utf-8")).hexdigest()[:12]
        series_key = re.sub(r"[^a-z0-9]+", "", series.lower()) or "gallery"
        doc_id = f"web_gallery_{series_key}_{h}"
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        items.append(
            {
                "doc_id": doc_id,
                "series": series,
                "quote": quote,
                "image_url": image_url,
            }
        )
    return items


def fetch_gallery_items_via_playwright(gallery_url: str = GALLERY_URL) -> list[dict]:
    """使用無頭 Playwright 開啟截圖搜尋站，攔截前端載入的 JS/JSON 資源並備援讀取分頁 DOM。"""
    from playwright.sync_api import sync_playwright

    js_urls: list[str] = []
    dom_items: list[dict] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        def on_response(resp):
            u = resp.url
            if "/assets/index-" in u and u.endswith(".js") and u not in js_urls:
                js_urls.append(u)

        page.on("response", on_response)
        page.goto(gallery_url, wait_until="networkidle", timeout=30000)

        # 若有攔截到 Vite 主 JS bundle，直接完整解析雙系列 2,000+ 筆資料
        for js_u in js_urls:
            try:
                resp = requests.get(js_u, timeout=20)
                if resp.status_code == 200 and resp.text:
                    parsed = _extract_items_from_js_bundle(resp.text, gallery_url)
                    if parsed:
                        browser.close()
                        return parsed
            except Exception:
                continue

        # 備援：分別點擊 Ave Mujica 與 MyGO!!!!! 分頁從 DOM 擷取
        for tab_label, series_name in (("Ave Mujica", "Ave Mujica"), ("MyGO!!!!!", "MyGO!!!!!")):
            try:
                page.locator(
                    f"button:has-text('{tab_label}'), [role=tab]:has-text('{tab_label}')"
                ).first.click(timeout=5000)
                page.wait_for_timeout(1200)
            except Exception:
                pass
            for _ in range(3):
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                page.wait_for_timeout(500)
            raw = page.evaluate(
                """() => Array.from(document.querySelectorAll('img'))
                    .filter(i => i.src && i.src.includes('/assets/') && !i.src.includes('logo') && !i.src.includes('background'))
                    .map(i => ({ src: i.src, quote: (i.alt || '').trim() }))"""
            )
            series_key = re.sub(r"[^a-z0-9]+", "", series_name.lower())
            for r in raw or []:
                img_u = str(r.get("src") or "").strip()
                q = str(r.get("quote") or "").strip()
                if not img_u or not q:
                    continue
                h = hashlib.sha1(f"{series_name}|{img_u}".encode("utf-8")).hexdigest()[:12]
                dom_items.append(
                    {
                        "doc_id": f"web_gallery_{series_key}_{h}",
                        "series": series_name,
                        "quote": q,
                        "image_url": img_u,
                    }
                )
        browser.close()
    return dom_items


def ingest_web_gallery(gallery_url: str = GALLERY_URL, batch_size: int = 128) -> dict:
    print(f"[WebGallery] 正在透過 Playwright 擷取截圖站：{gallery_url}")
    items = fetch_gallery_items_via_playwright(gallery_url)
    if not items:
        raise RuntimeError("未能從截圖站擷取到任何台詞與截圖資料")

    collection = get_collection()
    existing_map: dict[str, tuple[str, str]] = {}
    try:
        existing_res = collection.get(
            where={"source_type": "remote_gallery"},
            include=["metadatas"],
        )
        for did, meta in zip(
            existing_res.get("ids") or [],
            existing_res.get("metadatas") or [],
        ):
            m = dict(meta or {})
            existing_map[did] = (
                str(m.get("image_url") or ""),
                str(m.get("quote") or ""),
            )
    except Exception:
        pass

    to_upsert: list[dict] = []
    skipped_by_series: dict[str, int] = {}
    total_by_series: dict[str, int] = {}

    for item in items:
        s = item["series"]
        total_by_series[s] = total_by_series.get(s, 0) + 1
        prev = existing_map.get(item["doc_id"])
        if prev is not None and prev[0] == item["image_url"] and prev[1] == item["quote"]:
            skipped_by_series[s] = skipped_by_series.get(s, 0) + 1
            continue
        to_upsert.append(item)

    written_by_series: dict[str, int] = {}
    for start in range(0, len(to_upsert), batch_size):
        chunk = to_upsert[start : start + batch_size]
        docs = [f"{r['series']} 台詞：{r['quote']}" for r in chunk]
        embeddings = get_embeddings_batch(docs)
        ids = [r["doc_id"] for r in chunk]
        metadatas = [
            {
                "source_type": "remote_gallery",
                "series": r["series"],
                "quote": r["quote"],
                "image_url": r["image_url"],
                "public_url": r["image_url"],
                "community_aliases": r["quote"],
                "ocr_and_lyrics": r["quote"],
                "visual_description": f"{r['series']} 台詞截圖：{r['quote']}",
            }
            for r in chunk
        ]
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=docs,
            metadatas=metadatas,
        )
        for r in chunk:
            s = r["series"]
            written_by_series[s] = written_by_series.get(s, 0) + 1

    print("[WebGallery] 索引完成統計：")
    for s in sorted(total_by_series.keys()):
        print(
            f"  - {s}: 擷取 {total_by_series[s]} 筆 | 新增/更新 {written_by_series.get(s, 0)} 筆 | 跳過 {skipped_by_series.get(s, 0)} 筆"
        )
    return {
        "total_by_series": total_by_series,
        "written_by_series": written_by_series,
        "skipped_by_series": skipped_by_series,
    }


def main():
    parser = argparse.ArgumentParser(
        description="靜態截圖站索引腳本（支援 Ave Mujica 與 MyGO!!!!! 雙系列台詞截圖 URL 寫入 ChromaDB）。"
    )
    parser.add_argument("--url", default=GALLERY_URL, help="截圖搜尋網站網址")
    args = parser.parse_args()
    ingest_web_gallery(args.url)


if __name__ == "__main__":
    main()
