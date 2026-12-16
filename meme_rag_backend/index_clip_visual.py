import argparse
import io
import os
import sys

import requests
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from clip_engine import _ensure_clip_loaded, get_clip_collection, upsert_clip_image_item  # noqa: E402
from pipeline import get_collection  # noqa: E402


def index_remote_clean_memes(limit: int = 120, include_all_gallery: bool = False) -> int:
    _ensure_clip_loaded(local_only=False)
    main_col = get_collection()
    clip_col = get_clip_collection()

    existing_clip_ids = set((clip_col.get(include=[]) or {}).get("ids") or [])
    res = main_col.get(where={"source_type": "remote_gallery"}, include=["metadatas", "documents"])
    ids = res.get("ids") or []
    metas = res.get("metadatas") or []
    docs = res.get("documents") or []

    todo = []
    for mid, meta, doc in zip(ids, metas, docs):
        m = dict(meta or {})
        if not include_all_gallery and not str(mid).startswith("clean_"):
            continue
        if mid in existing_clip_ids:
            continue
        img_url = str(m.get("image_url") or m.get("public_url") or "").strip()
        if not img_url.startswith("http"):
            continue
        todo.append((mid, m, doc or "", img_url))

    if limit > 0:
        todo = todo[:limit]

    print(f"[ClipIndexer] 待編碼圖像向量：{len(todo)} 筆（已存在 {len(existing_clip_ids)} 筆）")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    ok_count = 0
    for idx, (mid, meta, doc, img_url) in enumerate(todo, 1):
        try:
            resp = requests.get(img_url, headers=headers, timeout=8)
            if resp.status_code != 200 or not resp.content:
                continue
            with Image.open(io.BytesIO(resp.content)) as pil_img:
                pil_img.seek(0)
                clip_meta = {
                    "image_url": img_url,
                    "title": str(meta.get("canonical_name") or meta.get("quote") or mid)[:120],
                    "series": str(meta.get("series") or "clean_meme"),
                    "is_animated": img_url.lower().endswith((".gif", ".webp")),
                }
                if upsert_clip_image_item(mid, pil_img, clip_meta, document_text=doc, local_only=True):
                    ok_count += 1
                    if ok_count % 10 == 0 or idx == len(todo):
                        print(f"  -> 已編碼 {ok_count}/{len(todo)} 張...")
        except Exception:
            continue
    print(f"[ClipIndexer] 完成！成功寫入 {ok_count} 筆圖像向量至 meme_visual_clip。")
    return ok_count


def main() -> None:
    parser = argparse.ArgumentParser(description="建立 Chinese-CLIP 跨模態圖像向量索引")
    parser.add_argument("--limit", type=int, default=120, help="最多編碼張數（0 代表全部，預設 120）")
    parser.add_argument("--all-gallery", action="store_true", help="一併索引 Ave Mujica / MyGO 截圖")
    args = parser.parse_args()
    index_remote_clean_memes(limit=args.limit, include_all_gallery=args.all_gallery)


if __name__ == "__main__":
    main()
