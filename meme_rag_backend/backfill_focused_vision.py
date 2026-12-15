import argparse
import asyncio
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from google_retriever import ResidentGoogleImagesRetriever  # noqa: E402
from knowledge_distiller import _enrich_video_meme_with_web_image_and_focused_vision  # noqa: E402
from pipeline import TRAINING_PAIRS_PATH, get_collection, get_embedding  # noqa: E402


def _update_pairs_file(path: str, updated_docs: dict[str, str]) -> int:
    if not updated_docs or not os.path.exists(path):
        return 0
    lines_out: list[str] = []
    changed = 0
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                lines_out.append(line)
                continue
            mid = str(obj.get("meme_id") or "").strip()
            if mid in updated_docs:
                obj["positive_doc"] = updated_docs[mid]
                changed += 1
            lines_out.append(json.dumps(obj, ensure_ascii=False))
    with open(path, "w", encoding="utf-8") as f:
        for l in lines_out:
            f.write(l + "\n")
    return changed


async def run_backfill(limit: int = 5, interval: float = 1.5, force: bool = False) -> None:
    col = get_collection()
    res = col.get(where={"source_type": "knowledge_base"}, include=["metadatas", "documents"])
    ids = res.get("ids") or []
    metas = res.get("metadatas") or []
    docs = res.get("documents") or []

    candidates: list[tuple[str, dict, str]] = []
    for mid, meta, doc in zip(ids, metas, docs):
        m = dict(meta or {})
        if not force and m.get("focused_vision_enriched"):
            continue
        aliases = [a.strip() for a in str(m.get("community_aliases") or "").split(",") if a.strip()]
        if not aliases and not m.get("canonical_name"):
            continue
        candidates.append((mid, m, doc or ""))

    total_eligible = len(candidates)
    if limit > 0:
        candidates = candidates[:limit]

    print(f"[BackfillVision] 待補齊知識條目：{total_eligible} 筆（本次處理 {len(candidates)} 筆）")
    if not candidates:
        return

    retriever = ResidentGoogleImagesRetriever()
    await retriever.start()
    updated_docs: dict[str, str] = {}
    enriched_count = 0

    try:
        for idx, (mid, meta, old_doc) in enumerate(candidates, 1):
            aliases = [a.strip() for a in str(meta.get("community_aliases") or "").split(",") if a.strip()]
            meme_name = str(meta.get("canonical_name") or (aliases[0] if aliases else "")).strip()
            old_vis = str(meta.get("visual_description") or "").strip()
            origin_lore = str(meta.get("origin_lore") or "").strip()
            emotion_tags = str(meta.get("emotion_tags") or "").strip()
            aliases_str = str(meta.get("community_aliases") or "").strip()

            video_hint = f"{meme_name} | {old_vis}".strip(" |")
            print(f"\n[{idx}/{len(candidates)}] {meme_name}")
            print(f"  舊視覺描述：{old_vis[:90] or '(空)'}")

            focused_vis = await _enrich_video_meme_with_web_image_and_focused_vision(
                meme_name=meme_name,
                video_hint=video_hint,
                origin_lore=origin_lore,
                retriever=retriever,
            )
            if not focused_vis:
                print("  -> 未取得聚焦視覺描述，略過")
                continue

            new_vis = f"{focused_vis}（{old_vis}）" if old_vis else focused_vis
            meta["visual_description"] = new_vis
            meta["focused_vision_enriched"] = True

            new_doc = (
                f"社群別名與聯想詞：{aliases_str} | "
                f"畫面動作描述：{new_vis} | "
                f"梗來源與典故：{origin_lore} | "
                f"情緒與情境標籤：{emotion_tags}"
            )
            vec = await asyncio.to_thread(get_embedding, new_doc)
            col.update(
                ids=[mid],
                embeddings=[vec],
                documents=[new_doc],
                metadatas=[meta],
            )
            updated_docs[mid] = new_doc
            enriched_count += 1
            print(f"  新聚焦描述：{focused_vis}")

            if idx < len(candidates) and interval > 0:
                await asyncio.sleep(interval)
    finally:
        await retriever.stop()

    tp_changed = _update_pairs_file(TRAINING_PAIRS_PATH, updated_docs)
    ep_changed = _update_pairs_file(os.path.join(BASE_DIR, "eval_pairs.jsonl"), updated_docs)
    print(
        f"\n[BackfillVision] 完成！成功補齊 {enriched_count}/{len(candidates)} 筆 | "
        f"同步更新 training_pairs.jsonl ({tp_changed} 筆), eval_pairs.jsonl ({ep_changed} 筆)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="為既有知識庫條目補齊上網搜乾淨梗圖＋聚焦視覺描述")
    parser.add_argument("--limit", type=int, default=5, help="本次處理筆數（0 代表全部，預設 5）")
    parser.add_argument("--interval", type=float, default=1.5, help="每筆間隔秒數（預設 1.5）")
    parser.add_argument("--force", action="store_true", help="強制重跑已補齊過的條目")
    args = parser.parse_args()
    asyncio.run(run_backfill(limit=args.limit, interval=args.interval, force=args.force))


if __name__ == "__main__":
    main()
