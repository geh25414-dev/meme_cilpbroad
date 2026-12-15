import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from google_retriever import ResidentGoogleImagesRetriever  # noqa: E402
from knowledge_distiller import (  # noqa: E402
    SKIPPED_COMPILATIONS_LOG,
    ingest_reference_url,
    is_compilation_video_title,
    record_skipped_compilation,
)
from pipeline import get_collection  # noqa: E402


def _load_entries(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("url"):
                    rows.append(obj)
            except Exception:
                continue
    return rows


def _save_entries(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def scan_existing_kb_for_compilations() -> int:
    """掃描現有 ChromaDB knowledge_base 中的舊影片資料，將標題或來源含合集/盤點的條目補錄至 skipped_compilations.jsonl。"""
    col = get_collection()
    res = col.get(where={"source_type": "knowledge_base"}, include=["metadatas", "documents"])
    metas = res.get("metadatas") or []
    docs = res.get("documents") or []

    existing_urls = {str(r.get("url") or "").strip() for r in _load_entries(SKIPPED_COMPILATIONS_LOG)}
    added = 0
    for meta, doc in zip(metas, docs):
        m = dict(meta or {})
        src_url = str(m.get("source_url") or m.get("public_url") or "").strip()
        if not src_url.startswith(("http://", "https://")) or src_url in existing_urls:
            continue
        is_video = any(d in src_url.lower() for d in ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")) or bool(
            m.get("is_video_kb")
        )
        if not is_video:
            continue
        candidate_title = str(m.get("ocr_and_lyrics") or m.get("canonical_name") or "").strip()
        doc_ref = ""
        if doc and "參考來源：" in doc:
            doc_ref = doc.split("參考來源：", 1)[-1].split("|", 1)[0].strip()
        check_text = f"{candidate_title} {doc_ref}".strip()
        if is_compilation_video_title(check_text):
            display_title = doc_ref or candidate_title or src_url
            record_skipped_compilation(src_url, display_title, reason="existing_kb_compilation")
            existing_urls.add(src_url)
            added += 1
    return added


async def interactive_review(scan_kb: bool = False, scan_only: bool = False) -> None:
    if scan_kb or not os.path.exists(SKIPPED_COMPILATIONS_LOG):
        added = scan_existing_kb_for_compilations()
        print(f"[ReviewCompilations] 已掃描現有 ChromaDB 知識庫，新增 {added} 筆合集／盤點影片紀錄。")

    all_rows = _load_entries(SKIPPED_COMPILATIONS_LOG)
    if scan_only:
        pending_cnt = sum(1 for r in all_rows if r.get("status", "pending") not in ("processed", "discarded"))
        print(f"[ReviewCompilations] 目前待審核合集共 {pending_cnt} 支。")
        return

    if not all_rows:
        print(f"[ReviewCompilations] 目前沒有待處理的合集影片紀錄（{SKIPPED_COMPILATIONS_LOG} 為空）。")
        return

    pending_indices = [
        idx for idx, r in enumerate(all_rows)
        if r.get("status", "pending") not in ("processed", "discarded")
    ]
    if not pending_indices:
        print("[ReviewCompilations] 所有合集影片都已處理或放棄完畢！")
        return

    print(f"\n=== 待審核合集／盤點影片清單（共 {len(pending_indices)} 支） ===")
    print("選項說明：")
    print("  [1] 使用 --audio-fallback 聽旁白拆解蒸餾（推薦給無外掛字幕但有旁白的合集）")
    print("  [2] 僅用現有字幕／標題強制蒸餾（不下載音軌）")
    print("  [3] 直接放棄（標記為 discarded，日後不再提示）")
    print("  [s] 暫時跳過（留在清單中下次再挑）")
    print("  [q] 儲存目前進度並結束\n")

    retriever = None
    processed_cnt = 0
    discarded_cnt = 0

    try:
        for step_no, row_idx in enumerate(pending_indices, 1):
            item = all_rows[row_idx]
            title = str(item.get("title") or "(無標題)").strip()
            url = str(item.get("url") or "").strip()
            print("------------------------------------------------------------")
            print(f"[{step_no}/{len(pending_indices)}] {title}")
            print(f"網址：{url}")

            while True:
                choice = input("請選擇處理方式 [1=聽旁白拆解 / 2=僅字幕蒸餾 / 3=放棄 / s=跳過 / q=離開]: ").strip().lower()
                if choice in ("1", "2", "3", "s", "q"):
                    break
                print("  無效輸入，請輸入 1、2、3、s 或 q。")

            if choice == "q":
                print("\n[ReviewCompilations] 已儲存進度並離開。")
                break
            if choice == "s":
                print("  -> 暫時跳過，保留於待處理清單。")
                continue
            if choice == "3":
                item["status"] = "discarded"
                item["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                _save_entries(SKIPPED_COMPILATIONS_LOG, all_rows)
                discarded_cnt += 1
                print("  -> 已標記為放棄。")
                continue

            use_audio = choice == "1"
            if retriever is None:
                retriever = ResidentGoogleImagesRetriever()
                await retriever.start()

            print(f"  -> 開始例外處理（audio_fallback={use_audio}）...")
            try:
                res = await ingest_reference_url(
                    url=url,
                    retriever=retriever,
                    user_id="manual_compilation_review",
                    audio_fallback=use_audio,
                    force=True,
                    allow_compilation=True,
                )
                item["status"] = "processed"
                item["audio_fallback_used"] = use_audio
                item["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                item["aliases"] = res.get("aliases") or []
                _save_entries(SKIPPED_COMPILATIONS_LOG, all_rows)
                processed_cnt += 1
                print(
                    f"  -> 成功拆解入庫！別名：{res.get('aliases', [])[:6]} | "
                    f"訓練對：+{res.get('training_pairs_added', 0)}"
                )
            except Exception as exc:
                print(f"  -> 處理失敗（保留於清單以便重試）：{exc}")
    finally:
        if retriever is not None:
            await retriever.stop()

    print(
        f"\n[ReviewCompilations] 本次審核結束：成功拆解 {processed_cnt} 支 | 放棄 {discarded_cnt} 支。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="互動式挑選與處理跳過的合集／盤點影片")
    parser.add_argument("--scan-kb", action="store_true", help="掃描現有 ChromaDB 知識庫中的舊合集影片並加入待審清單")
    parser.add_argument("--scan-only", action="store_true", help="僅掃描並統計數量，不進入互動挑選")
    args = parser.parse_args()
    asyncio.run(interactive_review(scan_kb=args.scan_kb, scan_only=args.scan_only))


if __name__ == "__main__":
    main()
