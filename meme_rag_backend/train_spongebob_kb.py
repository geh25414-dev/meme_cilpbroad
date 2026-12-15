import argparse
import hashlib
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline import get_collection, get_embeddings_batch  # noqa: E402

TXT_LINE_RE = re.compile(r"^【([^】]+)】\s*(.+)$")
FILENAME_CODE_RE = re.compile(r"^【([^】]+)】\s*(.*)$")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_quote_dict_from_txt(root_dir: str) -> dict[str, str]:
    """遞迴讀取目錄下所有 .txt 檔，建立 code -> quote 標準台詞字典。"""
    quote_dict: dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            if not fname.lower().endswith(".txt"):
                continue
            fpath = os.path.join(dirpath, fname)
            for enc in ("utf-8", "utf-8-sig", "cp950", "gbk"):
                try:
                    with open(fpath, "r", encoding=enc) as f:
                        for raw_line in f:
                            line = raw_line.strip()
                            if not line:
                                continue
                            m = TXT_LINE_RE.match(line)
                            if m:
                                code = m.group(1).strip()
                                quote = m.group(2).strip()
                                if code and quote:
                                    quote_dict[code] = quote
                    break
                except UnicodeDecodeError:
                    continue
                except Exception:
                    break
    return quote_dict


def scan_spongebob_images(root_dir: str, quote_dict: dict[str, str]) -> tuple[list[dict], set[str]]:
    """遞迴掃描所有原圖並綁定絕對路徑與完整台詞。"""
    records: list[dict] = []
    matched_codes: set[str] = set()
    seen_codes: set[str] = set()

    for dirpath, _, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            abs_path = os.path.abspath(os.path.join(dirpath, fname))
            stem = os.path.splitext(fname)[0].strip()

            m = FILENAME_CODE_RE.match(stem)
            if m:
                code = m.group(1).strip()
                fn_quote = m.group(2).strip()
            else:
                code = hashlib.md5(abs_path.encode("utf-8")).hexdigest()[:10]
                fn_quote = stem

            if code in quote_dict:
                quote = quote_dict[code]
                matched_codes.add(code)
            else:
                quote = fn_quote or stem

            if not quote:
                continue

            if code in seen_codes:
                continue
            seen_codes.add(code)

            records.append(
                {
                    "doc_id": f"spongebob_img_{code}",
                    "code": code,
                    "quote": quote,
                    "local_path": abs_path,
                }
            )

    return records, matched_codes


def build_spongebob_kb(root_dir: str, batch_size: int = 128) -> dict:
    abs_root = os.path.abspath(root_dir)
    if not os.path.isdir(abs_root):
        raise FileNotFoundError(f"找不到海綿寶寶圖庫目錄：{abs_root}")

    quote_dict = load_quote_dict_from_txt(abs_root)
    records, matched_codes = scan_spongebob_images(abs_root, quote_dict)
    missing_codes = [c for c in quote_dict if c not in matched_codes]

    collection = get_collection()
    existing_map: dict[str, tuple[str, str]] = {}
    try:
        existing_res = collection.get(
            where={"source_type": "local_spongebob"},
            include=["metadatas"],
        )
        for did, meta in zip(
            existing_res.get("ids") or [],
            existing_res.get("metadatas") or [],
        ):
            m = dict(meta or {})
            existing_map[did] = (
                str(m.get("local_path") or ""),
                str(m.get("quote") or ""),
            )
    except Exception:
        pass

    to_upsert: list[dict] = []
    skipped = 0
    for rec in records:
        prev = existing_map.get(rec["doc_id"])
        if prev is not None and prev[0] == rec["local_path"] and prev[1] == rec["quote"]:
            skipped += 1
            continue
        to_upsert.append(rec)

    written = 0
    for start in range(0, len(to_upsert), batch_size):
        chunk = to_upsert[start : start + batch_size]
        docs = [f"海綿寶寶台詞：{r['quote']}" for r in chunk]
        embeddings = get_embeddings_batch(docs)
        ids = [r["doc_id"] for r in chunk]
        metadatas = [
            {
                "source_type": "local_spongebob",
                "code": r["code"],
                "quote": r["quote"],
                "local_path": r["local_path"],
                "file_path": r["local_path"],
                "community_aliases": r["quote"],
                "ocr_and_lyrics": r["quote"],
                "visual_description": f"海綿寶寶原版中配截圖：{r['quote']}",
            }
            for r in chunk
        ]
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=docs,
            metadatas=metadatas,
        )
        written += len(chunk)

    summary = {
        "total_images": len(records),
        "txt_quotes": len(quote_dict),
        "written": written,
        "skipped": skipped,
        "missing_images_for_txt": len(missing_codes),
    }
    print(f"[SpongeBobKB] 根目錄：{abs_root}")
    print(f"[SpongeBobKB] .txt 標準台詞字典：{len(quote_dict)} 筆")
    print(
        f"[SpongeBobKB] 掃描圖片總數：{summary['total_images']} | "
        f"成功寫入：{written} | 跳過（未異動）：{skipped} | "
        f"有 .txt 台詞但找不到對應圖片：{summary['missing_images_for_txt']}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="《海綿寶寶》原版中配本地截圖知識庫建庫腳本（純本地 BGE 向量編碼，零外部 LLM、零暫存檔）。"
    )
    parser.add_argument(
        "root_dir",
        nargs="?",
        default=os.path.join(BASE_DIR, "spongebob"),
        help="海綿寶寶截圖與 .txt 索引檔根目錄（預設 meme_rag_backend/spongebob）",
    )
    args = parser.parse_args()
    build_spongebob_kb(args.root_dir)


if __name__ == "__main__":
    main()
