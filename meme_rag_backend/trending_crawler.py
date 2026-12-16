"""每日社群熱梗雷達（Auto-Trending Meme Crawler）：
巡檢 PTT Joke / C_Chat 與巴哈姆特場外休憩區熱門貼文圖片，
透過 Gemini Vision 蒸餾成台灣口語情境與梗典故，並同步寫入 ChromaDB 與 Chinese-CLIP 視覺向量庫。
全程純記憶體處理，不在硬碟產生暫存圖檔。
"""
import argparse
import hashlib
import io
import os
import re
import time
from typing import Any
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from PIL import Image

from clip_engine import is_clip_ready_locally, upsert_clip_image_item
from knowledge_distiller import distill_media_bytes_to_kb, get_collection

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

IMAGE_EXT_RE = re.compile(r"\.(jpg|jpeg|png|webp|gif)(\?.*)?$", re.IGNORECASE)
IMGUR_PAGE_RE = re.compile(r"^https?://(?:m\.)?imgur\.com/([A-Za-z0-9]{5,10})$")


def _normalize_image_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        return ""
    if u.startswith("//"):
        u = "https:" + u
    m = IMGUR_PAGE_RE.match(u)
    if m:
        return f"https://i.imgur.com/{m.group(1)}.jpg"
    if "imgur.com/" in u and not u.startswith("https://i.imgur.com/") and not IMAGE_EXT_RE.search(u):
        return ""
    if "truth.bahamut.com.tw" in u or "i.imgur.com" in u or IMAGE_EXT_RE.search(u):
        if any(bad in u.lower() for bad in ["avatar", "icon", "badge", "emoji", "logo", "banner"]):
            return ""
        return u
    return ""


def _crawl_ptt_board(
    client: httpx.Client,
    board: str,
    max_pages: int = 2,
    min_push: int = 20,
    max_posts: int = 12,
) -> list[dict[str, str]]:
    """抓取 PTT 指定看板高推文數文章中的圖片網址。"""
    base = f"https://www.ptt.cc/bbs/{board}/index.html"
    candidates: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    page_url = base

    for _ in range(max_pages):
        try:
            resp = client.get(page_url, cookies={"over18": "1"}, timeout=15)
            if resp.status_code != 200:
                break
        except Exception as exc:
            print(f"[TrendingCrawler] PTT {board} 頁面讀取失敗：{exc}")
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        post_links: list[tuple[str, str]] = []
        for entry in soup.select("div.r-ent"):
            nrec_el = entry.select_one("div.nrec span")
            nrec_txt = (nrec_el.get_text(strip=True) if nrec_el else "").strip()
            push_val = 100 if nrec_txt == "爆" else (int(nrec_txt) if nrec_txt.isdigit() else 0)
            if push_val < min_push:
                continue
            a_el = entry.select_one("div.title a")
            if not a_el or not a_el.get("href"):
                continue
            title = a_el.get_text(strip=True)
            if "[公告]" in title:
                continue
            href = urljoin("https://www.ptt.cc", str(a_el["href"]))
            post_links.append((title, href))

        for title, post_url in post_links[:max_posts]:
            try:
                p_resp = client.get(post_url, cookies={"over18": "1"}, timeout=15)
                if p_resp.status_code != 200:
                    continue
                p_soup = BeautifulSoup(p_resp.text, "html.parser")
                main_el = p_soup.select_one("#main-content")
                if not main_el:
                    continue
                for a in main_el.select("a[href]"):
                    norm = _normalize_image_url(str(a["href"]))
                    if norm and norm not in seen_urls:
                        seen_urls.add(norm)
                        candidates.append({
                            "image_url": norm,
                            "hint": f"PTT {board} 熱門貼文：{title}",
                            "source": f"ptt_{board.lower()}",
                        })
                for img in main_el.select("img[src]"):
                    norm = _normalize_image_url(str(img["src"]))
                    if norm and norm not in seen_urls:
                        seen_urls.add(norm)
                        candidates.append({
                            "image_url": norm,
                            "hint": f"PTT {board} 熱門貼文：{title}",
                            "source": f"ptt_{board.lower()}",
                        })
                time.sleep(0.4)
            except Exception:
                continue

        prev_btn = soup.select_one("div.btn-group-paging a.btn:nth-child(2)")
        if prev_btn and prev_btn.get("href"):
            page_url = urljoin("https://www.ptt.cc", str(prev_btn["href"]))
        else:
            break

    return candidates


def _crawl_bahamut_kuso(
    client: httpx.Client,
    bsn: str = "60076",
    max_posts: int = 10,
) -> list[dict[str, str]]:
    """抓取巴哈姆特場外休憩區熱門討論串圖片。"""
    list_url = f"https://forum.gamer.com.tw/B.php?bsn={bsn}"
    candidates: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    try:
        resp = client.get(list_url, timeout=15)
        if resp.status_code != 200:
            return candidates
    except Exception as exc:
        print(f"[TrendingCrawler] 巴哈姆特列表讀取失敗：{exc}")
        return candidates

    soup = BeautifulSoup(resp.text, "html.parser")
    threads: list[tuple[str, str]] = []
    for row in soup.select("tr.b-list__row"):
        title_el = row.select_one("p.b-list__main__title") or row.select_one("a.b-list__main__title")
        if not title_el:
            continue
        href = title_el.get("href") or ""
        if not href:
            parent_a = title_el.find_parent("a")
            href = parent_a.get("href") if parent_a else ""
        if not href or "C.php" not in str(href):
            continue
        title = title_el.get_text(strip=True)
        threads.append((title, urljoin("https://forum.gamer.com.tw/", str(href))))

    for title, t_url in threads[:max_posts]:
        try:
            t_resp = client.get(t_url, timeout=15)
            if t_resp.status_code != 200:
                continue
            t_soup = BeautifulSoup(t_resp.text, "html.parser")
            for img in t_soup.select("div.c-article__content img[data-src], div.c-article__content img[src]"):
                src = img.get("data-src") or img.get("src") or ""
                norm = _normalize_image_url(str(src))
                if norm and norm not in seen_urls:
                    seen_urls.add(norm)
                    candidates.append({
                        "image_url": norm,
                        "hint": f"巴哈場外熱門：{title}",
                        "source": "bahamut_60076",
                    })
            time.sleep(0.4)
        except Exception:
            continue

    return candidates


def _existing_trending_hashes() -> set[str]:
    hashes: set[str] = set()
    try:
        col = get_collection()
        res = col.get(where={"source_type": "trending_meme"}, include=["metadatas"])
        for meta in res.get("metadatas") or []:
            h = str((meta or {}).get("file_hash") or "").strip()
            if h:
                hashes.add(h)
    except Exception:
        pass
    return hashes


def run_trending_crawl(
    boards: list[str] | None = None,
    limit: int = 15,
    min_push: int = 20,
) -> dict[str, Any]:
    """執行一輪熱梗雷達巡檢與自動蒸餾入庫。"""
    target_boards = boards or ["Joke", "C_Chat", "baha"]
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9"}
    candidates: list[dict[str, str]] = []

    with httpx.Client(headers=headers, follow_redirects=True, timeout=15) as client:
        for b in target_boards:
            bl = b.strip().lower()
            if bl in {"baha", "bahamut", "60076"}:
                candidates.extend(_crawl_bahamut_kuso(client, max_posts=8))
            else:
                candidates.extend(_crawl_ptt_board(client, b.strip(), max_pages=2, min_push=min_push))

        known_hashes = _existing_trending_hashes()
        clip_ready = is_clip_ready_locally()
        ingested = 0
        skipped = 0
        failed = 0
        results_preview: list[dict[str, str]] = []

        for item in candidates:
            if ingested >= limit:
                break
            img_url = item["image_url"]
            try:
                img_resp = client.get(img_url, timeout=12)
                if img_resp.status_code != 200:
                    failed += 1
                    continue
                raw = img_resp.content
                if not raw or len(raw) < 4096 or len(raw) > 8 * 1024 * 1024:
                    skipped += 1
                    continue

                sha = hashlib.sha256(raw).hexdigest()
                if sha in known_hashes:
                    skipped += 1
                    continue

                with Image.open(io.BytesIO(raw)) as pil_img:
                    w, h = pil_img.size
                    if w < 120 or h < 120:
                        skipped += 1
                        continue
                    fmt = (pil_img.format or "JPEG").lower()
                    mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
                    rgb_img = pil_img.convert("RGB")

                media_id = f"trending_{sha[:16]}"
                distill_res = distill_media_bytes_to_kb(
                    media_id=media_id,
                    image_bytes=raw,
                    mime_type=mime,
                    user_hint=item["hint"],
                    source_type="trending_meme",
                    public_url=img_url,
                )
                if distill_res.get("status") != "done":
                    failed += 1
                    continue

                known_hashes.add(sha)
                if clip_ready:
                    upsert_clip_image_item(
                        doc_id=media_id,
                        pil_img=rgb_img,
                        metadata={
                            "source_type": "trending_meme",
                            "public_url": img_url,
                            "image_url": img_url,
                            "file_path": img_url,
                            "canonical_name": distill_res.get("canonical_name", ""),
                            "ocr_text": distill_res.get("ocr_text", ""),
                            "visual_description": distill_res.get("visual_description", ""),
                        },
                        document_text=f"{distill_res.get('canonical_name', '')} {distill_res.get('ocr_text', '')}",
                        local_only=True,
                    )
                ingested += 1
                results_preview.append({
                    "media_id": media_id,
                    "canonical_name": str(distill_res.get("canonical_name") or ""),
                    "image_url": img_url,
                })
                time.sleep(0.5)
            except Exception as exc:
                print(f"[TrendingCrawler] 圖片處理失敗 ({img_url}): {exc}")
                failed += 1

    summary = {
        "candidates_found": len(candidates),
        "ingested": ingested,
        "skipped": skipped,
        "failed": failed,
        "items": results_preview,
    }
    print(f"[TrendingCrawler] 完成：候選 {len(candidates)}，新入庫 {ingested}，跳過 {skipped}，失敗 {failed}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="台灣社群熱梗雷達（PTT / 巴哈姆特）")
    parser.add_argument("--boards", nargs="+", default=["Joke", "C_Chat", "baha"], help="巡檢看板")
    parser.add_argument("--limit", type=int, default=15, help="單次最多入庫張數")
    parser.add_argument("--min-push", type=int, default=20, help="PTT 最低推文數門檻")
    args = parser.parse_args()
    run_trending_crawl(boards=args.boards, limit=args.limit, min_push=args.min_push)
