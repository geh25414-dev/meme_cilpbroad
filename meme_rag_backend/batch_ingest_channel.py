import argparse
import asyncio
import math
import os
import re
import sys
import time
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlparse, urlunparse

import requests
import yt_dlp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from google_retriever import ResidentGoogleImagesRetriever  # noqa: E402
from knowledge_distiller import (  # noqa: E402
    SKIPPED_COMPILATIONS_LOG,
    clean_distilled_aliases,
    extract_yt_dlp_with_bilibili_fallback,
    ingest_reference_url,
    is_compilation_video_title,
    record_skipped_compilation,
    validate_safe_url,
)
from pipeline import get_collection  # noqa: E402


def normalize_channel_url(channel_url: str) -> str:
    """若輸入為 YouTube 頻道主頁（如 /@handle 或 /channel/UC...），自動補上 /videos 避免只抓到分頁標籤。"""
    raw = (channel_url or "").strip()
    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").rstrip("/")
    query = parsed.query or ""

    if "youtube.com" in host:
        if "list=" in query or "/watch" in path:
            return raw
        lower_path = path.lower()
        if any(
            lower_path.endswith(suffix)
            for suffix in ("/videos", "/shorts", "/playlists", "/streams", "/live")
        ):
            return raw
        is_channel_home = (
            lower_path.startswith("/@")
            or lower_path.startswith("/channel/")
            or lower_path.startswith("/c/")
            or lower_path.startswith("/user/")
        )
        if is_channel_home:
            new_path = f"{path}/videos"
            return urlunparse(parsed._replace(path=new_path))
    return raw


def _is_concrete_video_url(url: str) -> bool:
    """檢查 URL 是否包含具體單支影片 ID（watch?v=、youtu.be/、/shorts/ 或 B站 BV/av 號）。"""
    u = (url or "").strip()
    if not u:
        return False
    return bool(
        re.search(r"youtube\.com/watch\?[^#]*v=[\w-]+", u, re.IGNORECASE)
        or re.search(r"youtu\.be/[\w-]+", u, re.IGNORECASE)
        or re.search(r"youtube\.com/shorts/[\w-]+", u, re.IGNORECASE)
        or re.search(r"bilibili\.com/video/(?:BV[\w]+|av\d+)", u, re.IGNORECASE)
    )


def _load_netscape_cookies_for_playwright(cookie_path: str) -> list[dict]:
    """解析 Netscape 格式 bilibili_cookies.txt 為 Playwright context.add_cookies 所需格式。"""
    cookies: list[dict] = []
    if not os.path.exists(cookie_path):
        return cookies
    try:
        with open(cookie_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                http_only = False
                if line.startswith("#HttpOnly_"):
                    http_only = True
                    line = line[len("#HttpOnly_") :]
                elif line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 7:
                    continue
                domain, _flag, path, secure_str, exp_str, name, value = parts[:7]
                if not domain or not name:
                    continue
                item = {
                    "name": name,
                    "value": value,
                    "domain": domain,
                    "path": path or "/",
                    "secure": secure_str.upper() == "TRUE",
                    "httpOnly": http_only,
                }
                try:
                    exp_val = int(float(exp_str))
                    if exp_val > 0:
                        item["expires"] = exp_val
                except Exception:
                    pass
                cookies.append(item)
    except Exception:
        pass
    return cookies


def _fetch_bilibili_entries_via_playwright(target_url: str, max_fetch: int = 200) -> list[dict]:
    """改用無頭 Playwright 開啟 B站空間或合集頁面，載入 bilibili_cookies.txt 並捲動提取所有 BV 影片連結與標題。"""
    from playwright.sync_api import sync_playwright

    cookie_file = os.path.join(BASE_DIR, "bilibili_cookies.txt")
    cookies = _load_netscape_cookies_for_playwright(cookie_file)
    print(
        f"[BatchIngest] 使用 Playwright 解析 B站頁面（已載入 {len(cookies)} 筆 Cookie）：{target_url}"
    )

    entries: list[dict] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            locale="zh-CN",
            viewport={"width": 1280, "height": 900},
        )
        if cookies:
            try:
                context.add_cookies(cookies)
            except Exception as exc:
                print(f"[BatchIngest] 警告：載入部分 Cookie 失敗 ({exc})")

        page = context.new_page()
        try:
            page.goto(target_url, wait_until="domcontentloaded", timeout=20000)
            try:
                page.wait_for_selector('a[href*="/video/BV"]', timeout=8000)
            except Exception:
                pass
            page.wait_for_timeout(1000)

            collected_by_bv: dict[str, str] = {}
            max_pages = 30
            for page_idx in range(max_pages):
                for _ in range(2):
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    page.wait_for_timeout(900)

                raw_items = page.evaluate(
                    """() => {
                        const isStatsOnly = (txt) => {
                            const s = (txt || '').replace(/[\\s\\d.,:：万亿kKmM]+/g, '');
                            return s.length === 0;
                        };
                        const byBv = new Map();
                        const anchors = Array.from(document.querySelectorAll('a[href*="/video/BV"]'));
                        for (const a of anchors) {
                            const href = a.getAttribute('href') || a.href || '';
                            const m = href.match(/\\/video\\/(BV[0-9A-Za-z]+)/i);
                            if (!m) continue;
                            const bv = m[1];
                            const card = a.closest('li, .small-item, .list-item, .bili-video-card, .video-card, .feed-card, .upload-video-card');
                            const candTexts = [];
                            if (card) {
                                const titleNodes = card.querySelectorAll(
                                    '.bili-video-card__info--tit a, .bili-video-card__info--tit, a.title, .title, h3, [title]'
                                );
                                for (const el of titleNodes) {
                                    candTexts.push(el.getAttribute('title') || '');
                                    candTexts.push(el.innerText || '');
                                }
                            }
                            candTexts.push(a.getAttribute('title') || '');
                            candTexts.push(a.innerText || '');

                            let bestTitle = '';
                            for (const rawT of candTexts) {
                                const cleaned = (rawT || '').replace(/\\s+/g, ' ').trim();
                                if (!cleaned || isStatsOnly(cleaned)) continue;
                                if (cleaned.length > bestTitle.length) {
                                    bestTitle = cleaned;
                                }
                            }
                            if (bestTitle) {
                                const prev = byBv.get(bv) || '';
                                if (bestTitle.length > prev.length) {
                                    byBv.set(bv, bestTitle);
                                }
                            }
                        }
                        const out = [];
                        for (const [bv, title] of byBv.entries()) {
                            out.push({
                                url: `https://www.bilibili.com/video/${bv}`,
                                title
                            });
                        }
                        return out;
                    }"""
                )
                for item in raw_items or []:
                    vid_url = str(item.get("url") or "").strip()
                    if not _is_concrete_video_url(vid_url):
                        continue
                    title_str = str(item.get("title") or "").strip()
                    if vid_url not in collected_by_bv:
                        collected_by_bv[vid_url] = title_str
                        entries.append(
                            {
                                "title": title_str,
                                "url": vid_url,
                                "view_count": 0,
                                "upload_date": "",
                            }
                        )
                    if max_fetch > 0 and len(entries) >= max_fetch:
                        break

                if max_fetch > 0 and len(entries) >= max_fetch:
                    break

                # 嘗試點擊「下一頁」按鈕繼續翻頁收集
                clicked_next = False
                for next_sel in (
                    "li.be-pager-next:not(.be-pager-disabled) a",
                    ".be-pager-next:not(.be-pager-disabled)",
                    "button.vui_pagenation--btn-side:has-text('下一页'):not([disabled])",
                    "button:has-text('下一页'):not([disabled])",
                    "a:has-text('下一页')",
                ):
                    try:
                        loc = page.locator(next_sel).first
                        if loc.count() > 0 and loc.is_visible() and loc.is_enabled():
                            loc.click(timeout=3000)
                            clicked_next = True
                            page.wait_for_timeout(1500)
                            break
                    except Exception:
                        continue
                if not clicked_next:
                    break
        finally:
            try:
                page.close()
            except Exception:
                pass
            browser.close()

    print(f"[BatchIngest] Playwright 成功提取 {len(entries)} 支 B站影片。")
    if not entries and not cookies:
        print(
            "[BatchIngest] 提示：未偵測到 meme_rag_backend/bilibili_cookies.txt，"
            "B站空間／合集頁可能要求登入驗證而未顯示影片卡片；請匯出 Netscape 格式 Cookie 存成 "
            "meme_rag_backend/bilibili_cookies.txt 後再試。"
        )
    return entries


def _extract_bili_season_ids(target_url: str) -> tuple[str, str]:
    """從 B站合集網址（lists/、season_id、collectiondetail）擷取 (mid, season_id)。"""
    parsed = urlparse(target_url)
    qs = parse_qs(parsed.query)
    mid = ""
    season_id = ""

    m_mid = re.search(r"space\.bilibili\.com/(\d+)", target_url, re.IGNORECASE)
    if m_mid:
        mid = m_mid.group(1)
    elif qs.get("mid"):
        mid = str(qs["mid"][0]).strip()

    m_list = re.search(r"/lists/(\d+)", parsed.path, re.IGNORECASE)
    if m_list:
        season_id = m_list.group(1)
    elif qs.get("season_id"):
        season_id = str(qs["season_id"][0]).strip()
    elif qs.get("sid"):
        season_id = str(qs["sid"][0]).strip()
    return mid, season_id


def _fetch_bilibili_season_api(target_url: str, max_fetch: int = 0) -> list[dict]:
    """透過 B站合集列表 API 自動迴圈翻頁抓取全量影片（page_size=100），突破單頁 40 支限制。"""
    mid, season_id = _extract_bili_season_ids(target_url)
    if not mid or not season_id:
        return []

    cookie_file = os.path.join(BASE_DIR, "bilibili_cookies.txt")
    cookies = _load_netscape_cookies_for_playwright(cookie_file)
    cookie_header = "; ".join(f"{c['name']}={c['value']}" for c in cookies)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": f"https://space.bilibili.com/{mid}/",
        "Accept": "application/json, text/plain, */*",
    }
    if cookie_header:
        headers["Cookie"] = cookie_header

    entries: list[dict] = []
    seen_bv: set[str] = set()
    page_num = 1
    page_size = 100

    print(f"[BatchIngest] 呼叫 B站合集 API 分頁抓取：mid={mid}, season_id={season_id} (target={'ALL' if max_fetch <= 0 else max_fetch})")
    while True:
        api_url = (
            f"https://api.bilibili.com/x/polymer/web-space/seasons_archives_list"
            f"?mid={mid}&season_id={season_id}&page_num={page_num}&page_size={page_size}"
        )
        try:
            resp = requests.get(api_url, headers=headers, timeout=10)
            if resp.status_code != 200:
                print(f"[BatchIngest] B站合集 API HTTP {resp.status_code}，改用 Playwright 備援。")
                break
            data = resp.json()
            if data.get("code") != 0:
                print(f"[BatchIngest] B站合集 API 回傳 code={data.get('code')} ({data.get('message')})，改用 Playwright 備援。")
                break
            archives = ((data.get("data") or {}).get("archives")) or []
            total = int(((data.get("data") or {}).get("page") or {}).get("total") or 0)
            if not archives:
                break

            for item in archives:
                bvid = str(item.get("bvid") or "").strip()
                if not bvid or bvid in seen_bv:
                    continue
                seen_bv.add(bvid)
                pub_ts = int(item.get("pubdate") or 0)
                upload_date = (
                    datetime.fromtimestamp(pub_ts).strftime("%Y%m%d") if pub_ts > 0 else ""
                )
                view_cnt = int((item.get("stat") or {}).get("view") or 0)
                entries.append(
                    {
                        "title": str(item.get("title") or "").strip(),
                        "url": f"https://www.bilibili.com/video/{bvid}",
                        "view_count": view_cnt,
                        "upload_date": upload_date,
                    }
                )
                if max_fetch > 0 and len(entries) >= max_fetch:
                    break

            print(f"  -> 第 {page_num} 頁已累計 {len(entries)} / {total or '?'} 支")
            if (max_fetch > 0 and len(entries) >= max_fetch) or (total > 0 and len(entries) >= total) or len(archives) < page_size:
                break
            page_num += 1
            time.sleep(0.8)
        except Exception as exc:
            print(f"[BatchIngest] B站合集 API 請求異常 ({exc})，改用 Playwright 備援。")
            break

    return entries


def fetch_channel_entries(channel_url: str, max_fetch: int = 200) -> list[dict]:
    """使用 B站合集 API / Playwright（B站空間/合集）或 yt-dlp（YouTube）取得頻道影片清單。"""
    target_url = normalize_channel_url(channel_url)
    if target_url != channel_url:
        print(f"[BatchIngest] 自動補全頻道分頁路徑：{channel_url} -> {target_url}")

    lower_url = target_url.lower()
    if "bilibili.com" in lower_url:
        if any(k in lower_url for k in ("lists/", "season_id", "collectiondetail")):
            api_entries = _fetch_bilibili_season_api(target_url, max_fetch=max_fetch)
            if api_entries:
                return api_entries
        if (
            "space.bilibili.com" in lower_url
            or "/medialist/" in lower_url
            or "/list/" in lower_url
            or "/lists/" in lower_url
            or "/channel/" in lower_url
        ):
            return _fetch_bilibili_entries_via_playwright(target_url, max_fetch=max_fetch)

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "playlistend": max_fetch,
        "socket_timeout": 15,
    }
    entries: list[dict] = []
    info = extract_yt_dlp_with_bilibili_fallback(target_url, ydl_opts, download=False)
    if True:
        raw_entries = info.get("entries") or []
        for entry in raw_entries:
            if not entry:
                continue
            entry_type = str(entry.get("_type") or "").lower()
            ie_key = str(entry.get("ie_key") or "").lower()
            if entry_type == "playlist" or ie_key == "youtubetab":
                continue

            vid_url = str(entry.get("url") or entry.get("webpage_url") or "").strip()
            if vid_url and not vid_url.startswith("http"):
                if vid_url.startswith("/shorts/"):
                    vid_url = f"https://www.youtube.com{vid_url}"
                elif "youtube" in ie_key or "youtube" in target_url.lower() or "youtu.be" in target_url.lower():
                    if "/shorts" in target_url.lower() and "/" not in vid_url:
                        vid_url = f"https://www.youtube.com/shorts/{vid_url}"
                    else:
                        vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                elif "bilibili" in ie_key or "bilibili" in target_url.lower():
                    vid_url = f"https://www.bilibili.com/video/{vid_url}"
            if not _is_concrete_video_url(vid_url):
                continue

            entries.append(
                {
                    "title": str(entry.get("title") or "").strip(),
                    "url": vid_url,
                    "view_count": int(entry.get("view_count") or 0),
                    "upload_date": str(entry.get("upload_date") or "").strip(),
                }
            )
    return entries


def filter_hot_and_recent_videos(entries: list[dict]) -> list[dict]:
    """智慧篩選策略：保留『近 1.5 年內的新片』與『1.5 年前但觀看數排名前 20% 的歷史爆款片』。"""
    if not entries:
        return []

    cutoff_dt = datetime.now() - timedelta(days=int(365 * 1.5))
    cutoff_str = cutoff_dt.strftime("%Y%m%d")

    recent: list[dict] = []
    older: list[dict] = []

    for e in entries:
        ud = e.get("upload_date", "")
        if len(ud) == 8 and ud.isdigit() and ud >= cutoff_str:
            recent.append(e)
        else:
            older.append(e)

    selected = list(recent)
    if older:
        older_sorted = sorted(older, key=lambda x: x.get("view_count", 0), reverse=True)
        top_n = max(1, math.ceil(len(older_sorted) * 0.20))
        selected.extend(older_sorted[:top_n])

    return selected


def _extract_canonical_video_id(url: str) -> str:
    """從 YouTube / Bilibili 網址擷取純影片 ID（忽略 ?spm_id_from= 等追蹤參數）。"""
    u = (url or "").strip()
    if not u:
        return ""
    m_bv = re.search(r"(BV[0-9A-Za-z]+)", u)
    if m_bv:
        return f"bili:{m_bv.group(1)}"
    m_yt = re.search(r"(?:youtube\.com/watch\?[^#]*v=|youtu\.be/|youtube\.com/shorts/)([\w-]+)", u, re.IGNORECASE)
    if m_yt:
        return f"yt:{m_yt.group(1)}"
    return u.split("?")[0].rstrip("/").lower()


def _load_existing_kb_video_refs(collection) -> tuple[set[str], set[str]]:
    """查詢 ChromaDB 中 source_type='knowledge_base' 的所有已入庫影片 ID 與規範化網址。"""
    vid_ids: set[str] = set()
    norm_urls: set[str] = set()
    try:
        res = collection.get(where={"source_type": "knowledge_base"}, include=["metadatas"])
        for meta in (res.get("metadatas") or []):
            m = dict(meta or {})
            for key in ("source_url", "public_url", "file_path"):
                raw_u = str(m.get(key) or "").strip()
                if not raw_u:
                    continue
                norm_u = raw_u.split("?")[0].rstrip("/").lower()
                norm_urls.add(norm_u)
                vid_key = _extract_canonical_video_id(raw_u)
                if vid_key:
                    vid_ids.add(vid_key)
    except Exception:
        pass
    return vid_ids, norm_urls


def load_urls_from_file(file_path: str) -> list[dict]:
    """逐行讀取 .txt 檔內的 URL（忽略空行與 # 註解行）並轉為待蒸餾條目清單。"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到網址清單檔：{file_path}")
    entries: list[dict] = []
    seen: set[str] = set()
    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            validate_safe_url(line)
            if line in seen:
                continue
            seen.add(line)
            entries.append(
                {
                    "title": line,
                    "url": line,
                    "view_count": 0,
                    "upload_date": "",
                }
            )
    return entries


async def run_batch_ingest(
    channel_url: str = "",
    interval_seconds: float = 5.0,
    limit: int = 0,
    dry_run: bool = False,
    force: bool = False,
    file_path: str = "",
    audio_fallback: bool = False,
) -> None:
    if file_path:
        print(f"[BatchIngest] 正在讀取網址清單檔：{file_path}")
        selected = load_urls_from_file(file_path)
        print(f"[BatchIngest] 清單共 {len(selected)} 筆有效網址（已忽略空行與 # 註解）。")
    else:
        validate_safe_url(channel_url)
        print(f"[BatchIngest] 正在抓取頻道／播放清單：{channel_url}")
        fetch_cap = limit if limit > 0 else 1000
        entries = await asyncio.to_thread(fetch_channel_entries, channel_url, fetch_cap)

        lower_url = channel_url.lower()
        is_bili = "bilibili.com" in lower_url
        is_yt_shorts = "/shorts" in lower_url
        is_bili_collection = is_bili and any(
            k in lower_url for k in ("lists/", "season_id", "collectiondetail")
        )
        has_bili_cookie = is_bili and os.path.exists(os.path.join(BASE_DIR, "bilibili_cookies.txt"))

        if is_yt_shorts:
            print(
                f"[BatchIngest] 偵測到 YouTube Shorts 頻道（共 {len(entries)} 支），已解除 <60 秒與前 20% 截斷限制，直接取前 {limit if limit > 0 else len(entries)} 支..."
            )
            selected = list(entries)
        elif is_bili_collection or has_bili_cookie:
            print(
                f"[BatchIngest] 共取得 {len(entries)} 支影片，已放寬前 20% 截斷規則，依觀看數排序取前 {limit if limit > 0 else len(entries)} 支..."
            )
            selected = sorted(entries, key=lambda x: x.get("view_count", 0), reverse=True)
        else:
            print(f"[BatchIngest] 共取得 {len(entries)} 支影片，套用近 1.5 年 + 歷史前 20% 爆款篩選...")
            selected = filter_hot_and_recent_videos(entries)

    if limit > 0:
        selected = selected[:limit]
    print(f"[BatchIngest] 篩選後共 {len(selected)} 支目標影片。")

    if dry_run:
        for i, item in enumerate(selected, 1):
            print(
                f"  [{i}] {item['upload_date'] or 'N/A'} | views={item['view_count']} | {item['title']} ({item['url']})"
            )
        return

    collection = get_collection()
    existing_vids: set[str] = set()
    existing_urls: set[str] = set()
    if not force:
        existing_vids, existing_urls = _load_existing_kb_video_refs(collection)
        print(f"[BatchIngest] 前置去重：知識庫目前已有 {len(existing_vids)} 筆不重複影片紀錄。")

    retriever = ResidentGoogleImagesRetriever()
    await retriever.start()
    skipped_compilations: list[dict] = []

    try:
        for idx, item in enumerate(selected, 1):
            item_url = str(item.get("url") or "").strip()
            item_title = str(item.get("title") or "").strip()
            if is_compilation_video_title(item_title):
                record_skipped_compilation(item_url, item_title, reason="compilation_video")
                skipped_compilations.append({"title": item_title, "url": item_url})
                print(f"[{idx}/{len(selected)}] {item_title} -> 偵測為合集/盤點影片，跳過並記錄")
                continue

            vid_key = _extract_canonical_video_id(item_url)
            norm_url = item_url.split("?")[0].rstrip("/").lower()
            if not force and ((vid_key and vid_key in existing_vids) or (norm_url in existing_urls)):
                print(f"[{idx}/{len(selected)}] {item['title']} -> 已存在於知識庫，跳過")
                continue

            print(
                f"\n[BatchIngest] ({idx}/{len(selected)}) 處理中：{item['title']} "
                f"(views={item['view_count']}, date={item['upload_date']})"
            )
            try:
                res = await ingest_reference_url(
                    item["url"],
                    retriever,
                    user_id="batch_channel",
                    audio_fallback=audio_fallback,
                )
                if res.get("status") == "skipped" and res.get("reason") == "compilation_video":
                    skipped_compilations.append(
                        {"title": res.get("title") or item_title, "url": item_url}
                    )
                    print(f"  -> 偵測為合集/盤點影片，跳過並記錄：{res.get('title') or item_title}")
                    continue
                meme_id = res.get("meme_id")
                if meme_id:
                    existing = collection.get(ids=[meme_id], include=["metadatas"])
                    metas = existing.get("metadatas") or []
                    if metas:
                        meta = dict(metas[0] or {})
                        meta["view_count"] = int(item.get("view_count") or 0)
                        meta["upload_date"] = str(item.get("upload_date") or "")
                        meta["ingested_at"] = datetime.now().strftime("%Y%m%d")
                        meta["source_type"] = "knowledge_base"
                        raw_al = [
                            x.strip()
                            for x in str(meta.get("community_aliases") or "").split(",")
                            if x.strip()
                        ]
                        filtered_al = clean_distilled_aliases(raw_al)
                        if filtered_al:
                            meta["community_aliases"] = ", ".join(filtered_al)
                        collection.update(ids=[meme_id], metadatas=[meta])
                print(
                    f"  -> 成功！別名：{res.get('aliases', [])[:4]} | 訓練對：+{res.get('training_pairs_added', 0)}"
                )
            except Exception as exc:
                print(f"  -> 略過（失敗）：{exc}")

            if idx < len(selected):
                print(f"  -> 休息 {interval_seconds} 秒後繼續...")
                await asyncio.sleep(interval_seconds)
    finally:
        await retriever.stop()
        if skipped_compilations:
            print(f"\n=== 本次跳過的合集／盤點影片清單（共 {len(skipped_compilations)} 支，已記錄於 {SKIPPED_COMPILATIONS_LOG}）===")
            for s_idx, s_item in enumerate(skipped_compilations, 1):
                print(f"  {s_idx}. {s_item['title']} | {s_item['url']}")
        else:
            print("\n=== 本次無跳過的合集／盤點影片 ===")


def reset_knowledge_base() -> int:
    """僅清空 ChromaDB 中 source_type='knowledge_base' 的外部知識庫條目，嚴格保留個人雲端小簿子資料。"""
    collection = get_collection()
    before_total = collection.count()
    kb_res = collection.get(where={"source_type": "knowledge_base"}, include=[])
    kb_ids = kb_res.get("ids") or []
    if kb_ids:
        collection.delete(ids=kb_ids)
    after_total = collection.count()
    nb_res = collection.get(where={"source_type": "notebook"}, include=[])
    nb_count = len(nb_res.get("ids") or [])
    print(
        f"[ResetKB] 已清空 {len(kb_ids)} 筆外部知識庫條目 (source_type='knowledge_base')。"
        f"資料庫總數：{before_total} -> {after_total}（保留個人小簿子 {nb_count} 筆）"
    )
    return len(kb_ids)


def main():
    parser = argparse.ArgumentParser(
        description="離線頻道批次學習腳本：從 YouTube / Bilibili 頻道或播放清單篩選熱門與新片進行知識蒸餾。"
    )
    parser.add_argument("url", nargs="?", help="YouTube 或 Bilibili 頻道／播放清單網址")
    parser.add_argument("--file", dest="file_path", default="", help="讀取包含多筆網址的 .txt 清單檔（每行一個 URL）")
    parser.add_argument("--interval", type=float, default=5.0, help="每支影片處理間隔秒數（預設 5.0）")
    parser.add_argument("--limit", type=int, default=0, help="最多處理幾支影片（0 代表不限）")
    parser.add_argument("--dry-run", action="store_true", help="僅顯示篩選後的影片清單，不實際入庫")
    parser.add_argument("--force", action="store_true", help="強制重新抓取並覆寫知識庫中已存在的影片")
    parser.add_argument(
        "--audio-fallback",
        action="store_true",
        help="當影片抓不到外掛 CC 字幕時，自動下載最小純音軌(.m4a)由 Gemini 轉錄並自動刪除暫存檔",
    )
    parser.add_argument(
        "--reset-kb",
        action="store_true",
        help="清空 ChromaDB 中 source_type='knowledge_base' 的外部知識庫條目（保留個人小簿子）",
    )
    args = parser.parse_args()

    if args.reset_kb:
        reset_knowledge_base()
        if not args.url and not args.file_path:
            return

    if not args.url and not args.file_path:
        parser.error("請提供頻道網址、--file 清單檔，或使用 --reset-kb 清空知識庫")

    asyncio.run(
        run_batch_ingest(
            channel_url=args.url or "",
            interval_seconds=args.interval,
            limit=args.limit,
            dry_run=args.dry_run,
            force=args.force,
            file_path=args.file_path,
            audio_fallback=args.audio_fallback,
        )
    )


if __name__ == "__main__":
    main()
