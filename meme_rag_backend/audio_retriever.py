"""多來源並發聚合迷因音效引擎（Multi-Source Meme Audio Aggregator）：
並發查詢 Myinstants、101 Soundboards、Voicy、Bilibili（中文自動觸發）與 Freesound（選用），
各來源獨立 5 秒超時隔離、標題相似度去重、優先排序 1~8 秒短音效，全程純記憶體處理。
"""
import asyncio
import difflib
import hashlib
import json
import os
import re
from typing import Any
from urllib.parse import quote

import httpx
import yt_dlp
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

SOURCE_DISPLAY_NAMES = {
    "myinstants": "Myinstants",
    "voicemod_tuna": "Tuna音效庫",
    "101soundboards": "101Sound",
    "voicy": "Voicy",
    "bilibili": "B站原聲",
    "freesound": "Freesound",
}


def _make_id(source: str, url: str) -> str:
    prefix = source[:4] if source else "snd"
    return f"{prefix}_{hashlib.md5(url.encode('utf-8')).hexdigest()[:12]}"


def _normalize_title(title: str) -> str:
    return re.sub(r"[\W_]+", "", (title or "").lower())


def _is_similar_title(a: str, b: str) -> bool:
    na, nb = _normalize_title(a), _normalize_title(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    return difflib.SequenceMatcher(None, na, nb).ratio() >= 0.85


async def _fetch_myinstants(query: str, page: int = 1) -> list[dict[str, Any]]:
    if query:
        url = f"https://www.myinstants.com/search/?name={quote(query)}&page={max(1, page)}"
    else:
        url = f"https://www.myinstants.com/en/index/tw/?page={max(1, page)}"
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=5.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")

    items: list[dict[str, Any]] = []
    for block in soup.select(".instant"):
        link_el = block.select_one(".instant-link")
        btn_el = block.select_one("button.small-button")
        if not link_el or not btn_el:
            continue
        onclick = str(btn_el.get("onclick") or "")
        m = re.search(r"play\('([^']+\.(?:mp3|wav))'", onclick, re.IGNORECASE)
        if not m:
            continue
        p = m.group(1).strip()
        mp3_url = p if p.startswith("http") else f"https://www.myinstants.com{p}"
        title = link_el.get_text(strip=True) or "迷因音效"
        items.append(
            {
                "id": _make_id("myinstants", mp3_url),
                "title": title,
                "mp3_url": mp3_url,
                "url": mp3_url,
                "source": "myinstants",
                "sourceName": SOURCE_DISPLAY_NAMES["myinstants"],
                "duration": 3.0,
            }
        )
        if len(items) >= 10:
            break
    return items


async def _fetch_101soundboards(query: str) -> list[dict[str, Any]]:
    if not query:
        return []
    url = f"https://www.101soundboards.com/search/{quote(query)}"
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=5.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. 解析 data-sound-url / mp3 連結與標題
    for el in soup.select("[data-sound-url], [data-url], audio source[src], a[href$='.mp3']"):
        raw_url = (
            el.get("data-sound-url")
            or el.get("data-url")
            or el.get("src")
            or el.get("href")
            or ""
        )
        raw_url = str(raw_url).strip()
        if not raw_url or ".mp3" not in raw_url.lower():
            continue
        mp3_url = raw_url if raw_url.startswith("http") else f"https://www.101soundboards.com{raw_url}"
        if mp3_url in seen:
            continue
        seen.add(mp3_url)
        title = (
            el.get("title")
            or el.get("data-title")
            or el.get_text(strip=True)
            or os.path.basename(mp3_url).replace(".mp3", "").replace("-", " ")
        )
        items.append(
            {
                "id": _make_id("101soundboards", mp3_url),
                "title": str(title).strip()[:60] or "101Sound Clip",
                "mp3_url": mp3_url,
                "url": mp3_url,
                "source": "101soundboards",
                "sourceName": SOURCE_DISPLAY_NAMES["101soundboards"],
                "duration": 3.5,
            }
        )
        if len(items) >= 10:
            return items

    # 2. 備援：從內嵌 JSON / JS 抽出 .mp3 直連
    for m in re.finditer(r'(https?://[^"\'\s<>]+?\.mp3(?:\?[^"\'\s<>]*)?)', html, re.IGNORECASE):
        mp3_url = m.group(1).replace(r"\/", "/")
        if mp3_url in seen:
            continue
        seen.add(mp3_url)
        slug = os.path.basename(mp3_url.split("?")[0]).replace(".mp3", "").replace("-", " ").replace("_", " ")
        items.append(
            {
                "id": _make_id("101soundboards", mp3_url),
                "title": slug[:60] or "101Sound Clip",
                "mp3_url": mp3_url,
                "url": mp3_url,
                "source": "101soundboards",
                "sourceName": SOURCE_DISPLAY_NAMES["101soundboards"],
                "duration": 3.5,
            }
        )
        if len(items) >= 10:
            break
    return items


def _walk_voicy_next_data(node: Any, out: list[dict[str, Any]], seen: set[str]) -> None:
    if len(out) >= 10:
        return
    if isinstance(node, dict):
        mp3 = (
            node.get("audioUrl")
            or node.get("soundUrl")
            or node.get("mp3Url")
            or node.get("url")
            or ""
        )
        mp3_str = str(mp3).strip()
        if mp3_str.startswith("http") and (".mp3" in mp3_str.lower() or "voicy" in mp3_str.lower()):
            if mp3_str not in seen:
                seen.add(mp3_str)
                title = str(node.get("title") or node.get("name") or "Voicy Clip").strip()
                dur = float(node.get("duration") or 3.5)
                out.append(
                    {
                        "id": _make_id("voicy", mp3_str),
                        "title": title[:60],
                        "mp3_url": mp3_str,
                        "url": mp3_str,
                        "source": "voicy",
                        "sourceName": SOURCE_DISPLAY_NAMES["voicy"],
                        "duration": dur,
                    }
                )
        for v in node.values():
            _walk_voicy_next_data(v, out, seen)
    elif isinstance(node, list):
        for x in node:
            _walk_voicy_next_data(x, out, seen)


async def _fetch_voicy(query: str) -> list[dict[str, Any]]:
    if not query:
        return []
    url = f"https://www.voicy.network/search/{quote(query)}-sound-clips"
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=5.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        soup = BeautifulSoup(resp.text, "html.parser")

    next_script = soup.select_one("script#__NEXT_DATA__")
    if not next_script or not next_script.string:
        return []
    try:
        data = json.loads(next_script.string)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    _walk_voicy_next_data(data, out, set())
    return out[:10]


async def _fetch_voicemod_tuna(query: str, page: int = 1) -> list[dict[str, Any]]:
    search_q = (query or "").strip() or "meme"
    url = (
        f"https://tuna-api.voicemod.net/v1/sounds/search"
        f"?search={quote(search_q)}&page={max(1, page)}&size=10"
    )
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    async with httpx.AsyncClient(headers=headers, timeout=5.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        data = resp.json()

    items: list[dict[str, Any]] = []
    for it in data.get("items") or []:
        if not isinstance(it, dict):
            continue
        mp3_url = str(it.get("path") or "").strip()
        if not mp3_url.startswith("http"):
            continue
        title = str(it.get("title") or it.get("slug") or "Tuna Clip").strip()
        props = it.get("properties") if isinstance(it.get("properties"), dict) else {}
        raw_dur = props.get("duration") or it.get("duration") or 3.5
        try:
            dur = float(raw_dur)
            if dur > 100:
                dur = dur / 1000.0
        except Exception:
            dur = 3.5
        items.append(
            {
                "id": _make_id("voicemod_tuna", mp3_url),
                "title": title[:60],
                "mp3_url": mp3_url,
                "url": mp3_url,
                "source": "voicemod_tuna",
                "sourceName": SOURCE_DISPLAY_NAMES["voicemod_tuna"],
                "duration": round(dur, 2),
            }
        )
        if len(items) >= 10:
            break
    return items


def _parse_bili_duration_sec(dur_str: str) -> float:
    parts = str(dur_str or "").strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except Exception:
        pass
    return 999.0


async def _fetch_bilibili_cjk(query: str) -> list[dict[str, Any]]:
    if not query or not re.search(r"[\u4e00-\u9fff]", query):
        return []
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "zh-TW,zh;q=0.9"}
    items: list[dict[str, Any]] = []
    seen_bvids: set[str] = set()
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, timeout=5.0) as client:
        # 先取得 buvid3 cookie 避免 B站 412 阻擋
        await client.get("https://www.bilibili.com/")
        search_keywords = [query]
        if "音效" not in query:
            search_keywords.append(f"{query} 音效")

        short_candidates: list[tuple[dict[str, Any], float]] = []
        for kw in search_keywords:
            search_url = (
                f"https://api.bilibili.com/x/web-interface/search/type"
                f"?search_type=video&keyword={quote(kw)}&duration=1"
            )
            r = await client.get(search_url, headers={"Referer": "https://search.bilibili.com/"})
            if r.status_code != 200:
                continue
            raw_results = ((r.json().get("data") or {}).get("result") or [])
            for entry in raw_results:
                bvid = str(entry.get("bvid") or "").strip()
                if not bvid or bvid in seen_bvids:
                    continue
                dur_sec = _parse_bili_duration_sec(entry.get("duration", ""))
                if 0 < dur_sec <= 30.0:
                    seen_bvids.add(bvid)
                    short_candidates.append((entry, dur_sec))
                if len(short_candidates) >= 8:
                    break
            if len(short_candidates) >= 8:
                break

        for entry, dur_sec in short_candidates:
            bvid = str(entry["bvid"])
            title = re.sub(r"<[^>]+>", "", str(entry.get("title") or "B站迷因原聲")).strip()
            try:
                vr = await client.get(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
                cid = ((vr.json().get("data") or {}).get("cid"))
                if not cid:
                    continue
                pr = await client.get(
                    f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn=16&fnval=1"
                )
                pdata = pr.json().get("data") or {}
                durls = pdata.get("durl") or []
                stream_url = ""
                if durls:
                    cand_urls = [str(durls[0].get("url") or "")] + [
                        str(u) for u in (durls[0].get("backup_url") or [])
                    ]
                    stream_url = next(
                        (u for u in cand_urls if u.startswith("http") and "mcdn." not in u),
                        cand_urls[0] if cand_urls else "",
                    )
                if not stream_url:
                    audios = ((pdata.get("dash") or {}).get("audio") or [])
                    stream_url = str(audios[0].get("baseUrl") or "") if audios else ""
                if not stream_url.startswith("http"):
                    continue
                items.append(
                    {
                        "id": _make_id("bilibili", bvid),
                        "title": title[:60],
                        "mp3_url": stream_url,
                        "url": stream_url,
                        "source": "bilibili",
                        "sourceName": SOURCE_DISPLAY_NAMES["bilibili"],
                        "duration": dur_sec,
                    }
                )
            except Exception:
                continue
    return items


async def _fetch_freesound(query: str) -> list[dict[str, Any]]:
    api_key = os.environ.get("FREESOUND_API_KEY", "").strip()
    if not api_key or not query:
        return []
    url = (
        f"https://freesound.org/apiv2/search/text/"
        f"?query={quote(query)}&filter=duration:[0%20TO%205]&fields=id,name,previews,duration"
    )
    headers = {"Authorization": f"Token {api_key}", "User-Agent": USER_AGENT}
    async with httpx.AsyncClient(headers=headers, timeout=5.0) as client:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        data = resp.json()

    items: list[dict[str, Any]] = []
    for r in data.get("results") or []:
        previews = r.get("previews") or {}
        mp3_url = str(previews.get("preview-hq-mp3") or previews.get("preview-lq-mp3") or "").strip()
        if not mp3_url.startswith("http"):
            continue
        items.append(
            {
                "id": _make_id("freesound", mp3_url),
                "title": str(r.get("name") or "Freesound Clip")[:60],
                "mp3_url": mp3_url,
                "url": mp3_url,
                "source": "freesound",
                "sourceName": SOURCE_DISPLAY_NAMES["freesound"],
                "duration": float(r.get("duration") or 3.0),
            }
        )
        if len(items) >= 10:
            break
    return items


async def search_multi_source_audios(
    q: str = "",
    category: str = "全部",
    page: int = 1,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """多來源並發聚合搜尋迷因音效，各來源 5 秒超時隔離、標題去重、1~8 秒短音效優先排序。"""
    cat_map = {
        "全部": "",
        "經典BGM": "bgm",
        "song": "bgm",
        "bgm": "bgm",
        "綜藝音效": "cartoon",
        "cartoon": "cartoon",
        "戲劇震驚": "dramatic",
        "dramatic": "dramatic",
        "動漫遊戲": "anime",
        "anime": "anime",
    }
    q_clean = (q or "").strip() or cat_map.get(category, cat_map.get(category.lower(), ""))

    async def _guarded(coro):
        try:
            return await asyncio.wait_for(coro, timeout=5.0)
        except Exception:
            return []

    _CJK_SOUND_SYNONYMS = {
        "笑死": "laugh",
        "好笑": "laugh",
        "爆笑": "laughter",
        "震驚": "vine boom",
        "嚇": "jumpscare",
        "哭": "sad",
        "難過": "sad violin",
        "無言": "bruh",
        "尷尬": "crickets",
        "打臉": "emotional damage",
        "勝利": "victory",
        "鼓掌": "applause",
        "生氣": "angry",
        "尖叫": "scream",
        "警告": "alert",
        "放屁": "fart",
        "貓": "meow",
        "狗": "bark",
    }
    en_syn = ""
    if q_clean and re.search(r"[\u4e00-\u9fff]", q_clean):
        for k, v in _CJK_SOUND_SYNONYMS.items():
            if k in q_clean:
                en_syn = v
                break

    tasks = [
        _guarded(_fetch_myinstants(q_clean, page=page)),
        _guarded(_fetch_voicemod_tuna(q_clean, page=page)),
        _guarded(_fetch_101soundboards(q_clean)),
        _guarded(_fetch_voicy(q_clean)),
        _guarded(_fetch_bilibili_cjk(q_clean)),
        _guarded(_fetch_freesound(q_clean)),
    ]
    if en_syn:
        tasks.append(_guarded(_fetch_myinstants(en_syn, page=page)))
        tasks.append(_guarded(_fetch_voicemod_tuna(en_syn, page=page)))

    batches = await asyncio.gather(*tasks, return_exceptions=True)

    merged: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for batch in batches:
        if not isinstance(batch, list):
            continue
        for item in batch:
            url = str(item.get("mp3_url") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or url in seen_urls:
                continue
            if any(_is_similar_title(title, existing["title"]) for existing in merged):
                continue
            seen_urls.add(url)
            merged.append(item)

    def _rank_key(it: dict[str, Any]) -> tuple[int, float]:
        dur = float(it.get("duration") or 3.5)
        is_ideal_short = 1.0 <= dur <= 8.0
        return (0 if is_ideal_short else 1, dur)

    merged.sort(key=_rank_key)
    return merged[:limit]
