import asyncio
import base64
import hashlib
import os
import re
import shutil
import sys
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
import httpx
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from google_retriever import ResidentGoogleImagesRetriever  # noqa: E402
from clip_engine import query_clip_visual_hits  # noqa: E402
from knowledge_distiller import (  # noqa: E402
    approve_teach_miss_entry,
    distill_media_bytes_to_kb,
    get_media_distill_status,
    get_teach_miss_queue,
    ingest_reference_url,
    process_teach_miss_gating_in_background,
    submit_teach_miss_candidate,
)
from pipeline import (  # noqa: E402
    STORAGE_DIR,
    TRAINING_PAIRS_PATH,
    _scrape_bing_images,
    auto_learn_web_meme_to_kb,
    condense_long_query_to_meme_name,
    deduplicate_web_candidates_by_phash,
    delete_meme_by_ref,
    detect_query_language,
    expand_web_query,
    fetch_image_proxy_async,
    find_kb_translation_for_long_query,
    get_collection,
    get_gemini_api_key,
    get_status_info,
    ingest_meme,
    is_long_or_situational_query,
    list_memes,
    query_chromadb_track_a_hits,
    query_local_spongebob_hits,
    query_remote_gallery_hits,
    query_search_miss_hits,
    query_trending_and_video_hits,
    record_feedback,
    rerank_web_grid,
    search_meme_audios,
    search_memes_with_expansion,
    strip_conversational_filler,
    translate_situational_query_to_meme_queries,
)

google_retriever = ResidentGoogleImagesRetriever()
_WEB_SEARCH_CACHE: OrderedDict[tuple[str, str, bool], tuple[float, dict]] = OrderedDict()
_WEB_CACHE_MAX_SIZE = 128
_WEB_CACHE_TTL_SECONDS = 600.0

_GIPHY_CACHE: OrderedDict[tuple[str, int], tuple[float, list[dict]]] = OrderedDict()
_GIPHY_CACHE_MAX_SIZE = 128
_GIPHY_CACHE_TTL_SECONDS = 600.0
_giphy_http_client: Optional[httpx.AsyncClient] = None
ENV_FILE_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_FILE_PATH)


class FeedbackRequest(BaseModel):
    query: str
    meme_id: str
    file_path: str = ""
    title: str = ""


class DeleteMemeRequest(BaseModel):
    meme_id: str = ""
    file_path: str = ""
    public_url: str = ""


class WebExpandRequest(BaseModel):
    query: str
    mode: str = "meme"


class WebRerankGridRequest(BaseModel):
    query: str
    image_urls: list[str]
    top_k: int = 12


class WebExpandAndRerankRequest(BaseModel):
    query: str
    mode: str = "meme"
    image_urls: list[str] = []
    top_k: int = 12


class KnowledgeIngestRequest(BaseModel):
    url: str
    user_id: str = "default"


class MemeSearchRequest(BaseModel):
    q: str
    top_k: int = 6
    scope: str = "all"
    item_ids: Optional[list[str]] = None


class ConfigKeysRequest(BaseModel):
    giphy_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None


def _get_giphy_api_key() -> str:
    load_dotenv(ENV_FILE_PATH, override=False)
    return (os.environ.get("GIPHY_API_KEY") or "").strip()


def _upsert_env_var(key: str, value: str) -> None:
    lines: list[str] = []
    if os.path.exists(ENV_FILE_PATH):
        with open(ENV_FILE_PATH, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.startswith(f"{key}="):
            new_lines.append(f"{key}={value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{key}={value}")
    with open(ENV_FILE_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")
    os.environ[key] = value


async def search_giphy(query: str, limit: int = 8) -> list[dict]:
    """非同步呼叫 GIPHY API 取得高速無損 GIF（失敗或未設定 Key 時優雅降級回傳 []）。"""
    global _giphy_http_client
    clean_q = (query or "").strip()
    if not clean_q:
        return []

    api_key = _get_giphy_api_key()
    if not api_key:
        return []

    cache_key = (clean_q.lower(), limit)
    cached = _GIPHY_CACHE.get(cache_key)
    if cached is not None:
        ts, items = cached
        if time.monotonic() - ts < _GIPHY_CACHE_TTL_SECONDS:
            _GIPHY_CACHE.move_to_end(cache_key)
            return [dict(x) for x in items]
        _GIPHY_CACHE.pop(cache_key, None)

    try:
        if _giphy_http_client is None or _giphy_http_client.is_closed:
            _giphy_http_client = httpx.AsyncClient(timeout=2.0)

        resp = await _giphy_http_client.get(
            "https://api.giphy.com/v1/gifs/search",
            params={
                "api_key": api_key,
                "q": clean_q,
                "limit": limit,
                "rating": "pg-13",
                "lang": "zh-TW",
            },
            timeout=2.0,
        )
        if resp.status_code == 429:
            print(f"[GIPHY] 警告：遭遇 429 速率限制，已優雅降級略過 ({clean_q})")
            return []
        if resp.status_code != 200:
            print(f"[GIPHY] 警告：HTTP {resp.status_code}，已略過 ({clean_q})")
            return []

        payload = resp.json()
        data = payload.get("data") or []
        results: list[dict] = []
        for item in data:
            images = item.get("images") or {}
            still_obj = (
                images.get("fixed_height_still")
                or images.get("fixed_height_small_still")
                or images.get("fixed_height_small")
                or {}
            )
            full_obj = (
                images.get("fixed_height")
                or images.get("downsized_medium")
                or {}
            )
            thumb_url = str(still_obj.get("url") or "").strip()
            full_url = str(full_obj.get("url") or "").strip()
            if not full_url and not thumb_url:
                continue
            results.append(
                {
                    "url": full_url or thumb_url,
                    "full_url": full_url or thumb_url,
                    "thumbnail_url": thumb_url or full_url,
                    "title": str(item.get("title") or clean_q).strip() or clean_q,
                    "source": "giphy",
                    "is_animated": True,
                    "match_reason": "",
                }
            )

        _GIPHY_CACHE[cache_key] = (time.monotonic(), results)
        if len(_GIPHY_CACHE) > _GIPHY_CACHE_MAX_SIZE:
            _GIPHY_CACHE.popitem(last=False)
        print(f"[GIPHY] 查詢 '{clean_q}' 成功取得 {len(results)} 筆無損 GIF")
        return [dict(x) for x in results]
    except Exception as exc:
        print(f"[GIPHY] 警告：檢索失敗已優雅降級 ({type(exc).__name__}: {exc})")
        return []


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _giphy_http_client
    try:
        get_gemini_api_key()
    except Exception as exc:
        print(f"[MemeRAG] 警告：API Key 初始化檢查未通過：{exc}")
    # 背景預熱 Chinese-CLIP，避免首次畫面敘述搜尋逾時
    async def _bg_warm_clip():
        try:
            from clip_engine import query_clip_visual_hits
            await asyncio.to_thread(query_clip_visual_hits, "cat", 1)
        except Exception:
            pass
    asyncio.create_task(_bg_warm_clip())
    get_collection()
    _giphy_http_client = httpx.AsyncClient(timeout=2.0)
    try:
        await google_retriever.start()
    except Exception as exc:
        print(f"[GoogleRetriever] 警告：無法啟動瀏覽器，網頁搜圖功能暫時停用 ({exc})")
    try:
        yield
    finally:
        await google_retriever.stop()
        if _giphy_http_client is not None and not _giphy_http_client.is_closed:
            await _giphy_http_client.aclose()


app = FastAPI(title="MemeRAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(STORAGE_DIR, exist_ok=True)


@app.get("/")
@app.get("/api/health")
async def health_check(deep: bool = False):
    status = get_status_info()
    status["giphy_configured"] = bool(_get_giphy_api_key())
    if deep:
        async def _probe(url: str) -> bool:
            try:
                async with httpx.AsyncClient(follow_redirects=True, timeout=3.5) as client:
                    r = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                    return r.status_code < 400
            except Exception:
                return False

        web_ok, sounds_ok = await asyncio.gather(
            _probe("https://www.google.com/generate_204"),
            _probe("https://www.myinstants.com/en/index/tw/"),
        )
        status["web_image_ok"] = web_ok
        status["sounds_ok"] = sounds_ok
    return status


@app.get("/api/config/keys")
async def get_config_keys():
    return {
        "has_gemini_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "has_giphy_key": bool(_get_giphy_api_key()),
    }


@app.post("/api/config/keys")
async def update_config_keys(payload: ConfigKeysRequest):
    updated: list[str] = []
    if payload.giphy_api_key is not None:
        _upsert_env_var("GIPHY_API_KEY", payload.giphy_api_key.strip())
        _GIPHY_CACHE.clear()
        _WEB_SEARCH_CACHE.clear()
        updated.append("GIPHY_API_KEY")
    if payload.gemini_api_key is not None and payload.gemini_api_key.strip():
        _upsert_env_var("GEMINI_API_KEY", payload.gemini_api_key.strip())
        _WEB_SEARCH_CACHE.clear()
        updated.append("GEMINI_API_KEY")
    return {
        "status": "success",
        "updated": updated,
        "has_giphy_key": bool(_get_giphy_api_key()),
    }


@app.post("/api/memes/upload")
async def upload_meme(
    file: UploadFile = File(...),
    user_hint: str = Form(default=""),
    public_url: str = Form(default=""),
    source_type: str = Form(default="notebook"),
):
    safe_name = os.path.basename(file.filename or "uploaded_meme.png")
    save_path = os.path.join(STORAGE_DIR, safe_name)
    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = ingest_meme(
            save_path,
            user_hint=user_hint,
            public_url=public_url,
            source_type=source_type,
        )
        return {"status": "success", "data": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"入庫解析失敗：{exc}") from exc


@app.get("/api/memes/list")
async def get_all_memes():
    items = list_memes()
    return {"count": len(items), "items": items}


@app.post("/api/memes/delete")
async def delete_meme(payload: DeleteMemeRequest):
    return delete_meme_by_ref(
        meme_id=payload.meme_id,
        file_path=payload.file_path,
        public_url=payload.public_url,
    )


@app.get("/api/memes/search")
async def query_memes(
    q: str,
    top_k: int = 6,
    scope: str = "all",
    item_ids: Optional[str] = None,
):
    parsed_ids = (
        [x.strip() for x in item_ids.split(",") if x.strip()]
        if item_ids is not None
        else None
    )
    return search_memes_with_expansion(
        q,
        top_k=top_k,
        scope=scope,
        item_ids=parsed_ids,
    )


@app.post("/api/memes/search")
async def query_memes_post(payload: MemeSearchRequest):
    return search_memes_with_expansion(
        payload.q,
        top_k=payload.top_k,
        scope=payload.scope,
        item_ids=payload.item_ids,
    )


class ClickFeedbackRequest(BaseModel):
    query: str
    title: str = ""
    description: str = ""
    url: str = ""
    is_positive: bool = True


@app.post("/api/feedback/click")
async def record_click_feedback_endpoint(payload: ClickFeedbackRequest):
    """日常搜尋點擊與收藏／取消收藏訓練回饋：正向寫入訓練對，反向（取消收藏）移除同筆正向並記錄負樣本。"""
    import json
    from datetime import datetime, timezone

    clean_q = (payload.query or "").strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="query 不可為空")

    pos_parts = [p.strip() for p in (payload.title, payload.description) if (p or "").strip()]
    target_text = " | ".join(pos_parts) if pos_parts else clean_q

    if not payload.is_positive:
        # 取消收藏（反向回饋）：移除先前的 favorite_positive 配對，並寫入負樣本紀錄
        kept_lines: list[str] = []
        removed_cnt = 0
        if os.path.exists(TRAINING_PAIRS_PATH):
            with open(TRAINING_PAIRS_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                        if (
                            obj.get("source") == "favorite_positive"
                            and str(obj.get("query") or "").strip() == clean_q
                            and (
                                (payload.url and obj.get("url") == payload.url)
                                or str(obj.get("positive") or "").strip() == target_text
                            )
                        ):
                            removed_cnt += 1
                            continue
                    except Exception:
                        pass
                    kept_lines.append(raw)
            with open(TRAINING_PAIRS_PATH, "w", encoding="utf-8") as f:
                for l in kept_lines:
                    f.write(l + "\n")

        neg_entry = {
            "query": clean_q,
            "negative": target_text,
            "url": payload.url.strip(),
            "title": payload.title.strip(),
            "label": -1,
            "source": "unfavorite_negative",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(TRAINING_PAIRS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(neg_entry, ensure_ascii=False) + "\n")

        return {
            "status": "negative_recorded",
            "query": clean_q,
            "removed_positives": removed_cnt,
        }

    existing_pairs: set[tuple[str, str]] = set()
    if os.path.exists(TRAINING_PAIRS_PATH):
        with open(TRAINING_PAIRS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    eq = str(obj.get("query") or "").strip()
                    ep = str(obj.get("positive") or obj.get("positive_doc") or "").strip()
                    if eq and ep:
                        existing_pairs.add((eq, ep))
                except Exception:
                    continue

    if (clean_q, target_text) in existing_pairs:
        return {"status": "deduplicated", "query": clean_q, "added": False}

    entry = {
        "query": clean_q,
        "positive": target_text,
        "positive_doc": target_text,
        "url": payload.url.strip(),
        "title": payload.title.strip(),
        "label": 1,
        "source": "favorite_positive" if payload.url else "click_feedback",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(TRAINING_PAIRS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {"status": "recorded", "query": clean_q, "added": True}


@app.post("/api/memes/feedback")
async def submit_feedback(payload: FeedbackRequest):
    try:
        res = record_feedback(
            query=payload.query,
            meme_id=payload.meme_id,
            file_path=payload.file_path,
            title=payload.title,
        )
        if payload.file_path and payload.file_path.strip().startswith(("http://", "https://")):
            asyncio.create_task(
                asyncio.to_thread(
                    auto_learn_web_meme_to_kb,
                    payload.query,
                    payload.file_path,
                    payload.title,
                )
            )
            res["auto_learn_scheduled"] = True
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _get_public_base_url(request: Request) -> str:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "127.0.0.1:8000").split(",")[0].strip()
    return f"{proto}://{host}".rstrip("/")


def _rewrite_result_urls_for_request(payload: dict, public_base: str) -> dict:
    if not public_base:
        return payload
    new_results = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        copy_item = dict(item)
        for k in ("url", "full_url", "thumbnail_url"):
            val = str(copy_item.get(k) or "").strip()
            if val.startswith("/api/"):
                copy_item[k] = f"{public_base}{val}"
            elif val.startswith("http://127.0.0.1:8000/api/"):
                copy_item[k] = f"{public_base}{val[len('http://127.0.0.1:8000'):]}"
            elif val.startswith("http://localhost:8000/api/"):
                copy_item[k] = f"{public_base}{val[len('http://localhost:8000'):]}"
        new_results.append(copy_item)
    return {**payload, "results": new_results}


@app.get("/api/web/search")
async def web_search(
    request: Request,
    q: str,
    type: str = "all",
    ai_rerank: bool = True,
    priority: str = "private",
    prefer_private: Optional[bool] = None,
):
    public_base = _get_public_base_url(request)
    raw_query = re.sub(r"\s+", " ", (q or "").strip())
    if not raw_query:
        return {
            "query": "",
            "search_term": "",
            "route_mode": "direct",
            "route_hint": "",
            "language": "zh-TW",
            "type": type,
            "expanded_keywords": [],
            "results": [],
        }
    core_query = strip_conversational_filler(raw_query)
    prefer_web = (priority.strip().lower() == "web") or (prefer_private is False)

    cache_key = (raw_query.lower(), type.lower(), ai_rerank, "web" if prefer_web else "private")
    cached = _WEB_SEARCH_CACHE.get(cache_key)
    if cached is not None:
        cached_ts, cached_payload = cached
        if time.monotonic() - cached_ts < _WEB_CACHE_TTL_SECONDS:
            _WEB_SEARCH_CACHE.move_to_end(cache_key)
            return _rewrite_result_urls_for_request({**cached_payload, "query": q.strip(), "cached": True}, public_base)
        _WEB_SEARCH_CACHE.pop(cache_key, None)

    gif_only = type.lower() == "gif"

    # 優先檢索人工補圖學習錨點、本地《海綿寶寶》原版截圖、靜態截圖站知識庫、社群熱梗／影音切片動圖與 Chinese-CLIP 跨模態視覺比對
    miss_hits, trending_video_hits = await asyncio.gather(
        asyncio.to_thread(query_search_miss_hits, raw_query, 6),
        asyncio.to_thread(query_trending_and_video_hits, raw_query, 8, gif_only),
    )
    if gif_only:
        miss_hits = [m for m in miss_hits if m.get("is_animated")]
    spongebob_hits: list[dict] = []
    gallery_hits: list[dict] = []
    clip_hits: list[dict] = []
    if not gif_only:
        spongebob_hits, gallery_hits, clip_hits = await asyncio.gather(
            asyncio.to_thread(query_local_spongebob_hits, raw_query, 12),
            asyncio.to_thread(query_remote_gallery_hits, raw_query, 12),
            asyncio.to_thread(query_clip_visual_hits, core_query, 6),
        )
    else:
        spongebob_hits, gallery_hits, clip_hits = [], [], []
    priority_hits = sorted(
        miss_hits + trending_video_hits + spongebob_hits + gallery_hits + clip_hits,
        key=lambda x: x.get("score", 0),
        reverse=True,
    )
    if not gif_only:
        is_situational_or_desc = is_long_or_situational_query(core_query)
        top_score = float(priority_hits[0].get("score", 0)) if priority_hits else 0.0
        # 僅在「高信心命中 (>= 0.78)」且非僅靠 CLIP 猜測時才直接截胡回傳自有圖庫
        top_hit = priority_hits[0] if priority_hits else {}
        allow_early_private = (
            not prefer_web
            and bool(priority_hits)
            and top_score >= 0.78
            and (
                top_hit.get("is_search_miss_anchor")
                or top_hit.get("is_local_spongebob")
                or (not is_situational_or_desc and top_hit.get("source") != "Chinese-CLIP 視覺比對")
            )
        )
        if allow_early_private:
            if len(priority_hits) >= 1:
                top_mode = (
                    "search_miss_correction"
                    if priority_hits[0].get("is_search_miss_anchor")
                    else (
                        "local_spongebob"
                        if priority_hits[0].get("is_local_spongebob")
                        else "remote_gallery"
                    )
                )
                top_label = (
                    "[補圖學習命中]"
                    if top_mode == "search_miss_correction"
                    else (
                        "[海綿寶寶本地原圖]"
                        if top_mode == "local_spongebob"
                        else f"[{priority_hits[0].get('series', '台詞截圖庫')}]"
                    )
                )
                payload = {
                    "query": q.strip(),
                    "search_term": raw_query,
                    "route_mode": top_mode,
                    "route_hint": f"{top_label} {raw_query}",
                    "visual_rerank_used": False,
                    "language": "zh-TW",
                    "type": type,
                    "expanded_keywords": [raw_query],
                    "results": priority_hits[:12],
                }
                _WEB_SEARCH_CACHE[cache_key] = (time.monotonic(), payload)
                if len(_WEB_SEARCH_CACHE) > _WEB_CACHE_MAX_SIZE:
                    _WEB_SEARCH_CACHE.popitem(last=False)
                return _rewrite_result_urls_for_request(payload, public_base)

    kb_items: list[dict] = []
    kb_extra_query: str = ""
    en_meme_queries: list[str] = []
    zh_meme_queries: list[str] = []
    kb_lore: str = ""
    use_visual_rerank = False

    if is_long_or_situational_query(core_query):
        # 第二分流：長句描述或純情緒／動作短詞 -> 猜測心情＋本地知識庫翻譯 + 多路中英迷因檢索 + 視覺網格重排
        use_visual_rerank = bool(ai_rerank)
        kb_res = await asyncio.to_thread(find_kb_translation_for_long_query, core_query)
        if kb_res and kb_res.get("standard_name"):
            search_term = kb_res["standard_name"]
            route_mode = "rag_translation"
            route_hint = f"[知識庫翻譯 -> {search_term}]"
            if kb_res.get("kb_item"):
                kb_items.append(kb_res["kb_item"])
                kb_lore = str(kb_res["kb_item"].get("match_reason") or "")
        else:
            trans = await asyncio.to_thread(translate_situational_query_to_meme_queries, core_query)
            qtype = str(trans.get("query_type") or "situation").strip().lower()
            zh_meme_queries = list(trans.get("zh_queries") or [])
            en_meme_queries = list(trans.get("en_queries") or [])
            search_term = zh_meme_queries[0] if zh_meme_queries else trans["zh_query"]
            mood_label = trans.get("inferred_mood") or trans.get("short_label") or search_term
            if qtype == "visual_description":
                route_mode = "visual_description"
                route_hint = f"[畫面敘述: {mood_label}]"
            elif qtype == "exact_name":
                route_mode = "direct"
                route_hint = f"[直搜原名: {search_term}]"
                use_visual_rerank = False
            else:
                route_mode = "llm_condense"
                route_hint = f"[猜測心情: {mood_label}]"
    else:
        # 第一分流：純專有名詞短詞（<= 8 字且非純情緒／動作）-> 徹底關閉視覺網格重排，保留 Google 原生排序
        use_visual_rerank = False
        search_term = core_query
        route_mode = "direct"
        route_hint = f"[直搜原詞] {search_term}"
        kb_items = await asyncio.to_thread(query_chromadb_track_a_hits, search_term, 1, search_term)
        if kb_items:
            top_kb = kb_items[0]
            dist = float(top_kb.get("distance", 1.0))
            if dist < 0.35:
                aliases_list = top_kb.get("aliases_list") or []
                main_name = aliases_list[0] if aliases_list else str(top_kb.get("title") or "").strip()
                core_token = core_query.split()[0].strip() if core_query.split() else core_query
                if main_name and core_token and core_token not in main_name:
                    kb_extra_query = f"{main_name} {core_token}".strip()
                elif main_name and main_name != raw_query:
                    kb_extra_query = main_name

    lang = detect_query_language(search_term)
    is_pure_en = bool(re.search(r"[A-Za-z]", search_term)) and not bool(
        re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", search_term)
    )
    hl = "en" if is_pure_en else ("ja" if lang == "ja-JP" else "zh-TW")
    gl = "US" if is_pure_en else ("JP" if lang == "ja-JP" else "TW")

    q1 = search_term
    if zh_meme_queries or en_meme_queries:
        q2 = zh_meme_queries[1] if len(zh_meme_queries) > 1 else ""
        q3 = en_meme_queries[0] if en_meme_queries else ""
        q4 = en_meme_queries[1] if len(en_meme_queries) > 1 else ""
        expanded_keywords = [x for x in (q1, q2, q3, q4) if x]
    else:
        q2 = (
            f"{search_term} {'gif' if gif_only else 'meme'}"
            if is_pure_en
            else (search_term if "梗圖" in search_term else f"{search_term} 梗圖")
        )
        q3 = kb_extra_query
        q4 = ""
        expanded_keywords = [x for x in (q1, q2 if q2 != q1 else "", q3) if x]

    has_english = bool(re.search(r"[A-Za-z]", search_term)) or bool(en_meme_queries)

    async def _empty_list():
        return []

    g_coro1 = google_retriever.search_single(
        query=q1, gif_only=gif_only, hl=hl, gl=gl, limit=10, source_label="中文梗圖1"
    )
    g_coro2 = (
        google_retriever.search_single(
            query=q2, gif_only=gif_only, hl=hl, gl=gl, limit=10, source_label="中文梗圖2"
        )
        if q2 and q2 != q1
        else _empty_list()
    )
    g_coro3 = (
        google_retriever.search_single(
            query=q3,
            gif_only=gif_only,
            hl="en" if en_meme_queries else hl,
            gl="US" if en_meme_queries else gl,
            limit=10,
            source_label="英文迷因1" if en_meme_queries else "知識庫關聯",
        )
        if q3
        else _empty_list()
    )
    g_coro4 = (
        google_retriever.search_single(
            query=q4, gif_only=gif_only, hl="en", gl="US", limit=10, source_label="英文迷因2"
        )
        if q4
        else _empty_list()
    )
    giphy_q = en_meme_queries[0] if en_meme_queries else search_term
    giphy_coro = search_giphy(giphy_q, limit=8) if has_english else _empty_list()

    res1, res2, res3, res4, giphy_res = await asyncio.gather(
        g_coro1, g_coro2, g_coro3, g_coro4, giphy_coro, return_exceptions=True
    )

    merged: list[dict] = [] if prefer_web else [k for k in kb_items if not k.get("is_text_only_kb")]
    # 多路查詢結果採輪流交錯合併（Round-Robin Interleave），確保英文經典迷因 (res3/res4) 與中文查詢同享進入前 16 名視覺重排的機會
    valid_batches = [b for b in (res1, res2, res3, res4, giphy_res) if isinstance(b, list) and b]
    max_batch_len = max((len(b) for b in valid_batches), default=0)
    for idx in range(max_batch_len):
        for batch in valid_batches:
            if idx < len(batch):
                merged.append(batch[idx])
    if prefer_web:
        merged.extend(k for k in kb_items if not k.get("is_text_only_kb"))

    if len(merged) < 4:
        mkt = "en-US" if is_pure_en else ("ja-JP" if lang == "ja-JP" else "zh-TW")
        set_lang = "en" if is_pure_en else ("ja" if lang == "ja-JP" else "zh-Hant")
        bing_items = await asyncio.to_thread(
            _scrape_bing_images, q2, mkt, set_lang, 16, gif_only, "Bing 備援"
        )
        merged.extend(bing_items)

    candidates = await asyncio.to_thread(
        deduplicate_web_candidates_by_phash,
        merged,
        8,
        16,
    )

    priority_combined = sorted(
        miss_hits + spongebob_hits + gallery_hits + clip_hits,
        key=lambda x: x.get("score", 0),
        reverse=True,
    )
    if priority_combined:
        if prefer_web:
            c_urls = {c.get("url") for c in candidates}
            candidates = candidates + [x for x in priority_combined if x.get("url") not in c_urls]
        else:
            p_urls = {x["url"] for x in priority_combined}
            candidates = priority_combined + [c for c in candidates if c.get("url") not in p_urls]
        candidates = candidates[:12]

    # 第二分流（長句或純情緒短詞）才啟用 Gemini 視覺網格重排；純專有名詞短詞完全跳過
    if use_visual_rerank and len(candidates) > 1:
        top12 = candidates[:12]
        fallback_map = {
            c["url"]: c.get("full_url") or c.get("thumbnail_url", "")
            for c in top12
            if c.get("full_url") or c.get("thumbnail_url")
        }
        reranked = await asyncio.to_thread(
            rerank_web_grid,
            raw_query,
            [c["url"] for c in top12],
            12,
            fallback_map,
            kb_lore,
            route_mode == "visual_description",
        )
        by_url = {c["url"]: c for c in top12}
        excluded_urls = set(reranked.get("excluded_urls") or [])
        reordered: list[dict] = []
        used: set[str] = set()
        # 僅在「經典梗圖優先」且非嚴格畫面敘述模式下，將知識庫置頂圖優先保留
        if not prefer_web and route_mode != "visual_description":
            for c in top12:
                if c.get("is_chroma_kb") and not c.get("is_text_only_kb") and c["url"] not in used:
                    used.add(c["url"])
                    reordered.append(c)
        for hit in reranked.get("results") or []:
            u = hit.get("url", "")
            cand = by_url.get(u)
            if cand and u not in used and u not in excluded_urls:
                used.add(u)
                cand_copy = dict(cand)
                cand_copy["match_reason"] = hit.get("match_reason", "")
                reordered.append(cand_copy)
        # 嚴格過濾：若 Gemini 視覺重排已有挑出符合條件的圖，就不把未入選／不相關的雜圖塞回來；僅在 Gemini 未回傳任何結果時才退回未排除候選
        if not (reranked.get("results") or []):
            for cand in top12:
                if cand["url"] not in used and cand["url"] not in excluded_urls:
                    used.add(cand["url"])
                    reordered.append(cand)
        candidates = reordered

    payload = {
        "query": q.strip(),
        "search_term": search_term,
        "route_mode": route_mode,
        "route_hint": route_hint,
        "visual_rerank_used": use_visual_rerank,
        "language": lang,
        "type": type,
        "expanded_keywords": expanded_keywords,
        "results": candidates[:12],
    }
    _WEB_SEARCH_CACHE[cache_key] = (time.monotonic(), payload)
    if len(_WEB_SEARCH_CACHE) > _WEB_CACHE_MAX_SIZE:
        _WEB_SEARCH_CACHE.popitem(last=False)

    return _rewrite_result_urls_for_request(payload, public_base)


def _read_local_meme_bytes(local_path: str) -> tuple[bytes, str]:
    """直接從 local_path 讀取圖片位元組（Bytes）透過記憶體串流回傳，不在硬碟產生任何複製或暫存檔。"""
    abs_path = os.path.abspath((local_path or "").strip())
    allowed_roots = (os.path.abspath(BASE_DIR), os.path.abspath(STORAGE_DIR))
    if not any(abs_path.startswith(r + os.sep) or abs_path == r for r in allowed_roots):
        raise ValueError("安全防護：僅允許讀取知識庫目錄內的圖片")
    ext = os.path.splitext(abs_path)[1].lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    if ext not in mime_map or not os.path.isfile(abs_path):
        raise ValueError("找不到指定的本地圖片檔案")
    with open(abs_path, "rb") as f:
        return f.read(), mime_map[ext]


@app.get("/api/local_meme/stream")
async def stream_local_meme(local_path: str = ""):
    try:
        content, media_type = _read_local_meme_bytes(local_path)
        return Response(
            content=content,
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/web/image_proxy")
async def image_proxy(
    url: str = "",
    static_frame: bool = False,
    thumb: str = "",
    local_path: str = "",
):
    if local_path:
        try:
            content, media_type = _read_local_meme_bytes(local_path)
            return Response(
                content=content,
                media_type=media_type,
                headers={"Cache-Control": "public, max-age=3600"},
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not url:
        raise HTTPException(status_code=400, detail="缺少 url 或 local_path 參數")
    try:
        content, media_type = await fetch_image_proxy_async(
            url, static_frame=static_frame, thumb=thumb
        )
        return Response(
            content=content,
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=3600"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/web/expand_query")
async def web_expand_query(payload: WebExpandRequest):
    try:
        return expand_web_query(payload.query, mode=payload.mode)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"查詢擴展失敗：{exc}") from exc


@app.post("/api/web/rerank_grid")
async def web_rerank_grid(payload: WebRerankGridRequest):
    try:
        return rerank_web_grid(
            user_query=payload.query,
            image_urls=payload.image_urls,
            top_k=payload.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"網格視覺重排失敗：{exc}") from exc


@app.post("/api/web/expand_and_rerank")
async def web_expand_and_rerank(payload: WebExpandAndRerankRequest):
    try:
        exp = expand_web_query(payload.query, mode=payload.mode)
        if payload.image_urls:
            reranked = rerank_web_grid(
                user_query=payload.query,
                image_urls=payload.image_urls,
                top_k=payload.top_k,
            )
            return {**exp, **reranked}
        return exp
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"網路 AI 搜圖失敗：{exc}") from exc


@app.get("/api/audio/search")
async def audio_search(q: str = "", category: str = "全部", page: int = 1):
    items = await asyncio.to_thread(search_meme_audios, q, category, page)
    return {"query": q, "category": category, "page": page, "results": items}


def _build_audio_headers(target_url: str) -> dict[str, str]:
    low = (target_url or "").lower()
    referer = "https://www.myinstants.com/"
    if "101soundboards" in low:
        referer = "https://www.101soundboards.com/"
    elif "bilibili" in low or "bilivideo" in low or "hdslb" in low:
        referer = "https://www.bilibili.com/"
        return {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Referer": referer,
            "Origin": "https://www.bilibili.com",
            "Range": "bytes=0-",
            "Accept": "*/*",
        }
    elif "voicy" in low:
        referer = "https://www.voicy.network/"
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": referer,
        "Accept": "*/*",
    }


@app.get("/api/sounds/search")
async def sounds_search(q: str = "", category: str = "全部", page: int = 1):
    """多來源並發聚合搜尋迷因音效（Myinstants / 101Sound / Voicy / Bilibili / Freesound）。"""
    from audio_retriever import search_multi_source_audios

    results = await search_multi_source_audios(q=q, category=category, page=page, limit=25)
    return {"query": q, "category": category, "count": len(results), "results": results}


@app.get("/api/audio/proxy")
async def audio_proxy(url: str):
    """純記憶體音訊代理串流（帶上正確 Referer 與 User-Agent 繞過防盜鏈，零硬碟暫存）。"""
    clean_url = (url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="無效的音訊網址")
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            r = await client.get(clean_url, headers=_build_audio_headers(clean_url))
            if r.status_code in (403, 567) and any(
                k in clean_url.lower() for k in ("bilibili", "bilivideo", "hdslb")
            ):
                # 部分 B 站 CDN 節點會拒絕 Origin 或 Range 標頭，改用精簡標頭重試
                fallback_headers = {
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                    ),
                    "Referer": "https://www.bilibili.com/",
                    "Accept": "*/*",
                }
                r = await client.get(clean_url, headers=fallback_headers)
            if r.status_code not in (200, 206) or not r.content:
                raise HTTPException(status_code=502, detail=f"音訊代理下載失敗 (HTTP {r.status_code})")
            ct = (r.headers.get("content-type") or "audio/mpeg").lower()
            raw_bytes = r.content
            is_video_or_dash = (
                "video/" in ct
                or "octet-stream" in ct
                or ".m4s" in clean_url.lower()
                or ".mp4" in clean_url.lower()
                or "bilivideo.com" in clean_url.lower()
            )
            if is_video_or_dash:
                import shutil
                import subprocess

                ffmpeg_exe = shutil.which("ffmpeg")
                if not ffmpeg_exe:
                    try:
                        import imageio_ffmpeg

                        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                    except Exception:
                        ffmpeg_exe = None
                if ffmpeg_exe:
                    proc = await asyncio.to_thread(
                        subprocess.run,
                        [
                            ffmpeg_exe,
                            "-y",
                            "-i",
                            "pipe:0",
                            "-vn",
                            "-t",
                            "20",
                            "-c:a",
                            "libmp3lame",
                            "-b:a",
                            "128k",
                            "-f",
                            "mp3",
                            "pipe:1",
                        ],
                        input=raw_bytes,
                        capture_output=True,
                        timeout=15,
                    )
                    if proc.returncode == 0 and proc.stdout:
                        return Response(content=proc.stdout, media_type="audio/mpeg")
            return Response(content=raw_bytes, media_type=ct)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=504, detail=f"音訊代理超時：{exc}") from exc


@app.post("/api/sounds/to-mp4")
async def sound_to_mp4(request: Request):
    """純記憶體 pipe 將音效合成為小體積 H.264/AAC MP4，支援貼上 LINE / IG / Messenger 播放。"""
    body = await request.json()
    audio_url = str(body.get("audio_url") or body.get("url") or "").strip()
    audio_b64 = str(body.get("audio_base64") or "").strip()
    title = str(body.get("title") or "迷因音效").strip()
    max_duration = int(body.get("max_duration", 15))

    audio_bytes: bytes = b""
    if audio_b64:
        try:
            audio_bytes = base64.b64decode(audio_b64.split(",", 1)[-1])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"audio_base64 解碼失敗：{exc}") from exc
    elif audio_url.startswith(("http://", "https://")):
        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
                r = await client.get(audio_url, headers=_build_audio_headers(audio_url))
                if r.status_code != 200 or not r.content:
                    raise HTTPException(status_code=502, detail=f"下載音訊失敗 (HTTP {r.status_code})")
                audio_bytes = r.content
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=504, detail=f"下載音訊超時：{exc}") from exc
    else:
        raise HTTPException(status_code=400, detail="請提供 audio_url 或 audio_base64")

    from video_gif_slicer import synthesize_audio_mp4_bytes

    try:
        mp4_bytes = await asyncio.to_thread(synthesize_audio_mp4_bytes, audio_bytes, title, None, max_duration)
        return Response(content=mp4_bytes, media_type="video/mp4")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"MP4 合成失敗：{exc}") from exc


@app.get("/api/threads/resolve")
async def resolve_threads_endpoint(url: str):
    """解析 Threads 貼文真實圖片／短片，強制過濾 >30 秒的 Meta 混淆佔位長片。"""
    from video_gif_slicer import resolve_threads_post_media

    try:
        return await asyncio.to_thread(resolve_threads_post_media, url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Threads 解析失敗：{exc}") from exc


@app.post("/api/knowledge/ingest_url")
async def knowledge_ingest_url(payload: KnowledgeIngestRequest):
    try:
        return await ingest_reference_url(
            payload.url,
            google_retriever,
            user_id=payload.user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"知識蒸餾失敗：{exc}") from exc


@app.post("/api/distill-media", status_code=202)
async def distill_media_endpoint(request: Request, background_tasks: BackgroundTasks):
    """非同步存圖自動看圖標註端點（支援 JSON base64 與 multipart/form-data），立即回傳 202 Accepted。"""
    content_type = (request.headers.get("content-type") or "").lower()
    media_id = ""
    mime_type = "image/png"
    user_hint = ""
    source_type = "user_media"
    public_url = ""
    raw_bytes = b""

    if "application/json" in content_type:
        body = await request.json()
        media_id = str(body.get("media_id") or "").strip()
        mime_type = str(body.get("mime_type") or "image/png").strip()
        user_hint = str(body.get("user_hint") or "").strip()
        source_type = str(body.get("source_type") or "user_media").strip()
        public_url = str(body.get("public_url") or "").strip()
        b64_str = str(body.get("image_base64") or "").strip()
        if "," in b64_str and b64_str.startswith("data:"):
            b64_str = b64_str.split(",", 1)[1]
        if b64_str:
            raw_bytes = base64.b64decode(b64_str)
    else:
        form = await request.form()
        media_id = str(form.get("media_id") or "").strip()
        mime_type = str(form.get("mime_type") or "image/png").strip()
        user_hint = str(form.get("user_hint") or "").strip()
        source_type = str(form.get("source_type") or "user_media").strip()
        public_url = str(form.get("public_url") or "").strip()
        upload_file = form.get("file")
        if upload_file is not None and hasattr(upload_file, "read"):
            raw_bytes = await upload_file.read()
            if hasattr(upload_file, "content_type") and upload_file.content_type:
                mime_type = str(upload_file.content_type)
        elif form.get("image_base64"):
            b64_str = str(form.get("image_base64") or "").strip()
            if "," in b64_str and b64_str.startswith("data:"):
                b64_str = b64_str.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_str)

    if not media_id or not raw_bytes:
        raise HTTPException(status_code=400, detail="缺少 media_id 或圖片位元組資料")

    background_tasks.add_task(
        distill_media_bytes_to_kb,
        media_id,
        raw_bytes,
        mime_type,
        user_hint,
        source_type,
        public_url,
    )
    return JSONResponse(
        status_code=202,
        content={"status": "accepted", "media_id": media_id},
    )


@app.get("/api/distill-media/status")
async def distill_media_status_endpoint(media_id: str):
    return get_media_distill_status(media_id)


@app.post("/api/teach-miss")
async def teach_miss_endpoint(request: Request, background_tasks: BackgroundTasks):
    """搜尋失敗補圖學習（Search-Miss Teach-Back）：純記憶體接收圖片或網址，立即寫入高權重人工錨點與訓練集，並在背景觸發 Gemini 視覺補全。"""
    from urllib.parse import quote_plus

    content_type = (request.headers.get("content-type") or "").lower()
    failed_query = ""
    image_url = ""
    mime_type = "image/png"
    category = ""
    raw_bytes = b""

    if "application/json" in content_type:
        body = await request.json()
        failed_query = str(body.get("failed_query") or "").strip()
        image_url = str(body.get("image_url") or "").strip()
        mime_type = str(body.get("mime_type") or "image/png").strip()
        category = str(body.get("category") or "").strip()
        b64_str = str(body.get("image_base64") or "").strip()
        if "," in b64_str and b64_str.startswith("data:"):
            b64_str = b64_str.split(",", 1)[1]
        if b64_str:
            raw_bytes = base64.b64decode(b64_str)
    else:
        form = await request.form()
        failed_query = str(form.get("failed_query") or "").strip()
        image_url = str(form.get("image_url") or "").strip()
        mime_type = str(form.get("mime_type") or "image/png").strip()
        category = str(form.get("category") or "").strip()
        upload_file = form.get("file")
        if upload_file is not None and hasattr(upload_file, "read"):
            raw_bytes = await upload_file.read()
            if hasattr(upload_file, "content_type") and upload_file.content_type:
                mime_type = str(upload_file.content_type)
        elif form.get("image_base64"):
            b64_str = str(form.get("image_base64") or "").strip()
            if "," in b64_str and b64_str.startswith("data:"):
                b64_str = b64_str.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_str)

    if not failed_query:
        raise HTTPException(status_code=400, detail="缺少必填欄位 failed_query")
    if not raw_bytes and not image_url:
        raise HTTPException(status_code=400, detail="請提供圖片資料（image_base64 / file）或 image_url")

    # 若僅提供 image_url，於純記憶體中抓取圖片位元組供正式媒體庫與 Gemini 視覺補全使用
    if not raw_bytes and image_url:
        if not image_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="image_url 必須為 http:// 或 https:// 網址")
        try:
            async with httpx.AsyncClient(verify=False, follow_redirects=True, timeout=10.0) as client:
                resp = await client.get(
                    image_url,
                    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
                )
                if resp.status_code != 200 or not resp.content:
                    raise HTTPException(status_code=400, detail=f"無法下載圖片網址 (HTTP {resp.status_code})")
                raw_bytes = resp.content
                ct_header = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ct_header.startswith("image/"):
                    mime_type = ct_header
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"抓取 image_url 失敗：{exc}") from exc

    mime_lower = mime_type.lower()
    ext_map = {
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
    }
    ext = ext_map.get(mime_lower, ".png")
    if raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
        ext = ".gif"
        mime_type = "image/gif"
    elif raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        ext = ".webp"
        mime_type = "image/webp"

    is_animated = ext in (".gif", ".webp") and (
        ext == ".gif" or b"ANIM" in raw_bytes[:128]
    )

    media_id = f"miss_{uuid.uuid4().hex[:12]}"
    submitter_id = (
        request.headers.get("x-client-id")
        or (request.client.host if request.client else "")
        or "anonymous"
    ).strip()

    # 不將未審核的補圖永久寫入本地 STORAGE_DIR，全程純記憶體處理並送入待審核佇列
    queue_res = await asyncio.to_thread(
        submit_teach_miss_candidate,
        media_id=media_id,
        failed_query=failed_query,
        image_bytes=raw_bytes,
        mime_type=mime_type,
        image_url=image_url,
        category=category,
        submitter_id=submitter_id,
        is_animated=is_animated,
    )

    if queue_res.get("promoted"):
        _WEB_SEARCH_CACHE.clear()

    # 背景啟動 Gemini 合規檢查與視覺補全（達共識門檻 >=3 時自動升級進入全域知識庫與訓練集）
    background_tasks.add_task(
        process_teach_miss_gating_in_background,
        queue_res["entry_key"],
        media_id,
        raw_bytes,
        mime_type,
        failed_query,
    )

    return {
        "status": "ok",
        "media_id": media_id,
        "failed_query": failed_query,
        "url": image_url,
        "full_url": image_url,
        "is_animated": is_animated,
        "queue": queue_res,
    }


@app.get("/api/teach-miss/queue")
async def teach_miss_queue_endpoint(status: str = "pending"):
    items = await asyncio.to_thread(get_teach_miss_queue, status)
    return {"count": len(items), "items": items}


@app.post("/api/teach-miss/approve")
async def teach_miss_approve_endpoint(request: Request):
    body = await request.json()
    entry_key = str(body.get("entry_key") or "").strip()
    approve = bool(body.get("approve", True))
    if not entry_key:
        raise HTTPException(status_code=400, detail="缺少 entry_key")
    try:
        res = await asyncio.to_thread(approve_teach_miss_entry, entry_key, approve)
        _WEB_SEARCH_CACHE.clear()
        return res
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/admin/crawl-trending", status_code=202)
async def crawl_trending_endpoint(request: Request, background_tasks: BackgroundTasks):
    """手動或排程觸發社群熱梗雷達（PTT Joke / C_Chat + 巴哈場外）。"""
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    limit = max(1, min(int(body.get("limit", 15)), 50))
    boards = body.get("boards") or ["Joke", "C_Chat", "baha"]
    min_push = int(body.get("min_push", 20))
    sync_mode = bool(body.get("sync", False))
    from trending_crawler import run_trending_crawl

    if sync_mode:
        res = await asyncio.to_thread(run_trending_crawl, boards, limit, min_push)
        _WEB_SEARCH_CACHE.clear()
        return res

    def _bg():
        run_trending_crawl(boards=boards, limit=limit, min_push=min_push)
        _WEB_SEARCH_CACHE.clear()

    background_tasks.add_task(_bg)
    return {"status": "accepted", "message": "已排入背景巡檢 PTT / 巴哈姆特熱梗"}


@app.post("/api/distill-video-gif")
async def distill_video_gif_endpoint(request: Request):
    """貼上短影音網址，自動依字幕／時間軸切出 1.5~2.5 秒循環 GIF 並索引入庫。"""
    body = await request.json()
    video_url = str(body.get("video_url") or body.get("url") or "").strip()
    max_clips = int(body.get("max_clips", 4))
    clip_duration = float(body.get("clip_duration", 2.0))
    if not video_url:
        raise HTTPException(status_code=400, detail="請提供 video_url")
    from video_gif_slicer import slice_video_url_to_gifs

    try:
        res = await asyncio.to_thread(
            slice_video_url_to_gifs,
            video_url,
            max_clips,
            clip_duration,
        )
        _WEB_SEARCH_CACHE.clear()
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"影片切片失敗：{exc}") from exc


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)
