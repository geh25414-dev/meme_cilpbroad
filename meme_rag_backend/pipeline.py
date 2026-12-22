import base64
import hashlib
import io
import json
import math
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timezone
from typing import Optional

import chromadb
import httpx
import imagehash
import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sentence_transformers import SentenceTransformer

from schema import MemeSemanticMetadata

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
STORAGE_DIR = os.path.join(BASE_DIR, "meme_storage")
MODELS_DIR = os.path.join(BASE_DIR, "models")
FINETUNED_MODEL_DIR = os.path.join(MODELS_DIR, "memerag-bge-zh")
BASE_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
COLLECTION_NAME = "memes_collection"
TRAINING_PAIRS_PATH = os.path.join(BASE_DIR, "training_pairs.jsonl")
ENV_PATH = os.path.join(BASE_DIR, ".env")
ACTIVE_EMBEDDER_MARKER = os.path.join(CHROMA_DIR, ".active_embedder")
LEGACY_BACKUP_PATH = os.path.join(BASE_DIR, "chroma_legacy_backup.json")
FLUTTER_MAIN_DART_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "lib", "main.dart"))

os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

MEME_METADATA_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "visual_description": {
            "type": "STRING",
            "description": "詳細描述畫面中的主體、動作、微表情與視覺反差",
        },
        "ocr_and_lyrics": {
            "type": "STRING",
            "description": "圖片或畫面中出現的所有文字、字幕，若無則填 '無'",
        },
        "community_aliases": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "列出 5~8 個網友在社群(台灣/巴哈/Threads/B站)看到這張圖時最常使用的俗稱、別名、空耳諧音、彈幕黑話或高度聯想的口語詞",
        },
        "emotion_tags": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "3到5個精準的情緒與社交情境標籤",
        },
        "origin_lore": {
            "type": "STRING",
            "description": "該迷因的網路文化背景、出處、原作角色或常見使用典故",
        },
        "search_summary": {
            "type": "STRING",
            "description": "一段綜合上述所有資訊的自然語言摘要，專供向量語意搜尋比對使用",
        },
    },
    "required": [
        "visual_description",
        "ocr_and_lyrics",
        "community_aliases",
        "emotion_tags",
        "origin_lore",
        "search_summary",
    ],
}

_embedder: Optional[SentenceTransformer] = None
_loaded_model_path: Optional[str] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_collection_ready: bool = False
_preferred_gemini_model: Optional[str] = None

QUERY_EXPANSION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "slang_and_aliases": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "4~6 個台灣 PTT/巴哈/Threads 網路諧音梗、俗稱、空耳或同義情緒詞",
        },
        "visual_scenario": {
            "type": "STRING",
            "description": "推測該迷因可能的畫面角色、動作表情與聊天使用情境（約 50 字內）",
        },
    },
    "required": ["slang_and_aliases", "visual_scenario"],
}


def get_gemini_api_key() -> str:
    """讀取 Gemini API Key：優先從 lib/main.dart 的 _geminiApiKey 同步至 .env，或讀取環境變數。"""
    load_dotenv(ENV_PATH, override=False)
    dart_key = ""
    if os.path.exists(FLUTTER_MAIN_DART_PATH):
        try:
            with open(FLUTTER_MAIN_DART_PATH, "r", encoding="utf-8") as f:
                content = f.read()
            match = re.search(
                r"static\s+const\s+String\s+_geminiApiKey\s*=\s*'([^']+)'",
                content,
            )
            if match:
                candidate = match.group(1).strip()
                if candidate and "你的" not in candidate:
                    dart_key = candidate
        except Exception:
            pass

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_key = dart_key or env_key

    if dart_key and dart_key != env_key:
        try:
            with open(ENV_PATH, "w", encoding="utf-8") as f:
                f.write(f"GEMINI_API_KEY={dart_key}\n")
            os.environ["GEMINI_API_KEY"] = dart_key
        except Exception:
            pass

    if not api_key:
        raise RuntimeError(
            "找不到 GEMINI_API_KEY，請確認 meme_rag_backend/.env 或 lib/main.dart 的 _geminiApiKey。"
        )
    return api_key


def call_gemini_rest(
    parts: list[dict],
    generation_config: Optional[dict] = None,
    models: Optional[list[str]] = None,
    timeout: int = 25,
) -> str:
    """透過 REST API 呼叫 Gemini，並將 AQ. 格式金鑰置於 HTTP Header 'x-goog-api-key'。"""
    global _preferred_gemini_model
    api_key = get_gemini_api_key()
    base_models = list(
        models
        or [
            "gemini-3.5-flash-lite",
            "gemini-3.7-flash",
            "gemini-3.6-flash",
        ]
    )
    if _preferred_gemini_model and _preferred_gemini_model in base_models:
        base_models.remove(_preferred_gemini_model)
        models_to_try = [_preferred_gemini_model] + base_models
    else:
        models_to_try = base_models

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload: dict = {"contents": [{"parts": parts}]}
    if generation_config:
        payload["generationConfig"] = generation_config

    last_error: Optional[Exception] = None
    for idx, model_name in enumerate(models_to_try):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                if candidates:
                    res_parts = candidates[0].get("content", {}).get("parts") or []
                    _preferred_gemini_model = model_name
                    for part in res_parts:
                        if "text" in part and not part.get("thought"):
                            return part["text"].strip()
                    if res_parts and "text" in res_parts[0]:
                        return res_parts[0]["text"].strip()
                raise RuntimeError(f"Gemini 回傳結構異常: {data}")

            err_text = resp.text[:300]
            if resp.status_code in (404, 429, 500, 503) and idx < len(models_to_try) - 1:
                print(
                    f"[自動備援] {model_name} HTTP {resp.status_code}，切換至 {models_to_try[idx + 1]}..."
                )
                time.sleep(0.3)
                continue
            raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {err_text}")
        except Exception as exc:
            last_error = exc
            if idx < len(models_to_try) - 1:
                time.sleep(0.3)
                continue
            raise
    raise RuntimeError(str(last_error))


def get_active_model_path() -> str:
    """優先載入微調後的 models/memerag-bge-zh，若無則使用 BAAI/bge-small-zh-v1.5。"""
    if os.path.isdir(FINETUNED_MODEL_DIR) and os.path.exists(
        os.path.join(FINETUNED_MODEL_DIR, "config.json")
    ):
        return FINETUNED_MODEL_DIR
    return BASE_MODEL_NAME


def get_embedder(force_reload: bool = False) -> SentenceTransformer:
    global _embedder, _loaded_model_path
    target_path = get_active_model_path()
    if force_reload or _embedder is None or _loaded_model_path != target_path:
        print(f"[MemeRAG] 載入向量模型：{target_path}")
        try:
            _embedder = SentenceTransformer(target_path)
        except Exception:
            _embedder = SentenceTransformer(target_path, local_files_only=True)
        _loaded_model_path = target_path
    return _embedder


def get_embedding(text: str) -> list[float]:
    model = get_embedder()
    vec = model.encode(text, normalize_embeddings=True)
    return vec.tolist()


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = get_embedder()
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=32)
    return [v.tolist() for v in vecs]


def _get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _chroma_client


def _resolve_moved_file_path(file_path: str) -> str:
    """修正資料夾搬移後的舊路徑，並優先解析本機 meme_storage 實體路徑。"""
    if not file_path:
        return file_path
    if os.path.exists(file_path):
        return os.path.abspath(file_path)
    basename = os.path.basename(file_path)
    candidate = os.path.join(STORAGE_DIR, basename)
    if os.path.exists(candidate):
        return os.path.abspath(candidate)
    return file_path


def _read_active_marker() -> str:
    if os.path.exists(ACTIVE_EMBEDDER_MARKER):
        try:
            with open(ACTIVE_EMBEDDER_MARKER, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            pass
    return ""


def _write_active_marker(model_path: str) -> None:
    try:
        with open(ACTIVE_EMBEDDER_MARKER, "w", encoding="utf-8") as f:
            f.write(model_path)
    except Exception:
        pass


def reindex_collection(deduplicate_by_path: bool = False) -> int:
    """用目前啟用中的 BGE 模型重新計算並寫入 ChromaDB 向量。"""
    client = _get_chroma_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing = collection.get(include=["documents", "metadatas"])
    ids = existing.get("ids") or []
    docs = existing.get("documents") or []
    metas = existing.get("metadatas") or []

    if not ids:
        _write_active_marker(get_active_model_path())
        return 0

    records = []
    for mid, doc, meta in zip(ids, docs, metas):
        meta_copy = dict(meta or {})
        meta_copy["file_path"] = _resolve_moved_file_path(meta_copy.get("file_path", ""))
        records.append((mid, doc or "", meta_copy))

    if deduplicate_by_path:
        by_path: dict[str, tuple[str, str, dict]] = {}
        for mid, doc, meta in records:
            key = os.path.normcase(meta.get("file_path", mid))
            prev = by_path.get(key)
            if prev is None:
                by_path[key] = (mid, doc, meta)
            else:
                prev_score = (1000 if prev[2].get("community_aliases") else 0) + len(prev[1])
                curr_score = (1000 if meta.get("community_aliases") else 0) + len(doc)
                if curr_score > prev_score:
                    by_path[key] = (mid, doc, meta)
        records = list(by_path.values())

    new_ids = [r[0] for r in records]
    new_docs = [r[1] for r in records]
    new_metas = [r[2] for r in records]
    new_embeddings = get_embeddings_batch(new_docs)

    client.delete_collection(name=COLLECTION_NAME)
    new_collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    batch_size = 2000
    for start in range(0, len(new_ids), batch_size):
        end = start + batch_size
        new_collection.add(
            ids=new_ids[start:end],
            embeddings=new_embeddings[start:end],
            documents=new_docs[start:end],
            metadatas=new_metas[start:end],
        )
    _write_active_marker(get_active_model_path())
    print(f"[MemeRAG] 已完成 ChromaDB 向量重建：共 {len(new_ids)} 筆（模型：{get_active_model_path()}）")
    return len(new_ids)


def get_collection(force_check: bool = False):
    """取得 ChromaDB collection；若偵測到舊版 3072 維向量或模型切換，自動無痛遷移。"""
    global _collection_ready
    client = _get_chroma_client()
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if not _collection_ready or force_check:
        count = collection.count()
        active_model = get_active_model_path()
        marker = _read_active_marker()
        needs_reindex = False
        needs_dedup = False

        if count > 0:
            sample = collection.peek(limit=1)
            sample_embs = sample.get("embeddings")
            emb_model = get_embedder()
            dim_fn = getattr(
                emb_model,
                "get_embedding_dimension",
                emb_model.get_sentence_embedding_dimension,
            )
            target_dim = dim_fn()
            if sample_embs is not None and len(sample_embs) > 0:
                if len(sample_embs[0]) != target_dim:
                    # 備份舊版 ChromaDB 紀錄
                    if not os.path.exists(LEGACY_BACKUP_PATH):
                        legacy = collection.get(include=["documents", "metadatas"])
                        with open(LEGACY_BACKUP_PATH, "w", encoding="utf-8") as f:
                            json.dump(legacy, f, ensure_ascii=False, indent=2)
                    needs_reindex = True
                    needs_dedup = True

            if marker != active_model:
                needs_reindex = True

        if needs_reindex:
            reindex_collection(deduplicate_by_path=needs_dedup)
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        elif not marker:
            _write_active_marker(active_model)

        _collection_ready = True

    return collection


def sample_animation_to_2x2_grid(img: Image.Image, cell_size: int = 320) -> Image.Image:
    """若為多幀動圖 (.gif / .webp)，均勻抽取開頭、1/3、2/3、結尾 4 幀拼成 2x2 動作網格圖。"""
    total_frames = max(1, getattr(img, "n_frames", 1))
    indices = [int(round(i * (total_frames - 1) / 3)) for i in range(4)]
    frames = []
    for idx in indices:
        img.seek(idx)
        frame_rgb = img.convert("RGB")
        fitted = ImageOps.pad(frame_rgb, (cell_size, cell_size), color=(24, 24, 28))
        frames.append(fitted)

    grid = Image.new("RGB", (cell_size * 2, cell_size * 2), (24, 24, 28))
    grid.paste(frames[0], (0, 0))
    grid.paste(frames[1], (cell_size, 0))
    grid.paste(frames[2], (0, cell_size))
    grid.paste(frames[3], (cell_size, cell_size))
    return grid


def prepare_image_for_vlm(file_path: str) -> Image.Image:
    img = Image.open(file_path)
    if getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1:
        return sample_animation_to_2x2_grid(img, cell_size=320)
    return img.convert("RGB")


def _pil_image_to_base64_jpeg(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_json_response(raw_text: str):
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _compute_file_hash(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _trim_solid_borders(rgb_img: Image.Image) -> Image.Image:
    """自動偵測並裁切上下左右的純白 (RGB > 240) 或純黑 (RGB < 15) 邊框。"""
    arr = np.asarray(rgb_img)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return rgb_img
    is_white = (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
    is_black = (arr[:, :, 0] < 15) & (arr[:, :, 1] < 15) & (arr[:, :, 2] < 15)
    content_mask = ~(is_white | is_black)

    row_has_content = content_mask.mean(axis=1) > 0.02
    col_has_content = content_mask.mean(axis=0) > 0.02
    if not np.any(row_has_content) or not np.any(col_has_content):
        return rgb_img

    ys = np.where(row_has_content)[0]
    xs = np.where(col_has_content)[0]
    top, bottom = int(ys[0]), int(ys[-1]) + 1
    left, right = int(xs[0]), int(xs[-1]) + 1
    if (right - left) < 16 or (bottom - top) < 16:
        return rgb_img
    return rgb_img.crop((left, top, right, bottom))


def compute_trimmed_phash(img: Image.Image) -> tuple[str, str, int, int, int]:
    """自動去邊框 + 中心 70% 裁切雙重 64-bit pHash，回傳 (trimmed_phash, center_phash, w, h, area)。"""
    w, h = img.size
    area = max(0, int(w) * int(h))
    rgb_img = img.convert("RGB")
    trimmed_img = _trim_solid_borders(rgb_img)
    trimmed_phash = str(imagehash.phash(trimmed_img))

    tw, th = trimmed_img.size
    mx = int(tw * 0.15)
    my = int(th * 0.15)
    if (tw - 2 * mx) >= 16 and (th - 2 * my) >= 16:
        center_img = trimmed_img.crop((mx, my, tw - mx, th - my))
    else:
        center_img = trimmed_img
    center_phash = str(imagehash.phash(center_img))
    return trimmed_phash, center_phash, int(w), int(h), area


def compute_image_phash_and_size(img: Image.Image) -> tuple[str, int, int, int]:
    """計算去邊框 64-bit DCT pHash 與圖片原始像素面積 (width * height)。"""
    trimmed_ph, _, w, h, area = compute_trimmed_phash(img)
    return trimmed_ph, w, h, area


def compute_file_phash_and_size(file_path: str) -> tuple[str, int, int, int]:
    """讀取本地圖片檔（多幀動圖取首幀）並計算 64-bit pHash 與解析度。"""
    try:
        with Image.open(file_path) as img:
            img.seek(0)
            return compute_image_phash_and_size(img)
    except Exception:
        return "", 0, 0, 0


def phash_hamming_distance(hash1: str, hash2: str) -> int:
    """計算兩個 64-bit pHash 的漢明距離（無效雜湊回傳 999）。"""
    if not hash1 or not hash2:
        return 999
    try:
        return int(imagehash.hex_to_hash(hash1) - imagehash.hex_to_hash(hash2))
    except Exception:
        return 999


def _find_existing_meme(
    collection,
    file_hash: str,
    abs_path: str,
    public_url: str,
    source_type: str = "notebook",
    phash: str = "",
    phash_threshold: int = 6,
) -> Optional[dict]:
    """檢查 ChromaDB 是否已收錄相同或感知重複圖片（notebook 內比對 pHash 漢明距離 <= 6）。"""
    try:
        existing = (
            collection.get(where={"source_type": source_type}, include=["metadatas", "documents"])
            if source_type == "notebook"
            else collection.get(include=["metadatas", "documents"])
        )
    except Exception:
        existing = collection.get(include=["metadatas", "documents"])

    ids = existing.get("ids") or []
    metas = existing.get("metadatas") or []
    docs = existing.get("documents") or []
    norm_abs = os.path.normcase(abs_path)

    best_phash_match: Optional[dict] = None
    best_phash_dist = phash_threshold + 1

    for mid, meta, doc in zip(ids, metas, docs):
        m = dict(meta or {})
        m_url = m.get("public_url", "")
        m_path = _resolve_moved_file_path(m.get("file_path", ""))
        m_hash = m.get("file_hash", "")
        if not m_hash and m_path and os.path.exists(m_path):
            try:
                m_hash = _compute_file_hash(m_path)
            except Exception:
                m_hash = ""

        is_exact = (
            (file_hash and m_hash and file_hash == m_hash)
            or (public_url and m_url and public_url == m_url)
            or (m_path and os.path.normcase(m_path) == norm_abs)
        )
        if is_exact:
            return {
                "id": mid,
                "metadata": m,
                "document": doc or "",
                "file_path": m_path or abs_path,
                "match_type": "exact",
                "hamming_distance": 0,
            }

        if source_type == "notebook" and phash:
            m_phash = str(m.get("phash") or "").strip()
            if not m_phash and m_path and os.path.exists(m_path):
                m_phash, mw, mh, marea = compute_file_phash_and_size(m_path)
                if m_phash:
                    m["phash"] = m_phash
                    m["width"] = mw
                    m["height"] = mh
                    m["pixel_area"] = marea
            dist = phash_hamming_distance(phash, m_phash)
            if dist <= phash_threshold and dist < best_phash_dist:
                best_phash_dist = dist
                best_phash_match = {
                    "id": mid,
                    "metadata": m,
                    "document": doc or "",
                    "file_path": m_path or abs_path,
                    "match_type": "phash",
                    "hamming_distance": dist,
                }

    return best_phash_match


def ingest_meme(
    file_path: str,
    user_hint: str = "",
    public_url: str = "",
    source_type: str = "notebook",
) -> dict:
    """Pipeline A: Gemini 視覺解析 + 社群別名腦補 -> BGE 向量入庫（含 pHash 去重與來源隔離）"""
    clean_source_type = "knowledge_base" if source_type == "knowledge_base" else "notebook"
    abs_path = os.path.abspath(file_path)
    file_hash = _compute_file_hash(abs_path)
    phash_str, img_w, img_h, pixel_area = compute_file_phash_and_size(abs_path)
    collection = get_collection()

    existing = _find_existing_meme(
        collection,
        file_hash=file_hash,
        abs_path=abs_path,
        public_url=public_url,
        source_type=clean_source_type,
        phash=phash_str,
        phash_threshold=6,
    )
    if existing is not None:
        old_meta = existing["metadata"]
        old_area = int(old_meta.get("pixel_area") or 0)
        match_type = existing.get("match_type", "exact")
        hamming_dist = int(existing.get("hamming_distance", 0))
        upgraded = False

        if match_type == "phash" and pixel_area > old_area and pixel_area > 0:
            old_meta["file_path"] = abs_path
            if public_url:
                old_meta["public_url"] = public_url
            old_meta["file_hash"] = file_hash
            old_meta["phash"] = phash_str
            old_meta["width"] = img_w
            old_meta["height"] = img_h
            old_meta["pixel_area"] = pixel_area
            old_meta["source_type"] = clean_source_type
            collection.update(ids=[existing["id"]], metadatas=[old_meta])
            upgraded = True
            msg = f"小簿子內已有相似圖片（漢明距離 {hamming_dist} <= 6），已自動升級為較高解析度版本（{img_w}x{img_h}）"
        else:
            changed = False
            if public_url and not old_meta.get("public_url"):
                old_meta["public_url"] = public_url
                changed = True
            if phash_str and not old_meta.get("phash"):
                old_meta["phash"] = phash_str
                old_meta["width"] = img_w
                old_meta["height"] = img_h
                old_meta["pixel_area"] = pixel_area
                changed = True
            if old_meta.get("source_type") != clean_source_type:
                old_meta["source_type"] = clean_source_type
                changed = True
            if not old_meta.get("file_hash"):
                old_meta["file_hash"] = file_hash
                changed = True
            if changed:
                collection.update(ids=[existing["id"]], metadatas=[old_meta])
            msg = (
                f"小簿子內已存在相似圖片（漢明距離 {hamming_dist} <= 6），略過重複收藏"
                if match_type == "phash"
                else "小簿子內已收錄相同圖片，略過重複入庫"
            )

        return {
            "id": existing["id"],
            "metadata": {
                "visual_description": old_meta.get("visual_description", ""),
                "ocr_and_lyrics": old_meta.get("ocr_and_lyrics", "無"),
                "community_aliases": [
                    x.strip()
                    for x in old_meta.get("community_aliases", "").split(",")
                    if x.strip()
                ],
                "emotion_tags": [
                    x.strip()
                    for x in old_meta.get("emotion_tags", "").split(",")
                    if x.strip()
                ],
                "origin_lore": old_meta.get("origin_lore", ""),
                "search_summary": old_meta.get("visual_description", ""),
            },
            "file_path": old_meta.get("file_path") or existing["file_path"],
            "deduplicated": True,
            "duplicate_type": match_type,
            "hamming_distance": hamming_dist,
            "upgraded_resolution": upgraded,
            "message": msg,
        }

    processed_img = prepare_image_for_vlm(abs_path)
    img_b64 = _pil_image_to_base64_jpeg(processed_img)

    prompt = (
        "你是一個資深的台灣巴哈姆特、Threads、PTT、B站與抖音迷因文化專家。"
        "請分析這張迷因（如果是 2x2 網格圖，代表 GIF 從左上、右上、左下到右下的連續動作）。"
        "【重要任務】：很多迷因圖上『沒有文字』，網友搜尋時只會用『外號、空耳諧音、動作聯想或圈內別名』來找。"
        "請務必在 community_aliases 欄位中，大量聯想並列出網友最可能用來稱呼這張圖的別名與聯想詞！"
    )
    if user_hint:
        prompt += f"\n使用者補充的圈內別名或提示：{user_hint}"

    raw_text = call_gemini_rest(
        parts=[
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
        ],
        generation_config={
            "responseMimeType": "application/json",
            "responseSchema": MEME_METADATA_RESPONSE_SCHEMA,
            "temperature": 0.3,
        },
        timeout=30,
    )

    parsed = _parse_json_response(raw_text)
    validated = MemeSemanticMetadata(**parsed)
    metadata_dict = validated.model_dump()
    aliases_str = ", ".join(metadata_dict.get("community_aliases", []))

    document_text = (
        f"社群別名與聯想詞：{aliases_str} | "
        f"畫面動作描述：{metadata_dict['visual_description']} | "
        f"梗來源與典故：{metadata_dict['origin_lore']} | "
        f"情緒標籤：{', '.join(metadata_dict['emotion_tags'])} | "
        f"圖中文字：{metadata_dict['ocr_and_lyrics']} | "
        f"綜合摘要：{metadata_dict['search_summary']}"
    )
    vector = get_embedding(document_text)

    meme_id = str(uuid.uuid4())
    meta_record = {
        "file_path": abs_path,
        "public_url": public_url or "",
        "file_hash": file_hash,
        "phash": phash_str,
        "width": img_w,
        "height": img_h,
        "pixel_area": pixel_area,
        "source_type": clean_source_type,
        "visual_description": metadata_dict["visual_description"],
        "community_aliases": aliases_str,
        "ocr_and_lyrics": metadata_dict["ocr_and_lyrics"],
        "emotion_tags": ",".join(metadata_dict["emotion_tags"]),
        "origin_lore": metadata_dict["origin_lore"],
    }
    collection.add(
        ids=[meme_id],
        embeddings=[vector],
        documents=[document_text],
        metadatas=[meta_record],
    )
    return {
        "id": meme_id,
        "metadata": metadata_dict,
        "file_path": abs_path,
        "deduplicated": False,
    }


def list_memes() -> list[dict]:
    """列出 ChromaDB 目前所有迷因紀錄，供前端雙向同步使用。"""
    collection = get_collection()
    data = collection.get(include=["metadatas", "documents"])
    ids = data.get("ids") or []
    metas = data.get("metadatas") or []
    docs = data.get("documents") or []

    items = []
    for mid, meta, doc in zip(ids, metas, docs):
        m = dict(meta or {})
        resolved_fp = _resolve_moved_file_path(m.get("file_path", ""))
        display_path = (
            resolved_fp
            if (resolved_fp and os.path.exists(resolved_fp))
            else (m.get("public_url") or resolved_fp)
        )
        items.append(
            {
                "id": mid,
                "file_path": display_path,
                "public_url": m.get("public_url", ""),
                "document": doc or "",
                "metadata": m,
            }
        )
    return items


def delete_meme_by_ref(
    meme_id: str = "",
    file_path: str = "",
    public_url: str = "",
) -> dict:
    """依 meme_id、file_path 或 public_url 從 ChromaDB 移除對應迷因紀錄。"""
    collection = get_collection()
    target_ids: list[str] = []
    if meme_id:
        res = collection.get(ids=[meme_id])
        if res.get("ids"):
            target_ids.extend(res["ids"])

    if not target_ids and (file_path or public_url):
        all_data = collection.get(include=["metadatas"])
        norm_fp = os.path.normcase(file_path) if file_path else ""
        for mid, meta in zip(all_data.get("ids") or [], all_data.get("metadatas") or []):
            m = meta or {}
            m_fp = os.path.normcase(_resolve_moved_file_path(m.get("file_path", "")))
            m_url = m.get("public_url", "")
            if (public_url and m_url == public_url) or (norm_fp and m_fp == norm_fp):
                target_ids.append(mid)

    if target_ids:
        collection.delete(ids=target_ids)
    return {"status": "deleted", "deleted_ids": target_ids}


def expand_query_with_llm(user_query: str) -> dict:
    """雙軌 LLM Query Expansion：結合 alias_map.json 次文化別名展開 + 一般情緒／動作純視覺翻譯。"""
    from knowledge_distiller import lookup_aliases_for_query

    alias_info = lookup_aliases_for_query(user_query)
    alias_context = ""
    if alias_info["matched_aliases"] or alias_info["visual_hints"]:
        alias_context = (
            f"\n【熱更新別名庫命中】：別名={', '.join(alias_info['matched_aliases'])}；"
            f"視覺線索={', '.join(alias_info['visual_hints'])}；"
            f"情境={', '.join(alias_info['scenario_hints'])}\n"
        )

    prompt = (
        f"使用者正在迷因庫中搜尋：「{user_query}」。\n"
        f"{alias_context}"
        "請同時進行雙軌語意擴展：\n"
        "1. slang_and_aliases：列出 4~6 個相關的台灣網路諧音梗、俗稱、黑話或情緒同義詞（若有命中別名庫請務必納入）。\n"
        "2. visual_scenario：將使用者的白話情境翻譯成純視覺的『畫面主體、表情、動作與聊天使用情境』（約 50 字內），"
        "確保即使該搜尋沒有特定出處也能搜出對應情緒或動作的梗圖。"
    )
    raw = call_gemini_rest(
        parts=[{"text": prompt}],
        generation_config={
            "responseMimeType": "application/json",
            "responseSchema": QUERY_EXPANSION_SCHEMA,
            "temperature": 0.35,
        },
        timeout=8,
    )
    parsed = _parse_json_response(raw)
    keywords = [
        str(k).strip()
        for k in (parsed.get("slang_and_aliases") or [])
        if str(k).strip()
    ]
    for a in alias_info["matched_aliases"]:
        if a not in keywords:
            keywords.insert(0, a)
    scenario = str(parsed.get("visual_scenario") or "").strip()
    expanded_query = f"{user_query} | {' '.join(keywords[:6])} | {scenario}".strip(" |")
    return {
        "expanded_query": expanded_query,
        "expanded_keywords": keywords[:6],
        "visual_scenario": scenario,
    }


def generate_hyde_query(user_query: str) -> str:
    """HyDE 相容包裝：回傳擴展後的完整語意查詢字串。"""
    return expand_query_with_llm(user_query)["expanded_query"]


def _normalize_ref_set(item_ids: Optional[list[str]]) -> set[str]:
    """將前端傳來的現有小簿子 ID / URL / 檔名正規化為白名單比對集合。"""
    refs: set[str] = set()
    if not item_ids:
        return refs
    for raw in item_ids:
        val = str(raw or "").strip()
        if not val:
            continue
        refs.add(val)
        refs.add(os.path.normcase(val))
        base = os.path.basename(val.split("?")[0])
        if base:
            refs.add(base)
            refs.add(os.path.normcase(base))
    return refs


def _is_candidate_in_whitelist(candidate: dict, allowed_refs: set[str]) -> bool:
    """雙重白名單交叉驗證：確認候選圖片確實存在於小簿子現有清單中。"""
    if not allowed_refs:
        return False
    meta = candidate.get("metadata") or {}
    checks = [
        candidate.get("id", ""),
        candidate.get("file_path", ""),
        meta.get("public_url", ""),
        meta.get("file_path", ""),
    ]
    for raw in checks:
        val = str(raw or "").strip()
        if not val:
            continue
        if val in allowed_refs or os.path.normcase(val) in allowed_refs:
            return True
        base = os.path.basename(val.split("?")[0])
        if base and (base in allowed_refs or os.path.normcase(base) in allowed_refs):
            return True
    return False


def search_memes_with_expansion(
    user_query: str,
    top_k: int = 6,
    use_expansion: bool = True,
    use_rerank: bool = True,
    scope: str = "all",
    item_ids: Optional[list[str]] = None,
) -> dict:
    """Pipeline B: LLM Query Expansion + BGE 雙向量召回融合 + 來源過濾與白名單驗證 + LLM 重排"""
    collection = get_collection()
    is_notebook_scope = str(scope or "").strip().lower() == "notebook"
    has_whitelist = item_ids is not None
    allowed_refs = _normalize_ref_set(item_ids)

    if is_notebook_scope and has_whitelist and not allowed_refs:
        return {
            "query": user_query,
            "expanded_query": user_query,
            "expanded_keywords": [],
            "results": [],
        }

    where_filter = {"source_type": "notebook"} if is_notebook_scope else None
    if is_notebook_scope:
        nb_existing = collection.get(where=where_filter, include=[])
        total_docs = len(nb_existing.get("ids") or [])
    else:
        total_docs = collection.count()

    if total_docs == 0:
        return {
            "query": user_query,
            "expanded_query": user_query,
            "expanded_keywords": [],
            "results": [],
        }

    direct_vec = get_embedding(user_query)
    recall_k = min(max(top_k * 2, 12) if is_notebook_scope else max(top_k, 8), total_docs)

    query_kwargs = {
        "query_embeddings": [direct_vec],
        "n_results": recall_k,
    }
    if where_filter:
        query_kwargs["where"] = where_filter

    direct_res = collection.query(**query_kwargs)

    candidates_by_id: dict[str, dict] = {}
    for i, mid in enumerate(direct_res["ids"][0]):
        meta = dict(direct_res["metadatas"][0][i] or {})
        if is_notebook_scope and meta.get("source_type") != "notebook":
            continue
        sim = round(max(0.0, 1.0 - float(direct_res["distances"][0][i])), 4)
        resolved_fp = _resolve_moved_file_path(meta.get("file_path", ""))
        display_path = resolved_fp if os.path.exists(resolved_fp) else (meta.get("public_url") or resolved_fp)
        cand = {
            "id": mid,
            "similarity": sim,
            "file_path": display_path,
            "metadata": meta,
        }
        if is_notebook_scope and has_whitelist and not _is_candidate_in_whitelist(cand, allowed_refs):
            continue
        candidates_by_id[mid] = cand

    expanded_query = user_query
    expanded_keywords: list[str] = []

    # LLM Query Expansion 語意擴展召回（若 Gemini 暫時無法連線則自動降級為純 BGE 向量檢索）
    if use_expansion:
        try:
            exp_info = expand_query_with_llm(user_query)
            expanded_query = exp_info["expanded_query"] or user_query
            expanded_keywords = exp_info["expanded_keywords"]
            exp_vec = get_embedding(expanded_query)
            exp_kwargs = {
                "query_embeddings": [exp_vec],
                "n_results": recall_k,
            }
            if where_filter:
                exp_kwargs["where"] = where_filter
            exp_res = collection.query(**exp_kwargs)
            for i, mid in enumerate(exp_res["ids"][0]):
                meta = dict(exp_res["metadatas"][0][i] or {})
                if is_notebook_scope and meta.get("source_type") != "notebook":
                    continue
                exp_sim = round(max(0.0, 1.0 - float(exp_res["distances"][0][i])), 4)
                if mid not in candidates_by_id:
                    resolved_fp = _resolve_moved_file_path(meta.get("file_path", ""))
                    display_path = resolved_fp if os.path.exists(resolved_fp) else (meta.get("public_url") or resolved_fp)
                    cand = {
                        "id": mid,
                        "similarity": exp_sim,
                        "file_path": display_path,
                        "metadata": meta,
                    }
                    if is_notebook_scope and has_whitelist and not _is_candidate_in_whitelist(cand, allowed_refs):
                        continue
                    candidates_by_id[mid] = cand
                else:
                    # 融合原始查詢與擴展查詢的最高語意分數
                    candidates_by_id[mid]["similarity"] = max(
                        candidates_by_id[mid]["similarity"], exp_sim
                    )
        except Exception:
            pass

    # 依圖片內容雜湊 (file_hash)、語意指紋與實際媒體路徑／網址去重，保留最高相似度者
    dedup_by_media: dict[str, dict] = {}
    for c in candidates_by_id.values():
        meta = c.get("metadata") or {}
        file_hash = str(meta.get("file_hash") or "").strip().lower()
        fp_key = (c.get("file_path") or "").strip()
        if fp_key and not fp_key.startswith("http"):
            fp_key = os.path.normcase(os.path.normpath(fp_key))

        if file_hash:
            media_key = f"hash:{file_hash}"
        elif is_notebook_scope:
            canon = str(meta.get("canonical_name") or "").strip().lower()
            vdesc = str(meta.get("visual_description") or "").strip().lower()
            if canon and len(vdesc) >= 12:
                media_key = f"desc:{canon}|{vdesc[:60]}"
            else:
                media_key = fp_key or str(c.get("id") or "")
        else:
            media_key = fp_key or str(c.get("id") or "")

        prev = dedup_by_media.get(media_key)
        if prev is None or float(c.get("similarity") or 0.0) > float(prev.get("similarity") or 0.0):
            dedup_by_media[media_key] = c

    candidates_list = list(dedup_by_media.values())
    max_log_views = max(
        (math.log1p(max(0, int((c["metadata"] or {}).get("view_count") or 0))) for c in candidates_list),
        default=0.0,
    )
    now_dt = datetime.now()

    for c in candidates_list:
        meta = c["metadata"] or {}
        sim = float(c["similarity"])
        vc = max(0, int(meta.get("view_count") or 0))
        norm_pop = (math.log1p(vc) / max_log_views) if max_log_views > 0 else 0.0

        recency_score = 0.0
        date_str = str(meta.get("upload_date") or meta.get("ingested_at") or "").strip()
        if len(date_str) == 8 and date_str.isdigit():
            try:
                dt = datetime.strptime(date_str, "%Y%m%d")
                days_ago = max(0, (now_dt - dt).days)
                if days_ago <= 90:
                    recency_score = max(0.0, 1.0 - (days_ago / 90.0))
            except Exception:
                pass

        clicks = max(0, int(meta.get("click_count") or 0))
        click_score = min(1.0, math.log1p(clicks) / math.log1p(10)) if clicks > 0 else 0.0
        recency_click = (
            (0.5 * recency_score + 0.5 * click_score)
            if (recency_score > 0 and click_score > 0)
            else max(recency_score, click_score)
        )

        # 綜合分數：向量語意相似度 (0.65) + 正規化觀看數人氣分 (0.20) + 近90天新梗與點擊次數 (0.15)
        composite = 0.65 * sim + 0.20 * norm_pop + 0.15 * recency_click
        c["semantic_similarity"] = sim
        c["composite_score"] = round(composite, 4)

    candidates = sorted(
        [c for c in candidates_list if float(c.get("similarity") or 0.0) >= 0.005],
        key=lambda x: x["composite_score"],
        reverse=True,
    )
    for idx, c in enumerate(candidates):
        c["index"] = idx

    ranked_indices = [c["index"] for c in candidates[:top_k]]

    if use_rerank and len(candidates) > 1 and not (is_notebook_scope and len(candidates) <= 3):
        candidates_text = "\n".join(
            [
                f"[{c['index']}] 別名:{c['metadata'].get('community_aliases', '')} | "
                f"畫面:{c['metadata'].get('visual_description', '')} | "
                f"典故:{c['metadata'].get('origin_lore', '')}"
                for c in candidates
            ]
        )
        rerank_prompt = (
            f"使用者搜尋：「{user_query}」\n"
            f"LLM 語意擴展線索：{expanded_query}\n"
            f"以下是資料庫候選迷因：\n{candidates_text}\n\n"
            f"請選出最符合使用者聯想或別名的前 {min(top_k, len(candidates))} 個編號"
            "（只回傳 JSON 陣列，例如 [2, 0, 1]）。"
        )
        try:
            rerank_text = call_gemini_rest(
                parts=[{"text": rerank_prompt}],
                generation_config={
                    "responseMimeType": "application/json",
                    "temperature": 0.1,
                },
                timeout=6,
            )
            parsed_indices = _parse_json_response(rerank_text)
            if isinstance(parsed_indices, list) and parsed_indices:
                ranked_indices = parsed_indices
        except Exception:
            pass

    hits = []
    seen = set()
    for idx in ranked_indices:
        if isinstance(idx, int) and 0 <= idx < len(candidates) and idx not in seen:
            seen.add(idx)
            c = candidates[idx]
            meta = c["metadata"]
            aliases = meta.get("community_aliases", "")
            visual = meta.get("visual_description", "")
            reason = (
                f"別名聯想命中：[{aliases}] — {visual}"
                if aliases
                else f"語意命中：{visual}"
            )
            hits.append(
                {
                    "id": c["id"],
                    "similarity": c["similarity"],
                    "file_path": c["file_path"],
                    "match_reason": reason,
                    "metadata": meta,
                }
            )

    if len(hits) < min(top_k, len(candidates)):
        for c in candidates:
            if c["index"] not in seen:
                seen.add(c["index"])
                meta = c["metadata"]
                aliases = meta.get("community_aliases", "")
                visual = meta.get("visual_description", "")
                reason = (
                    f"別名聯想命中：[{aliases}] — {visual}"
                    if aliases
                    else f"語意命中：{visual}"
                )
                hits.append(
                    {
                        "id": c["id"],
                        "similarity": c["similarity"],
                        "file_path": c["file_path"],
                        "match_reason": reason,
                        "metadata": meta,
                    }
                )
            if len(hits) >= top_k:
                break

    return {
        "query": user_query,
        "expanded_query": expanded_query,
        "expanded_keywords": expanded_keywords,
        "results": hits[:top_k],
    }


def search_memes(
    user_query: str,
    top_k: int = 6,
    use_hyde: bool = True,
    use_rerank: bool = True,
) -> list[dict]:
    return search_memes_with_expansion(
        user_query=user_query,
        top_k=top_k,
        use_expansion=use_hyde,
        use_rerank=use_rerank,
    )["results"]


def record_feedback(
    query: str,
    meme_id: str,
    file_path: str = "",
    title: str = "",
) -> dict:
    """記錄使用者點擊或拖曳的正樣本 (query, meme_id) 至 training_pairs.jsonl。"""
    clean_query = query.strip()
    clean_id = meme_id.strip()
    if not clean_query or not clean_id:
        raise ValueError("query 與 meme_id 皆不可為空")

    collection = get_collection()
    positive_doc = ""
    matched_id = clean_id

    try:
        res = collection.get(ids=[clean_id], include=["documents", "metadatas"])
        if res.get("documents"):
            positive_doc = res["documents"][0] or ""
            metas = res.get("metadatas") or []
            if metas:
                meta_copy = dict(metas[0] or {})
                meta_copy["click_count"] = int(meta_copy.get("click_count") or 0) + 1
                collection.update(ids=[clean_id], metadatas=[meta_copy])
    except Exception:
        pass

    # 若前端傳入的是小簿子本機 ID 而非 Chroma UUID，嘗試用路徑或 URL 比對
    if not positive_doc and file_path:
        try:
            all_items = collection.get(include=["documents", "metadatas"])
            for cid, cdoc, cmeta in zip(
                all_items.get("ids") or [],
                all_items.get("documents") or [],
                all_items.get("metadatas") or [],
            ):
                meta = cmeta or {}
                if file_path == meta.get("file_path") or file_path == meta.get("public_url"):
                    matched_id = cid
                    positive_doc = cdoc or ""
                    break
        except Exception:
            pass

    entry = {
        "query": clean_query,
        "meme_id": matched_id,
        "positive_doc": positive_doc,
        "title": title,
        "source": "user_feedback",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(TRAINING_PAIRS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {"status": "recorded", "meme_id": matched_id, "has_doc": bool(positive_doc)}


def auto_learn_web_meme_to_kb(query: str, image_url: str, title: str = "") -> dict:
    """複製即全自動學習：將使用者複製的外部搜尋圖片與查詢關鍵字寫入 ChromaDB (source_type='knowledge_base')。"""
    clean_q = (query or "").strip()
    clean_url = (image_url or "").strip()
    clean_title = (title or "").strip()
    if not clean_q or not clean_url.startswith(("http://", "https://")):
        return {"status": "skipped", "reason": "invalid_input"}

    try:
        collection = get_collection()
        existing = collection.get(include=["metadatas", "documents"])
        ids = existing.get("ids") or []
        metas = existing.get("metadatas") or []
        docs = existing.get("documents") or []

        for mid, meta, doc in zip(ids, metas, docs):
            m = dict(meta or {})
            if m.get("public_url") == clean_url or m.get("file_path") == clean_url:
                old_aliases = [
                    x.strip()
                    for x in str(m.get("community_aliases") or "").split(",")
                    if x.strip()
                ]
                if clean_q not in old_aliases:
                    old_aliases.append(clean_q)
                    m["community_aliases"] = ", ".join(old_aliases)
                m["click_count"] = int(m.get("click_count") or 0) + 1
                collection.update(ids=[mid], metadatas=[m])
                print(f"[AutoLearn] 知識庫既有圖片已追加別名：'{clean_q}' -> {clean_url[:60]}")
                return {"status": "updated_alias", "meme_id": mid}

        # 尚未存在於知識庫：下載縮圖特徵並計算 pHash
        phash_str = ""
        img_w, img_h, pixel_area = 0, 0, 0
        try:
            headers = _build_image_proxy_headers(clean_url)
            resp = requests.get(clean_url, headers=headers, timeout=4.0, verify=False)
            if resp.status_code == 200 and resp.content:
                with Image.open(io.BytesIO(resp.content)) as img:
                    img.seek(0)
                    phash_str, _, img_w, img_h, pixel_area = compute_trimmed_phash(img)
        except Exception:
            pass

        aliases_str = ", ".join(dict.fromkeys([x for x in (clean_q, clean_title) if x and len(x) <= 24]))
        document_text = (
            f"社群別名與聯想詞：{aliases_str} | "
            f"標題：{clean_title or clean_q} | "
            f"來源：{clean_url}"
        )
        vector = get_embedding(document_text)
        meme_id = str(uuid.uuid4())
        meta_record = {
            "file_path": clean_url,
            "public_url": clean_url,
            "source_url": clean_url,
            "phash": phash_str,
            "width": img_w,
            "height": img_h,
            "pixel_area": pixel_area,
            "source_type": "knowledge_base",
            "community_aliases": aliases_str,
            "ocr_and_lyrics": clean_title or clean_q,
            "visual_description": clean_title or clean_q,
            "emotion_tags": clean_q,
            "origin_lore": f"使用者搜尋「{clean_q}」後複製採納的網路梗圖",
            "click_count": 1,
            "ingested_at": datetime.now().strftime("%Y%m%d"),
        }
        collection.add(
            ids=[meme_id],
            embeddings=[vector],
            documents=[document_text],
            metadatas=[meta_record],
        )
        print(f"[AutoLearn] 已自動學習新梗圖入知識庫：'{clean_q}' -> {clean_url[:60]}")
        return {"status": "learned", "meme_id": meme_id}
    except Exception as exc:
        print(f"[AutoLearn] 警告：背景學習失敗 ({exc})")
        return {"status": "error", "detail": str(exc)}


def get_status_info() -> dict:
    collection = get_collection()
    return {
        "status": "ok",
        "active_model": get_active_model_path(),
        "is_finetuned": get_active_model_path() == FINETUNED_MODEL_DIR,
        "meme_count": collection.count(),
    }


def query_local_spongebob_hits(query: str, max_hits: int = 8) -> list[dict]:
    """檢索本地《海綿寶寶》原版截圖知識庫 (source_type='local_spongebob')，命中時回傳記憶體串流網址。"""
    from urllib.parse import quote_plus

    clean_q = (query or "").strip()
    if not clean_q:
        return []
    try:
        collection = get_collection()
        sb_existing = collection.get(where={"source_type": "local_spongebob"}, include=[])
        total_sb = len(sb_existing.get("ids") or [])
        if total_sb == 0:
            return []

        vec = get_embedding(clean_q)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(max(max_hits * 2, 12), total_sb),
            where={"source_type": "local_spongebob"},
            include=["metadatas", "distances"],
        )

        hits: list[dict] = []
        q_lower = clean_q.lower()
        for i, mid in enumerate((res.get("ids") or [[]])[0]):
            meta = dict((res.get("metadatas") or [[]])[0][i] or {})
            local_path = str(meta.get("local_path") or meta.get("file_path") or "").strip()
            if not local_path or not os.path.exists(local_path):
                continue

            quote = str(meta.get("quote") or meta.get("community_aliases") or "").strip()
            code = str(meta.get("code") or "").strip()
            sim = max(0.0, 1.0 - float((res.get("distances") or [[]])[0][i]))
            exact_sub = bool(quote) and (q_lower in quote.lower() or quote.lower() in q_lower)
            score = sim + (0.25 if exact_sub else 0.0)
            if score < 0.62 and not exact_sub:
                continue

            stream_url = f"http://127.0.0.1:8000/api/web/image_proxy?local_path={quote_plus(local_path)}"
            hits.append(
                {
                    "url": stream_url,
                    "full_url": stream_url,
                    "thumbnail_url": stream_url,
                    "title": quote or clean_q,
                    "is_animated": False,
                    "source": "海綿寶寶本地圖庫",
                    "match_reason": f"海綿寶寶原版台詞命中：{quote}",
                    "is_local_spongebob": True,
                    "is_chroma_kb": True,
                    "local_path": local_path,
                    "code": code,
                    "similarity": round(sim, 4),
                    "score": round(score, 4),
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:max_hits]
    except Exception:
        return []


def query_remote_gallery_hits(query: str, max_hits: int = 8) -> list[dict]:
    """檢索靜態截圖站知識庫 (source_type='remote_gallery')，高分命中時優先回傳截圖直連 image_url。"""
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    try:
        collection = get_collection()
        rg_existing = collection.get(where={"source_type": "remote_gallery"}, include=[])
        total_rg = len(rg_existing.get("ids") or [])
        if total_rg == 0:
            return []

        vec = get_embedding(clean_q)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(max(max_hits * 2, 12), total_rg),
            where={"source_type": "remote_gallery"},
            include=["metadatas", "distances"],
        )

        hits: list[dict] = []
        q_lower = clean_q.lower()
        for i, mid in enumerate((res.get("ids") or [[]])[0]):
            meta = dict((res.get("metadatas") or [[]])[0][i] or {})
            image_url = str(meta.get("image_url") or meta.get("public_url") or "").strip()
            if not image_url.startswith("http"):
                continue

            series = str(meta.get("series") or "Ave Mujica").strip()
            quote = str(meta.get("quote") or meta.get("community_aliases") or "").strip()
            sim = max(0.0, 1.0 - float((res.get("distances") or [[]])[0][i]))
            exact_sub = bool(quote) and (q_lower in quote.lower() or quote.lower() in q_lower)
            score = sim + (0.25 if exact_sub else 0.0)
            if score < 0.65 and not exact_sub:
                continue

            hits.append(
                {
                    "url": image_url,
                    "full_url": image_url,
                    "thumbnail_url": image_url,
                    "title": f"[{series}] {quote}" if quote else series,
                    "is_animated": False,
                    "source": series,
                    "match_reason": f"{series} 台詞命中：{quote}",
                    "is_remote_gallery": True,
                    "is_chroma_kb": True,
                    "series": series,
                    "similarity": round(sim, 4),
                    "score": round(score, 4),
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:max_hits]
    except Exception:
        return []


def query_trending_and_video_hits(
    query: str,
    max_hits: int = 8,
    gif_only: bool = False,
) -> list[dict]:
    """檢索社群熱梗雷達 (trending_meme) 與動態影音切片動圖 (video_gif_meme)。"""
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    try:
        collection = get_collection()
        where_filter = (
            {"source_type": "video_gif_meme"}
            if gif_only
            else {"source_type": {"$in": ["trending_meme", "video_gif_meme"]}}
        )
        existing = collection.get(where=where_filter, include=[])
        total = len(existing.get("ids") or [])
        if total == 0:
            return []

        vec = get_embedding(clean_q)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(max(max_hits * 2, 12), total),
            where=where_filter,
            include=["metadatas", "distances"],
        )

        hits: list[dict] = []
        q_lower = clean_q.lower()
        for i, mid in enumerate((res.get("ids") or [[]])[0]):
            meta = dict((res.get("metadatas") or [[]])[0][i] or {})
            src_type = str(meta.get("source_type") or "")
            local_path = str(meta.get("local_path") or "").strip()
            public_url = str(meta.get("public_url") or meta.get("image_url") or "").strip()
            if src_type == "video_gif_meme" and local_path and os.path.isfile(local_path):
                from urllib.parse import quote
                url = f"/api/local_meme/stream?path={quote(local_path)}"
            elif public_url.startswith("http"):
                url = public_url
            else:
                continue

            is_anim = bool(meta.get("is_animated")) or src_type == "video_gif_meme" or url.lower().endswith(".gif")
            if gif_only and not is_anim:
                continue

            name = str(meta.get("canonical_name") or "").strip()
            ocr = str(meta.get("ocr_text") or "").strip()
            scenarios = str(meta.get("scenarios") or "").strip()
            combined_txt = f"{name} {ocr} {scenarios}".lower()
            sim = max(0.0, 1.0 - float((res.get("distances") or [[]])[0][i]))
            exact_sub = bool(name and q_lower in name.lower()) or bool(ocr and q_lower in ocr.lower())
            score = sim + (0.20 if exact_sub else 0.0)
            if score < 0.60 and not exact_sub:
                continue

            label = "影音切片動圖" if src_type == "video_gif_meme" else "社群熱梗雷達"
            hits.append(
                {
                    "url": url,
                    "full_url": url,
                    "thumbnail_url": url,
                    "title": name or ocr or label,
                    "is_animated": is_anim,
                    "source": label,
                    "match_reason": f"{label}：{scenarios[:60] or ocr[:60] or name}",
                    "is_chroma_kb": True,
                    "similarity": round(sim, 4),
                    "score": round(score, 4),
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:max_hits]
    except Exception:
        return []


def query_search_miss_hits(query: str, max_hits: int = 6) -> list[dict]:
    """檢索人工補圖學習高權重錨點 (source_type='search_miss_correction')，確保相同或高度相似詞彙直接命中第一名。"""
    from urllib.parse import quote_plus

    clean_q = (query or "").strip()
    if not clean_q:
        return []
    try:
        collection = get_collection()
        existing = collection.get(where={"source_type": "search_miss_correction"}, include=[])
        total_miss = len(existing.get("ids") or [])
        if total_miss == 0:
            return []

        vec = get_embedding(clean_q)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(max(max_hits * 2, 10), total_miss),
            where={"source_type": "search_miss_correction"},
            include=["metadatas", "distances"],
        )

        hits: list[dict] = []
        q_lower = clean_q.lower()
        q_compact = re.sub(r"\s+", "", q_lower)
        for i, mid in enumerate((res.get("ids") or [[]])[0]):
            meta = dict((res.get("metadatas") or [[]])[0][i] or {})
            local_path = str(meta.get("local_path") or "").strip()
            image_url = str(meta.get("image_url") or "").strip()

            display_url = ""
            if local_path and os.path.exists(local_path):
                display_url = f"http://127.0.0.1:8000/api/web/image_proxy?local_path={quote_plus(local_path)}"
            elif image_url.startswith("http"):
                display_url = image_url
            if not display_url:
                continue

            failed_q = str(meta.get("failed_query") or "").strip()
            fq_lower = failed_q.lower()
            fq_compact = re.sub(r"\s+", "", fq_lower)
            sim = max(0.0, 1.0 - float((res.get("distances") or [[]])[0][i]))
            exact_match = bool(fq_compact) and (
                q_compact == fq_compact
                or q_lower in fq_lower
                or fq_lower in q_lower
            )
            if not exact_match and sim < 0.72:
                continue

            score = sim + (0.55 if exact_match else 0.35)
            is_anim = bool(meta.get("is_animated"))
            hits.append(
                {
                    "url": display_url,
                    "full_url": image_url if image_url.startswith("http") else display_url,
                    "thumbnail_url": display_url,
                    "title": failed_q or clean_q,
                    "is_animated": is_anim,
                    "source": "補圖學習錨點",
                    "match_reason": f"人工補圖精準錨點：{failed_q}",
                    "is_search_miss_anchor": True,
                    "is_chroma_kb": True,
                    "local_path": local_path,
                    "media_id": str(meta.get("media_id") or mid),
                    "similarity": round(sim, 4),
                    "score": round(score, 4),
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:max_hits]
    except Exception:
        return []


WEB_QUERY_EXPANSION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "search_keywords": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2~3 組最適合圖片搜尋引擎的具體關鍵字（含角色名、經典台詞與情緒詞）",
        },
        "reasoning": {
            "type": "STRING",
            "description": "簡短說明翻譯成這些關鍵字的原因",
        },
    },
    "required": ["search_keywords", "reasoning"],
}

WEB_GRID_RERANK_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "ranked_items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "index": {
                        "type": "INTEGER",
                        "description": "網格圖左上角標示的 1-based 編號",
                    },
                    "match_reason": {
                        "type": "STRING",
                        "description": "用繁體中文一句話說明這張圖為何符合使用者情境",
                    },
                },
                "required": ["index", "match_reason"],
            },
            "description": "依符合程度由高到低排序的候選項目清單",
        },
        "excluded_indices": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
            "description": "與知識庫典故完全無關的字面誤判圖片編號（如風景照、街景照、無關下雨圖）",
        },
    },
    "required": ["ranked_items"],
}


def expand_web_query(user_query: str, mode: str = "meme") -> dict:
    """將使用者的白話情境描述翻譯成 2~3 組適合搜尋台灣梗圖或英文 GIF 的具體關鍵字。"""
    clean_q = user_query.strip()
    if not clean_q:
        return {"query": "", "search_keywords": [], "reasoning": ""}

    if mode == "gif":
        prompt = (
            f"使用者想找一張動圖（GIF）來表達以下情境：「{clean_q}」。\n"
            "請將這個白話情境翻譯成 2～3 組最適合用於 Bing GIF 搜尋的具體關鍵字"
            "（建議以英文迷因關鍵詞或台灣熱門動圖角色詞為主，包含角色名、經典台詞或動作情緒詞，每組後面可帶 gif）。\n"
            "例如：'敷衍拍手' -> ['slow clap sarcastic gif', 'patrick bateman clapping gif', '敷衍鼓掌 gif']。"
        )
    else:
        prompt = (
            f"使用者想找一張梗圖（Meme）來表達以下情境：「{clean_q}」。\n"
            "請將這個白話情境翻譯成 2～3 組最適合用於搜尋台灣梗圖或經典迷因的具體關鍵字"
            "（包含可能的角色名稱、經典台詞、網路流行語與情緒詞）。\n"
            "例如：'嘴上說好心裡想打人' -> ['假笑 梗圖', '表面笑嘻嘻 梗圖', '微笑拳頭 迷因']。"
        )

    raw = call_gemini_rest(
        parts=[{"text": prompt}],
        generation_config={
            "responseMimeType": "application/json",
            "responseSchema": WEB_QUERY_EXPANSION_SCHEMA,
            "temperature": 0.3,
        },
        timeout=10,
    )
    parsed = _parse_json_response(raw)
    keywords = [
        str(k).strip()
        for k in (parsed.get("search_keywords") or [])
        if str(k).strip()
    ][:3]
    if not keywords:
        keywords = [clean_q]
    return {
        "query": clean_q,
        "search_keywords": keywords,
        "reasoning": str(parsed.get("reasoning") or "").strip(),
    }


def _load_badge_font(size: int = 24) -> ImageFont.ImageFont:
    for font_name in ("arialbd.ttf", "arial.ttf", "msjhbd.ttc", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(font_name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _download_and_prepare_grid_tile(
    idx_1based: int,
    url: str,
    tile_size: int = 240,
    fallback_url: str = "",
) -> Optional[tuple[int, str, Image.Image, bool]]:
    """下載候選圖並轉為統一尺寸縮圖；若為多幀動圖 (.gif/.webp) 則拼成 2x2 四幀動作網格。"""
    urls_to_try = [url] + ([fallback_url] if fallback_url and fallback_url != url else [])
    for target_url in urls_to_try:
        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "image/avif,image/webp,image/apng,image/gif,image/*,*/*;q=0.8",
            }
            resp = requests.get(target_url, headers=headers, timeout=3.5)
            if resp.status_code != 200 or not resp.content:
                continue

            img = Image.open(io.BytesIO(resp.content))
            is_anim = bool(getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1)
            if is_anim:
                tile = sample_animation_to_2x2_grid(img, cell_size=tile_size // 2)
            else:
                tile = ImageOps.pad(img.convert("RGB"), (tile_size, tile_size), color=(24, 24, 28))

            draw = ImageDraw.Draw(tile)
            font = _load_badge_font(24)
            label = str(idx_1based)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            pad_x, pad_y = 10, 6
            draw.rectangle(
                [4, 4, 4 + tw + pad_x * 2, 4 + th + pad_y * 2],
                fill=(255, 193, 7),
                outline=(0, 0, 0),
                width=2,
            )
            draw.text((4 + pad_x, 4 + pad_y - 2), label, fill=(0, 0, 0), font=font)
            if is_anim:
                small_font = _load_badge_font(14)
                draw.rectangle([tile_size - 64, 4, tile_size - 4, 26], fill=(0, 150, 136))
                draw.text((tile_size - 58, 6), "GIF 4F", fill=(255, 255, 255), font=small_font)

            return (idx_1based, url, tile, is_anim)
        except Exception:
            continue
    return None


def rerank_web_grid(
    user_query: str,
    image_urls: list[str],
    top_k: int = 12,
    fallback_urls: Optional[dict[str, str]] = None,
    kb_lore: str = "",
    strict_visual: bool = False,
) -> dict:
    """平行下載候選圖拼成帶編號網格圖（最多 12 張、下載總超時 1.5 秒），呼叫 Gemini 視覺重排並產出一句話 match_reason。"""
    clean_q = user_query.strip()
    candidates = [u.strip() for u in image_urls if u and u.strip()][:12]
    if not candidates:
        return {"query": clean_q, "results": []}

    fb_map = fallback_urls or {}
    tiles: dict[int, tuple[str, Image.Image, bool]] = {}
    pool = ThreadPoolExecutor(max_workers=12)
    try:
        futures = {
            pool.submit(_download_and_prepare_grid_tile, idx, url, 240, fb_map.get(url, "")): idx
            for idx, url in enumerate(candidates, start=1)
        }
        done, not_done = wait(futures.keys(), timeout=1.5)
        for fut in not_done:
            fut.cancel()
        for fut in done:
            try:
                res = fut.result()
                if res is not None:
                    idx_1based, url, tile_img, is_anim = res
                    tiles[idx_1based] = (url, tile_img, is_anim)
            except Exception:
                pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if not tiles:
        return {
            "query": clean_q,
            "results": [
                {"url": u, "index": i, "match_reason": "候選縮圖下載逾時，保留原序"}
                for i, u in enumerate(candidates[:top_k], start=1)
            ],
        }

    ordered_indices = sorted(tiles.keys())
    tile_size = 240
    cols = min(4, len(ordered_indices))
    rows = math.ceil(len(ordered_indices) / cols)
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), (18, 18, 22))
    for pos, orig_idx in enumerate(ordered_indices):
        r = pos // cols
        c = pos % cols
        canvas.paste(tiles[orig_idx][1], (c * tile_size, r * tile_size))

    grid_b64 = _pil_image_to_base64_jpeg(canvas)
    lore_block = (
        f"\n【知識庫權威出處與畫面典故】：{kb_lore}\n"
        "請嚴格比對上述典故！凡是與該典故無關的字面誤判圖片（例如日本街景照、一般風景照、下雨天撐傘照或無關圖），"
        "請將其編號填入 excluded_indices 並排除於 ranked_items 之外！\n"
        if kb_lore
        else ""
    )
    strict_block = (
        f"\n【畫面敘述嚴格驗證模式】：使用者正在尋找特定畫面的梗圖（「{clean_q}」）。"
        "請逐格看圖驗證：只有畫面真的符合所描述的主角特徵與動作的圖片才能選入 ranked_items；"
        "凡是主角不對、動作不對、無關人物或商品照，請務必填入 excluded_indices 剔除！\n"
        if strict_visual
        else ""
    )
    prompt = (
        f"使用者想尋找最符合以下{'畫面敘述' if strict_visual else '情境'}的梗圖或動圖：「{clean_q}」。\n"
        f"{lore_block}"
        f"{strict_block}"
        f"這張網格圖中共有 {len(ordered_indices)} 張候選圖，每張圖左上角都有黃底黑字編號（{ordered_indices}）。\n"
        "若某格內是 2x2 四格小圖（標有 GIF 4F），代表該動圖從左上→右上→左下→右下的連續動作。\n"
        "【嚴格剔除規則】：若某格是「梗圖網站／搜尋器宣傳海報（如『快取梗圖』、『免費使用』）、App 介紹圖、YouTube 影片大字封面、純文字教學資訊圖表」或與情境完全無關，請務必將該編號放入 excluded_indices 予以剔除！\n"
        "請仔細觀察每格的畫面人物、文字、表情與動作，選出真正適合聊天發送的梗圖編號，依「最貼切到最不貼切」排序，"
        "並為每個選出的編號寫一句簡短的繁體中文 match_reason。"
    )

    ranked_results: list[dict] = []
    seen_indices: set[int] = set()
    excluded_indices: set[int] = set()
    try:
        raw = call_gemini_rest(
            parts=[
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": grid_b64}},
            ],
            generation_config={
                "responseMimeType": "application/json",
                "responseSchema": WEB_GRID_RERANK_SCHEMA,
                "temperature": 0.2,
            },
            timeout=15,
        )
        parsed = _parse_json_response(raw)
        for ex_idx in parsed.get("excluded_indices") or []:
            if isinstance(ex_idx, int) and ex_idx in tiles:
                excluded_indices.add(ex_idx)
        for item in parsed.get("ranked_items") or []:
            idx = item.get("index")
            reason = str(item.get("match_reason") or "").strip()
            if isinstance(idx, int) and idx in tiles and idx not in seen_indices and idx not in excluded_indices:
                seen_indices.add(idx)
                ranked_results.append(
                    {
                        "url": tiles[idx][0],
                        "index": idx,
                        "is_animated_sampled": tiles[idx][2],
                        "match_reason": reason or "Gemini 視覺情境符合",
                    }
                )
    except Exception:
        pass

    # 嚴格畫面敘述模式下，若視覺模型已選出符合圖或剔除清單，不再補回未通過驗證的圖片
    if not (strict_visual and (ranked_results or excluded_indices)):
        for idx in ordered_indices:
            if idx not in seen_indices and idx not in excluded_indices:
                seen_indices.add(idx)
                ranked_results.append(
                    {
                        "url": tiles[idx][0],
                        "index": idx,
                        "is_animated_sampled": tiles[idx][2],
                        "match_reason": "候選補充排序",
                    }
                )
        for idx, url in enumerate(candidates, start=1):
            if idx not in tiles:
                ranked_results.append(
                    {
                        "url": url,
                        "index": idx,
                        "is_animated_sampled": False,
                        "match_reason": "原搜尋結果",
                    }
                )

    return {
        "query": clean_q,
        "sampled_count": len(tiles),
        "excluded_urls": [tiles[idx][0] for idx in excluded_indices if idx in tiles],
        "results": ranked_results[:top_k],
    }


ZH_BILINGUAL_QUERY_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "zh_keywords": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2 組最適合搜尋台灣繁體中文梗圖的具體關鍵字（包含角色名、經典台詞或情緒詞）",
        },
        "en_action_keyword": {
            "type": "STRING",
            "description": "1 組對應的英文動作或情緒 GIF 關鍵字（例如 'black cat clapping gif'）",
        },
    },
    "required": ["zh_keywords", "en_action_keyword"],
}


def detect_query_language(query: str) -> str:
    """依字元自動判斷語系：優先偵測日文假名，其次中文，其餘為英文。"""
    if re.search(r"[\u3040-\u30ff]", query):
        return "ja-JP"
    if re.search(r"[\u4e00-\u9fff]", query):
        return "zh-TW"
    return "en-US"


def _scrape_bing_images(
    query: str,
    mkt: str,
    set_lang: str,
    count: int = 16,
    gif_only: bool = False,
    source_label: str = "Bing",
) -> list[dict]:
    params = {
        "q": query,
        "first": "1",
        "count": str(count),
        "mkt": mkt,
        "setLang": set_lang,
    }
    if gif_only:
        params["qft"] = "+filterui:photo-animatedgif"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": f"{mkt},en;q=0.8",
    }
    results: list[dict] = []
    try:
        resp = requests.get(
            "https://www.bing.com/images/async",
            params=params,
            headers=headers,
            timeout=8,
        )
        if resp.status_code != 200:
            return results
        html = resp.content.decode("utf-8", errors="ignore")
        pattern = re.compile(
            r'murl&quot;:&quot;(https?://[^&]+?)&quot;.*?t&quot;:&quot;([^&]*?)&quot;'
        )
        for match in pattern.finditer(html):
            img_url = match.group(1).strip()
            title = re.sub(r"<[^>]*>", "", match.group(2)).strip()
            if not img_url or "fbsbx.com" in img_url:
                continue
            lower = img_url.lower()
            is_anim = (
                gif_only
                or ".gif" in lower
                or ".webp" in lower
                or "tenor.com" in lower
                or "giphy.com" in lower
            )
            results.append(
                {
                    "url": img_url,
                    "title": title or query,
                    "is_animated": is_anim,
                    "source": source_label,
                    "match_reason": "",
                }
            )
    except Exception:
        pass
    return results


def _expand_zh_bilingual_queries(query: str) -> tuple[list[str], str]:
    """雙軌擴展：整合 alias_map.json 次文化別名 + 一般情緒／動作視覺翻譯（中英雙語）。"""
    from knowledge_distiller import lookup_aliases_for_query

    alias_info = lookup_aliases_for_query(query)
    alias_hint_block = ""
    if alias_info["matched_aliases"] or alias_info["visual_hints"]:
        alias_hint_block = (
            f"\n【參考別名庫】：{', '.join(alias_info['matched_aliases'])} | "
            f"視覺線索：{', '.join(alias_info['visual_hints'])}\n"
        )

    prompt = (
        f"使用者正在搜尋梗圖或動圖，輸入：「{query}」。\n"
        f"{alias_hint_block}"
        "請進行雙軌關鍵字翻譯（兼顧次文化梗、純一般情緒／動作視覺畫面與高人氣迷因錨點）：\n"
        "1. zh_keywords：2 組繁體中文搜尋關鍵字，請主動帶入高人氣梗圖錨點（例如「梗圖」、「爆紅」、「迷因」），"
        "一組側重次文化別名，另一組側重純一般情緒／動作視覺畫面（例如「尷尬看鏡頭 狗 梗圖」）。\n"
        "2. en_action_keyword：1 組對應的英文動作或情緒 GIF 視覺關鍵字（務必包含 meme 或 gif 錨點，例如 'awkward dog staring meme gif'）。"
    )
    raw = call_gemini_rest(
        parts=[{"text": prompt}],
        generation_config={
            "responseMimeType": "application/json",
            "responseSchema": ZH_BILINGUAL_QUERY_SCHEMA,
            "temperature": 0.3,
        },
        timeout=10,
    )
    parsed = _parse_json_response(raw)
    zh_kws = [str(k).strip() for k in (parsed.get("zh_keywords") or []) if str(k).strip()][:2]
    en_kw = str(parsed.get("en_action_keyword") or "").strip()
    if alias_info["visual_hints"] and zh_kws:
        zh_kws[0] = f"{alias_info['visual_hints'][0]} 梗圖"
    if not zh_kws:
        zh_kws = [f"{query} 梗圖 爆紅"]
    elif not any(anchor in zh_kws[0] for anchor in ("梗圖", "迷因", "爆紅")):
        zh_kws[0] = f"{zh_kws[0]} 梗圖"
    if en_kw and "meme" not in en_kw.lower() and "gif" not in en_kw.lower():
        en_kw = f"{en_kw} meme"
    return zh_kws, en_kw


HIGH_ENGAGEMENT_MEME_DOMAINS = (
    "knowyourmeme.com",
    "kym-cdn.com",
    "tenor.com",
    "giphy.com",
    "i.redd.it",
    "reddit.com",
    "imgur.com",
    "dcard.tw",
    "bahamut.com.tw",
    "ptt.cc",
    "threads.net",
    "memeprod",
    "stickershop.line-scdn.net",
)


def boost_community_meme_domains(candidates: list[dict]) -> list[dict]:
    """提升迷因百科或高互動社群來源網域的排序權重。"""
    def _rank_key(item: dict) -> tuple[int, int]:
        url_check = (item.get("full_url") or item.get("url") or "").lower()
        is_community = any(dom in url_check for dom in HIGH_ENGAGEMENT_MEME_DOMAINS)
        return (0 if is_community else 1, 0)

    return sorted(candidates, key=_rank_key)


def _probe_candidate_phash(idx_and_cand: tuple[int, dict]) -> tuple[int, dict, str, str, int, int, int]:
    """平行下載候選圖縮圖並計算去邊框 pHash、中心 70% pHash 與解析度面積。"""
    idx, cand = idx_and_cand
    probe_url = cand.get("thumbnail_url") or cand.get("url") or cand.get("full_url") or ""
    if not probe_url or probe_url.startswith("data:"):
        return idx, cand, "", "", 0, 0, 0
    try:
        headers = _build_image_proxy_headers(probe_url)
        resp = requests.get(probe_url, headers=headers, timeout=1.8, verify=False)
        if resp.status_code != 200 or not resp.content:
            return idx, cand, "", "", 0, 0, 0
        with Image.open(io.BytesIO(resp.content)) as img:
            img.seek(0)
            trimmed_ph, center_ph, w, h, area = compute_trimmed_phash(img)
            return idx, cand, trimmed_ph, center_ph, w, h, area
    except Exception:
        return idx, cand, "", "", 0, 0, 0


def deduplicate_web_candidates_by_phash(
    candidates: list[dict],
    threshold: int = 8,
    target_count: int = 12,
    total_timeout: float = 2.5,
    center_threshold: int = 6,
) -> list[dict]:
    """自動去邊框 + 中心裁切雙重 pHash 分群去重（去邊框 <= 8 或中心 70% <= 6 視為同圖，保留最高畫質）。"""
    if len(candidates) <= 1:
        return candidates[:target_count]

    indexed = list(enumerate(candidates))
    probed: list[tuple[int, dict, str, str, int, int, int]] = []

    executor = ThreadPoolExecutor(max_workers=min(12, len(indexed)))
    future_map = {executor.submit(_probe_candidate_phash, item): item for item in indexed}
    done, not_done = wait(future_map.keys(), timeout=total_timeout)
    for fut in done:
        try:
            probed.append(fut.result())
        except Exception:
            pass
    for fut in not_done:
        fut.cancel()
        idx, cand = future_map[fut]
        probed.append((idx, cand, "", "", 0, 0, 0))
    executor.shutdown(wait=False, cancel_futures=True)

    probed.sort(key=lambda x: x[0])

    # 分群：去邊框 pHash <= 8 或中心 70% pHash <= 6 歸為同一群並保留像素面積最大者
    clusters: list[dict] = []
    for idx, cand, trimmed_ph, center_ph, w, h, area in probed:
        enriched = dict(cand)
        if trimmed_ph:
            enriched["phash"] = trimmed_ph
            enriched["center_phash"] = center_ph
            enriched["width"] = w
            enriched["height"] = h
            enriched["pixel_area"] = area

        matched_cluster = None
        if trimmed_ph or center_ph:
            for cl in clusters:
                trimmed_match = (
                    trimmed_ph
                    and cl["trimmed_phash"]
                    and phash_hamming_distance(trimmed_ph, cl["trimmed_phash"]) <= threshold
                )
                center_match = (
                    center_ph
                    and cl["center_phash"]
                    and phash_hamming_distance(center_ph, cl["center_phash"]) <= center_threshold
                )
                if trimmed_match or center_match:
                    matched_cluster = cl
                    break

        if matched_cluster is None:
            clusters.append({
                "order": idx,
                "trimmed_phash": trimmed_ph,
                "center_phash": center_ph,
                "area": area,
                "item": enriched,
            })
        else:
            # 比較解析度面積：保留像素較高、較清晰的版本
            if area > matched_cluster["area"]:
                if matched_cluster["item"].get("is_chroma_kb"):
                    enriched["is_chroma_kb"] = True
                    enriched["source"] = matched_cluster["item"].get("source", "MemeRAG 知識庫")
                matched_cluster["item"] = enriched
                matched_cluster["trimmed_phash"] = trimmed_ph
                matched_cluster["center_phash"] = center_ph
                matched_cluster["area"] = area

    clusters.sort(key=lambda c: c["order"])
    all_items = [c["item"] for c in clusters]
    chroma_first = [x for x in all_items if x.get("is_chroma_kb")]
    rest_items = [x for x in all_items if not x.get("is_chroma_kb")]
    deduped = (chroma_first + rest_items)[:target_count]
    removed = len(candidates) - len(deduped)
    print(
        f"[pHash Dedup] raw={len(candidates)} -> unique={len(deduped)} "
        f"(clusters={len(clusters)}, trimmed<={threshold}, center<={center_threshold}, removed={removed})"
    )
    return deduped


SITUATIONAL_MARKERS = (
    "那個",
    "什麼",
    "甚麼",
    "感覺",
    "心情",
    "的時候",
    "怎麼",
    "好像",
    "找一張",
    "有沒有",
    "類似",
    "配很",
    "影片",
)


EMOTION_ACTION_KEYWORDS = (
    "鼓掌",
    "拍手",
    "微笑",
    "假笑",
    "尷尬",
    "下班",
    "厭世",
    "社恐",
    "大叫",
    "尖叫",
    "斜眼",
    "點頭",
    "搖頭",
    "抱頭",
    "比讚",
    "跳舞",
    "搖擺",
    "無言",
    "生氣",
    "震驚",
    "崩潰",
    "敷衍",
    "嘲諷",
    "開心",
    "難過",
    "想睡",
    "疲憊",
    "慌張",
    "害怕",
    "委屈",
    "傻眼",
    "裝傻",
    "偷看",
    "翻白眼",
    "嘆氣",
    "笑死",
    "哭",
)


def strip_conversational_filler(raw_query: str) -> str:
    """移除口語找圖前綴／後綴（例如「我想要找一隻憤怒鳥」->「憤怒鳥」），保留真正的核心實體名詞。"""
    q = (raw_query or "").strip()
    if not q:
        return ""
    stripped = re.sub(
        r"^(?:請問|麻煩|可以)?(?:幫我|替我|我想|我想要|我要|想|要)?(?:找一下|找一隻|找一張|找個|找|搜一下|搜一隻|搜一張|搜|有沒有|給我)+",
        "",
        q,
    ).strip()
    stripped = re.sub(r"(?:的)?(?:梗圖|圖片|迷因圖|表情包|圖|嗎|\?|？)+$", "", stripped).strip()
    # 若剝除後仍留下有意義的核心詞（>= 2 字且不是純情境長句），採用剝除後詞彙
    if len(stripped) >= 2 and len(stripped) <= 10 and not any(m in stripped for m in ("配", "其實", "但是", "結果", "然後")):
        return stripped
    return q


def is_long_or_situational_query(raw_query: str) -> bool:
    """判斷是否走第二分流（長句／情境描述或純情緒動作短詞）。"""
    q = (raw_query or "").strip()
    if len(q) > 8:
        return True
    if any(marker in q for marker in SITUATIONAL_MARKERS):
        return True
    return any(ek in q for ek in EMOTION_ACTION_KEYWORDS)


def _is_video_cover_entry(meta: dict, pub_url: str) -> bool:
    source_url = str(meta.get("source_url") or "").lower()
    pu = (pub_url or "").lower()
    if meta.get("is_video_kb") or meta.get("is_text_only_kb"):
        return True
    if any(d in source_url for d in ("youtube.com", "youtu.be", "bilibili.com", "b23.tv")):
        return True
    if any(d in pu for d in ("ytimg.com", "hdslb.com", "biliimg.com")):
        return True
    return False


def find_kb_translation_for_long_query(raw_query: str) -> Optional[dict]:
    """第二分流第一步：檢索本地 ChromaDB 知識庫，找出最相近的迷因典故與標準迷因名稱。"""
    try:
        collection = get_collection()
        total = collection.count()
        if total == 0:
            return None
        vec = get_embedding(raw_query)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(5, total),
            include=["metadatas", "documents", "distances"],
        )
        best_hit = None
        best_score = -1.0
        for i, mid in enumerate(res["ids"][0]):
            sim = max(0.0, 1.0 - float(res["distances"][0][i]))
            meta = dict(res["metadatas"][0][i] or {})
            doc = str((res.get("documents") or [[]])[0][i] or "")
            aliases_text = str(meta.get("community_aliases") or "")
            origin_lore = str(meta.get("origin_lore") or "")
            visual_desc = str(meta.get("visual_description") or "")
            blob = f"{aliases_text} {origin_lore} {visual_desc} {doc}"

            # 計算詞彙命中加分（例如「五條悟」「宿儺」「悲傷」「雨愛」出現在典故中）
            overlap_bonus = 0.0
            for idx_c in range(len(raw_query) - 1):
                bigram = raw_query[idx_c : idx_c + 2].strip()
                if len(bigram) == 2 and bigram in blob:
                    overlap_bonus += 0.06
            score = sim + min(0.30, overlap_bonus)

            if score > best_score:
                best_score = score
                aliases_list = [a.strip() for a in aliases_text.split(",") if a.strip()]
                std_name = str(meta.get("canonical_name") or "").strip()
                if not std_name and aliases_list:
                    std_name = aliases_list[0]
                # 避免 auto_learn 存下的長句直接覆蓋掉雙語情境翻譯
                if len(std_name) > 8 or std_name == raw_query:
                    continue
                pub_url = str(meta.get("public_url") or "").strip()
                kb_item = None
                if pub_url.startswith("http"):
                    pub_lower = pub_url.lower()
                    kb_item = {
                        "url": pub_url,
                        "full_url": pub_url,
                        "thumbnail_url": pub_url,
                        "title": std_name or raw_query,
                        "is_animated": any(e in pub_lower for e in (".gif", ".webp", "giphy.com", "tenor.com")),
                        "source": "MemeRAG 知識庫",
                        "match_reason": visual_desc or origin_lore,
                        "is_chroma_kb": True,
                        "is_text_only_kb": _is_video_cover_entry(meta, pub_url),
                    }
                best_hit = {
                    "score": score,
                    "similarity": sim,
                    "standard_name": std_name,
                    "aliases": aliases_list,
                    "kb_item": kb_item,
                }

        if best_hit and best_hit["standard_name"] and best_hit["score"] >= 0.68 and best_hit["similarity"] >= 0.58:
            return best_hit
        return None
    except Exception:
        return None


SITUATIONAL_MEME_TRANSLATE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "query_type": {
            "type": "STRING",
            "description": "必選三者之一：'situation'（情境/心情/對話吐槽）、'visual_description'（畫面敘述，例如人物特徵+動作如金髮白人小孩拍手、黑貓大叫）、'exact_name'（明確的梗圖/角色原名或台詞）",
        },
        "inferred_mood": {
            "type": "STRING",
            "description": "若為 situation：猜測使用者現在的心情（2~8字）；若為 visual_description：保留核心畫面關鍵詞（如：金髮白人小孩拍手）；若為 exact_name：保留原名",
        },
        "zh_queries": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2 組中文搜尋關鍵字（強制包含 梗圖）。若為 visual_description 必須完整保留人物特徵與動作（不可改編成其他無關梗）；若為 situation 則翻譯成反應梗圖",
        },
        "en_queries": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
            "description": "2 組對應的英文搜尋關鍵字（強制包含 meme）。若為 visual_description 請精準直譯畫面外觀與動作（如 blonde kid clapping meme）",
        },
    },
    "required": ["query_type", "inferred_mood", "zh_queries", "en_queries"],
}


def translate_situational_query_to_meme_queries(raw_query: str) -> dict:
    """三軌意圖分流：區分情境猜心情（situation）、畫面敘述直譯（visual_description）、原本名字直搜（exact_name）。"""
    prompt = (
        f"使用者在梗圖搜尋框輸入了：「{raw_query}」。\n"
        "請先嚴格判斷這句輸入屬於以下哪一種查詢類型（`query_type`）：\n"
        "1. `situation`（情境／心情）：使用者在講一個生活情境、對話或情緒（例如「別人輕易做到了我做不到的事」、「學習時腦袋一直播放音樂」、「不想上班」）。\n"
        "   → 請先猜測使用者現在的心情（`inferred_mood`），再聯想群組聊天會發的反應梗圖中英文關鍵字。\n"
        "2. `visual_description`（畫面敘述）：使用者在描述「某張圖長什麼樣子、誰在做什麼動作」（例如「金髮白人小孩拍手」、「黑貓在餐桌大叫」、「戴墨鏡點頭的狗」）。\n"
        "   → **嚴禁過度聯想或改編成別的梗（例如把小孩拍手改成李奧納多或公民凱恩）！** 必須忠實保留畫面中的主角特徵與動作，`zh_queries` 與 `en_queries` 請精準對應外觀與動作（例如「金髮白人小孩 拍手 梗圖」、「blonde white kid clapping meme」）。\n"
        "3. `exact_name`（原本名字）：使用者直接打了特定梗圖、角色或台詞名稱（例如「海綿寶寶 這工作真是超爛的」、「pepe sad」）。\n"
        "   → 直接以原名稱搜尋，不需改編。\n"
    )
    try:
        raw = call_gemini_rest(
            parts=[{"text": prompt}],
            generation_config={
                "responseMimeType": "application/json",
                "responseSchema": SITUATIONAL_MEME_TRANSLATE_SCHEMA,
                "temperature": 0.25,
            },
            timeout=10,
        )
        parsed = _parse_json_response(raw)
        qtype = str(parsed.get("query_type") or "situation").strip().lower()
        if qtype not in ("situation", "visual_description", "exact_name"):
            qtype = "situation"
        mood = str(parsed.get("inferred_mood") or "").strip()
        zh_list = [str(x).strip() for x in (parsed.get("zh_queries") or []) if str(x).strip()][:2]
        en_list = [str(x).strip() for x in (parsed.get("en_queries") or []) if str(x).strip()][:2]
        if qtype == "exact_name":
            zh_list = [raw_query.strip()]
            en_list = en_list[:1]
        else:
            zh_list = [q if ("梗圖" in q or "meme" in q.lower()) else f"{q} 梗圖" for q in zh_list]
        if zh_list or en_list:
            return {
                "query_type": qtype,
                "inferred_mood": mood or (zh_list[0] if zh_list else raw_query.strip()),
                "zh_queries": zh_list,
                "en_queries": en_list,
                "zh_query": zh_list[0] if zh_list else (en_list[0] if en_list else raw_query.strip()),
                "en_query": en_list[0] if en_list else "",
                "short_label": mood or (zh_list[0] if zh_list else raw_query.strip()),
            }
    except Exception:
        pass
    fallback = raw_query.strip()[:32]
    return {
        "query_type": "visual_description",
        "inferred_mood": fallback,
        "zh_queries": [f"{fallback} 梗圖"],
        "en_queries": [],
        "zh_query": f"{fallback} 梗圖",
        "en_query": "",
        "short_label": fallback,
    }


def condense_long_query_to_meme_name(raw_query: str) -> str:
    """相容包裝：回傳濃縮後的中文搜尋詞。"""
    res = translate_situational_query_to_meme_queries(raw_query)
    return res.get("short_label") or raw_query.strip()


THREE_TRACK_INTENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "intent_mode": {"type": "STRING"},
        "is_chinese_slang": {"type": "BOOLEAN"},
        "exact_meme": {"type": "STRING"},
        "en_exact_meme": {"type": "STRING", "nullable": True},
        "emotion": {"type": "STRING", "nullable": True},
        "en_emotion": {"type": "STRING", "nullable": True},
        "entity": {"type": "STRING", "nullable": True},
        "en_entity": {"type": "STRING", "nullable": True},
    },
    "required": ["intent_mode", "is_chinese_slang", "exact_meme"],
}


def normalize_web_query(query: str) -> str:
    """消除中文字元間多餘空白（如「尷尬 狗」->「尷尬狗」），確保連寫與空白查詢走完全一致管線。"""
    cleaned = re.sub(r"\s+", " ", (query or "").strip())
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", cleaned)


def parse_three_track_intent(query: str) -> dict:
    """呼叫 Gemini 2.5 Flash 將搜尋詞拆解為 exact_meme / emotion / entity 三軌結構化意圖。"""
    from knowledge_distiller import lookup_aliases_for_query

    norm_q = normalize_web_query(query)
    alias_info = lookup_aliases_for_query(norm_q)
    alias_hint = ""
    if alias_info["matched_aliases"] or alias_info["visual_hints"]:
        alias_hint = (
            f"\n【參考別名庫】：{', '.join(alias_info['matched_aliases'])} | "
            f"視覺線索：{', '.join(alias_info['visual_hints'])}\n"
        )

    prompt = (
        f"使用者正在搜尋梗圖或動圖，輸入：「{norm_q}」。\n"
        f"{alias_hint}"
        "請判斷查詢的 intent_mode 與 is_chinese_slang，並輸出精簡 JSON（每個欄位只能填 1~4 個詞，嚴禁把任何說明文字、提示詞或範例字眼複製到輸出欄位）：\n"
        "【is_chinese_slang 判斷】：\n"
        "- true：屬於華語社群專屬黑話、空耳諧音、抽象梗或中文圈限定迷因（例如「我的刀盾」、「芭比Q了」、「哈基米」、「閃身步」、「我要驗牌」），英文世界沒有對應直譯名詞。此時**嚴禁直譯成英文**，請將 en_exact_meme、en_emotion、en_entity 全數設為 null！\n"
        "- false：國際通用迷因、遊戲作品或有明確英文原名（例如「明日方舟」-> Arknights、「尷尬狗」-> awkward look dog meme）。\n\n"
        "【intent_mode 三選一】：\n"
        "1. ENTITY_ONLY：純名詞／作品／角色（如「明日方舟」、「派大星」），必須將 emotion 與 en_emotion 設為 null。\n"
        "2. EMOTION_ONLY：純情緒／情境／動作（如「好想下班」、「敷衍鼓掌」），必須將 entity 與 en_entity 設為 null。\n"
        "3. HYBRID：同時具備主體與情緒，或特定抽象梗圖（如「尷尬狗」、「我的刀盾」）。\n\n"
        '範例1：輸入「明日方舟」-> {"intent_mode":"ENTITY_ONLY","is_chinese_slang":false,"exact_meme":"明日方舟","en_exact_meme":"Arknights meme","emotion":null,"en_emotion":null,"entity":"明日方舟","en_entity":"Arknights"}\n'
        '範例2：輸入「我的刀盾」-> {"intent_mode":"HYBRID","is_chinese_slang":true,"exact_meme":"我的刀盾","en_exact_meme":null,"emotion":"魔性 抽象","en_emotion":null,"entity":"柴犬 Cheems","en_entity":null}\n'
        '範例3：輸入「尷尬狗」-> {"intent_mode":"HYBRID","is_chinese_slang":false,"exact_meme":"尷尬狗","en_exact_meme":"awkward look dog meme","emotion":"尷尬 斜眼","en_emotion":"awkward side-eye","entity":"狗","en_entity":"dog"}'
    )
    _PROMPT_LEAK_MARKERS = (
        "角色或",
        "遊戲主體",
        "物品名詞",
        "主體名詞",
        "完整梗圖",
        "核心情緒",
        "範例",
        "繁體中文",
        "嚴禁",
        "不用這句",
        "對應英文",
        "欄位",
        "提示詞",
        "說明文字",
    )

    def _clean_short(val, max_len=32, strip_ja=False):
        s = str(val or "").strip()
        s = re.split(r"[\r\n_]", s)[0].strip()
        if strip_ja:
            s = re.sub(r"[\u3040-\u30ff].*$", "", s).strip()
        if any(m in s for m in _PROMPT_LEAK_MARKERS):
            return ""
        if s.lower() in {"null", "none", "無", ""}:
            return ""
        return s[:max_len].strip()

    try:
        raw = call_gemini_rest(
            parts=[{"text": prompt}],
            generation_config={
                "responseMimeType": "application/json",
                "responseSchema": THREE_TRACK_INTENT_SCHEMA,
                "temperature": 0.0,
            },
            timeout=12,
        )
        parsed = _parse_json_response(raw)
        has_ja_query = bool(re.search(r"[\u3040-\u30ff]", norm_q))
        raw_mode = str(parsed.get("intent_mode") or "").strip().upper()
        if raw_mode not in {"ENTITY_ONLY", "EMOTION_ONLY", "HYBRID"}:
            raw_mode = "HYBRID"
        is_chinese_slang = bool(parsed.get("is_chinese_slang", False))

        exact_meme = _clean_short(parsed.get("exact_meme"), 24, strip_ja=not has_ja_query) or norm_q
        en_exact = _clean_short(parsed.get("en_exact_meme"), 48)
        emotion = _clean_short(parsed.get("emotion"), 24, strip_ja=not has_ja_query)
        en_emotion = _clean_short(parsed.get("en_emotion"), 40)
        entity = _clean_short(parsed.get("entity"), 16, strip_ja=not has_ja_query)
        if entity and re.match(r"^[\u4e00-\u9fff]", entity):
            m_zh = re.match(r"^[\u4e00-\u9fff]+", entity)
            if m_zh:
                entity = m_zh.group(0)
        en_entity = _clean_short(parsed.get("en_entity"), 28)
        if en_entity and not re.match(r"^[a-zA-Z0-9\s\-]+$", en_entity):
            m_en = re.match(r"^[a-zA-Z0-9\s\-]+", en_entity)
            en_entity = m_en.group(0).strip() if m_en else ""

        if is_chinese_slang:
            en_exact = ""
            en_emotion = ""
            en_entity = ""
        else:
            if alias_info["visual_hints"] and not en_exact:
                en_exact = alias_info["visual_hints"][0]
            if entity and not en_entity and entity == "狗":
                en_entity = "dog"

        # 嚴格依據 intent_mode 執行欄位隔離防呆
        if raw_mode == "ENTITY_ONLY":
            emotion = ""
            en_emotion = ""
            entity = entity or exact_meme
            if not is_chinese_slang and not en_entity and en_exact:
                en_entity = re.sub(r"\b(meme|memes|gif|gifs)\b", "", en_exact, flags=re.IGNORECASE).strip()
        elif raw_mode == "EMOTION_ONLY":
            entity = ""
            en_entity = ""
            emotion = emotion or exact_meme
            if not is_chinese_slang:
                en_emotion = en_emotion or en_exact or "reaction meme"
        else:  # HYBRID
            if entity and not emotion:
                raw_mode = "ENTITY_ONLY"
                en_emotion = ""
            elif emotion and not entity:
                raw_mode = "EMOTION_ONLY"
                en_entity = ""
            elif not entity and not emotion:
                raw_mode = "EMOTION_ONLY"
                emotion = exact_meme
                if not is_chinese_slang:
                    en_emotion = en_exact or "reaction meme"

        return {
            "intent_mode": raw_mode,
            "is_chinese_slang": is_chinese_slang,
            "normalized_query": norm_q,
            "exact_meme": exact_meme,
            "en_exact_meme": None if is_chinese_slang else (en_exact or f"{exact_meme} meme"),
            "emotion": emotion or None,
            "en_emotion": None if is_chinese_slang else (en_emotion or None),
            "entity": entity or None,
            "en_entity": None if is_chinese_slang else (en_entity or None),
        }
    except Exception:
        entity_map = {
            "柴犬": "shiba inu",
            "黑貓": "black cat",
            "貓咪": "cat",
            "狗狗": "dog",
            "狗": "dog",
            "貓": "cat",
            "鴨": "duck",
            "猴": "monkey",
            "熊": "bear",
            "兔": "rabbit",
            "蛙": "frog",
            "鼠": "mouse",
        }
        emo_map = {
            "尷尬": "awkward",
            "無言": "speechless",
            "拍手": "clapping",
            "鼓掌": "clapping",
            "傻眼": "shocked",
            "震驚": "shocked",
            "崩潰": "crying",
            "厭世": "tired",
            "開心": "happy",
            "生氣": "angry",
        }
        matched_ent = next((k for k in entity_map if norm_q.endswith(k) and len(norm_q) > len(k)), None)
        if matched_ent:
            emo_part = norm_q[: -len(matched_ent)].strip()
            en_ent = entity_map[matched_ent]
            en_emo = emo_map.get(emo_part, "reaction")
            return {
                "intent_mode": "HYBRID",
                "is_chinese_slang": False,
                "normalized_query": norm_q,
                "exact_meme": norm_q,
                "en_exact_meme": f"{en_emo} {en_ent} meme".strip(),
                "emotion": emo_part or norm_q,
                "en_emotion": en_emo,
                "entity": matched_ent,
                "en_entity": en_ent,
            }
        return {
            "intent_mode": "EMOTION_ONLY",
            "is_chinese_slang": bool(re.search(r"[\u4e00-\u9fff]", norm_q)),
            "normalized_query": norm_q,
            "exact_meme": norm_q,
            "en_exact_meme": None if re.search(r"[\u4e00-\u9fff]", norm_q) else f"{norm_q} meme",
            "emotion": norm_q,
            "en_emotion": None if re.search(r"[\u4e00-\u9fff]", norm_q) else "reaction meme",
            "entity": None,
            "en_entity": None,
        }


def query_chromadb_track_a_hits(query: str, max_hits: int = 3, raw_query: str = "") -> list[dict]:
    """從本地 ChromaDB 知識庫擷取高分或別名／詞彙精準命中項，供軌道 A 置頂與 RAG 反向關鍵字注入。"""
    try:
        collection = get_collection()
        total = collection.count()
        if total == 0:
            return []
        vec = get_embedding(query)
        res = collection.query(
            query_embeddings=[vec],
            n_results=min(max(max_hits * 4, 8), total),
            include=["metadatas", "documents", "distances"],
        )
        tokens = [
            t.strip().lower()
            for t in re.split(r"[\s,，]+", raw_query or query)
            if len(t.strip()) >= 2
        ]
        hits: list[dict] = []
        seen: set[str] = set()
        for i, mid in enumerate(res["ids"][0]):
            sim = max(0.0, 1.0 - float(res["distances"][0][i]))
            meta = dict(res["metadatas"][0][i] or {})
            doc = str((res.get("documents") or [[]])[0][i] or "")
            aliases_text = str(meta.get("community_aliases") or "")
            origin_lore = str(meta.get("origin_lore") or "")
            visual_desc = str(meta.get("visual_description") or "")
            searchable_blob = f"{aliases_text} {origin_lore} {doc}".lower()

            exact_alias_hit = query.lower() in aliases_text.lower()
            token_hit = bool(tokens) and all(t in searchable_blob for t in tokens)
            if sim < 0.58 and not exact_alias_hit and not token_hit:
                continue

            pub_url = str(meta.get("public_url") or "").strip()
            if not pub_url.startswith("http") or pub_url in seen:
                continue
            seen.add(pub_url)
            aliases_list = [a.strip() for a in aliases_text.split(",") if a.strip()]
            title = str(meta.get("canonical_name") or (aliases_list[0] if aliases_list else query)).strip()
            pub_url_lower = pub_url.lower()
            is_anim = any(ext in pub_url_lower for ext in (".gif", ".webp", "giphy.com", "tenor.com"))
            hits.append(
                {
                    "url": pub_url,
                    "full_url": pub_url,
                    "thumbnail_url": pub_url,
                    "title": title,
                    "is_animated": is_anim,
                    "source": "MemeRAG 知識庫",
                    "match_reason": visual_desc or origin_lore,
                    "track": "A",
                    "track_label": "知識庫置頂",
                    "is_chroma_kb": True,
                    "is_text_only_kb": _is_video_cover_entry(meta, pub_url),
                    "community_aliases": aliases_text,
                    "aliases_list": aliases_list,
                    "origin_lore": origin_lore,
                    "visual_description": visual_desc,
                    "chroma_similarity": round(sim, 4),
                    "distance": round(1.0 - sim, 4),
                }
            )
            if len(hits) >= max_hits:
                break
        return hits
    except Exception:
        return []


def prepare_three_track_web_plan(
    query: str,
    search_type: str = "all",
    chroma_hits: Optional[list[dict]] = None,
    raw_query: str = "",
) -> dict:
    """依據 intent_mode + ChromaDB RAG 反向別名注入，動態產生三軌並行檢索任務。"""
    exact_raw = (raw_query or query).strip()
    norm_q = normalize_web_query(query)
    gif_only = search_type.lower() == "gif"
    lang = detect_query_language(norm_q)
    intent = parse_three_track_intent(norm_q)

    # 擷取知識庫命中條目的精準別名與典故（RAG Query Expansion）
    kb_aliases: list[str] = []
    kb_lore_parts: list[str] = []
    if chroma_hits:
        top_kb = chroma_hits[0]
        kb_aliases = [
            a for a in (top_kb.get("aliases_list") or [])
            if a and len(a) >= 2
        ]
        if kb_aliases:
            kb_lore_parts.append(f"核心別名：{', '.join(kb_aliases[:5])}")
        if top_kb.get("origin_lore"):
            kb_lore_parts.append(f"出處典故：{top_kb['origin_lore'][:240]}")
        if top_kb.get("visual_description"):
            kb_lore_parts.append(f"畫面特徵：{top_kb['visual_description'][:160]}")
    kb_lore = " | ".join(kb_lore_parts)

    intent_mode = intent.get("intent_mode") or "HYBRID"
    is_chinese_slang = bool(intent.get("is_chinese_slang", False)) or bool(kb_aliases)
    exact_meme = intent["exact_meme"]
    en_exact = "" if is_chinese_slang else (intent.get("en_exact_meme") or "")
    emotion = intent.get("emotion") or ""
    en_emotion = "" if is_chinese_slang else (intent.get("en_emotion") or "")
    entity = intent.get("entity") or ""
    en_entity = "" if is_chinese_slang else (intent.get("en_entity") or "")

    if gif_only and en_exact and "gif" not in en_exact.lower():
        en_exact = f"{en_exact} gif"

    # (track, query, gif_only, hl, gl, limit, source_label)
    track_tasks: list[tuple[str, str, bool, str, str, int, str]] = []
    if kb_aliases:
        # RAG 知識庫命中：將知識庫提煉出的精準專有名詞設為軌道 A 與軌道 B 的前兩組搜尋詞，並保留無後綴原字
        primary_alias = kb_aliases[0]
        secondary_alias = kb_aliases[1] if len(kb_aliases) > 1 else kb_aliases[0]
        third_alias = kb_aliases[2] if len(kb_aliases) > 2 else primary_alias
        track_tasks.append(("A", f"{primary_alias} 梗圖", gif_only, "zh-TW", "TW", 10, "軌道A-知識庫別名"))
        track_tasks.append(("A", exact_raw, gif_only, "zh-TW", "TW", 8, "軌道A-無後綴原字"))
        track_tasks.append(("A", f"{exact_raw} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道A-原字梗圖"))
        track_tasks.append(("B", f"{secondary_alias} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道B-知識庫角色"))
        track_tasks.append(("C", f"{third_alias} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道C-知識庫延伸"))
        giphy_query = ""
    elif is_chinese_slang:
        # 華語本土黑話／諧音梗：保留無後綴純原字 + 原字梗圖，嚴禁「圖片」後綴與英文直譯
        track_tasks.append(("A", exact_raw, gif_only, "zh-TW", "TW", 8, "軌道A-無後綴原字"))
        track_tasks.append(("A", f"{exact_raw} 梗圖", gif_only, "zh-TW", "TW", 10, "軌道A-原始黑話"))
        track_tasks.append(("B", f"{norm_q} 表情包 梗圖", gif_only, "zh-TW", "TW", 8, "軌道B-中文表情包"))
        if entity and entity != norm_q:
            track_tasks.append(("C", f"{norm_q} {entity} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道C-黑話主體"))
        else:
            track_tasks.append(("C", f"{norm_q} 迷因", gif_only, "zh-TW", "TW", 8, "軌道C-中文迷因"))
        giphy_query = ""
    elif intent_mode == "ENTITY_ONLY":
        target_zh = entity or exact_meme
        target_en = en_entity or en_exact
        track_tasks.append(("A", exact_raw, gif_only, "zh-TW", "TW", 8, "軌道A-無後綴原字"))
        track_tasks.append(("A", f"{exact_raw} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道A-作品本尊"))
        if target_en:
            track_tasks.append(("A", f"{target_en} meme" if "meme" not in target_en.lower() else target_en, gif_only, "en", "US", 8, "軌道A-英文作品"))
            track_tasks.append(("B", f"{target_en} gif", True, "en", "US", 8, "軌道B-作品GIF"))
        track_tasks.append(("C", f"{target_zh} 表情包 梗圖", gif_only, "zh-TW", "TW", 8, "軌道C-作品表情包"))
        track_tasks.append(("C", f"{target_zh} 二創 迷因", gif_only, "zh-TW", "TW", 6, "軌道C-作品二創"))
        giphy_query = target_en
    elif intent_mode == "EMOTION_ONLY":
        emo_zh = emotion or exact_meme
        emo_en = en_emotion or en_exact
        track_tasks.append(("A", exact_raw, gif_only, "zh-TW", "TW", 8, "軌道A-無後綴原字"))
        track_tasks.append(("A", f"{exact_raw} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道A-情緒本尊"))
        if emo_en:
            track_tasks.append(("A", f"{emo_en} meme" if "meme" not in emo_en.lower() else emo_en, gif_only, "en", "US", 8, "軌道A-英文情緒"))
            track_tasks.append(("B", f"{emo_en} {'gif' if gif_only else 'reaction meme'}", gif_only, "en", "US", 8, "軌道B-反應GIF"))
        track_tasks.append(("B", f"{emo_zh} 表情包 梗圖", gif_only, "zh-TW", "TW", 8, "軌道B-情緒延伸"))
        giphy_query = emo_en
    else:
        # HYBRID（主體＋情緒）
        track_tasks.append(("A", exact_raw, gif_only, "zh-TW", "TW", 8, "軌道A-無後綴原字"))
        track_tasks.append(("A", f"{exact_raw} 梗圖", gif_only, "zh-TW", "TW", 8, "軌道A-繁中本尊"))
        if en_exact:
            track_tasks.append(("A", en_exact, gif_only, "en", "US", 8, "軌道A-英文本尊"))
        track_tasks.append(("B", f"{emotion} 表情包 梗圖", gif_only, "zh-TW", "TW", 8, "軌道B-重情緒"))
        if en_emotion:
            track_tasks.append(("B", f"{en_emotion} {'gif' if gif_only else 'reaction meme'}", gif_only, "en", "US", 8, "軌道B-英文情緒"))
        zh_c = f"{entity} {emotion} 梗圖" if emotion and emotion != entity else f"{entity} 表情包 梗圖"
        track_tasks.append(("C", zh_c, gif_only, "zh-TW", "TW", 8, "軌道C-重主體"))
        en_c_base = en_entity or entity
        if en_c_base and not re.search(r"[\u4e00-\u9fff]", en_c_base):
            en_c = f"{en_c_base} {en_emotion} {'gif' if gif_only else 'meme'}".strip()
            track_tasks.append(("C", en_c, gif_only, "en", "US", 8, "軌道C-英文主體"))
        giphy_query = (
            norm_q
            if all(ord(ch) < 128 for ch in norm_q)
            else en_exact
        )

    expanded_keywords = [t[1] for t in track_tasks]
    return {
        "normalized_query": norm_q,
        "language": lang,
        "intent": intent,
        "intent_mode": intent_mode,
        "is_chinese_slang": is_chinese_slang,
        "kb_aliases": kb_aliases,
        "kb_lore": kb_lore,
        "giphy_query": giphy_query,
        "has_entity": bool(entity) or bool(kb_aliases),
        "track_tasks": track_tasks,
        "expanded_keywords": expanded_keywords,
    }


def deduplicate_and_blend_three_tracks(
    track_a: list[dict],
    track_b: list[dict],
    track_c: list[dict],
    has_entity: bool,
    threshold: int = 8,
    center_threshold: int = 6,
    total_count: int = 12,
    total_timeout: float = 2.6,
    intent_mode: str = "HYBRID",
) -> list[dict]:
    """跨軌道去邊框 pHash 去重（保留最高畫質）並依 intent_mode 組裝 12 格版位。"""
    track_priority = {"A": 0, "B": 1, "C": 2}
    if intent_mode == "ENTITY_ONLY":
        track_labels = {"A": "作品本尊", "B": "作品GIF", "C": "作品二創"}
    elif intent_mode == "EMOTION_ONLY":
        track_labels = {"A": "情緒本尊", "B": "情緒延伸", "C": "情緒延伸"}
    else:
        track_labels = {"A": "本尊精準", "B": "重情緒延伸", "C": "重主體延伸"}

    tagged_all: list[dict] = []
    seen_urls: set[str] = set()
    for t_name, items in (("A", track_a), ("B", track_b), ("C", track_c)):
        for item in items:
            u = item.get("full_url") or item.get("url") or ""
            if not u or u in seen_urls:
                continue
            seen_urls.add(u)
            c = dict(item)
            c["track"] = t_name
            c["track_label"] = track_labels[t_name]
            tagged_all.append(c)

    if not tagged_all:
        return []

    indexed = list(enumerate(tagged_all))
    probed: list[tuple[int, dict, str, str, int, int, int]] = []

    executor = ThreadPoolExecutor(max_workers=min(12, len(indexed)))
    future_map = {executor.submit(_probe_candidate_phash, item): item for item in indexed}
    done, not_done = wait(future_map.keys(), timeout=total_timeout)
    for fut in done:
        try:
            probed.append(fut.result())
        except Exception:
            pass
    for fut in not_done:
        fut.cancel()
        idx, cand = future_map[fut]
        probed.append((idx, cand, "", "", 0, 0, 0))
    executor.shutdown(wait=False, cancel_futures=True)
    probed.sort(key=lambda x: x[0])

    clusters: list[dict] = []
    for idx, cand, trimmed_ph, center_ph, w, h, area in probed:
        enriched = dict(cand)
        if trimmed_ph:
            enriched["phash"] = trimmed_ph
            enriched["center_phash"] = center_ph
            enriched["width"] = w
            enriched["height"] = h
            enriched["pixel_area"] = area

        matched_cluster = None
        if trimmed_ph or center_ph:
            for cl in clusters:
                t_match = (
                    trimmed_ph
                    and cl["trimmed_phash"]
                    and phash_hamming_distance(trimmed_ph, cl["trimmed_phash"]) <= threshold
                )
                c_match = (
                    center_ph
                    and cl["center_phash"]
                    and phash_hamming_distance(center_ph, cl["center_phash"]) <= center_threshold
                )
                if t_match or c_match:
                    matched_cluster = cl
                    break

        if matched_cluster is None:
            clusters.append({
                "order": idx,
                "track": enriched["track"],
                "trimmed_phash": trimmed_ph,
                "center_phash": center_ph,
                "area": area,
                "item": enriched,
            })
        else:
            # 跨軌道同圖：保留較高優先軌道的版位歸屬，並升級為最高解析度版本
            best_track = (
                matched_cluster["track"]
                if track_priority[matched_cluster["track"]] <= track_priority[enriched["track"]]
                else enriched["track"]
            )
            if area > matched_cluster["area"]:
                upgraded = dict(enriched)
                upgraded["track"] = best_track
                upgraded["track_label"] = track_labels[best_track]
                if matched_cluster["item"].get("is_chroma_kb"):
                    upgraded["is_chroma_kb"] = True
                    upgraded["source"] = matched_cluster["item"].get("source", "MemeRAG 知識庫")
                matched_cluster["item"] = upgraded
                matched_cluster["trimmed_phash"] = trimmed_ph
                matched_cluster["center_phash"] = center_ph
                matched_cluster["area"] = area
            matched_cluster["track"] = best_track

    clusters.sort(key=lambda c: c["order"])
    raw_a = [c["item"] for c in clusters if c["track"] == "A"]
    chroma_a = [x for x in raw_a if x.get("is_chroma_kb")]
    web_a = boost_community_meme_domains([x for x in raw_a if not x.get("is_chroma_kb")])
    unique_a = chroma_a + web_a
    unique_b = boost_community_meme_domains([c["item"] for c in clusters if c["track"] == "B"])
    unique_c = boost_community_meme_domains([c["item"] for c in clusters if c["track"] == "C"])

    blended: list[dict] = []
    used_urls: set[str] = set()

    def _push(item: dict) -> bool:
        u = item.get("full_url") or item.get("url") or ""
        if not u or u in used_urls:
            return False
        used_urls.add(u)
        blended.append(item)
        return True

    # 第 1~3 格：軌道 A（經典本尊）
    for item in unique_a:
        if len(blended) >= 3:
            break
        _push(item)

    # 第 4~12 格：ENTITY_ONLY / HYBRID 時 B 與 C 交替（均鎖定各自目標）；EMOTION_ONLY 時全數由 B 填滿
    if intent_mode in {"ENTITY_ONLY", "HYBRID"} and (has_entity or intent_mode == "ENTITY_ONLY"):
        ib, ic = 0, 0
        turn_b = True
        while len(blended) < total_count and (ib < len(unique_b) or ic < len(unique_c)):
            if turn_b:
                if ib < len(unique_b):
                    _push(unique_b[ib])
                    ib += 1
                elif ic < len(unique_c):
                    _push(unique_c[ic])
                    ic += 1
            else:
                if ic < len(unique_c):
                    _push(unique_c[ic])
                    ic += 1
                elif ib < len(unique_b):
                    _push(unique_b[ib])
                    ib += 1
            turn_b = not turn_b
    else:
        for item in unique_b:
            if len(blended) >= total_count:
                break
            _push(item)

    # 若仍有空位，從剩餘候選補齊至 12 張
    for pool in (unique_a, unique_b, unique_c):
        for item in pool:
            if len(blended) >= total_count:
                break
            _push(item)

    print(
        f"[3-Track Blend] raw(A={len(track_a)},B={len(track_b)},C={len(track_c)}) "
        f"-> unique(A={len(unique_a)},B={len(unique_b)},C={len(unique_c)}) "
        f"-> blended={len(blended[:total_count])}"
    )
    return blended[:total_count]


def search_meme_audios(query: str = "", category: str = "全部", page: int = 1) -> list[dict]:
    """從 Myinstants 公開網頁解析迷因音效（取代已需認證的 /api/v1/instants/）。"""
    from urllib.parse import quote_plus
    from bs4 import BeautifulSoup

    cat_map = {
        "全部": "",
        "經典BGM": "bgm",
        "綜藝音效": "cartoon",
        "戲劇震驚": "dramatic",
        "動漫遊戲": "anime",
    }
    q_clean = query.strip() or cat_map.get(category, "")
    if q_clean:
        url = f"https://www.myinstants.com/en/search/?name={quote_plus(q_clean)}&page={max(1, page)}"
    else:
        url = f"https://www.myinstants.com/en/index/tw/?page={max(1, page)}"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
    }
    resp = requests.get(url, headers=headers, timeout=10)
    if resp.status_code != 200:
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    items: list[dict] = []
    seen_urls: set[str] = set()
    for block in soup.select(".instant"):
        link_el = block.select_one(".instant-link")
        btn_el = block.select_one("button.small-button")
        if not link_el or not btn_el:
            continue
        onclick = btn_el.get("onclick") or ""
        m = re.search(r"play\('([^']+\.(?:mp3|wav))'", onclick, re.IGNORECASE)
        if not m:
            continue
        sound_path = m.group(1)
        sound_url = (
            sound_path
            if sound_path.startswith("http")
            else f"https://www.myinstants.com{sound_path}"
        )
        if sound_url in seen_urls:
            continue
        seen_urls.add(sound_url)
        title = link_el.get_text(strip=True) or "迷因音效"
        items.append(
            {
                "id": f"mi_{abs(hash(sound_url))}",
                "title": title,
                "url": sound_url,
                "sourceName": "Myinstants 台灣熱門" if not q_clean else "Myinstants",
                "category": category,
            }
        )
    return items


def web_search_with_language_routing(
    query: str,
    search_type: str = "all",
    ai_rerank: bool = True,
) -> dict:
    """依據使用者輸入語言自動路由搜圖來源，並支援最多 16 張候選圖的網格視覺重排。"""
    clean_q = query.strip()
    if not clean_q:
        return {
            "query": "",
            "language": "zh-TW",
            "type": search_type,
            "expanded_keywords": [],
            "results": [],
        }

    gif_only = search_type.lower() == "gif"
    lang = detect_query_language(clean_q)
    expanded_keywords: list[str] = []
    fetch_tasks: list[tuple[str, str, str, int, bool, str]] = []

    if lang == "zh-TW":
        if ai_rerank:
            try:
                zh_kws, en_kw = _expand_zh_bilingual_queries(clean_q)
                expanded_keywords = list(zh_kws)
                for zq in zh_kws:
                    fetch_tasks.append((zq, "zh-TW", "zh-Hant", 10, gif_only, "Bing 繁中"))
                if en_kw:
                    expanded_keywords.append(en_kw)
                    fetch_tasks.append((en_kw, "en-US", "en", 10, True, "Bing 國際 GIF"))
            except Exception:
                pass
        if not fetch_tasks:
            fallback_zh = f"{clean_q} gif" if gif_only else f"{clean_q} 梗圖"
            expanded_keywords = [fallback_zh]
            fetch_tasks.append((fallback_zh, "zh-TW", "zh-Hant", 18, gif_only, "Bing 繁中"))

    elif lang == "ja-JP":
        if ai_rerank:
            try:
                exp = expand_web_query(clean_q, mode="gif" if gif_only else "meme")
                expanded_keywords = exp.get("search_keywords") or []
                for jq in expanded_keywords[:2]:
                    fetch_tasks.append((jq, "ja-JP", "ja", 10, gif_only, "Bing 日本"))
            except Exception:
                pass
        if not fetch_tasks:
            jq = f"{clean_q} gif" if gif_only else f"{clean_q} ミーム"
            expanded_keywords = [jq]
            fetch_tasks.append((jq, "ja-JP", "ja", 18, gif_only, "Bing 日本"))

    else:
        # 純英文：mkt=en-US 並優先從 Tenor / GIPHY 與國際圖庫抓取
        tenor_giphy_q = f"(site:tenor.com OR site:giphy.com) {clean_q}"
        general_q = f"{clean_q} gif" if gif_only else f"{clean_q} meme"
        expanded_keywords = [tenor_giphy_q, general_q]
        fetch_tasks.append((tenor_giphy_q, "en-US", "en", 12, True, "Tenor / GIPHY"))
        fetch_tasks.append((general_q, "en-US", "en", 12, gif_only, "Bing 國際"))

    all_candidates: list[dict] = []
    seen_urls: set[str] = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(_scrape_bing_images, q_str, mkt, set_lang, cnt, is_g, src)
            for (q_str, mkt, set_lang, cnt, is_g, src) in fetch_tasks
        ]
        for fut in as_completed(futures):
            for item in fut.result():
                u = item["url"]
                if u not in seen_urls:
                    seen_urls.add(u)
                    all_candidates.append(item)

    # 純英文查詢確保 Tenor / GIPHY 來源優先排序
    if lang == "en-US":
        all_candidates.sort(
            key=lambda x: (
                0
                if ("tenor.com" in x["url"].lower() or "giphy.com" in x["url"].lower())
                else 1
            )
        )

    max_limit = 16 if gif_only else 24
    if ai_rerank and len(all_candidates) > 1:
        top16 = all_candidates[:16]
        rerank_res = rerank_web_grid(
            user_query=clean_q,
            image_urls=[c["url"] for c in top16],
            top_k=16,
        )
        by_url = {c["url"]: c for c in all_candidates}
        reordered: list[dict] = []
        used: set[str] = set()
        for hit in rerank_res.get("results") or []:
            u = hit.get("url", "")
            cand = by_url.get(u)
            if cand and u not in used:
                used.add(u)
                cand_copy = dict(cand)
                cand_copy["match_reason"] = hit.get("match_reason", "")
                reordered.append(cand_copy)
        for cand in all_candidates:
            if cand["url"] not in used:
                reordered.append(cand)
        all_candidates = reordered

    return {
        "query": clean_q,
        "language": lang,
        "type": search_type,
        "expanded_keywords": expanded_keywords,
        "results": all_candidates[:max_limit],
    }


def prepare_web_search_plan(
    query: str,
    search_type: str = "all",
    ai_rerank: bool = True,
) -> dict:
    """依語系產生 Google Images 平行檢索任務（支援中英雙語擴展詞）。"""
    clean_q = query.strip()
    gif_only = search_type.lower() == "gif"
    lang = detect_query_language(clean_q)
    expanded_keywords: list[str] = []
    google_tasks: list[tuple[str, bool, str, str, int, str]] = []

    if not clean_q:
        return {
            "language": lang,
            "expanded_keywords": [],
            "google_tasks": [],
        }

    if lang == "zh-TW":
        if ai_rerank:
            try:
                zh_kws, en_kw = _expand_zh_bilingual_queries(clean_q)
                expanded_keywords = list(zh_kws)
                for zq in zh_kws:
                    google_tasks.append((zq, gif_only, "zh-TW", "TW", 10, "Google 繁中"))
                if en_kw:
                    expanded_keywords.append(en_kw)
                    google_tasks.append((en_kw, True, "en-US", "US", 10, "Google 國際 GIF"))
            except Exception:
                pass
        if not google_tasks:
            fallback_zh = f"{clean_q} gif" if gif_only else f"{clean_q} 梗圖"
            expanded_keywords = [fallback_zh]
            google_tasks.append((fallback_zh, gif_only, "zh-TW", "TW", 16, "Google 繁中"))

    elif lang == "ja-JP":
        if ai_rerank:
            try:
                exp = expand_web_query(clean_q, mode="gif" if gif_only else "meme")
                expanded_keywords = exp.get("search_keywords") or []
                for jq in expanded_keywords[:2]:
                    google_tasks.append((jq, gif_only, "ja", "JP", 10, "Google 日本"))
            except Exception:
                pass
        if not google_tasks:
            jq = f"{clean_q} gif" if gif_only else f"{clean_q} ミーム"
            expanded_keywords = [jq]
            google_tasks.append((jq, gif_only, "ja", "JP", 16, "Google 日本"))

    else:
        tenor_giphy_q = f"(site:tenor.com OR site:giphy.com) {clean_q}"
        general_q = f"{clean_q} gif" if gif_only else f"{clean_q} meme"
        expanded_keywords = [tenor_giphy_q, general_q]
        google_tasks.append((tenor_giphy_q, True, "en-US", "US", 10, "Google Tenor/GIPHY"))
        google_tasks.append((general_q, gif_only, "en-US", "US", 10, "Google 國際"))

    return {
        "language": lang,
        "expanded_keywords": expanded_keywords,
        "google_tasks": google_tasks,
    }


def _build_image_proxy_headers(target_url: str) -> dict[str, str]:
    from urllib.parse import urlparse

    parsed = urlparse(target_url)
    lower_host = (parsed.hostname or "").lower()
    if "instagram" in lower_host or "fbcdn" in lower_host or "cdninstagram" in lower_host:
        referer = "https://www.instagram.com/"
    elif "bilibili" in lower_host or "hdslb" in lower_host:
        referer = "https://www.bilibili.com/"
    elif "gstatic" in lower_host or "google" in lower_host:
        referer = "https://www.google.com/"
    elif "zhimg.com" in lower_host:
        referer = "https://www.zhihu.com/"
    else:
        referer = f"{parsed.scheme}://{parsed.netloc}/"

    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "image/avif,image/webp,image/apng,image/gif,image/*,*/*;q=0.8",
        "Referer": referer,
    }


async def fetch_image_proxy_async(
    url: str,
    static_frame: bool = False,
    thumb: str = "",
) -> tuple[bytes, str]:
    """使用 httpx.AsyncClient (verify=False, follow_redirects=True) 代理抓圖，支援詳細錯誤日誌與縮圖自動備援。"""
    clean_url = url.strip()
    print(f"[Proxy] Fetching: {clean_url[:80]}")

    if clean_url.lower().startswith("data:") or not (
        clean_url.startswith("http://") or clean_url.startswith("https://")
    ):
        raise ValueError(f"無效或不支援的圖片網址：{clean_url[:80]}")

    candidates = [clean_url]
    clean_thumb = thumb.strip()
    if (
        clean_thumb
        and clean_thumb != clean_url
        and (clean_thumb.startswith("http://") or clean_thumb.startswith("https://"))
        and not clean_thumb.lower().startswith("data:")
    ):
        candidates.append(clean_thumb)

    last_status = 502
    last_detail = "Unknown proxy error"

    async with httpx.AsyncClient(
        verify=False,
        follow_redirects=True,
        timeout=10.0,
    ) as client:
        for idx, target_url in enumerate(candidates):
            if idx > 0:
                print(f"[Proxy] Fallback to thumbnail: {target_url[:80]}")
            headers = _build_image_proxy_headers(target_url)
            try:
                resp = await client.get(target_url, headers=headers)
                if resp.status_code != 200 or not resp.content:
                    err_msg = f"HTTP {resp.status_code} ({len(resp.content)} bytes)"
                    print(
                        f"[Proxy Error] status={resp.status_code} | error=UpstreamStatusError: {err_msg} | url={target_url}"
                    )
                    last_status = resp.status_code if resp.status_code >= 400 else 502
                    last_detail = f"Upstream {resp.status_code}: {err_msg}"
                    continue

                raw_bytes = resp.content
                if static_frame:
                    try:
                        img = Image.open(io.BytesIO(raw_bytes))
                        img.seek(0)
                        rgb = img.convert("RGB")
                        rgb.thumbnail((320, 320))
                        out = io.BytesIO()
                        rgb.save(out, format="JPEG", quality=85)
                        return out.getvalue(), "image/jpeg"
                    except Exception:
                        pass

                content_type = (
                    resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
                )
                if not content_type.startswith("image/"):
                    content_type = "image/jpeg"
                return raw_bytes, content_type
            except Exception as exc:
                status_code = getattr(getattr(exc, "response", None), "status_code", None) or 502
                print(
                    f"[Proxy Error] status={status_code} | error={type(exc).__name__}: {exc} | url={target_url}"
                )
                last_status = status_code
                last_detail = f"Upstream {status_code}: {type(exc).__name__}: {exc}"

    raise RuntimeError(last_detail if last_status else "Upstream 502: Failed")


def fetch_image_proxy(url: str, static_frame: bool = False) -> tuple[bytes, str]:
    """同步相容包裝。"""
    import asyncio
    return asyncio.run(fetch_image_proxy_async(url, static_frame=static_frame))
