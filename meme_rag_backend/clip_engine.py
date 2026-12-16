import os
import threading
from typing import Optional

import chromadb
import torch
from PIL import Image
from transformers import ChineseCLIPModel, ChineseCLIPProcessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
CLIP_MODEL_NAME = os.getenv("MEMERAG_CLIP_MODEL", "OFA-Sys/chinese-clip-vit-base-patch16")
CLIP_COLLECTION_NAME = "meme_visual_clip"

_clip_lock = threading.Lock()
_clip_model: Optional[ChineseCLIPModel] = None
_clip_processor: Optional[ChineseCLIPProcessor] = None
_clip_device: str = "cpu"
_clip_client: Optional[chromadb.PersistentClient] = None


def _ensure_clip_loaded(local_only: bool = False) -> tuple[ChineseCLIPModel, ChineseCLIPProcessor]:
    global _clip_model, _clip_processor, _clip_device
    if _clip_model is not None and _clip_processor is not None:
        return _clip_model, _clip_processor
    with _clip_lock:
        if _clip_model is not None and _clip_processor is not None:
            return _clip_model, _clip_processor
        _clip_device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[ClipEngine] 載入跨模態圖文模型：{CLIP_MODEL_NAME} (device={_clip_device})")
        _clip_processor = ChineseCLIPProcessor.from_pretrained(
            CLIP_MODEL_NAME,
            local_files_only=local_only,
        )
        _clip_model = ChineseCLIPModel.from_pretrained(
            CLIP_MODEL_NAME,
            local_files_only=local_only,
        ).to(_clip_device)
        _clip_model.eval()
        return _clip_model, _clip_processor


def is_clip_ready_locally() -> bool:
    if _clip_model is not None:
        return True
    try:
        _ensure_clip_loaded(local_only=True)
        return True
    except Exception:
        return False


def get_clip_collection():
    global _clip_client
    if _clip_client is None:
        os.makedirs(CHROMA_DIR, exist_ok=True)
        _clip_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return _clip_client.get_or_create_collection(
        name=CLIP_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _extract_tensor(out):
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0, :]
    return out


def encode_clip_text(text: str, local_only: bool = False) -> list[float]:
    model, processor = _ensure_clip_loaded(local_only=local_only)
    inputs = processor(text=[text.strip()], padding=True, truncation=True, return_tensors="pt").to(_clip_device)
    with torch.no_grad():
        feats = _extract_tensor(model.get_text_features(**inputs))
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats[0].detach().cpu().tolist()


def encode_clip_image(pil_img: Image.Image, local_only: bool = False) -> list[float]:
    model, processor = _ensure_clip_loaded(local_only=local_only)
    rgb = pil_img.convert("RGB")
    inputs = processor(images=rgb, return_tensors="pt").to(_clip_device)
    with torch.no_grad():
        feats = _extract_tensor(model.get_image_features(**inputs))
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats[0].detach().cpu().tolist()


def upsert_clip_image_item(
    doc_id: str,
    pil_img: Image.Image,
    metadata: dict,
    document_text: str = "",
    local_only: bool = False,
) -> bool:
    try:
        vec = encode_clip_image(pil_img, local_only=local_only)
        col = get_clip_collection()
        col.upsert(
            ids=[doc_id],
            embeddings=[vec],
            documents=[document_text or str(metadata.get("title") or doc_id)],
            metadatas=[metadata],
        )
        return True
    except Exception as exc:
        print(f"[ClipEngine] 圖像向量寫入略過 ({doc_id}): {exc}")
        return False


def query_clip_visual_hits(query: str, max_hits: int = 6) -> list[dict]:
    """用中文文字查詢直接比對圖片像素向量（Chinese-CLIP 跨模態檢索）。"""
    clean_q = (query or "").strip()
    if not clean_q:
        return []
    try:
        col = get_clip_collection()
        total = col.count()
        if total == 0:
            return []
        # 僅在模型已快取於本機時執行，避免查詢 API 卡在下載權重
        vec = encode_clip_text(clean_q, local_only=True)
        res = col.query(
            query_embeddings=[vec],
            n_results=min(max(max_hits * 3, 12), total),
            include=["metadatas", "distances", "documents"],
        )
        hits: list[dict] = []
        q_lower = clean_q.lower()
        q_tokens = [t for t in q_lower.split() if len(t) >= 2]
        for i, mid in enumerate((res.get("ids") or [[]])[0]):
            meta = dict((res.get("metadatas") or [[]])[0][i] or {})
            doc_txt = str((res.get("documents") or [[]])[0][i] or "")
            sim = max(0.0, 1.0 - float((res.get("distances") or [[]])[0][i]))
            if sim < 0.28:
                continue
            image_url = str(meta.get("image_url") or meta.get("public_url") or "").strip()
            if not image_url.startswith("http"):
                continue
            title = str(meta.get("title") or meta.get("canonical_name") or clean_q).strip()
            searchable = f"{title} {doc_txt}".lower()
            text_match = q_lower in searchable or any(tok in searchable for tok in q_tokens)
            if not text_match and sim < 0.39:
                # 純像素比對若無文字關聯且相似度未達高門檻，僅作為低權重補充，避免蓋過正牌搜圖結果
                continue
            base_score = min(0.88, sim * 1.65) + (0.18 if text_match else 0.0)
            hits.append(
                {
                    "url": image_url,
                    "full_url": image_url,
                    "thumbnail_url": image_url,
                    "title": title,
                    "is_animated": bool(meta.get("is_animated")),
                    "source": "Chinese-CLIP 視覺比對",
                    "match_reason": f"畫面像素視覺比對命中（相似度 {sim:.2f}）",
                    "is_clip_visual": True,
                    "similarity": round(sim, 4),
                    "score": round(min(0.95, base_score), 4),
                }
            )
        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits[:max_hits]
    except Exception:
        return []
