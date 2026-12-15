import argparse
import json
import os
import shutil
import sys

import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline import (  # noqa: E402
    BASE_MODEL_NAME,
    FINETUNED_MODEL_DIR,
    TRAINING_PAIRS_PATH,
    get_collection,
    get_embedder,
    reindex_collection,
)

BACKUP_MODEL_DIR = os.path.join(BASE_DIR, "models", "memerag-bge-zh-backup")


def load_input_examples(path: str) -> list[InputExample]:
    if not os.path.exists(path):
        print(f"[finetune_bge] 警告：找不到 {path}，請先執行 build_seed_dataset.py 生成訓練資料。")
        return []

    doc_by_id: dict[str, str] = {}
    try:
        col = get_collection()
        db_data = col.get(include=["documents"])
        doc_by_id = {
            mid: (doc or "").strip()
            for mid, doc in zip(db_data.get("ids") or [], db_data.get("documents") or [])
        }
    except Exception:
        pass

    examples: list[InputExample] = []
    seen: set[tuple[str, str]] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            query = str(obj.get("query") or "").strip()
            positive = str(obj.get("positive") or obj.get("positive_doc") or "").strip()
            if not positive:
                mid = str(obj.get("meme_id") or "").strip()
                if mid:
                    positive = doc_by_id.get(mid, "")
            if not query or not positive:
                continue
            key = (query, positive)
            if key in seen:
                continue
            seen.add(key)
            examples.append(InputExample(texts=[query, positive]))
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 MultipleNegativesRankingLoss 微調本地 memerag-bge-zh 模型")
    parser.add_argument("--epochs", type=int, default=3, help="訓練 epochs（預設 3）")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size（預設 16）")
    args = parser.parse_args()

    examples = load_input_examples(TRAINING_PAIRS_PATH)
    if len(examples) < 50:
        print(
            f"[finetune_bge] 警告：目前有效訓練樣本僅 {len(examples)} 筆（少於 50 筆），"
            "強烈建議先執行 `python build_seed_dataset.py` 補充經典梗圖語料！"
        )
    if len(examples) < 2:
        print("[finetune_bge] 錯誤：樣本數不足 2 筆，無法進行對比學習訓練。")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source_model = FINETUNED_MODEL_DIR if os.path.isdir(FINETUNED_MODEL_DIR) else BASE_MODEL_NAME
    print(f"[finetune_bge] 載入模型：{source_model} | 裝置：{device} | 有效樣本：{len(examples)} 筆")

    model = SentenceTransformer(source_model, device=device)
    effective_batch = max(2, min(args.batch_size, len(examples)))
    train_dataloader = DataLoader(examples, shuffle=True, batch_size=effective_batch)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)

    total_steps = max(1, len(train_dataloader) * args.epochs)
    warmup_steps = max(1, int(total_steps * 0.1))

    print(f"[finetune_bge] 開始對比學習微調：epochs={args.epochs}, batch_size={effective_batch}, warmup_steps={warmup_steps}")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
    )

    # 備份原模型至 models/memerag-bge-zh-backup（若尚未備份）
    if os.path.isdir(FINETUNED_MODEL_DIR) and not os.path.exists(BACKUP_MODEL_DIR):
        print(f"[finetune_bge] 備份原模型至：{BACKUP_MODEL_DIR}")
        shutil.copytree(FINETUNED_MODEL_DIR, BACKUP_MODEL_DIR)

    os.makedirs(FINETUNED_MODEL_DIR, exist_ok=True)
    model.save(FINETUNED_MODEL_DIR)
    print(f"[finetune_bge] 微調後的新權重已儲存至：{FINETUNED_MODEL_DIR}")

    try:
        col = get_collection()
        if col.count() > 0:
            get_embedder(force_reload=True)
            reindex_collection(deduplicate_by_path=False)
    except Exception as exc:
        print(f"[finetune_bge] 提示：跳過 ChromaDB 向量重建 ({exc})")


if __name__ == "__main__":
    main()
