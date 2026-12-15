import argparse
import json
import os
import random
import sys
from collections import defaultdict

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
)
try:
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.training_args import (
        BatchSamplers,
        SentenceTransformerTrainingArguments,
    )
except ImportError:
    from sentence_transformers import SentenceTransformerTrainingArguments, losses
    from sentence_transformers.training_args import BatchSamplers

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

EVAL_PAIRS_PATH = os.path.join(BASE_DIR, "eval_pairs.jsonl")


def load_training_pairs(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到訓練資料檔：{path}，請先執行 generate_synthetic_queries.py 或收集使用者回饋。"
        )

    collection = get_collection()
    db_data = collection.get(include=["documents", "metadatas"])
    doc_by_id = {
        mid: (doc or "")
        for mid, doc in zip(db_data.get("ids") or [], db_data.get("documents") or [])
    }

    seen = set()
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            query = str(item.get("query", "")).strip()
            meme_id = str(item.get("meme_id", "")).strip()
            pos_doc = str(item.get("positive_doc", "")).strip() or doc_by_id.get(meme_id, "").strip()
            if not query or not meme_id or not pos_doc:
                continue
            key = (query, meme_id)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "query": query,
                    "meme_id": meme_id,
                    "positive_doc": pos_doc,
                    "source": item.get("source", "unknown"),
                }
            )
    return rows


def stratified_split(
    rows: list[dict],
    eval_per_meme: int = 1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_meme: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_meme[row["meme_id"]].append(row)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    for _meme_id, items in sorted(by_meme.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        if len(shuffled) > eval_per_meme and eval_per_meme > 0:
            eval_rows.extend(shuffled[:eval_per_meme])
            train_rows.extend(shuffled[eval_per_meme:])
        else:
            train_rows.extend(shuffled)

    return train_rows, eval_rows


def main():
    parser = argparse.ArgumentParser(
        description="使用 MultipleNegativesRankingLoss 微調 BAAI/bge-small-zh-v1.5"
    )
    parser.add_argument("--epochs", type=int, default=4, help="訓練 epochs（預設 4）")
    parser.add_argument("--batch-size", type=int, default=6, help="Batch size（預設 6）")
    parser.add_argument("--lr", type=float, default=1e-5, help="學習率（預設 1e-5）")
    parser.add_argument("--no-split", action="store_true", help="不切分驗證集，使用全部樣本訓練")
    args = parser.parse_args()

    all_rows = load_training_pairs(TRAINING_PAIRS_PATH)
    if len(all_rows) < 2:
        raise RuntimeError(f"有效訓練樣本數不足（目前僅 {len(all_rows)} 筆），無法進行對比學習訓練。")

    if args.no_split:
        train_rows = all_rows
        eval_rows = []
    else:
        train_rows, eval_rows = stratified_split(all_rows, eval_per_meme=1, seed=42)
        if eval_rows:
            with open(EVAL_PAIRS_PATH, "w", encoding="utf-8") as ef:
                for er in eval_rows:
                    ef.write(json.dumps(er, ensure_ascii=False) + "\n")
            print(f"[train_embedder] 已保留 {len(eval_rows)} 筆未見查詢作為測試集：{EVAL_PAIRS_PATH}")

    print(
        f"[train_embedder] 準備訓練：總樣本 {len(all_rows)} 筆 | 訓練集 {len(train_rows)} 筆 | 基礎模型 {BASE_MODEL_NAME}"
    )

    try:
        model = SentenceTransformer(BASE_MODEL_NAME, local_files_only=True)
    except Exception:
        model = SentenceTransformer(BASE_MODEL_NAME)
    loss = losses.MultipleNegativesRankingLoss(model)

    train_dataset = Dataset.from_dict(
        {
            "anchor": [r["query"] for r in train_rows],
            "positive": [r["positive_doc"] for r in train_rows],
        }
    )

    unique_memes = len({r["meme_id"] for r in train_rows})
    effective_batch = max(2, min(args.batch_size, len(train_rows), max(2, unique_memes)))
    checkpoint_dir = os.path.join(BASE_DIR, "models", "_checkpoints")
    os.makedirs(FINETUNED_MODEL_DIR, exist_ok=True)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=effective_batch,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no",
        logging_steps=max(1, len(train_rows) // effective_batch),
        report_to="none",
        fp16=False,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
    )
    trainer.train()

    model.save_pretrained(FINETUNED_MODEL_DIR)
    print(f"[train_embedder] 微調模型已儲存至：{FINETUNED_MODEL_DIR}")

    # 同步重新編碼 ChromaDB 向量空間
    get_embedder(force_reload=True)
    reindex_collection(deduplicate_by_path=False)
    print("[train_embedder] ChromaDB 向量已同步更新為微調後模型。")


if __name__ == "__main__":
    main()
