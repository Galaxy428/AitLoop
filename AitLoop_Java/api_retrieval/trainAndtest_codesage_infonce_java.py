import argparse
import hashlib
import importlib.util
import json
import logging
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_IMPORT_ERROR = ""
except Exception as exc:
    matplotlib = None
    plt = None
    MATPLOTLIB_IMPORT_ERROR = str(exc)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

base = None



# ===================== 1. Runtime paths =====================
TRAIN_DATA_JSON = ""
API_LIB_DIR = ""
TEST_DATA_JSON = ""
REAL_API_JSON = ""
LOCAL_MODEL_DIR = ""
OUTPUT_DIR = ""
BEST_MODEL_DIR = ""
FINAL_MODEL_DIR = ""
TEST_OUTPUT_DIR = ""
HARD_NEGATIVE_CACHE_FILE = ""
LOG_FILE = ""
PLOT_FILE = ""
TEST_LOG_FILE = ""
TEST_METRICS_FILE = ""

SEED = 42
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2
EPOCHS = 20
LEARNING_RATE = 5e-5
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 1e-4
FULL_EVAL_EVERY = 5
PATIENCE_FULL_EVALS = 3
MIN_MRR_DELTA = 1e-4

INFONCE_TEMPERATURE = 0.07

PROJECTION_BOTTLENECK_SIZE = 512
PROJECTION_DROPOUT_RATE = 0.05
PROJECTION_RESIDUAL_SCALE = 0.20

HARD_NEGATIVE_TOP_K = 20
SEMI_HARD_NEGATIVE_END = 100
RANDOM_NEGATIVE_POOL_SIZE = 100
HARD_NEGATIVE_PROBABILITY = 0.50
SEMI_HARD_NEGATIVE_PROBABILITY = 0.30
RANDOM_NEGATIVE_PROBABILITY = 0.20
MINING_ENCODE_BATCH_SIZE = 16


def configure_runtime(args):
    global base, TRAIN_DATA_JSON, API_LIB_DIR, TEST_DATA_JSON, REAL_API_JSON
    global LOCAL_MODEL_DIR, OUTPUT_DIR, BEST_MODEL_DIR, FINAL_MODEL_DIR, TEST_OUTPUT_DIR
    global HARD_NEGATIVE_CACHE_FILE, LOG_FILE, PLOT_FILE, TEST_LOG_FILE, TEST_METRICS_FILE
    module_path = Path(args.base_module).resolve()
    spec = importlib.util.spec_from_file_location("codesage_base", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load CodeSage base module: {module_path}")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    TRAIN_DATA_JSON = str(Path(args.train_data).resolve())
    API_LIB_DIR = str(Path(args.api_lib_dir).resolve())
    TEST_DATA_JSON = str(Path(args.test_data).resolve())
    REAL_API_JSON = str(Path(args.real_api).resolve())
    LOCAL_MODEL_DIR = str(Path(args.model_dir).resolve())
    OUTPUT_DIR = str(Path(args.output_dir).resolve())
    BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best_model")
    FINAL_MODEL_DIR = os.path.join(OUTPUT_DIR, "final_model")
    TEST_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "test_results_HF")
    HARD_NEGATIVE_CACHE_FILE = os.path.join(OUTPUT_DIR, "hard_negative_cache.json")
    LOG_FILE = os.path.join(OUTPUT_DIR, "train_logs.txt")
    PLOT_FILE = os.path.join(OUTPUT_DIR, "train_metrics.png")
    TEST_LOG_FILE = os.path.join(TEST_OUTPUT_DIR, "test_logs.txt")
    TEST_METRICS_FILE = os.path.join(TEST_OUTPUT_DIR, "test_metrics.json")


logger = logging.getLogger(__name__)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_base_module():
    global logger

    probability_sum = (
        HARD_NEGATIVE_PROBABILITY
        + SEMI_HARD_NEGATIVE_PROBABILITY
        + RANDOM_NEGATIVE_PROBABILITY
    )
    if not np.isclose(probability_sum, 1.0):
        raise ValueError(f"Negative sampling probabilities must sum to 1.0, got {probability_sum}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)

    overrides = {
        "TRAIN_DATA_JSON": TRAIN_DATA_JSON,
        "API_LIB_DIR": API_LIB_DIR,
        "TEST_DATA_JSON": TEST_DATA_JSON,
        "REAL_API_JSON": REAL_API_JSON,
        "LOCAL_MODEL_DIR": LOCAL_MODEL_DIR,
        "OUTPUT_DIR": OUTPUT_DIR,
        "BEST_MODEL_DIR": BEST_MODEL_DIR,
        "FINAL_MODEL_DIR": FINAL_MODEL_DIR,
        "TEST_OUTPUT_DIR": TEST_OUTPUT_DIR,
        "LOG_FILE": LOG_FILE,
        "PLOT_FILE": PLOT_FILE,
        "TEST_LOG_FILE": TEST_LOG_FILE,
        "TEST_METRICS_FILE": TEST_METRICS_FILE,
        "TRAIN_BACKBONE": False,
        "BATCH_SIZE": BATCH_SIZE,
        "GRADIENT_ACCUMULATION_STEPS": GRADIENT_ACCUMULATION_STEPS,
        "EPOCHS": EPOCHS,
        "LEARNING_RATE": LEARNING_RATE,
        "WARMUP_RATIO": WARMUP_RATIO,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "FULL_EVAL_EVERY": FULL_EVAL_EVERY,
        "PROJECTION_HIDDEN_SIZE": PROJECTION_BOTTLENECK_SIZE,
        "PROJECTION_DIM": 2048,
        "PROJECTION_DROPOUT_RATE": PROJECTION_DROPOUT_RATE,
        "USE_INBATCH_HARD_NEGATIVES": False,
        "INBATCH_NEG_LOSS_WEIGHT": 0.0,
        "USE_GRADIENT_CHECKPOINTING": False,
    }
    for name, value in overrides.items():
        setattr(base, name, value)

    for handler in list(logging.getLogger().handlers):
        logging.getLogger().removeHandler(handler)
        handler.close()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    logger = logging.getLogger(__name__)
    base.logger = logger

    logger.info("Configured frozen CodeSage candidate-hard-negative + InfoNCE-only experiment")
    logger.info(f"Train data: {TRAIN_DATA_JSON}")
    logger.info(f"API library: {API_LIB_DIR}")
    logger.info(f"Base model: {LOCAL_MODEL_DIR}")
    logger.info(f"Output dir: {OUTPUT_DIR}")
    logger.info(
        "Optimization: "
        f"lr={LEARNING_RATE}, temperature={INFONCE_TEMPERATURE}, micro_batch={BATCH_SIZE}, "
        f"grad_accum={GRADIENT_ACCUMULATION_STEPS}"
    )
    logger.info(
        "Negative mining: "
        f"hard_top={HARD_NEGATIVE_TOP_K}, semi_end={SEMI_HARD_NEGATIVE_END}, "
        f"mix={HARD_NEGATIVE_PROBABILITY:.0%}/{SEMI_HARD_NEGATIVE_PROBABILITY:.0%}/"
        f"{RANDOM_NEGATIVE_PROBABILITY:.0%}, cache={HARD_NEGATIVE_CACHE_FILE}"
    )


# ===================== 2. Projection model =====================
class ResidualProjectionHead(nn.Module):
    def __init__(self, input_dim, bottleneck_dim, dropout, residual_scale):
        super().__init__()
        self.down = nn.Linear(input_dim, bottleneck_dim, bias=False)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, input_dim, bias=False)
        self.residual_scale = float(residual_scale)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        update = self.up(self.dropout(self.activation(self.down(inputs))))
        return inputs + (self.residual_scale * update)


def build_projection_model(
    model_dir,
    dtype,
    max_seq_len,
    bottleneck_size=PROJECTION_BOTTLENECK_SIZE,
    projection_dropout=PROJECTION_DROPOUT_RATE,
    residual_scale=PROJECTION_RESIDUAL_SCALE,
):
    model = base.build_model(
        model_dir=model_dir,
        dtype=dtype,
        train_backbone=False,
        max_seq_len=max_seq_len,
        use_gradient_checkpointing=False,
    )

    old_projection_param = next(model.projection_head.parameters())
    model.projection_head = ResidualProjectionHead(
        input_dim=model.hidden_size,
        bottleneck_dim=int(bottleneck_size),
        dropout=float(projection_dropout),
        residual_scale=float(residual_scale),
    ).to(device=old_projection_param.device, dtype=old_projection_param.dtype)
    model.projection_dim = model.hidden_size

    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.projection_head.parameters():
        param.requires_grad = True

    # Keep encoder dropout disabled even when the projection head is training.
    original_train = model.train

    def projection_only_train(mode=True):
        result = original_train(mode)
        model.encoder.eval()
        return result

    model.train = projection_only_train

    original_config_dict = model.config_dict

    def config_dict():
        config = original_config_dict()
        config.update(
            {
                "projection_type": "residual_adapter_identity_init_hardneg_infonce_only",
                "projection_bottleneck_size": int(bottleneck_size),
                "projection_dim": model.hidden_size,
                "projection_dropout_rate": float(projection_dropout),
                "projection_residual_scale": float(residual_scale),
                "infonce_temperature": float(INFONCE_TEMPERATURE),
                "hard_negative_top_k": int(HARD_NEGATIVE_TOP_K),
                "semi_hard_negative_end": int(SEMI_HARD_NEGATIVE_END),
            }
        )
        return config

    model.config_dict = config_dict

    trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
    logger.info(f"Trainable parameters: {sum(n for _, n in trainable)}")
    for name, count in trainable:
        logger.info(f"  {name}: {count}")
    return model


# ===================== 3. Candidate-library negative mining =====================
def record_key(query, instance_id):
    raw = json.dumps(
        {"instance_id": instance_id, "query": query},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def aggregate_training_records(data):
    records = {}
    for query, positive_apis, instance_id in data:
        key = record_key(query, instance_id)
        if key not in records:
            records[key] = {
                "key": key,
                "query": query,
                "instance_id": instance_id,
                "positive_apis": set(),
            }
        records[key]["positive_apis"].update(positive_apis)

    aggregated = []
    for record in records.values():
        record["positive_apis"] = sorted(record["positive_apis"])
        aggregated.append(record)
    return aggregated


def mining_metadata(model):
    return {
        "version": 2,
        "base_model_dir": model.model_dir,
        "api_lib_dir": API_LIB_DIR,
        "max_seq_len": int(model.max_seq_len),
        "hard_negative_top_k": int(HARD_NEGATIVE_TOP_K),
        "semi_hard_negative_end": int(SEMI_HARD_NEGATIVE_END),
        "random_negative_pool_size": int(RANDOM_NEGATIVE_POOL_SIZE),
        "mining_embedding": "identity_initialized_frozen_codesage",
    }


def positive_set_fingerprint(positive_apis):
    raw = json.dumps(sorted(positive_apis), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_negative_cache(expected_metadata, rebuild=False):
    if rebuild or not os.path.exists(HARD_NEGATIVE_CACHE_FILE):
        return {"metadata": expected_metadata, "entries": {}}

    try:
        with open(HARD_NEGATIVE_CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
    except Exception as exc:
        logger.warning(f"Cannot load hard-negative cache; rebuilding it: {exc}")
        return {"metadata": expected_metadata, "entries": {}}

    if cache.get("metadata") != expected_metadata:
        logger.warning("Hard-negative cache metadata changed; rebuilding it.")
        return {"metadata": expected_metadata, "entries": {}}
    if not isinstance(cache.get("entries"), dict):
        cache["entries"] = {}
    return cache


def save_negative_cache(cache):
    temp_file = HARD_NEGATIVE_CACHE_FILE + ".tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)
    os.replace(temp_file, HARD_NEGATIVE_CACHE_FILE)


def encode_for_mining(model, texts, batch_size):
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        embeddings = model.get_embedding(batch_texts, device=base.DEVICE)
        chunks.append(embeddings.detach())
    if not chunks:
        return torch.empty((0, model.projection_dim), device=base.DEVICE)
    return torch.cat(chunks, dim=0)


def mine_candidate_library_negatives(model, data, rebuild=False, encode_batch_size=MINING_ENCODE_BATCH_SIZE):
    records = aggregate_training_records(data)
    expected_metadata = mining_metadata(model)
    cache = load_negative_cache(expected_metadata, rebuild=rebuild)
    entries = cache["entries"]
    missing_records = [
        record
        for record in records
        if record["key"] not in entries
        or entries[record["key"]].get("positive_fingerprint")
        != positive_set_fingerprint(record["positive_apis"])
    ]

    logger.info(
        f"Hard-negative cache entries={len(entries)}, required={len(records)}, "
        f"missing={len(missing_records)}"
    )
    if not missing_records:
        return entries

    grouped = defaultdict(list)
    for record in missing_records:
        grouped[record["instance_id"]].append(record)

    was_training = model.training
    model.eval()
    processed_instances = 0
    with torch.no_grad():
        iterator = tqdm(grouped.items(), desc="Mining candidate-library hard negatives")
        for instance_id, instance_records in iterator:
            full_library = list(dict.fromkeys(base.load_api_lib(instance_id)))
            if not full_library:
                logger.warning(f"No candidate library for mining: {instance_id}")
                for record in instance_records:
                    entries[record["key"]] = {
                        "positive_fingerprint": positive_set_fingerprint(record["positive_apis"]),
                        "hard_indices": [],
                        "semi_hard_indices": [],
                        "random_indices": [],
                    }
                continue

            library_embeddings = encode_for_mining(model, full_library, encode_batch_size)
            for start in range(0, len(instance_records), encode_batch_size):
                batch_records = instance_records[start : start + encode_batch_size]
                query_embeddings = encode_for_mining(
                    model,
                    [record["query"] for record in batch_records],
                    encode_batch_size,
                )
                similarities = torch.matmul(query_embeddings, library_embeddings.T)
                ranked_indices = torch.argsort(similarities, dim=1, descending=True).cpu().tolist()

                for record, indices in zip(batch_records, ranked_indices):
                    positive_set = set(record["positive_apis"])
                    ranked_candidate_indices = [
                        index
                        for index in indices
                        if full_library[index] not in positive_set
                    ]

                    hard_pool = ranked_candidate_indices[:HARD_NEGATIVE_TOP_K]
                    semi_pool = ranked_candidate_indices[
                        HARD_NEGATIVE_TOP_K:SEMI_HARD_NEGATIVE_END
                    ]
                    tail = ranked_candidate_indices[SEMI_HARD_NEGATIVE_END:]
                    if not tail:
                        tail = ranked_candidate_indices[HARD_NEGATIVE_TOP_K:]
                    if not tail:
                        tail = ranked_candidate_indices

                    rng = random.Random(SEED + int(record["key"][:16], 16))
                    if len(tail) > RANDOM_NEGATIVE_POOL_SIZE:
                        random_pool = rng.sample(tail, RANDOM_NEGATIVE_POOL_SIZE)
                    else:
                        random_pool = list(tail)

                    entries[record["key"]] = {
                        "positive_fingerprint": positive_set_fingerprint(record["positive_apis"]),
                        "hard_indices": hard_pool,
                        "semi_hard_indices": semi_pool,
                        "random_indices": random_pool,
                    }

            processed_instances += 1
            iterator.set_postfix({"instances": processed_instances, "entries": len(entries)})
            if processed_instances % 10 == 0:
                save_negative_cache(cache)

            del library_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_negative_cache(cache)
    logger.info(f"Saved {len(entries)} mined-query entries to {HARD_NEGATIVE_CACHE_FILE}")
    if was_training:
        model.train()
    return entries


class CandidateHardNegativeDataset(Dataset):
    def __init__(self, data, mined_entries, deterministic=False, seed=SEED):
        self.records = aggregate_training_records(data)
        self.mined_entries = mined_entries
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.examples = []
        self.group_ids = {}
        self.unique_library_cache = {}
        skipped_without_negatives = 0

        for group_id, record in enumerate(self.records):
            pools = self.mined_entries.get(record["key"], {})
            if not any(
                pools.get(name)
                for name in ("hard_indices", "semi_hard_indices", "random_indices")
            ):
                skipped_without_negatives += 1
                continue
            self.group_ids[record["key"]] = group_id
            for positive_api in record["positive_apis"]:
                self.examples.append((record, positive_api, group_id))

        logger.info(
            f"Created {len(self.examples)} mined examples from {len(self.records)} unique queries; "
            f"skipped_without_negatives={skipped_without_negatives}, deterministic={self.deterministic}"
        )

    def __len__(self):
        return len(self.examples)

    def get_unique_library(self, instance_id):
        if instance_id not in self.unique_library_cache:
            self.unique_library_cache[instance_id] = list(
                dict.fromkeys(base.load_api_lib(instance_id))
            )
        return self.unique_library_cache[instance_id]

    def __getitem__(self, index):
        record, positive_api, group_id = self.examples[index]
        pools = self.mined_entries.get(record["key"], {})
        full_library = self.get_unique_library(record["instance_id"])
        hard_pool = pools.get("hard_indices") or []
        semi_pool = pools.get("semi_hard_indices") or []
        random_pool = pools.get("random_indices") or []

        rng = random.Random(self.seed + index) if self.deterministic else random
        draw = rng.random()
        if draw < HARD_NEGATIVE_PROBABILITY:
            preferred = hard_pool
        elif draw < HARD_NEGATIVE_PROBABILITY + SEMI_HARD_NEGATIVE_PROBABILITY:
            preferred = semi_pool
        else:
            preferred = random_pool

        fallback = hard_pool or semi_pool or random_pool
        candidates = preferred or fallback
        valid_indices = [candidate_index for candidate_index in candidates if 0 <= candidate_index < len(full_library)]
        if valid_indices:
            negative_api = full_library[rng.choice(valid_indices)]
        else:
            negative_api = positive_api

        return {
            "query_text": record["query"],
            "pos_text": positive_api,
            "neg_text": negative_api,
            "group_id": torch.tensor(group_id, dtype=torch.long),
        }


# ===================== 4. Multi-positive InfoNCE =====================
def multi_positive_infonce_loss(
    anchor_embeddings,
    positive_embeddings,
    explicit_negative_embeddings,
    group_ids,
    positive_texts,
    temperature=INFONCE_TEMPERATURE,
):
    temperature = max(float(temperature), 1e-6)
    positive_logits = torch.matmul(anchor_embeddings, positive_embeddings.T) / temperature
    explicit_negative_logits = (
        (anchor_embeddings * explicit_negative_embeddings).sum(dim=-1, keepdim=True) / temperature
    )

    group_ids = group_ids.to(anchor_embeddings.device, non_blocking=True)
    positive_mask = group_ids.unsqueeze(0) == group_ids.unsqueeze(1)

    # Identical positive documents must never become false in-batch negatives.
    same_document = torch.tensor(
        [[left == right for right in positive_texts] for left in positive_texts],
        dtype=torch.bool,
        device=anchor_embeddings.device,
    )
    positive_mask = positive_mask | same_document

    mask_value = torch.finfo(positive_logits.dtype).min
    positive_numerator = torch.logsumexp(
        positive_logits.masked_fill(~positive_mask, mask_value),
        dim=1,
    )
    all_logits = torch.cat([positive_logits, explicit_negative_logits], dim=1)
    denominator = torch.logsumexp(all_logits, dim=1)
    return (denominator - positive_numerator).mean()


def compute_infonce_loss(model, batch):
    anchor_embeddings = model.get_embedding(batch["query_text"], device=base.DEVICE)
    positive_embeddings = model.get_embedding(batch["pos_text"], device=base.DEVICE)
    negative_embeddings = model.get_embedding(batch["neg_text"], device=base.DEVICE)

    return multi_positive_infonce_loss(
        anchor_embeddings=anchor_embeddings,
        positive_embeddings=positive_embeddings,
        explicit_negative_embeddings=negative_embeddings,
        group_ids=batch["group_id"],
        positive_texts=batch["pos_text"],
    )


# ===================== 5. Training/artifacts =====================
def save_training_artifacts(metrics, best_epoch, best_mrr):
    if plt is None:
        logger.warning(
            "matplotlib is unavailable; skip training plot. "
            f"Import error: {MATPLOTLIB_IMPORT_ERROR}"
        )
        metrics_file = os.path.join(OUTPUT_DIR, "train_metrics.json")
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        summary = {
            "epochs_trained": len(metrics["train_loss"]),
            "best_val_mrr_epoch": best_epoch,
            "best_val_mrr": best_mrr,
            "final_train_loss": metrics["train_loss"][-1] if metrics["train_loss"] else None,
            "final_val_loss": metrics["val_loss"][-1] if metrics["val_loss"] else None,
            "hard_negative_cache": HARD_NEGATIVE_CACHE_FILE,
            "plot_skipped": True,
            "plot_skip_reason": MATPLOTLIB_IMPORT_ERROR,
        }
        with open(os.path.join(OUTPUT_DIR, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info(f"Training metrics saved to {metrics_file}")
        return

    epochs = np.arange(1, len(metrics["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(metrics["step_loss"], color="steelblue", alpha=0.55, linewidth=0.7)
    ax1.set_title("Training Step Loss")
    ax1.set_xlabel("Micro-batches")
    ax1.set_ylabel("InfoNCE Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, metrics["train_loss"], marker="o", label="Train InfoNCE")
    ax2.plot(epochs, metrics["val_loss"], marker="s", label="Val InfoNCE")
    ax2.set_title("InfoNCE Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    eval_epochs = [i + 1 for i, value in enumerate(metrics["val_full_mrr"]) if value is not None]
    eval_mrr = [value for value in metrics["val_full_mrr"] if value is not None]
    eval_recall5 = [value for value in metrics["val_full_recall_at_5"] if value is not None]
    ax3.plot(eval_epochs, eval_mrr, marker="s", color="purple")
    ax3.set_title("Validation Full-library MRR")
    ax3.set_xlabel("Epoch")
    ax3.grid(True, alpha=0.3)

    ax4.plot(eval_epochs, eval_recall5, marker="s", color="teal")
    ax4.set_title("Validation Full-library Recall@5")
    ax4.set_xlabel("Epoch")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_FILE, dpi=300, bbox_inches="tight")
    plt.close(fig)

    metrics_file = os.path.join(OUTPUT_DIR, "train_metrics.json")
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    summary = {
        "epochs_trained": len(metrics["train_loss"]),
        "best_val_mrr_epoch": best_epoch,
        "best_val_mrr": best_mrr,
        "final_train_loss": metrics["train_loss"][-1] if metrics["train_loss"] else None,
        "final_val_loss": metrics["val_loss"][-1] if metrics["val_loss"] else None,
        "hard_negative_cache": HARD_NEGATIVE_CACHE_FILE,
    }
    with open(os.path.join(OUTPUT_DIR, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info(f"Training plot saved to {PLOT_FILE}")
    logger.info(f"Training metrics saved to {metrics_file}")


def train_model(args):
    global LOCAL_MODEL_DIR, BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS, EPOCHS
    global LEARNING_RATE, FULL_EVAL_EVERY, MINING_ENCODE_BATCH_SIZE

    LOCAL_MODEL_DIR = args.model_dir
    BATCH_SIZE = int(args.batch_size)
    GRADIENT_ACCUMULATION_STEPS = int(args.grad_accum_steps)
    EPOCHS = int(args.epochs)
    LEARNING_RATE = float(args.learning_rate)
    FULL_EVAL_EVERY = int(args.full_eval_every)
    MINING_ENCODE_BATCH_SIZE = int(args.mining_batch_size)

    configure_base_module()
    set_seed(SEED)

    model = build_projection_model(
        model_dir=LOCAL_MODEL_DIR,
        dtype=args.dtype,
        max_seq_len=args.max_seq_len,
    )
    logger.info(f"Loaded frozen CodeSage on {base.DEVICE}")

    all_train_data = base.load_train_data()
    train_data, val_data = base.split_train_val_data(
        all_train_data,
        base.VALIDATION_RATIO,
        base.SEED,
    )
    mined_entries = mine_candidate_library_negatives(
        model=model,
        data=train_data + val_data,
        rebuild=args.rebuild_hard_negative_cache,
        encode_batch_size=MINING_ENCODE_BATCH_SIZE,
    )

    train_dataset = CandidateHardNegativeDataset(train_data, mined_entries, deterministic=False)
    val_dataset = CandidateHardNegativeDataset(val_data, mined_entries, deterministic=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    optimizer_steps_per_epoch = max(
        1,
        int(np.ceil(len(train_loader) / GRADIENT_ACCUMULATION_STEPS)),
    )
    total_steps = optimizer_steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = base.get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(base.USE_AMP and base.DEVICE.type == "cuda"))

    metrics = {
        "step_loss": [],
        "train_loss": [],
        "val_loss": [],
        "val_full_mrr": [],
        "val_full_recall_at_5": [],
        "epoch_time": [],
    }
    best_mrr = float("-inf")
    best_epoch = None
    last_full_eval_mrr = None
    full_eval_without_improvement = 0
    last_epoch = 0

    for epoch in range(EPOCHS):
        last_epoch = epoch + 1
        epoch_start = datetime.now()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_losses = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        for step, batch in enumerate(pbar):
            with torch.cuda.amp.autocast(enabled=(base.USE_AMP and base.DEVICE.type == "cuda")):
                loss = compute_infonce_loss(model, batch)
                scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            should_step = (
                (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
                or (step + 1) == len(train_loader)
            )
            if should_step:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            loss_value = float(loss.item())
            train_losses.append(loss_value)
            metrics["step_loss"].append(loss_value)
            pbar.set_postfix(
                {
                    "infonce": f"{loss_value:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.6f}",
                }
            )

        train_loss = float(np.mean(train_losses)) if train_losses else 0.0
        metrics["train_loss"].append(train_loss)

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Val InfoNCE"):
                with torch.cuda.amp.autocast(enabled=(base.USE_AMP and base.DEVICE.type == "cuda")):
                    loss = compute_infonce_loss(model, batch)
                val_losses.append(float(loss.item()))

        val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        metrics["val_loss"].append(val_loss)

        do_full_eval = ((epoch + 1) % FULL_EVAL_EVERY == 0) or (epoch + 1 == EPOCHS)
        val_mrr = None
        val_recall = None
        if do_full_eval:
            logger.info(f"Evaluating full-library validation at epoch {epoch + 1}")
            (
                val_mrr,
                val_recall,
                val_processed,
                val_failed,
                val_unevaluable,
                _,
            ) = base.evaluate_full_library(
                model=model,
                eval_data=base.get_val_subset(val_data, base.VALIDATION_SUBSET_SIZE),
                device=base.DEVICE,
                k_values=base.TOP_K_VALUES,
                desc=f"Epoch {epoch + 1} - Val full library",
                encode_batch_size=max(1, BATCH_SIZE),
            )
            logger.info(
                f"Val processed={val_processed}, failed={val_failed}, unevaluable={val_unevaluable}"
            )
            last_full_eval_mrr = float(val_mrr)

            if val_mrr > best_mrr + MIN_MRR_DELTA:
                best_mrr = float(val_mrr)
                best_epoch = epoch + 1
                full_eval_without_improvement = 0
                base.save_model(
                    model=model,
                    optimizer=optimizer,
                    save_dir=BEST_MODEL_DIR,
                    epoch=best_epoch,
                    train_loss=train_loss,
                    val_mrr=best_mrr,
                    extra_config={
                        "selection_metric": "val_full_mrr",
                        "best_val_mrr": best_mrr,
                        "best_val_recall": {k: float(val_recall[k]) for k in base.TOP_K_VALUES},
                    },
                )
                logger.info(f"Best validation MRR improved to {best_mrr:.4f} at epoch {best_epoch}")
            else:
                full_eval_without_improvement += 1
                logger.info(
                    f"No MRR improvement for {full_eval_without_improvement}/"
                    f"{PATIENCE_FULL_EVALS} full evaluations"
                )

        metrics["val_full_mrr"].append(float(val_mrr) if val_mrr is not None else None)
        metrics["val_full_recall_at_5"].append(
            float(val_recall[5]) if val_recall is not None else None
        )
        epoch_time = (datetime.now() - epoch_start).total_seconds()
        metrics["epoch_time"].append(epoch_time)

        logger.info("=" * 70)
        logger.info(f"Epoch {epoch + 1} Summary")
        logger.info(f"Train InfoNCE: {train_loss:.4f}")
        logger.info(f"Val InfoNCE: {val_loss:.4f}")
        if val_mrr is not None:
            logger.info(f"Val full-library MRR: {val_mrr:.4f}")
            logger.info(f"Val full-library Recall@5: {val_recall[5]:.4f}")
        else:
            logger.info("Val full-library metrics: not evaluated this epoch")
        logger.info(f"Time: {epoch_time:.2f}s")
        logger.info("=" * 70)

        if do_full_eval and full_eval_without_improvement >= PATIENCE_FULL_EVALS:
            logger.info("Early stopping: validation MRR did not improve.")
            break

    base.save_model(
        model=model,
        optimizer=optimizer,
        save_dir=FINAL_MODEL_DIR,
        epoch=last_epoch,
        train_loss=metrics["train_loss"][-1] if metrics["train_loss"] else None,
        val_mrr=last_full_eval_mrr,
        extra_config={
            "selection_metric": "val_full_mrr",
            "best_val_mrr": best_mrr if best_mrr != float("-inf") else None,
            "best_val_mrr_epoch": best_epoch,
        },
    )
    save_training_artifacts(
        metrics=metrics,
        best_epoch=best_epoch,
        best_mrr=best_mrr if best_mrr != float("-inf") else None,
    )
    return model, metrics


# ===================== 6. Saved-model test =====================
def resolve_model_path(model_path):
    if model_path is None:
        return BEST_MODEL_DIR
    normalized = str(model_path).strip().lower()
    if normalized in {"best", "best_model"}:
        return BEST_MODEL_DIR
    if normalized in {"final", "final_model"}:
        return FINAL_MODEL_DIR
    return model_path


def load_saved_projection_model(model_path, dtype):
    resolved_path = resolve_model_path(model_path)
    config_file = os.path.join(resolved_path, "triplet_config.json")
    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    model = build_projection_model(
        model_dir=config.get("base_model_dir", LOCAL_MODEL_DIR),
        dtype=dtype,
        max_seq_len=int(config.get("max_seq_len", base.MAX_SEQ_LEN)),
        bottleneck_size=int(config.get("projection_bottleneck_size", PROJECTION_BOTTLENECK_SIZE)),
        projection_dropout=float(config.get("projection_dropout_rate", PROJECTION_DROPOUT_RATE)),
        residual_scale=float(config.get("projection_residual_scale", PROJECTION_RESIDUAL_SCALE)),
    )
    state_file = os.path.join(resolved_path, "pytorch_model.bin")
    model.load_state_dict(torch.load(state_file, map_location=base.DEVICE))
    model.eval()
    logger.info(f"Loaded saved hard-negative InfoNCE model from {state_file}")
    return model, resolved_path


def test_saved_model(args):
    configure_base_module()
    model, resolved_path = load_saved_projection_model(args.model_path, dtype=args.dtype)
    return base.run_test_evaluation(model, resolved_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Frozen CodeSage projection with candidate-library hard negatives and InfoNCE only."
    )
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--base-module", required=True, help="Path to trainAndtest_single_codesage_by_instance_recall_nompl.py")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--api-lib-dir", required=True)
    parser.add_argument("--test-data", required=True)
    parser.add_argument("--real-api", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", default="best_model")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-accum-steps", type=int, default=GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--full-eval-every", type=int, default=FULL_EVAL_EVERY)
    parser.add_argument("--mining-batch-size", type=int, default=MINING_ENCODE_BATCH_SIZE)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--rebuild-hard-negative-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    configure_runtime(cli_args)
    if cli_args.mode == "train":
        train_model(cli_args)
    else:
        test_saved_model(cli_args)
