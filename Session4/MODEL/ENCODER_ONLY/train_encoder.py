
import sys
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer


# --------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from MODEL.ENCODER_ONLY.encoder_model import EncoderOnlyTransformer
from MODEL.ENCODER_ONLY.mlm_head import MLMHead
from MODEL.ENCODER_ONLY.mlm_dataset import MLMDataset, MLMCollator


MODEL_DIR = PROJECT_DIR / "MODEL"

TOKENIZER_FILE = (
    MODEL_DIR / "TOKENIZATION" /
    "output" / "bpe_tokenizer.json"
)

TRAIN_FILE = (
    MODEL_DIR / "TOKENIZATION" /
    "output" / "tokenized_data.jsonl"
)

VALIDATION_RAW_FILE = (
    MODEL_DIR / "DATA" / "validation.jsonl"
)

VALIDATION_TOKENIZED_FILE = (
    MODEL_DIR / "TOKENIZATION" /
    "output" / "validation_tokenized_data.jsonl"
)

CHECKPOINT_DIR = (
    MODEL_DIR / "ENCODER_ONLY" / "checkpoints"
)

CHECKPOINT_FILE = (
    CHECKPOINT_DIR / "best_encoder_mlm.pt"
)

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. TRAINING CONFIGURATION
# --------------------------------------------------

MAX_SEQ_LEN = 1179

BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 0.0001

D_MODEL = 128
NUM_HEADS = 4
D_FF = 512
NUM_LAYERS = 2
DROPOUT_RATE = 0.1

MASK_PROBABILITY = 0.15

RANDOM_SEED = 42


# --------------------------------------------------
# 3. SET RANDOM SEEDS
# --------------------------------------------------

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# --------------------------------------------------
# 4. DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training Device:", device)


# --------------------------------------------------
# 5. CHECK REQUIRED FILES
# --------------------------------------------------

for file_path in [TOKENIZER_FILE, TRAIN_FILE, VALIDATION_RAW_FILE]:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )


# --------------------------------------------------
# 6. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

vocab_size = tokenizer.get_vocab_size()

pad_token_id = tokenizer.token_to_id("[PAD]")

required_tokens = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]"]

for token in required_tokens:

    if tokenizer.token_to_id(token) is None:
        raise ValueError(
            f"Required token {token} not found in tokenizer."
        )

print("Vocabulary Size:", vocab_size)
print("Maximum Sequence Length:", MAX_SEQ_LEN)


# --------------------------------------------------
# 7. CREATE TOKENIZED VALIDATION DATA
# --------------------------------------------------

def extract_validation_story(record):

    if isinstance(record, dict):

        for key in ["text", "story", "content", "story_text"]:

            if key in record and isinstance(record[key], str):
                return record[key]

        raise ValueError(
            "Validation record does not contain story text. "
            f"Available keys: {list(record.keys())}"
        )

    if isinstance(record, str):
        return record

    raise ValueError("Unsupported validation record format.")


def create_validation_data():

    VALIDATION_TOKENIZED_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    count = 0

    with open(
        VALIDATION_RAW_FILE,
        "r",
        encoding="utf-8"
    ) as input_file, open(
        VALIDATION_TOKENIZED_FILE,
        "w",
        encoding="utf-8"
    ) as output_file:

        for line in input_file:

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = line.strip()

            story = extract_validation_story(record)

            if not story.strip():
                continue

            encoding = tokenizer.encode(story)

            tokenized_record = {
                "tokens": encoding.tokens,
                "token_ids": encoding.ids
            }

            output_file.write(
                json.dumps(
                    tokenized_record,
                    ensure_ascii=False
                ) + "\n"
            )

            count += 1

    if count == 0:
        raise ValueError("No validation stories were tokenized.")

    print("Validation data tokenized successfully!")
    print("Validation stories created:", count)


create_validation_data()


# --------------------------------------------------
# 8. LOAD DATASETS
# --------------------------------------------------

train_dataset = MLMDataset(
    data_file=str(TRAIN_FILE),
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROBABILITY
)

validation_dataset = MLMDataset(
    data_file=str(VALIDATION_TOKENIZED_FILE),
    tokenizer=tokenizer,
    max_seq_len=MAX_SEQ_LEN,
    mask_probability=MASK_PROBABILITY
)

print("Training Stories:", len(train_dataset))
print("Validation Stories:", len(validation_dataset))


# --------------------------------------------------
# 9. DATA LOADERS
# --------------------------------------------------

collator = MLMCollator(
    pad_token_id=pad_token_id
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collator,
    num_workers=0
)


# --------------------------------------------------
# 10. INITIALIZE MODEL
# --------------------------------------------------

encoder = EncoderOnlyTransformer(
    vocab_size=vocab_size,
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    d_ff=D_FF,
    num_layers=NUM_LAYERS,
    max_seq_len=MAX_SEQ_LEN,
    dropout_rate=DROPOUT_RATE
).to(device)

mlm_head = MLMHead(
    d_model=D_MODEL,
    vocab_size=vocab_size
).to(device)

print("\nEncoder and MLM Head initialized.")


# --------------------------------------------------
# 11. LOSS AND OPTIMIZER
# --------------------------------------------------

criterion = nn.CrossEntropyLoss(
    ignore_index=-100,
    reduction="sum"
)

optimizer = torch.optim.AdamW(
    list(encoder.parameters()) +
    list(mlm_head.parameters()),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# 12. VALIDATION FUNCTION
# --------------------------------------------------

def validate():

    encoder.eval()
    mlm_head.eval()

    total_loss = 0.0
    total_masked_tokens = 0

    # Reset random masking for repeatable validation
    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    with torch.no_grad():

        for batch in validation_loader:

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            encoder_output, _ = encoder(
                input_ids,
                attention_mask
            )

            logits = mlm_head(encoder_output)

            loss = criterion(
                logits.reshape(-1, vocab_size),
                labels.reshape(-1)
            )

            masked_count = (labels != -100).sum().item()

            total_loss += loss.item()
            total_masked_tokens += masked_count

    if total_masked_tokens == 0:
        raise ValueError("No masked tokens in validation dataset.")

    return total_loss / total_masked_tokens


# --------------------------------------------------
# 13. TRAINING LOOP
# --------------------------------------------------

best_validation_loss = float("inf")

for epoch in range(EPOCHS):

    encoder.train()
    mlm_head.train()

    total_loss = 0.0
    total_masked_tokens = 0

    print(f"\nStarting Epoch {epoch + 1}/{EPOCHS}")

    for step, batch in enumerate(train_loader):

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        masked_count = (labels != -100).sum().item()

        if masked_count == 0:
            continue

        optimizer.zero_grad()

        encoder_output, _ = encoder(
            input_ids,
            attention_mask
        )

        logits = mlm_head(encoder_output)

        loss = criterion(
            logits.reshape(-1, vocab_size),
            labels.reshape(-1)
        )

        normalized_loss = loss / masked_count

        normalized_loss.backward()

        optimizer.step()

        total_loss += loss.item()
        total_masked_tokens += masked_count

        if (step + 1) % 100 == 0:

            print(
                f"Epoch {epoch + 1} | "
                f"Step {step + 1}/{len(train_loader)} | "
                f"Loss: {normalized_loss.item():.4f}"
            )

    if total_masked_tokens == 0:
        raise ValueError("No training tokens were masked.")

    train_loss = total_loss / total_masked_tokens

    validation_loss = validate()

    print(f"\nEpoch {epoch + 1} Results")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {validation_loss:.4f}")

    # Save best checkpoint
    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "encoder_state_dict": encoder.state_dict(),
                "mlm_head_state_dict": mlm_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
                "config": {
                    "vocab_size": vocab_size,
                    "max_seq_len": MAX_SEQ_LEN,
                    "d_model": D_MODEL,
                    "num_heads": NUM_HEADS,
                    "d_ff": D_FF,
                    "num_layers": NUM_LAYERS,
                    "dropout_rate": DROPOUT_RATE
                }
            },
            CHECKPOINT_FILE
        )

        print("\nBest checkpoint saved:")
        print(CHECKPOINT_FILE)


print("\nEncoder MLM Training Completed!")
print("Best Validation Loss:", best_validation_loss)
