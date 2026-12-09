
import sys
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

VALIDATION_FILE = (
    MODEL_DIR / "TOKENIZATION" /
    "output" / "validation_tokenized_data.jsonl"
)

CHECKPOINT_FILE = (
    MODEL_DIR / "ENCODER_ONLY" /
    "checkpoints" / "best_encoder_mlm.pt"
)


# --------------------------------------------------
# 2. CHECK FILES
# --------------------------------------------------

for file_path in [
    TOKENIZER_FILE,
    VALIDATION_FILE,
    CHECKPOINT_FILE
]:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}\n"
            "Run train_encoder.py first."
        )


# --------------------------------------------------
# 3. DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------------------------
# 4. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

vocab_size = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")

print("Tokenizer loaded.")
print("Vocabulary Size:", vocab_size)


# --------------------------------------------------
# 5. LOAD CHECKPOINT
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=device,
    weights_only=False
)

config = checkpoint["config"]

if config["vocab_size"] != vocab_size:
    raise ValueError(
        "Checkpoint vocabulary size does not match tokenizer."
    )

print("Checkpoint loaded.")
print("Epoch:", checkpoint["epoch"])
print("Training validation loss:", checkpoint["validation_loss"])


# --------------------------------------------------
# 6. CREATE VALIDATION DATASET
# --------------------------------------------------

validation_dataset = MLMDataset(
    data_file=str(VALIDATION_FILE),
    tokenizer=tokenizer,
    max_seq_len=config["max_seq_len"],
    mask_probability=0.15
)

collator = MLMCollator(
    pad_token_id=PAD_ID
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=collator,
    num_workers=0
)

print("Validation Stories:", len(validation_dataset))


# --------------------------------------------------
# 7. INITIALIZE MODELS
# --------------------------------------------------

encoder = EncoderOnlyTransformer(
    vocab_size=config["vocab_size"],
    d_model=config["d_model"],
    num_heads=config["num_heads"],
    d_ff=config["d_ff"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"],
    dropout_rate=config["dropout_rate"]
).to(device)

mlm_head = MLMHead(
    d_model=config["d_model"],
    vocab_size=config["vocab_size"]
).to(device)


# --------------------------------------------------
# 8. LOAD TRAINED WEIGHTS
# --------------------------------------------------

encoder.load_state_dict(
    checkpoint["encoder_state_dict"]
)

mlm_head.load_state_dict(
    checkpoint["mlm_head_state_dict"]
)

encoder.eval()
mlm_head.eval()

print("Trained Encoder loaded successfully.")
print("Trained MLM Head loaded successfully.")


# --------------------------------------------------
# 9. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate():

    random.seed(42)
    torch.manual_seed(42)

    total_loss = 0.0
    total_masked_tokens = 0

    correct_top1 = 0
    correct_top5 = 0

    criterion = nn.CrossEntropyLoss(
        ignore_index=-100,
        reduction="sum"
    )

    with torch.no_grad():

        for step, batch in enumerate(validation_loader):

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

            total_loss += loss.item()

            masked_positions = labels != -100

            masked_logits = logits[masked_positions]
            masked_labels = labels[masked_positions]

            num_masked = masked_labels.numel()

            if num_masked > 0:

                total_masked_tokens += num_masked

                top1_predictions = masked_logits.argmax(dim=-1)

                correct_top1 += (
                    top1_predictions == masked_labels
                ).sum().item()

                top5_predictions = torch.topk(
                    masked_logits,
                    k=min(5, vocab_size),
                    dim=-1
                ).indices

                correct_top5 += (
                    top5_predictions == masked_labels.unsqueeze(1)
                ).any(dim=1).sum().item()

            if (step + 1) % 100 == 0:

                print(
                    f"Evaluated batches: "
                    f"{step + 1}/{len(validation_loader)}"
                )

    if total_masked_tokens == 0:
        raise ValueError("No masked tokens found.")

    validation_loss = total_loss / total_masked_tokens

    top1_accuracy = (
        correct_top1 / total_masked_tokens
    ) * 100

    top5_accuracy = (
        correct_top5 / total_masked_tokens
    ) * 100

    print("\n========== VALIDATION RESULTS ==========")

    print("Total masked tokens:", total_masked_tokens)

    print(f"Validation Loss: {validation_loss:.4f}")

    print(f"Top-1 Accuracy: {top1_accuracy:.2f}%")

    print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")

    print("========================================")


# --------------------------------------------------
# 10. RUN EVALUATION
# --------------------------------------------------

if __name__ == "__main__":

    evaluate()
