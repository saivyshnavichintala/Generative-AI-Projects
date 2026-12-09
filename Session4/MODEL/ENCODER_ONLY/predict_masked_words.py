
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer


# --------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from MODEL.ENCODER_ONLY.encoder_model import EncoderOnlyTransformer
from MODEL.ENCODER_ONLY.mlm_head import MLMHead


MODEL_DIR = PROJECT_DIR / "MODEL"

TOKENIZER_FILE = (
    MODEL_DIR / "TOKENIZATION" /
    "output" / "bpe_tokenizer.json"
)

CHECKPOINT_FILE = (
    MODEL_DIR / "ENCODER_ONLY" /
    "checkpoints" / "best_encoder_mlm.pt"
)


# --------------------------------------------------
# 2. DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------------------------
# 3. CHECK FILES
# --------------------------------------------------

for file_path in [TOKENIZER_FILE, CHECKPOINT_FILE]:

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}\n"
            "Train the model first."
        )


# --------------------------------------------------
# 4. LOAD TOKENIZER
# --------------------------------------------------

tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

vocab_size = tokenizer.get_vocab_size()

PAD_ID = tokenizer.token_to_id("[PAD]")
UNK_ID = tokenizer.token_to_id("[UNK]")
BOS_ID = tokenizer.token_to_id("[BOS]")
EOS_ID = tokenizer.token_to_id("[EOS]")
MASK_ID = tokenizer.token_to_id("[MASK]")

special_token_ids = {
    PAD_ID,
    UNK_ID,
    BOS_ID,
    EOS_ID,
    MASK_ID
}

if None in special_token_ids:
    raise ValueError("Tokenizer is missing required special tokens.")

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
        "Checkpoint and tokenizer vocabulary sizes do not match."
    )


# --------------------------------------------------
# 6. INITIALIZE ENCODER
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


# --------------------------------------------------
# 7. INITIALIZE MLM HEAD
# --------------------------------------------------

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
# 9. PREDICT MASKED WORDS
# --------------------------------------------------

def predict_masked_words(sentence, top_k=5):

    if sentence.count("[MASK]") != 1:
        raise ValueError(
            "Please provide exactly one [MASK] token."
        )

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    left_text, right_text = sentence.split("[MASK]")

    left_encoding = tokenizer.encode(left_text)
    right_encoding = tokenizer.encode(right_text)

    left_ids = left_encoding.ids
    right_ids = right_encoding.ids

    input_ids = (
        [BOS_ID]
        + left_ids
        + [MASK_ID]
        + right_ids
        + [EOS_ID]
    )

    mask_position = len(left_ids) + 1

    if len(input_ids) > config["max_seq_len"]:
        raise ValueError(
            "Input sentence exceeds maximum sequence length."
        )

    print("\nTokenization Details:")
    print("Left tokens:", left_encoding.tokens)
    print("Right tokens:", right_encoding.tokens)
    print("Input IDs:", input_ids)
    print("MASK ID:", MASK_ID)
    print("MASK position:", mask_position)

    input_tensor = torch.tensor(
        [input_ids],
        dtype=torch.long
    ).to(device)

    attention_mask = torch.ones_like(input_tensor)

    # Model inference
    with torch.no_grad():

        encoder_output, _ = encoder(
            input_tensor,
            attention_mask
        )

        logits = mlm_head(encoder_output)

        mask_logits = logits[0, mask_position].clone()

        for token_id in special_token_ids:
            mask_logits[token_id] = float("-inf")

        probabilities = torch.softmax(
            mask_logits,
            dim=-1
        )

        valid_token_count = vocab_size - len(special_token_ids)

        selected_top_k = min(top_k, valid_token_count)

        top_probabilities, top_token_ids = torch.topk(
            probabilities,
            selected_top_k
        )

    print("\nInput Sentence:")
    print(sentence)

    print("\nTop Predictions:")

    for rank, (token_id, probability) in enumerate(
        zip(
            top_token_ids.tolist(),
            top_probabilities.tolist()
        ),
        start=1
    ):

        predicted_token = tokenizer.decode([token_id])

        print(
            f"{rank}. {predicted_token} "
            f"(Probability: {probability:.4f})"
        )


# --------------------------------------------------
# 10. TEST THE TRAINED MODEL
# --------------------------------------------------

if __name__ == "__main__":

    test_sentence = "The little girl went to the [MASK]."

    predict_masked_words(
        test_sentence,
        top_k=5
    )
