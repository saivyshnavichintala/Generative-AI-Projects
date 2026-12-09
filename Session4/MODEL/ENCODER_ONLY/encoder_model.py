
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer


# --------------------------------------------------
# 1. Project paths and imports
# --------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = MODEL_DIR.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from MODEL.COMPONENTS.encoder_block import TransformerEncoderBlock


# --------------------------------------------------
# 2. Encoder-Only Transformer Model
# --------------------------------------------------

class EncoderOnlyTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=1179,
        dropout_rate=0.1
    ):

        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model
        )

        self.embedding_dropout = nn.Dropout(dropout_rate)

        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout_rate=dropout_rate
            )
            for _ in range(num_layers)
        ])

    def forward(self, input_ids, padding_mask=None):

        batch_size, seq_len = input_ids.shape

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum {self.max_seq_len}"
            )

        position_ids = torch.arange(
            seq_len,
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        token_embeddings = self.token_embedding(input_ids)

        position_embeddings = self.position_embedding(position_ids)

        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        if padding_mask is None:
            padding_mask = torch.ones_like(input_ids)

        all_attention_weights = []

        for encoder_block in self.encoder_blocks:

            x, attention_weights = encoder_block(
                x,
                padding_mask
            )

            all_attention_weights.append(attention_weights)

        return x, all_attention_weights


# --------------------------------------------------
# 3. Extract Story Text
# --------------------------------------------------

def extract_story(record):

    if isinstance(record, dict):

        for key in ["text", "story", "content", "story_text"]:

            if key in record and isinstance(record[key], str):
                return record[key]

        raise ValueError(
            "Story text not found. Available keys: "
            + str(list(record.keys()))
        )

    if isinstance(record, str):
        return record

    raise ValueError("Unsupported story record format.")


# --------------------------------------------------
# 4. Load Test Stories
# --------------------------------------------------

def load_test_stories(data_file, number_of_stories=2):

    stories = []

    with open(data_file, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = line.strip()

            story = extract_story(record)

            if story.strip():
                stories.append(story)

            if len(stories) == number_of_stories:
                break

    if len(stories) < number_of_stories:
        raise ValueError(
            f"Only {len(stories)} valid stories found."
        )

    return stories


# --------------------------------------------------
# 5. Prepare Input IDs
# --------------------------------------------------

def prepare_input_ids(stories, tokenizer, max_seq_len):

    pad_id = tokenizer.token_to_id("[PAD]")
    bos_id = tokenizer.token_to_id("[BOS]")
    eos_id = tokenizer.token_to_id("[EOS]")

    if None in (pad_id, bos_id, eos_id):
        raise ValueError(
            "Tokenizer must contain [PAD], [BOS], [EOS]."
        )

    encoded_stories = []

    for story in stories:

        token_ids = tokenizer.encode(story).ids

        token_ids = token_ids[:max_seq_len - 2]

        token_ids = [bos_id] + token_ids + [eos_id]

        encoded_stories.append(token_ids)

    batch_max_len = max(len(ids) for ids in encoded_stories)

    input_ids = torch.full(
        (len(encoded_stories), batch_max_len),
        pad_id,
        dtype=torch.long
    )

    for i, ids in enumerate(encoded_stories):

        input_ids[i, :len(ids)] = torch.tensor(
            ids,
            dtype=torch.long
        )

    padding_mask = (input_ids != pad_id).long()

    return input_ids, padding_mask


# --------------------------------------------------
# 6. Encoder Model Test
# --------------------------------------------------

if __name__ == "__main__":

    TOKENIZER_FILE = (
        MODEL_DIR / "TOKENIZATION" /
        "output" / "bpe_tokenizer.json"
    )

    TRAIN_FILE = MODEL_DIR / "DATA" / "train.jsonl"

    if not TOKENIZER_FILE.exists():
        raise FileNotFoundError(TOKENIZER_FILE)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    vocab_size = tokenizer.get_vocab_size()

    print("Vocabulary Size:", vocab_size)

    stories = load_test_stories(
        TRAIN_FILE,
        number_of_stories=2
    )

    print("Number of stories loaded:", len(stories))

    for i, story in enumerate(stories):
        print(f"\nStory {i + 1}:")
        print(story[:200])

    max_seq_len = 256

    input_ids, padding_mask = prepare_input_ids(
        stories,
        tokenizer,
        max_seq_len
    )

    model = EncoderOnlyTransformer(
        vocab_size=vocab_size,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_layers=2,
        max_seq_len=max_seq_len,
        dropout_rate=0.1
    )

    model.eval()

    with torch.no_grad():

        output, attention_weights = model(
            input_ids,
            padding_mask
        )

    print("\n----- ENCODER MODEL TEST -----")
    print("Input IDs Shape:", input_ids.shape)
    print("Padding Mask Shape:", padding_mask.shape)
    print("Encoder Output Shape:", output.shape)
    print("Number of Encoder Blocks:", len(attention_weights))
    print("Attention Weights Shape:", attention_weights[0].shape)

    print(
        "Total Trainable Parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )

    print("\nEncoder Model Test Completed Successfully!")
