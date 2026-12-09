
import json
import random

import torch
from torch.utils.data import Dataset


# --------------------------------------------------
# 1. MLM Dataset
# --------------------------------------------------

class MLMDataset(Dataset):

    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_len=1179,
        mask_probability=0.15
    ):

        self.max_seq_len = max_seq_len
        self.mask_probability = mask_probability

        self.pad_id = tokenizer.token_to_id("[PAD]")
        self.unk_id = tokenizer.token_to_id("[UNK]")
        self.bos_id = tokenizer.token_to_id("[BOS]")
        self.eos_id = tokenizer.token_to_id("[EOS]")
        self.mask_id = tokenizer.token_to_id("[MASK]")

        required_tokens = {
            "[PAD]": self.pad_id,
            "[UNK]": self.unk_id,
            "[BOS]": self.bos_id,
            "[EOS]": self.eos_id,
            "[MASK]": self.mask_id
        }

        missing = [
            token for token, token_id in required_tokens.items()
            if token_id is None
        ]

        if missing:
            raise ValueError(
                f"Missing special tokens: {missing}"
            )

        self.special_token_ids = {
            self.pad_id,
            self.unk_id,
            self.bos_id,
            self.eos_id,
            self.mask_id
        }

        vocab_size = tokenizer.get_vocab_size()

        self.regular_token_ids = [
            token_id
            for token_id in range(vocab_size)
            if token_id not in self.special_token_ids
        ]

        if not self.regular_token_ids:
            raise ValueError("No regular vocabulary tokens found.")

        self.stories = []

        with open(data_file, "r", encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                record = json.loads(line)

                if "token_ids" not in record:
                    raise ValueError(
                        "Each JSONL record must contain 'token_ids'."
                    )

                token_ids = record["token_ids"]

                # Reserve space for BOS and EOS
                token_ids = token_ids[:max_seq_len - 2]

                if token_ids:
                    self.stories.append(token_ids)

        if not self.stories:
            raise ValueError("No valid tokenized stories found.")

        print(
            "Total pre-tokenized stories loaded:",
            len(self.stories)
        )

    def __len__(self):
        return len(self.stories)

    # --------------------------------------------------
    # 2. Apply MLM Masking
    # --------------------------------------------------

    def __getitem__(self, index):

        token_ids = self.stories[index]

        token_ids = (
            [self.bos_id]
            + token_ids
            + [self.eos_id]
        )

        input_ids = token_ids.copy()

        labels = [-100] * len(token_ids)

        candidate_positions = [
            i
            for i, token_id in enumerate(token_ids)
            if token_id not in self.special_token_ids
        ]

        if candidate_positions:

            num_to_mask = max(
                1,
                round(
                    len(candidate_positions) * self.mask_probability
                )
            )

            num_to_mask = min(
                num_to_mask,
                len(candidate_positions)
            )

            masked_positions = random.sample(
                candidate_positions,
                num_to_mask
            )

            for position in masked_positions:

                original_token = token_ids[position]

                labels[position] = original_token

                probability = random.random()

                if probability < 0.80:

                    input_ids[position] = self.mask_id

                elif probability < 0.90:

                    input_ids[position] = random.choice(
                        self.regular_token_ids
                    )

                else:

                    input_ids[position] = original_token

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }


# --------------------------------------------------
# 3. MLM Collator
# --------------------------------------------------

class MLMCollator:

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):

        max_len = max(
            len(item["input_ids"])
            for item in batch
        )

        batch_size = len(batch)

        input_ids = torch.full(
            (batch_size, max_len),
            self.pad_token_id,
            dtype=torch.long
        )

        labels = torch.full(
            (batch_size, max_len),
            -100,
            dtype=torch.long
        )

        attention_mask = torch.zeros(
            (batch_size, max_len),
            dtype=torch.long
        )

        for i, item in enumerate(batch):

            seq_len = len(item["input_ids"])

            input_ids[i, :seq_len] = item["input_ids"]
            labels[i, :seq_len] = item["labels"]
            attention_mask[i, :seq_len] = 1

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask
        }


# --------------------------------------------------
# 4. Dataset Test
# --------------------------------------------------

if __name__ == "__main__":

    from pathlib import Path
    from tokenizers import Tokenizer
    from torch.utils.data import DataLoader

    MODEL_DIR = Path(__file__).resolve().parents[1]

    TOKENIZER_FILE = (
        MODEL_DIR / "TOKENIZATION" /
        "output" / "bpe_tokenizer.json"
    )

    TOKENIZED_FILE = (
        MODEL_DIR / "TOKENIZATION" /
        "output" / "tokenized_data.jsonl"
    )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    print("Vocabulary Size:", tokenizer.get_vocab_size())

    dataset = MLMDataset(
        data_file=str(TOKENIZED_FILE),
        tokenizer=tokenizer,
        max_seq_len=256,
        mask_probability=0.15
    )

    collator = MLMCollator(
        pad_token_id=tokenizer.token_to_id("[PAD]")
    )

    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collator
    )

    batch = next(iter(dataloader))

    print("\n----- MLM DATASET TEST -----")
    print("Input IDs Shape:", batch["input_ids"].shape)
    print("Labels Shape:", batch["labels"].shape)
    print("Attention Mask Shape:", batch["attention_mask"].shape)

    print(
        "Number of Selected Mask Positions:",
        (batch["labels"] != -100).sum().item()
    )

    print("\nMLM Dataset Test Completed Successfully!")
