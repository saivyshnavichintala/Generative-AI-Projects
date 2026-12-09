
import json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# 1. Get current folder path
CURRENT_DIR = Path(__file__).resolve().parent

# 2. File paths
TRAIN_FILE = CURRENT_DIR.parent / "DATA" / "train.jsonl"

OUTPUT_DIR = CURRENT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Special tokens
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[MASK]"]

# 4. Read training stories
def read_stories():
    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    with open(TRAIN_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                story = json.loads(line)["text"]

                if story.strip():
                    yield story


# 5. Create BPE tokenizer
tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

# 6. Configure pre-tokenizer and decoder
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
tokenizer.decoder = decoders.ByteLevel()

# 7. Configure BPE trainer
trainer = trainers.BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)

# 8. Train tokenizer
print("Starting BPE tokenizer training...")

tokenizer.train_from_iterator(read_stories(), trainer)

# 9. Save complete tokenizer
tokenizer_file = OUTPUT_DIR / "bpe_tokenizer.json"
tokenizer.save(str(tokenizer_file))

# 10. Save vocabulary
vocabulary = tokenizer.get_vocab()

vocab_file = OUTPUT_DIR / "vocabulary.json"

with open(vocab_file, "w", encoding="utf-8") as file:
    json.dump(
        vocabulary,
        file,
        ensure_ascii=False,
        indent=2
    )

# 11. Print vocabulary size
print("\nVocabulary size:", len(vocabulary))

# 12. Test tokenization
sentence = "The student is learning artificial intelligence."

encoding = tokenizer.encode(sentence)

print("\nTokens:", encoding.tokens)
print("Token IDs:", encoding.ids)
print("Decoded text:", tokenizer.decode(encoding.ids))

# 13. Confirm saved files
print("\nTokenizer training and saving completed.")
print("Tokenizer saved at:", tokenizer_file)
print("Vocabulary saved at:", vocab_file)
