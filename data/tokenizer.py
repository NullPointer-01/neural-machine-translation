import os

from tokenizers import Tokenizer
from tokenizers.decoders import BPEDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

BOS, EOS, PAD, UNK = "<s>", "</s>", "<blank>", "<unk>"
SPECIALS = [BOS, EOS, PAD, UNK]  # ids 0, 1, 2, 3
END_OF_WORD = "</w>"


def yield_sentences(data):
    for row in data:
        yield row["de"]
        yield row["en"]


def build_tokenizer(data, vocab_size=8000, min_frequency=2):
    tokenizer = Tokenizer(BPE(unk_token=UNK, end_of_word_suffix=END_OF_WORD))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.decoder = BPEDecoder(suffix=END_OF_WORD)

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIALS,
        end_of_word_suffix=END_OF_WORD,
    )
    tokenizer.train_from_iterator(yield_sentences(data), trainer=trainer)
    return tokenizer


def load_tokenizer(data=None, path="bpe_tokenizer.json", vocab_size=8000):
    if not os.path.exists(path):
        if data is None:
            raise ValueError(f"{path} not found and no training data provided")
        tokenizer = build_tokenizer(data, vocab_size)
        tokenizer.save(path)
    else:
        tokenizer = Tokenizer.from_file(path)

    return tokenizer


class BPETokenizer:
    def __init__(self, data=None, path="bpe_tokenizer.json", vocab_size=8000):
        self.tokenizer = load_tokenizer(data, path, vocab_size)
        self.bos_id = self.tokenizer.token_to_id(BOS)
        self.eos_id = self.tokenizer.token_to_id(EOS)
        self.pad_id = self.tokenizer.token_to_id(PAD)
        self.unk_id = self.tokenizer.token_to_id(UNK)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def encode(self, text, max_len=None):
        ids = self.tokenizer.encode(text).ids
        if max_len is not None:
            ids = ids[: max_len - 2]
        return [self.bos_id] + ids + [self.eos_id]

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=True)
