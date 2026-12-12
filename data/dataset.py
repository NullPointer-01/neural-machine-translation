from torch.utils.data import Dataset
from .tokenizer import BPETokenizer


class TranslationDataset(Dataset):
    def __init__(self, bpe: BPETokenizer, data, max_len):
        super().__init__()
        self.src = [bpe.encode(row["en"], max_len) for row in data]
        self.tgt = [bpe.encode(row["de"], max_len) for row in data]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, index):
        return (self.src[index], self.tgt[index])
