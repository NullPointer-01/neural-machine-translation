import datasets
from torch.utils.data import Dataset
from .tokenizer import BPETokenizer

SOURCE = "bbaaaa/iwslt14-de-en"
PATH = "data/iwslt14"


def download_iwslt14(path):
    print("Downloading dataset")
    ds = datasets.load_dataset(
        SOURCE, revision="refs/convert/parquet", data_dir="de-en"
    )
    ds = ds.map(
        lambda row: {"en": row["translation"]["en"], "de": row["translation"]["de"]},
        remove_columns=["translation"],
    )
    ds.save_to_disk(path)
    print(f"{SOURCE} Dataset saved to {path}")
    return ds


class TranslationDataset(Dataset):
    def __init__(self, bpe: BPETokenizer, data, max_len):
        super().__init__()
        self.src = [bpe.encode(row["en"], max_len) for row in data]
        self.tgt = [bpe.encode(row["de"], max_len) for row in data]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, index):
        return (self.src[index], self.tgt[index])


if __name__ == "__main__":
    download_iwslt14(PATH)
