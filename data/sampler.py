import torch
from torch.utils.data import Sampler


def make_batches(src, tgt, max_tokens):
    limit = 2 * max_tokens  # Max tokens for src + tgt
    order = sorted(range(len(src)), key=lambda i: (len(src[i]), len(tgt[i])))

    batches, curr, curr_tokens = [], [], 0
    for i in order:
        n = len(src[i]) + len(tgt[i])

        if curr and curr_tokens + n > limit:
            batches.append(curr)
            curr, curr_tokens = [], 0

        curr.append(i)
        curr_tokens += n

    if curr:
        batches.append(curr)

    return batches


class RandomBatchSampler(Sampler):
    def __init__(self, dataset, max_tokens, shuffle=False):
        self.batches = make_batches(dataset.src, dataset.tgt, max_tokens)
        self.shuffle = shuffle

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(len(self.batches)).tolist()
        else:
            order = range(len(self.batches))

        for idx in order:
            yield self.batches[idx]

    def __len__(self):
        return len(self.batches)
