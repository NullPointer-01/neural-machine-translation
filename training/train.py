import dataclasses
import os
from functools import partial

import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from nmt.data.dataset import TranslationDataset
from nmt.data.sampler import RandomBatchSampler
from nmt.data.tokenizer import BPETokenizer
from nmt.models.transformer import build_transformer
from nmt.training.config import Config
from nmt.training.scheduler import NoamScheduler
from nmt.training.utils import compute_bleu, greedy_decode


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_rng_states():
    states = {"cpu": torch.get_rng_state()}

    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        states["mps"] = torch.mps.get_rng_state()
    return states


def set_rng_states(states):
    torch.set_rng_state(states["cpu"])

    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])
    if "mps" in states and torch.backends.mps.is_available():
        torch.mps.set_rng_state(states["mps"])


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def subset(split, n):
    return split if n is None else split.select(range(min(n, len(split))))


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def collate_fn(batch, pad_id):
    # Pad to the longest sentence in this batch
    src_batch = [torch.tensor(src, dtype=torch.int64) for src, _ in batch]
    tgt_batch = [torch.tensor(tgt, dtype=torch.int64) for _, tgt in batch]

    padded_src = pad_sequence(src_batch, batch_first=True, padding_value=pad_id)
    padded_tgt = pad_sequence(tgt_batch, batch_first=True, padding_value=pad_id)

    dec_input = padded_tgt[:, :-1]  # (B, T)
    target = padded_tgt[:, 1:]

    enc_self_attn_mask = (padded_src != pad_id)[:, None, None, :]  # (B, 1, 1, S)
    dec_cross_attn_mask = enc_self_attn_mask  # (B, 1, 1, S)

    T = dec_input.shape[1]
    causal_mask = torch.tril(torch.ones((T, T), dtype=torch.bool), diagonal=0)  # (T, T)

    # (B, 1, 1, T) & (T, T) -> (B, 1, T, T)
    dec_self_attn_mask = (dec_input != pad_id)[:, None, None, :] & causal_mask

    return {
        "enc_input": padded_src,
        "dec_input": dec_input,
        "target": target,
        "enc_self_attn_mask": enc_self_attn_mask,
        "dec_self_attn_mask": dec_self_attn_mask,
        "dec_cross_attn_mask": dec_cross_attn_mask,
        "n_tokens": (target != pad_id).sum().item(),
    }


def loss_fn(logits, target, n_tokens, pad_id, label_smoothing):
    confidence = 1 - label_smoothing
    kldiv_loss = nn.KLDivLoss(reduction="sum")

    vocab_size = logits.shape[-1]
    logits = logits.reshape(-1, vocab_size)
    target = target.reshape(-1)

    with torch.no_grad():
        target_dist = torch.full_like(logits, (label_smoothing / (vocab_size - 2)))
        target_dist.scatter_(1, target.unsqueeze(1), confidence)
        target_dist[:, pad_id] = 0.0  # Zero out padding column

        padding_mask = torch.eq(target, pad_id)
        target_dist[padding_mask, :] = 0.0  # Zero out padding token rows

    loss = kldiv_loss(logits, target_dist)
    loss /= n_tokens
    return loss


def train_steps(
    n_steps,
    model,
    batches,
    optimizer,
    scheduler,
    criterion,
    device,
    global_step,
    max_steps,
    log_every,
    accum_steps=1,
):
    model.train()

    total_loss = 0.0
    total_tokens = 0

    for i in range(1, n_steps + 1):
        current_step = global_step + i

        microbatches = [next(batches) for _ in range(accum_steps)]
        accum_tokens = sum(micro["n_tokens"] for micro in microbatches)
        accum_loss = 0.0

        for micro in microbatches:
            micro = to_device(micro, device)
            logits = model(
                micro["enc_input"],
                micro["dec_input"],
                micro["enc_self_attn_mask"],
                micro["dec_self_attn_mask"],
                micro["dec_cross_attn_mask"],
            )

            n_tokens = micro["n_tokens"]
            loss = criterion(logits, micro["target"], n_tokens)

            # Accumulate stats every microbatch
            accum_loss += loss.item() * n_tokens

            scaled_loss = loss * n_tokens / accum_tokens
            scaled_loss.backward()

        lr = scheduler.get_last_lr()[0]  # the learning rate used for this update
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += accum_loss
        total_tokens += accum_tokens

        if current_step % log_every == 0:
            print(
                f"step {current_step}/{max_steps} | "
                f"loss {accum_loss / accum_tokens:.4f} | lr {lr:.2e}"
            )

    avg_loss = total_loss / total_tokens
    print(f"step {global_step + n_steps}/{max_steps} | Train Avg. Loss {avg_loss:.4f}")
    return avg_loss


@torch.no_grad()
def evaluate(model, loader, criterion, device, log_every):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for i, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)
        logits = model(
            batch["enc_input"],
            batch["dec_input"],
            batch["enc_self_attn_mask"],
            batch["dec_self_attn_mask"],
            batch["dec_cross_attn_mask"],
        )

        n_tokens = batch["n_tokens"]
        loss = criterion(logits, batch["target"], n_tokens)

        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

        if i % log_every == 0:
            print(f"val batch {i}/{len(loader)} | loss {loss.item():.4f}")

    return total_loss / total_tokens


@torch.no_grad()
def show_samples(model, bpe, rows, device, max_len, extra_len):
    model.eval()

    for row in rows:
        enc_input = torch.tensor(
            [bpe.encode(row["en"], max_len)], dtype=torch.int64, device=device
        )
        out_len = enc_input.shape[1] + extra_len
        pred = bpe.decode(greedy_decode(model, bpe, enc_input, out_len))
        print(f"English: {row['en']}, Pred: {pred}, Actual: {row['de']}")


def main():
    cfg = Config()

    device = get_device()
    print(f"Using device: {device}")

    # ds = datasets.load_dataset("bentrevett/multi30k")
    # ds.save_to_disk("data/multi30k")

    torch.manual_seed(cfg.seed)

    ds = datasets.load_from_disk(cfg.data_path)
    train = subset(ds["train"], cfg.train_size)
    val = subset(ds["validation"], cfg.val_size)
    test = subset(ds["test"], cfg.test_size)

    checkpoint_dir = cfg.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(checkpoint_dir, "last.pt")
    best_path = os.path.join(checkpoint_dir, "best.pt")

    bpe = BPETokenizer(
        train,
        path=os.path.join(checkpoint_dir, cfg.tokenizer_path),
        vocab_size=cfg.bpe_vocab_size,
    )

    train_ds = TranslationDataset(bpe, train, cfg.max_len)
    val_ds = TranslationDataset(bpe, val, cfg.max_len)

    collate = partial(collate_fn, pad_id=bpe.pad_id)

    # Token-based batching
    train_loader = DataLoader(
        train_ds,
        batch_sampler=RandomBatchSampler(train_ds, cfg.max_tokens, shuffle=True),
        collate_fn=collate,
    )

    val_loader = DataLoader(
        val_ds,
        batch_sampler=RandomBatchSampler(val_ds, cfg.max_tokens, shuffle=False),
        collate_fn=collate,
    )

    vocab_size = bpe.vocab_size  # shared BPE: source and target use one vocabulary

    model = build_transformer(
        vocab_size,
        N=cfg.N,
        d_model=cfg.d_model,
        d_ff=cfg.d_ff,
        h=cfg.h,
        seq_len=cfg.seq_len,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, betas=cfg.betas, eps=cfg.eps
    )
    scheduler = NoamScheduler(
        optimizer, cfg.d_model, warmup_steps=cfg.warmup_steps, factor=cfg.noam_factor
    )

    criterion = partial(loss_fn, pad_id=bpe.pad_id, label_smoothing=cfg.label_smoothing)

    # Checkpointing
    resume_step = 0
    best_loss = float("inf")

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        resume_step = checkpoint["global_step"]
        best_loss = checkpoint["best_loss"]

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        set_rng_states(checkpoint["rng_states"])

    max_steps = cfg.max_steps  # Total training steps
    batches = cycle(train_loader)
    global_step = resume_step  # Optimizer updates completed so far

    while global_step < max_steps:
        n_steps = min(cfg.eval_every, max_steps - global_step)
        train_steps(
            n_steps,
            model,
            batches,
            optimizer,
            scheduler,
            criterion,
            device,
            global_step,
            max_steps,
            cfg.log_every,
            cfg.accum_steps,
        )
        global_step += n_steps

        val_loss = evaluate(model, val_loader, criterion, device, cfg.log_every)
        print(f"step {global_step}/{max_steps} | Val Avg. Loss {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": dataclasses.asdict(cfg),
                    "global_step": global_step,
                    "val_loss": best_loss,
                },
                best_path,
            )

            print(f"Best loss saved: {best_loss}, step {global_step}/{max_steps}")

        show_samples(
            model,
            bpe,
            val.select(range(min(3, len(val)))),
            device,
            cfg.max_len,
            cfg.max_extra_len,
        )

        checkpoint = {
            "global_step": global_step,
            "best_loss": best_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_states": get_rng_states(),
            "config": dataclasses.asdict(cfg),
        }
        torch.save(checkpoint, checkpoint_path)

    print("Complete")


if __name__ == "__main__":
    main()
