import dataclasses
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import datasets
from torch.utils.data import DataLoader

from nmt.data.dataset import TranslationDataset
from nmt.data.tokenizer import BPETokenizer
from nmt.models.transformer import build_transformer
from nmt.training.config import Config
from nmt.training.scheduler import NoamScheduler

cfg = Config()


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


def collate_fn(batch, max_len=cfg.max_len):
    pad_id = bpe.pad_id
    src_batch, tgt_batch = [], []

    for row in batch:
        src = torch.tensor(bpe.encode(row["en"], max_len), dtype=torch.int64)
        tgt = torch.tensor(bpe.encode(row["de"], max_len), dtype=torch.int64)

        src_batch.append(src)
        tgt_batch.append(tgt)

    padded_src = [
        F.pad(src, (0, max_len - len(src)), value=pad_id) for src in src_batch
    ]
    padded_tgt = [
        F.pad(tgt, (0, max_len - len(tgt)), value=pad_id) for tgt in tgt_batch
    ]

    padded_src = torch.stack(padded_src)  # (B, S)
    padded_tgt = torch.stack(padded_tgt)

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


device = get_device()
print(f"Using device: {device}")

ds = datasets.load_dataset("bentrevett/multi30k")
ds.save_to_disk("data/multi30k")


def subset(split, n):
    return split if n is None else split.select(range(min(n, len(split))))


torch.manual_seed(42)

ds = datasets.load_from_disk(cfg.data_path)
train = subset(ds["train"], cfg.train_size)
val = subset(ds["validation"], cfg.val_size)
test = subset(ds["test"], cfg.test_size)

train_ds = TranslationDataset(train)
val_ds = TranslationDataset(val)
test_ds = TranslationDataset(test)

CHECKPOINT_DIR = cfg.checkpoint_dir
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "last.pt")
BEST_PATH = os.path.join(CHECKPOINT_DIR, "best.pt")

bpe = BPETokenizer(
    train_ds,
    path=os.path.join(CHECKPOINT_DIR, cfg.tokenizer_path),
    vocab_size=cfg.bpe_vocab_size,
)

train_loader = DataLoader(
    train_ds,
    batch_size=cfg.batch_size,
    shuffle=True,
    collate_fn=collate_fn,
)

val_loader = DataLoader(
    val_ds,
    batch_size=cfg.batch_size,
    shuffle=False,
    collate_fn=collate_fn,
)

test_loader = DataLoader(
    test_ds,
    batch_size=cfg.batch_size,
    shuffle=False,
    collate_fn=collate_fn,
)

src_vocab_size = bpe.vocab_size
tgt_vocab_size = bpe.vocab_size

model = build_transformer(
    src_vocab_size,
    tgt_vocab_size,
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

# Checkpointing
start_epoch = 0
best_loss = float("inf")

if os.path.exists(CHECKPOINT_PATH):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)

    start_epoch = checkpoint["start_epoch"]
    best_loss = checkpoint["best_loss"]

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    set_rng_states(checkpoint["rng_states"])


def loss_fn(logits, target, n_tokens):
    label_smoothing = cfg.label_smoothing
    confidence = 1 - label_smoothing
    kldiv_loss = nn.KLDivLoss(reduction="sum")

    vocab_size = logits.shape[-1]
    logits = logits.reshape(-1, vocab_size)
    target = target.reshape(-1)

    with torch.no_grad():
        target_dist = torch.full_like(logits, (label_smoothing / (vocab_size - 2)))
        target_dist.scatter_(1, target.unsqueeze(1), confidence)
        target_dist[:, bpe.pad_id] = 0.0  # Zero out padding column

        padding_mask = torch.eq(target, bpe.pad_id)
        target_dist[padding_mask, :] = 0.0  # Zero out padding token rows

    loss = kldiv_loss(logits, target_dist)
    loss /= n_tokens
    return loss


def greedy_decode(enc_input, max_len):
    enc_self_attn_mask = (enc_input != bpe.pad_id)[:, None, None, :]
    enc_output = model.encode(enc_input, enc_self_attn_mask)
    dec_input = torch.tensor([[bpe.bos_id]], dtype=torch.int64, device=enc_input.device)
    dec_cross_attn_mask = enc_self_attn_mask

    for _ in range(max_len - 1):
        T = dec_input.shape[1]
        dec_self_attn_mask = torch.tril(
            torch.ones((T, T), dtype=torch.bool, device=enc_input.device), diagonal=0
        )
        # (1, T, d_model)
        out = model.decode(
            enc_output, dec_input, dec_self_attn_mask, dec_cross_attn_mask
        )
        # (1, vocab_size)
        logits = model.project(out[:, -1, :])
        next_tokenid = torch.argmax(logits, dim=1).unsqueeze(0)

        dec_input = torch.cat([dec_input, next_tokenid], dim=1)
        if next_tokenid == bpe.eos_id:
            return dec_input[0].tolist()

    return dec_input[0].tolist()


def beam_search(enc_input, max_len):
    beam_size = cfg.beam_size
    alpha = cfg.beam_alpha

    enc_self_attn_mask = (enc_input != bpe.pad_id)[:, None, None, :]
    enc_output = model.encode(enc_input, enc_self_attn_mask).expand(beam_size, -1, -1)
    dec_cross_attn_mask = enc_self_attn_mask

    sequences = torch.full(
        (beam_size, 1), bpe.bos_id, dtype=torch.int64, device=enc_input.device
    )
    beam_scores = torch.full((beam_size,), float("-inf"), device=enc_input.device)
    beam_scores[0] = 0.0

    finished = torch.zeros(beam_size, dtype=torch.bool, device=enc_input.device)
    lengths = torch.zeros(beam_size, dtype=torch.int64, device=enc_input.device)

    for _ in range(max_len - 1):
        T = sequences.shape[1]
        dec_self_attn_mask = torch.tril(
            torch.ones((T, T), dtype=torch.bool, device=enc_input.device), diagonal=0
        )

        out = model.decode(
            enc_output, sequences, dec_self_attn_mask, dec_cross_attn_mask
        )

        logits = model.project(out[:, -1, :])

        # Finished beams must not generate more tokens.
        # Continue with padding token only
        if finished.any():
            logits[finished, :] = float("-inf")
            logits[finished, bpe.pad_id] = 0.0

        candidate_scores = beam_scores.unsqueeze(1) + logits
        candidate_lengths = (
            lengths.unsqueeze(1) + (~finished).long().unsqueeze(1)
        ).expand_as(candidate_scores)

        # GNMT-style Length penalty
        length_penalty = ((5 + candidate_lengths.float()) / 6.0) ** alpha
        ranking_scores = candidate_scores / length_penalty

        _, top_indices = torch.topk(ranking_scores.reshape(-1), k=beam_size)
        vocab_size = logits.shape[1]

        parent_beams = top_indices // vocab_size
        next_tokens = top_indices % vocab_size

        beam_scores = candidate_scores.reshape(-1)[top_indices]
        lengths = candidate_lengths.reshape(-1)[top_indices]

        # Reconstruct next set of sequences.
        sequences = torch.cat(
            [sequences[parent_beams], next_tokens.unsqueeze(1)], dim=1
        )

        finished = finished[parent_beams] | (next_tokens == bpe.eos_id)
        # Stop when every beam has generated EOS.
        if finished.all():
            break

    final_penalty = ((5 + lengths.float()) / 6.0) ** alpha
    beam_scores /= final_penalty

    return sequences[torch.argmax(beam_scores)].tolist()


def to_device(batch):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


epochs = cfg.epochs
log_every = cfg.log_every
max_len = cfg.max_len

for epoch in range(start_epoch, epochs):
    model.train()

    train_total_loss = 0.0
    train_total_tokens = 0

    for step, batch in enumerate(train_loader, start=1):
        batch = to_device(batch)
        optimizer.zero_grad()

        logits = model(
            batch["enc_input"],
            batch["dec_input"],
            batch["enc_self_attn_mask"],
            batch["dec_self_attn_mask"],
            batch["dec_cross_attn_mask"],
        )

        n_tokens = batch["n_tokens"]
        train_loss = loss_fn(logits, batch["target"], n_tokens)

        train_loss.backward()
        optimizer.step()
        scheduler.step()

        train_total_loss += train_loss.item() * n_tokens
        train_total_tokens += n_tokens

        if step % log_every == 0:
            print(
                f"epoch {epoch + 1}/{epochs} | step {step}/{len(train_loader)} | loss {train_loss.item():.4f}"
            )

    print(
        f"epoch {epoch + 1}/{epochs} | Train Avg. Loss {train_total_loss / train_total_tokens:.4f}"
    )

    model.eval()
    val_total_loss = 0.0
    val_total_tokens = 0

    with torch.no_grad():
        for step, batch in enumerate(val_loader, start=1):
            batch = to_device(batch)
            logits = model(
                batch["enc_input"],
                batch["dec_input"],
                batch["enc_self_attn_mask"],
                batch["dec_self_attn_mask"],
                batch["dec_cross_attn_mask"],
            )

            n_tokens = batch["n_tokens"]
            val_loss = loss_fn(logits, batch["target"], n_tokens)

            val_total_loss += val_loss.item() * n_tokens
            val_total_tokens += n_tokens

            if step % log_every == 0:
                print(
                    f"epoch {epoch + 1}/{epochs} | val step {step}/{len(val_loader)} | loss {val_loss.item():.4f}"
                )

        val_avg_loss = val_total_loss / val_total_tokens
        print(f"epoch {epoch + 1}/{epochs} | Val Avg. Loss {val_avg_loss:.4f}")

        if val_avg_loss < best_loss:
            best_loss = val_avg_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": dataclasses.asdict(cfg),
                    "epoch": epoch + 1,
                    "val_loss": best_loss,
                },
                BEST_PATH,
            )

            print(f"Best loss saved: {best_loss}, epoch {epoch + 1}/{epochs}")

        for row in val.select(range(3)):
            enc_input = torch.tensor(
                [bpe.encode(row["en"], max_len)], dtype=torch.int64, device=device
            )
            pred = bpe.decode(greedy_decode(enc_input, max_len))
            print(f"English: {row['en']}, Pred: {pred}, Actual: {row['de']}")

    checkpoint = {
        "start_epoch": epoch + 1,
        "best_loss": best_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "rng_states": get_rng_states(),
        "config": dataclasses.asdict(cfg),
    }
    torch.save(checkpoint, CHECKPOINT_PATH)

print("Complete")
