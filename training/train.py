import dataclasses
import logging
import os
import sys
import time
from functools import partial

import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from nmt.data.dataset import TranslationDataset, download_iwslt14
from nmt.data.sampler import RandomBatchSampler
from nmt.data.tokenizer import BPETokenizer
from nmt.models.transformer import build_transformer
from nmt.training.config import Config
from nmt.training.scheduler import NoamScheduler
from nmt.training.utils import compute_bleu, greedy_decode

logger = logging.getLogger("nmt.training.train")


def setup_logging(log_path):
    # Console and file (appended, so resumed runs continue the same log)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_path, mode="a"),
    ):
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    logger.propagate = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_amp_dtype(device, enabled):
    if not enabled or device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def autocast(device, amp_dtype):
    return torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None)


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


def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{seconds:.1f}s"


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def load_data(path):
    if os.path.exists(path):
        logger.info(f"Loading dataset from {path}")
        return datasets.load_from_disk(path)
    logger.info(f"No dataset at {path}")
    return download_iwslt14(path)


def subset(split, n):
    return split if n is None else split.select(range(min(n, len(split))))


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def collate_fn(batch, pad_id):
    # batch: list of (src_ids, tgt_ids); pad to the longest sentence in this batch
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
    amp_dtype=None,
    scaler=None,
):
    model.train()

    # No-op scalar
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=False)

    total_loss = torch.zeros((), device=device)
    total_tokens = 0

    start = time.perf_counter()

    for i in range(1, n_steps + 1):
        current_step = global_step + i

        microbatches = [next(batches) for _ in range(accum_steps)]
        accum_tokens = sum(micro["n_tokens"] for micro in microbatches)
        accum_loss = torch.zeros((), device=device)

        for micro in microbatches:
            micro = to_device(micro, device)
            with autocast(device, amp_dtype):
                logits = model(
                    micro["enc_input"],
                    micro["dec_input"],
                    micro["enc_self_attn_mask"],
                    micro["dec_self_attn_mask"],
                    micro["dec_cross_attn_mask"],
                )

            # Loss outside autocast
            n_tokens = micro["n_tokens"]
            loss = criterion(logits, micro["target"], n_tokens)

            # Accumulate stats every microbatch, without waiting for the GPU
            accum_loss += loss.detach() * n_tokens

            weighted_loss = loss * n_tokens / accum_tokens
            scaler.scale(weighted_loss).backward()

        lr = scheduler.get_last_lr()[0]  # the learning rate used for this update

        # Unscale the grads, skip update on inf/NaN
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += accum_loss
        total_tokens += accum_tokens

        if current_step % log_every == 0:
            logger.info(
                f"step {current_step}/{max_steps} | "
                f"loss {accum_loss.item() / accum_tokens:.4f} | lr {lr:.2e}"
            )

    avg_loss = total_loss.item() / total_tokens
    train_time = time.perf_counter() - start
    logger.info(
        f"step {global_step + n_steps}/{max_steps} | Train Avg. Loss {avg_loss:.4f} | "
        f"{format_time(train_time)} ({train_time / n_steps:.2f}s/step)"
    )
    return avg_loss


@torch.no_grad()
def evaluate(model, loader, criterion, device, log_every, amp_dtype=None):
    model.eval()

    total_loss = torch.zeros((), device=device)
    total_tokens = 0

    for i, batch in enumerate(loader, start=1):
        batch = to_device(batch, device)
        with autocast(device, amp_dtype):
            logits = model(
                batch["enc_input"],
                batch["dec_input"],
                batch["enc_self_attn_mask"],
                batch["dec_self_attn_mask"],
                batch["dec_cross_attn_mask"],
            )

        n_tokens = batch["n_tokens"]
        loss = criterion(logits, batch["target"], n_tokens)

        total_loss += loss * n_tokens
        total_tokens += n_tokens

        if i % log_every == 0:
            logger.info(f"val batch {i}/{len(loader)} | loss {loss.item():.4f}")

    return total_loss.item() / total_tokens


@torch.no_grad()
def show_samples(model, bpe, rows, device, max_len, extra_len, amp_dtype=None):
    model.eval()

    for row in rows:
        enc_input = torch.tensor(
            [bpe.encode(row["en"], max_len)], dtype=torch.int64, device=device
        )
        out_len = enc_input.shape[1] + extra_len
        with autocast(device, amp_dtype):
            ids = greedy_decode(model, bpe, enc_input, out_len)
        pred = bpe.decode(ids)
        logger.info(f"English: {row['en']}, Pred: {pred}, Actual: {row['de']}")


def main():
    run_start = time.perf_counter()
    cfg = Config()

    checkpoint_dir = cfg.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    setup_logging(os.path.join(checkpoint_dir, "train.log"))

    device = get_device()
    logger.info(f"Using device: {device}")
    logger.info(f"Config: {cfg}")

    torch.manual_seed(cfg.seed)

    ds = load_data(cfg.data_path)
    train = subset(ds["train"], cfg.train_size)
    val = subset(ds["validation"], cfg.val_size)
    test = subset(ds["test"], cfg.test_size)
    logger.info(f"Data: train {len(train)} | val {len(val)} | test {len(test)}")

    checkpoint_path = os.path.join(checkpoint_dir, "last.pt")
    best_path = os.path.join(checkpoint_dir, "best.pt")

    tokenizer_path = os.path.join(checkpoint_dir, cfg.tokenizer_path)
    if os.path.exists(tokenizer_path):
        logger.info(f"Loading tokenizer from {tokenizer_path}")
    else:
        logger.info(
            f"Training tokenizer (vocab {cfg.bpe_vocab_size}), saving to {tokenizer_path}"
        )

    bpe = BPETokenizer(
        train,
        path=tokenizer_path,
        vocab_size=cfg.bpe_vocab_size,
    )
    logger.info(f"Tokenizer vocab size: {bpe.vocab_size}")

    logger.info("Encoding train and val sets")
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
    logger.info(
        f"Batches per epoch: train {len(train_loader)} "
        f"({len(train_loader) // cfg.accum_steps} updates) | val {len(val_loader)}"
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
        attn_dropout=cfg.attn_dropout,
        ffn_dropout=cfg.ffn_dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params / 1e6:.1f}M")

    # Fused Adam: one kernel for all parameter updates (CUDA only)
    fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=fused,
    )
    scheduler = NoamScheduler(
        optimizer, cfg.d_model, warmup_steps=cfg.warmup_steps, factor=cfg.noam_factor
    )

    criterion = partial(loss_fn, pad_id=bpe.pad_id, label_smoothing=cfg.label_smoothing)

    amp_dtype = get_amp_dtype(device, cfg.mixed_precision)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    logger.info(f"Mixed precision: {amp_dtype or 'off (fp32)'}")

    # Checkpointing
    resume_step = 0
    best_loss = float("inf")

    if os.path.exists(checkpoint_path):
        logger.info(f"Resuming from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        resume_step = checkpoint["global_step"]
        best_loss = checkpoint["best_loss"]

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Empty for bf16/fp32
        if scaler.is_enabled() and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        set_rng_states(checkpoint["rng_states"])
        logger.info(
            f"Resumed at step {resume_step}/{cfg.max_steps} | "
            f"best val loss {best_loss:.4f} | lr {scheduler.get_last_lr()[0]:.2e}"
        )
    else:
        logger.info(f"No checkpoint at {checkpoint_path}, starting from step 0")

    if cfg.compile_model and device.type == "cuda":
        train_model = torch.compile(model, dynamic=True)
        logger.info("torch.compile enabled")
    else:
        train_model = model

    max_steps = cfg.max_steps  # Total training steps
    batches = cycle(train_loader)
    global_step = resume_step  # Optimizer updates completed so far

    if global_step >= max_steps:
        logger.info(f"Already at step {global_step}/{max_steps}, skipping training")
    else:
        logger.info(
            f"Training steps {global_step + 1}-{max_steps} | "
            f"eval every {cfg.eval_every} | {cfg.accum_steps} x {cfg.max_tokens} tokens per update"
        )

    while global_step < max_steps:
        block_start = time.perf_counter()
        n_steps = min(cfg.eval_every, max_steps - global_step)
        train_steps(
            n_steps,
            train_model,
            batches,
            optimizer,
            scheduler,
            criterion,
            device,
            global_step,
            max_steps,
            cfg.log_every,
            cfg.accum_steps,
            amp_dtype,
            scaler,
        )
        global_step += n_steps

        t0 = time.perf_counter()
        val_loss = evaluate(
            train_model, val_loader, criterion, device, cfg.log_every, amp_dtype
        )
        logger.info(
            f"step {global_step}/{max_steps} | Val Avg. Loss {val_loss:.4f} | "
            f"{format_time(time.perf_counter() - t0)}"
        )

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

            logger.info(f"Best loss saved: {best_loss}, step {global_step}/{max_steps}")

        logger.info("Samples (greedy):")
        show_samples(
            model,
            bpe,
            val.select(range(min(3, len(val)))),
            device,
            cfg.max_len,
            cfg.max_extra_len,
            amp_dtype,
        )

        checkpoint = {
            "global_step": global_step,
            "best_loss": best_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_states": get_rng_states(),
            "config": dataclasses.asdict(cfg),
        }
        torch.save(checkpoint, checkpoint_path)
        logger.info(
            f"Checkpoint saved: {checkpoint_path} (step {global_step}/{max_steps})"
        )

        block_time = time.perf_counter() - block_start
        eta = (max_steps - global_step) / n_steps * block_time
        logger.info(
            f"step {global_step}/{max_steps} | block {format_time(block_time)} | "
            f"ETA {format_time(eta)}"
        )

    if os.path.exists(best_path):
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best["model_state_dict"])
        logger.info(
            f"Loaded {best_path} (step {best['global_step']}, val loss {best['val_loss']:.4f})"
        )
        logger.info(
            f"Computing test BLEU on {len(test)} sentences (beam {cfg.beam_size})"
        )

        t0 = time.perf_counter()
        with autocast(device, amp_dtype):
            bleu, signature = compute_bleu(
                model,
                bpe,
                test,
                device,
                cfg.max_len,
                cfg.max_extra_len,
                cfg.beam_size,
                cfg.beam_alpha,
            )
        logger.info(
            f"Test BLEU (best.pt from step {best['global_step']}, beam {cfg.beam_size}): {bleu.score:.2f} "
            f"({format_time(time.perf_counter() - t0)})"
        )
        logger.info(bleu)
        logger.info(f"sacreBLEU signature: {signature}")
    else:
        logger.info(f"No checkpoint at {best_path}, skipping test BLEU")

    logger.info(f"Complete in {format_time(time.perf_counter() - run_start)}")


if __name__ == "__main__":
    main()
