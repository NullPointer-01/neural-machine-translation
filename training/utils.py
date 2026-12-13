import torch
from sacrebleu.metrics import BLEU
from torch.nn.utils.rnn import pad_sequence


def greedy_decode(model, bpe, enc_input, max_len):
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


def beam_search_single(model, bpe, enc_input, max_len, beam_size, alpha):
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


def trim_ids(ids, bpe):
    # Keep until EOS, if EOS is present
    if bpe.eos_id in ids:
        return ids[: ids.index(bpe.eos_id) + 1]

    # Remove all padding, if EOS is absent
    end = len(ids)
    while end > 0 and ids[end - 1] == bpe.pad_id:
        end -= 1

    return ids[:end]


def beam_search(model, bpe, enc_input, max_len, beam_size, alpha):
    device = enc_input.device
    B, k = enc_input.shape[0], beam_size

    limits = torch.as_tensor(max_len, device=device).expand(B)

    enc_self_attn_mask = (enc_input != bpe.pad_id)[:, None, None, :]
    # (B, S, d) -> (B*k, S, d)
    enc_output = model.encode(enc_input, enc_self_attn_mask).repeat_interleave(k, dim=0)
    dec_cross_attn_mask = enc_self_attn_mask.repeat_interleave(k, dim=0)

    sequences = torch.full((B, k, 1), bpe.bos_id, dtype=torch.int64, device=device)
    beam_scores = torch.full((B, k), float("-inf"), device=device)
    beam_scores[:, 0] = 0.0  # only one live beam at the start

    finished = torch.zeros((B, k), dtype=torch.bool, device=device)
    lengths = torch.zeros((B, k), dtype=torch.int64, device=device)

    for _ in range(int(limits.max()) - 1):
        T = sequences.shape[-1]
        dec_self_attn_mask = torch.tril(
            torch.ones((T, T), dtype=torch.bool, device=device), diagonal=0
        )

        out = model.decode(
            enc_output,
            sequences.view(B * k, T),
            dec_self_attn_mask,
            dec_cross_attn_mask,
        )

        # (B*k, vocab) -> (B, k, vocab)
        logits = model.project(out[:, -1, :]).view(B, k, -1)
        vocab_size = logits.shape[-1]

        # Finished beams must not generate more tokens.
        # Continue with padding token only
        if finished.any():
            logits[finished] = float("-inf")
            logits[finished, bpe.pad_id] = 0.0

        candidate_scores = beam_scores.unsqueeze(-1) + logits  # (B, k, vocab)
        candidate_lengths = (
            (lengths + (~finished).long()).unsqueeze(-1).expand_as(candidate_scores)
        )

        # GNMT-style Length penalty
        length_penalty = ((5 + candidate_lengths.float()) / 6.0) ** alpha
        ranking_scores = candidate_scores / length_penalty

        # (B, k)
        _, top_indices = torch.topk(
            ranking_scores.reshape(B, k * vocab_size), k=k, dim=1
        )

        parent_beams = top_indices // vocab_size
        next_tokens = top_indices % vocab_size

        beam_scores = candidate_scores.reshape(B, -1).gather(1, top_indices)
        lengths = candidate_lengths.reshape(B, -1).gather(1, top_indices)

        # Reconstruct next set of sequences.
        parent_seqs = sequences.gather(
            1, parent_beams.unsqueeze(-1).expand(-1, -1, sequences.shape[-1])
        )
        sequences = torch.cat([parent_seqs, next_tokens.unsqueeze(-1)], dim=-1)

        finished = finished.gather(1, parent_beams) | (next_tokens == bpe.eos_id)
        finished = finished | (sequences.shape[-1] >= limits).unsqueeze(1)

        # Stop when every beam of every sentence is finished.
        if finished.all():
            break

    final_penalty = ((5 + lengths.float()) / 6.0) ** alpha
    beam_scores = beam_scores / final_penalty

    best = torch.argmax(beam_scores, dim=1)  # (B,)
    best_seqs = sequences[torch.arange(B, device=device), best, :]  # (B, T)
    return [trim_ids(ids, bpe) for ids in best_seqs.tolist()]


@torch.no_grad()
def compute_bleu(
    model, bpe, rows, device, max_len, extra_len, beam_size, alpha, batch_size=32
):
    model.eval()

    hypotheses = [None] * len(rows)
    sources = [bpe.encode(row["en"], max_len) for row in rows]
    # Sort by length to keep padding minimal
    order = sorted(range(len(rows)), key=lambda i: len(sources[i]))

    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        enc_input = pad_sequence(
            [torch.tensor(sources[i], dtype=torch.int64) for i in indices],
            batch_first=True,
            padding_value=bpe.pad_id,
        ).to(device)

        limits = torch.tensor([len(sources[i]) + extra_len for i in indices])
        outputs = beam_search(model, bpe, enc_input, limits, beam_size, alpha)

        # Fill the appropriate indices in list
        for i, ids in zip(indices, outputs):
            hypotheses[i] = bpe.decode(ids)

    references = [row["de"] for row in rows]

    metric = BLEU()
    bleu = metric.corpus_score(hypotheses, [references])
    return bleu, metric.get_signature()
