import torch
from sacrebleu.metrics import BLEU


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


def beam_search(model, bpe, enc_input, max_len, beam_size, alpha):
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


@torch.no_grad()
def compute_bleu(model, bpe, rows, device, max_len, extra_len, beam_size, alpha):
    model.eval()
    hypotheses, references = [], []

    for row in rows:
        enc_input = torch.tensor(
            [bpe.encode(row["en"], max_len)], dtype=torch.int64, device=device
        )
        out_len = enc_input.shape[1] + extra_len
        ids = beam_search(model, bpe, enc_input, out_len, beam_size, alpha)
        hypotheses.append(bpe.decode(ids))
        references.append(row["de"])

    metric = BLEU()
    bleu = metric.corpus_score(hypotheses, [references])
    return bleu, metric.get_signature()
