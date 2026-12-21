from dataclasses import dataclass


@dataclass
class Config:
    seed: int = 42

    data_path: str = "data/iwslt14"
    train_size: int | None = None
    val_size: int | None = None
    test_size: int | None = None

    # Tokenizer
    tokenizer_path: str = "bpe_tokenizer.json"
    bpe_vocab_size: int = 10000

    # Model
    N: int = 6
    d_model: int = 512
    d_ff: int = 1024
    h: int = 4
    seq_len: int = 5000
    dropout: float = 0.3
    attn_dropout: float = 0.0
    ffn_dropout: float = 0.0

    # Training
    max_steps: int = 50000
    max_len: int = 128  # max tokens per sentence
    max_extra_len: int = 50  # decoding stops at source length + max_extra_len
    max_tokens: int = 4096  # max src/tgt tokens per micro-batch
    accum_steps: int = 1  # micro-batches per optimizer update
    label_smoothing: float = 0.1
    mixed_precision: bool = True
    compile_model: bool = True
    eval_every: int = 1000  # evaluate + save a checkpoint every N updates
    log_every: int = 100  # print the loss every N steps
    checkpoint_dir: str = "checkpoints/iwslt14_fairseq"

    # Beam search
    beam_size: int = 4
    beam_alpha: float = 0.6

    # Optimizer & Scheduler
    lr: float = 0.0  # the Noam scheduler sets the real learning rate
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-9
    weight_decay: float = 1e-4
    warmup_steps: int = 4000
    noam_factor: float = 0.715
