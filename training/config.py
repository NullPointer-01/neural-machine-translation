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
    d_ff: int = 2048
    h: int = 8
    seq_len: int = 5000
    dropout: float = 0.1

    # Training
    max_steps: int = 100000
    max_len: int = 128  # max tokens per sentence
    max_extra_len: int = 50  # decoding stops at source length + max_extra_len
    max_tokens: int = 2048  # max src/tgt tokens per micro-batch
    accum_steps: int = 12  # micro-batches per optimizer update
    label_smoothing: float = 0.1
    mixed_precision: bool = True
    compile_model: bool = True
    eval_every: int = 500  # evaluate + save a checkpoint every N updates
    log_every: int = 50  # print the loss every N steps
    checkpoint_dir: str = "checkpoints/iwslt14_base"

    # Beam search
    beam_size: int = 4
    beam_alpha: float = 0.6

    # Optimizer & Scheduler
    lr: float = 0.0  # the Noam scheduler sets the real learning rate
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-9
    warmup_steps: int = 4000
    noam_factor: float = 1.0
