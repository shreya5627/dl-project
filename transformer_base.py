from base import *
from talking_head import TalkingHeadsAttention
from vanilla_mha import MultiHeadAttention
# =========================
# Full Transformer model
# =========================

#This annotation helps to store data in a class - similar to config file
#Auto generates all boiler plate code
@dataclass
class TransformerConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    d_model: int = 512
    num_heads: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_len: int = 256 #Dont need 512 as WMT dataset max length is less than 200
    pad_idx: int = 0


class TransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        encoder_attn_impl: Optional[AttentionBase] = None,
        decoder_self_attn_impl: Optional[AttentionBase] = None,
        decoder_cross_attn_impl: Optional[AttentionBase] = None
    ):
        super().__init__()
        self.config = config

        #Vocab size = input_size in assignment 3
        #d_model is embedding dimension
        self.src_embedding = nn.Embedding(config.src_vocab_size, config.d_model, padding_idx=config.pad_idx)
        self.tgt_embedding = nn.Embedding(config.tgt_vocab_size, config.d_model, padding_idx=config.pad_idx)

        #Sinusoidal scales to any length
        self.pos_encoder = SinusoidalPositionalEncoding(config.d_model, config.max_len, dropout=config.dropout)
        self.pos_decoder = SinusoidalPositionalEncoding(config.d_model, config.max_len, dropout=config.dropout)

        self.encoder = Encoder(
            num_layers=config.num_encoder_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            attn_impl=encoder_attn_impl
        )

        self.decoder = Decoder(
            num_layers=config.num_decoder_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            self_attn_impl=decoder_self_attn_impl,
            cross_attn_impl=decoder_cross_attn_impl
        )

        self.output_projection = nn.Linear(config.d_model, config.tgt_vocab_size)

    def encode(
        self,
        src_tokens: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.src_embedding(src_tokens) * math.sqrt(self.config.d_model)
        x = self.pos_encoder(x)
        memory = self.encoder(x, src_mask=None, src_key_padding_mask=src_key_padding_mask)
        return memory

    def decode(
        self,
        tgt_tokens: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.tgt_embedding(tgt_tokens) * math.sqrt(self.config.d_model)
        x = self.pos_decoder(x)
        out = self.decoder(
            x,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        logits = self.output_projection(out)
        return logits

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens_input: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        memory = self.encode(src_tokens, src_key_padding_mask=src_key_padding_mask)
        logits = self.decode(
            tgt_tokens_input,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask
        )
        return logits

    @staticmethod
    def generate_square_subsequent_mask(T: int, device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
        return mask


# =========================
# Simple tokenizer / vocab
# =========================

SPECIAL_TOKENS = {
    "<pad>": 0,
    "<sos>": 1,
    "<eos>": 2,
    "<unk>": 3,
}


def tokenize(text: str) -> List[str]:
    return text.strip().split()


def build_vocab(texts: List[str], min_freq: int = 2, max_size: int = 32000) -> Dict[str, int]:
    from collections import Counter

    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))

    vocab = dict(SPECIAL_TOKENS)
    for token, freq in counter.most_common():
        if freq < min_freq:
            continue
        if token in vocab:
            continue
        if len(vocab) >= max_size:
            break
        #Assign the length of the vocab as the index for the token based on the order of most_common token order
        vocab[token] = len(vocab)
    return vocab


def encode_sentence(text: str, vocab: Dict[str, int], max_len: int) -> List[int]:
    tokens = tokenize(text)
    ids = [vocab.get(tok, SPECIAL_TOKENS["<unk>"]) for tok in tokens]
    ids = [SPECIAL_TOKENS["<sos>"]] + ids + [SPECIAL_TOKENS["<eos>"]]
    if len(ids) > max_len:
        ids = ids[:max_len]
        ids[-1] = SPECIAL_TOKENS["<eos>"]
    return ids


def pad_sequence(ids: List[int], max_len: int, pad_idx: int) -> List[int]:
    return ids + [pad_idx] * (max_len - len(ids))


# =========================
# WMT14 DataModule via Hugging Face
# =========================

class WMT14DataModule:
    def __init__(self, batch_size: int, max_len: int, src_lang: str = "en", tgt_lang: str = "de"):
        self.batch_size = batch_size
        self.max_len = max_len
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        self.raw_train = load_dataset("wmt14", "de-en", split="train")
        self.raw_val = load_dataset("wmt14", "de-en", split="validation[:1%]")
        
        #Sample the data to make it smaller for easy training - 50K
        src_texts = [ex["translation"][self.src_lang] for ex in self.raw_train.select(range(50000))]
        tgt_texts = [ex["translation"][self.tgt_lang] for ex in self.raw_train.select(range(50000))]

        self.src_vocab = build_vocab(src_texts)
        self.tgt_vocab = build_vocab(tgt_texts)

        self.pad_idx = SPECIAL_TOKENS["<pad>"]
        self.src_vocab_size = len(self.src_vocab)
        self.tgt_vocab_size = len(self.tgt_vocab)

    def _encode_pair(self, example):
        src = example["translation"][self.src_lang]
        tgt = example["translation"][self.tgt_lang]

        src_ids = encode_sentence(src, self.src_vocab, self.max_len)
        tgt_ids = encode_sentence(tgt, self.tgt_vocab, self.max_len)

        src_ids = pad_sequence(src_ids, self.max_len, self.pad_idx)
        tgt_ids = pad_sequence(tgt_ids, self.max_len, self.pad_idx)

        return {"src_ids": src_ids, "tgt_ids": tgt_ids}

    def _build_dataset(self, raw_ds):
        ds = raw_ds.map(self._encode_pair, remove_columns=raw_ds.column_names, num_proc=4)
        ds.set_format(type="torch", columns=["src_ids", "tgt_ids"])
        return ds

    def setup(self):
        self.train_ds = self._build_dataset(self.raw_train)
        self.val_ds = self._build_dataset(self.raw_val)

    def collate_fn(self, batch):
        src = torch.stack([b["src_ids"] for b in batch], dim=0)
        tgt = torch.stack([b["tgt_ids"] for b in batch], dim=0)
        return src, tgt

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.collate_fn
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.collate_fn
        )

    def test_dataloader(self):
        return self.val_dataloader()


# =========================
# Training pipeline
# =========================

class TransformerTrainer:
    def __init__(
        self,
        model: TransformerSeq2Seq,
        data_module: WMT14DataModule,
        device: torch.device,
        lr: float = 5e-4,
        label_smoothing: float = 0.1
    ):
        self.model = model.to(device)
        self.data_module = data_module
        self.device = device

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            betas=(0.9, 0.98),
            eps=1e-9
        )
        self.label_smoothing = label_smoothing

    def _compute_loss(self, logits: torch.Tensor, targets: torch.Tensor, pad_idx: int) -> torch.Tensor:
        N, T, V = logits.shape
        logits = logits.reshape(N * T, V)
        targets = targets.reshape(N * T)

        if self.label_smoothing > 0.0:
            with torch.no_grad():
                true_dist = torch.zeros_like(logits)
                true_dist.fill_(self.label_smoothing / (V - 1))
                ignore = targets == pad_idx
                non_pad = ~ignore
                true_dist[non_pad, targets[non_pad]] = 1.0 - self.label_smoothing
                true_dist[ignore] = 0.0

            log_probs = F.log_softmax(logits, dim=-1)
            loss = -(true_dist * log_probs).sum(dim=-1)
            loss = loss[targets != pad_idx].mean()
        else:
            loss = F.cross_entropy(
                logits, targets,
                ignore_index=pad_idx
            )
        return loss

    def train_one_epoch(self, epoch: int):
        self.model.train()
        train_loader = self.data_module.train_dataloader()
        pad_idx = self.data_module.pad_idx

        for step, (src, tgt) in enumerate(train_loader):
            src = src.to(self.device)
            tgt = tgt.to(self.device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            src_key_padding_mask = (src == pad_idx)
            tgt_key_padding_mask = (tgt_input == pad_idx)

            T_tgt = tgt_input.size(1)
            tgt_mask = self.model.generate_square_subsequent_mask(T_tgt, self.device)

            logits = self.model(
                src_tokens=src,
                tgt_tokens_input=tgt_input,
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                tgt_mask=tgt_mask
            )

            loss = self._compute_loss(logits, tgt_output, pad_idx)

            if torch.isnan(loss) or torch.isinf(loss):
                print("NaN/Inf loss detected, aborting this batch.")
                print("logits stats:", logits.min().item(), logits.max().item())
                break

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            if step % 100 == 0:
                print(f"Epoch {epoch} Step {step} Loss {loss.item():.4f}")

    def validate(self, epoch: int):
        self.model.eval()
        val_loader = self.data_module.val_dataloader()
        pad_idx = self.data_module.pad_idx
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for src, tgt in val_loader:
                src = src.to(self.device)
                tgt = tgt.to(self.device)

                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]

                src_key_padding_mask = (src == pad_idx)
                tgt_key_padding_mask = (tgt_input == pad_idx)

                T_tgt = tgt_input.size(1)
                tgt_mask = self.model.generate_square_subsequent_mask(T_tgt, self.device)

                logits = self.model(
                    src_tokens=src,
                    tgt_tokens_input=tgt_input,
                    src_key_padding_mask=src_key_padding_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    tgt_mask=tgt_mask
                )

                loss = self._compute_loss(logits, tgt_output, pad_idx)
                non_pad = (tgt_output != pad_idx).sum().item()
                total_loss += loss.item() * non_pad
                total_tokens += non_pad

        avg_loss = total_loss / max(total_tokens, 1)
        print(f"Epoch {epoch} Validation Loss {avg_loss:.4f}")

    def fit(self, num_epochs: int):
        for epoch in range(1, num_epochs + 1):
            self.train_one_epoch(epoch)
            self.validate(epoch)


# =========================
# Wiring function and main
# =========================

def build_model_and_trainer(use_talking_heads: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #data_module = WMT14DataModule(batch_size=32, max_len=64)
    data_module = WMT14DataModule(batch_size=64, max_len=64)  
    data_module.setup()

    config = TransformerConfig(
        src_vocab_size=data_module.src_vocab_size,
        tgt_vocab_size=data_module.tgt_vocab_size,
        d_model=512,
        num_heads=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1,
        max_len=data_module.max_len,
        pad_idx=data_module.pad_idx
    )

    if use_talking_heads:
        enc_attn = TalkingHeadsAttention(config.d_model, config.num_heads, config.dropout)
        dec_self_attn = TalkingHeadsAttention(config.d_model, config.num_heads, config.dropout)
        dec_cross_attn = TalkingHeadsAttention(config.d_model, config.num_heads, config.dropout)
        lr = 1e-4
        label_smoothing = 0.0
    else:
        enc_attn = None
        dec_self_attn = None
        dec_cross_attn = None
        lr = 5e-4
        label_smoothing = 0.1

    model = TransformerSeq2Seq(
        config,
        encoder_attn_impl=enc_attn,
        decoder_self_attn_impl=dec_self_attn,
        decoder_cross_attn_impl=dec_cross_attn
    )
    trainer = TransformerTrainer(
        model=model,
        data_module=data_module,
        device=device,
        lr=lr,
        label_smoothing=label_smoothing
    )
    return model, trainer, data_module, device

# =========================
# Sanity check helper
# =========================

def sanity_check_one_batch(model, trainer, data_module, device):
    model.eval()
    trainer.label_smoothing = 0.0
    loader = data_module.train_dataloader()
    src, tgt = next(iter(loader))
    src, tgt = src.to(device), tgt.to(device)

    pad_idx = data_module.pad_idx
    tgt_input = tgt[:, :-1]
    tgt_output = tgt[:, 1:]

    src_key_padding_mask = (src == pad_idx)
    tgt_key_padding_mask = (tgt_input == pad_idx)

    T_tgt = tgt_input.size(1)
    tgt_mask = model.generate_square_subsequent_mask(T_tgt, device)

    with torch.no_grad():
        logits = model(
            src_tokens=src,
            tgt_tokens_input=tgt_input,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            tgt_mask=tgt_mask
        )
        loss = trainer._compute_loss(logits, tgt_output, pad_idx)

    print("Sanity-check batch loss:", loss.item())
    print("Logits stats: min", logits.min().item(), "max", logits.max().item())
    return loss.item()
