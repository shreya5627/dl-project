from base import * 
class MultiHeadAttention(AttentionBase):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x: torch.Tensor, N: int, T: int) -> torch.Tensor:
        return x.view(N, T, self.num_heads, self.d_head).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        N, T_q, _ = query.size()
        N, T_k, _ = key.size()

        Q = self._shape(self.W_q(query), N, T_q)
        K = self._shape(self.W_k(key), N, T_k)
        V = self._shape(self.W_v(value), N, T_k)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)

        if key_padding_mask is not None:
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (N, 1, 1, T_k)
            scores = scores.masked_fill(mask, float("-inf"))

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            elif attn_mask.dim() == 3:
                scores = scores.masked_fill(attn_mask.unsqueeze(1), float("-inf"))
            else:
                scores = scores.masked_fill(attn_mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(N, T_q, self.d_model)
        output = self.W_o(context)
        return output, attn_weights

