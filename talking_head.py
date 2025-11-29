from base import *

class TalkingHeadsAttention(AttentionBase):
    """
    Talking-Heads multi-head attention (stabilized version), earlier it was giving NaN losses.

    - Uses standard Q/K/V + scaled dot-product attention.
    - Head-mixing across heads is:
        * Pre-softmax: DISABLED initially for stability.
        * Post-softmax: enabled, but initialized to identity and followed by renormalization.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        # Standard QKV projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # Head-mixing projections (H x H)
        self.pre_softmax_head_mix = nn.Linear(num_heads, num_heads, bias=False)
        self.post_softmax_head_mix = nn.Linear(num_heads, num_heads, bias=False)

        # Initialize mixing as identity - same as vanilla multi-head
        with torch.no_grad():
            self.pre_softmax_head_mix.weight.copy_(torch.eye(num_heads))
            self.post_softmax_head_mix.weight.copy_(torch.eye(num_heads))

        # Output projection
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x: torch.Tensor, N: int, T: int) -> torch.Tensor:
        # (N, T, d_model) -> (N, H, T, d_head)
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

        Q = self._shape(self.W_q(query), N, T_q)   # (N, H, T_q, d_h)
        K = self._shape(self.W_k(key),   N, T_k)   # (N, H, T_k, d_h)
        V = self._shape(self.W_v(value), N, T_k)   # (N, H, T_k, d_h)

        # Raw scores: (N, H, T_q, T_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Standard masking before any mixing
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

        # --- Pre-softmax head mixing (DISABLED for stability) ---
        # Uncomment the block below and keep masks+clamp.
        # scores_th = scores.permute(0, 2, 3, 1)            # (N, T_q, T_k, H)
        # scores_th = self.pre_softmax_head_mix(scores_th)  # linear over head dim
        # scores = scores_th.permute(0, 3, 1, 2)            # (N, H, T_q, T_k)
        #
        # # Re-apply masks (in case mixing disturbed them)
        # if key_padding_mask is not None:
        #     mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
        #     scores = scores.masked_fill(mask, float("-inf"))
        # if attn_mask is not None:
        #     if attn_mask.dim() == 2:
        #         scores = scores.masked_fill(attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        #     elif attn_mask.dim() == 3:
        #         scores = scores.masked_fill(attn_mask.unsqueeze(1), float("-inf"))
        #     else:
        #         scores = scores.masked_fill(attn_mask, float("-inf"))

        # Clamp to a safe numeric range
        scores = torch.clamp(scores, min=-1e4, max=1e4)

        # Softmax over keys
        attn_weights = F.softmax(scores, dim=-1)

        # --- Post-softmax head mixing + renormalization ---
        # Mix across heads but preserve a valid distribution over keys.
        attn_th = attn_weights.permute(0, 2, 3, 1)        # (N, T_q, T_k, H)
        attn_th = self.post_softmax_head_mix(attn_th)     # linear over heads
        attn_weights = attn_th.permute(0, 3, 1, 2)        # (N, H, T_q, T_k)

        # Ensure non-negative and renormalize across keys
        attn_weights = torch.clamp(attn_weights, min=0.0)
        attn_sum = attn_weights.sum(dim=-1, keepdim=True)  # (N, H, T_q, 1)
        attn_weights = attn_weights / (attn_sum + 1e-9)

        attn_weights = self.dropout(attn_weights)

        # Context: (N, H, T_q, d_h)
        context = torch.matmul(attn_weights, V)
        # Merge heads: (N, T_q, d_model)
        context = context.transpose(1, 2).contiguous().view(N, T_q, self.d_model)
        output = self.W_o(context)
        return output, attn_weights
