# minigpt.py -- The tiny ChatGPT brain, built from scratch.
#
# Every modern chat AI (ChatGPT, Claude, Gemini, Llama...) is built from the
# same basic recipe. The shapes and sizes differ enormously, but the ideas are
# identical:
#
#   1. TOKENS    Turn text into numbers.
#   2. EMBEDDING Turn each number into a list of "meaning" numbers (a vector).
#   3. ATTENTION Let every word look at earlier words to gather context.
#   4. MLP       A small neural network that "thinks" about what it gathered.
#   5. Repeat steps 3-4 several times.
#   6. HEAD      Predict the most likely NEXT token.
#
# That's what "GPT" means: Generative (it generates text), Pre-trained
# (it learned from lots of text first), Transformer (the attention blocks).

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    """The size of our brain. Change these numbers and you get a bigger/smaller model."""
    vocab_size: int = 80     # how many different characters/words we know
    block_size: int = 256    # how many tokens of context it can see at once
    n_layer: int = 4         # how many Transformer blocks are stacked
    n_head: int = 4          # how many "attention heads" (ways to pay attention)
    n_embd: int = 256        # width: how many numbers describe each token
    dropout: float = 0.1     # randomly ignore 10% of connections to prevent memorizing


class CausalSelfAttention(nn.Module):
    """Attention = 'which earlier tokens matter for predicting what comes next?'

    Each token makes three vectors:
      Query (Q): what am I looking for?
      Key   (K): what do I contain?
      Value (V): what should I pass on if you pay attention to me?

    Q matches against K to give a score, scores become weights, and the
    weighted mix of V is the new, context-aware version of each token.
    'Causal' means a token may only look at itself and the PAST, never the future.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # One learned matrix that produces Q, K and V for every token at once.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # Mix the attention results back together.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = config.dropout

    def forward(self, x):
        B, T, C = x.shape  # batch, time (tokens), channels (embedding size)

        # Ask every token for its query, key and value.
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Split into separate heads: (B, T, C) -> (B, n_head, T, head_dim)
        # Different heads can learn different jobs, e.g. grammar vs. names.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # PyTorch's fast built-in attention: scores = QK^T/sqrt(d), mask future,
        # softmax, then multiply by V. is_causal=True applies the "no peeking
        # into the future" mask for us.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Put the heads back together: (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    """A mini 'thinking' network applied to each token separately.

    It expands the width 4x, bends the result with GELU (a smooth ReLU),
    and squeezes it back. This is where most of the model's knowledge lives.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return self.dropout(x)


class Block(nn.Module):
    """One Transformer block = attention -> think -> add back -> repeat.

    The "add back" parts are called residual connections. They let information
    and learning signals flow straight through the network, which is what makes
    deep networks trainable at all.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=False)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=False)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))   # talk to earlier tokens
        x = x + self.mlp(self.ln_2(x))    # think about what was said
        return x


class MiniGPT(nn.Module):
    """The whole language model: embeddings -> blocks -> next-token scores."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # A learned vector for every token ID and every position 0..block_size-1.
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=False)

        # Turns the final hidden vector into one score per vocabulary item.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the input meaning of a token and its output score share
        # the same numbers. Saves parameters and helps small models learn faster.
        self.lm_head.weight = self.tok_emb.weight

        # Small random initialization. Scale down the output projections by
        # 1/sqrt(2*n_layer) so the residual stream starts calm and stable.
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        """idx: (B, T) token IDs. Returns (logits, loss or None).

        logits[b, t, v] = the model's unnormalized score that token v is next
        after idx[b, :t+1]. Training compares these scores with the true next
        token using cross-entropy loss (lower is better; random guessing would
        be ln(vocab_size), about 4.2 for our vocabulary).
        """
        B, T = idx.shape
        assert T <= self.config.block_size, "sequence longer than block_size"

        positions = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)  # (B, T, C)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Every position predicts the next token, so one sequence gives T
            # little learning examples at once. That is why transformers are
            # so efficient to train: no human labels needed, just text.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_id=None):
        """Generate text one token at a time.

        temperature: low (0.5) = safe and repetitive, high (1.2) = wild/random.
                     temperature=0 means always pick the single most likely token.
        top_k: only consider the k most likely next tokens at each step.
        stop_id: optional token ID that ends generation (e.g. newline marker).
        """
        self.eval()
        for _ in range(max_new_tokens):
            # The model only sees the last block_size tokens.
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # scores for the NEXT token

            if temperature <= 0:
                # Greedy decoding: always take the single best guess.
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    top_vals = torch.topk(logits, k).values
                    cutoff = top_vals[:, [-1]]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))

                probs = F.softmax(logits, dim=-1)            # scores -> probabilities
                next_id = torch.multinomial(probs, num_samples=1)  # roll a weighted die

            idx = torch.cat((idx, next_id), dim=1)
            if stop_id is not None and next_id.item() == stop_id:
                break
        return idx
