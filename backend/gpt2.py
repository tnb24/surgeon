"""GPT-2 small as plain tensor operations.

A neuron is one post-GELU MLP activation. `GPT2.forward` computes these
activations, so it can also edit them and capture them.
"""
import torch
import torch.nn.functional as F

LAYERS = 12
HEADS = 12
WIDTH = 768
NEURONS = 4 * WIDTH
CONTEXT = 1024

# Each operation takes the activations of one neuron and the edit value.
OPERATIONS = {
    'add': lambda h, value: h + value,
    'multiply': lambda h, value: h * value,
    'set': lambda h, value: torch.full_like(h, value),
    'ablate': lambda h, value: torch.zeros_like(h),
}


class Cache:
    """The attention keys and values of the tokens that the model has read."""

    def __init__(self, rows, tokens, device):
        shape = (LAYERS, rows, HEADS, tokens, WIDTH // HEADS)
        self.keys = torch.empty(shape, device=device)
        self.values = torch.empty(shape, device=device)
        self.length = 0

    def append(self, layer, keys, values):
        """Store the new keys and values of one layer. Return all of them."""
        end = self.length + keys.shape[2]
        self.keys[layer, :, :, self.length:end] = keys
        self.values[layer, :, :, self.length:end] = values
        return self.keys[layer, :, :, :end], self.values[layer, :, :, :end]


class GPT2:
    def __init__(self, weights, device):
        """Take the tensors of the `openai-community/gpt2` checkpoint, by name."""
        def part(name):
            # The checkpoint stores a matrix as (input, output). `F.linear` reads (output, input).
            weight = weights[f'{name}.weight'].t().contiguous()
            return weight.to(device), weights[f'{name}.bias'].to(device)

        names = ('ln_1', 'attn.c_attn', 'attn.c_proj', 'ln_2', 'mlp.c_fc', 'mlp.c_proj')
        self.blocks = [{name: part(f'h.{layer}.{name}') for name in names} for layer in range(LAYERS)]
        self.final_norm = part('ln_f')
        self.embedding = weights['wte.weight'].to(device)
        self.positions = weights['wpe.weight'].to(device)

    def forward(self, ids, edits=(), cache=None, capture=None):
        """Return the final hidden states, with the shape (row, token, width).

        The edits change only the last row. `capture` is a tensor with the shape
        (row, layer, token, neuron). It receives the activations after the edits.
        With a cache, send the full prompt first, and then one token at a time.
        """
        start = cache.length if cache is not None else 0
        x = self.embedding[ids] + self.positions[start:start + ids.shape[1]]
        for layer, block in enumerate(self.blocks):
            x = x + attention(block, x, layer, cache)
            h = F.gelu(F.linear(norm(x, block['ln_2']), *block['mlp.c_fc']), approximate='tanh')
            for e in edits:
                if e['layer'] == layer:
                    neuron = h[-1, :, e['neuron']]
                    neuron.copy_(OPERATIONS[e['mode']](neuron, e['value']))
            if capture is not None:
                capture[:, layer] = h
            x = x + F.linear(h, *block['mlp.c_proj'])
        if cache is not None:
            cache.length += ids.shape[1]
        return norm(x, self.final_norm)

    def logits(self, hidden):
        """Return the score of each vocabulary token."""
        return F.linear(hidden, self.embedding)


def norm(x, weights):
    return F.layer_norm(x, (WIDTH,), *weights)


def attention(block, x, layer, cache):
    rows, tokens, _ = x.shape
    parts = F.linear(norm(x, block['ln_1']), *block['attn.c_attn']).split(WIDTH, dim=-1)
    query, keys, values = (p.view(rows, tokens, HEADS, -1).transpose(1, 2) for p in parts)
    if cache is not None:
        keys, values = cache.append(layer, keys, values)
    # One new token can read all earlier tokens, so it needs no mask.
    mixed = F.scaled_dot_product_attention(query, keys, values, is_causal=tokens > 1)
    return F.linear(mixed.transpose(1, 2).reshape(rows, tokens, WIDTH), *block['attn.c_proj'])
