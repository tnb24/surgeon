"""GPT-2 runtime: load the model, capture MLP activations, and edit neurons.

A neuron is one post-GELU MLP activation. The runtime reads and edits the
activation with a forward pre-hook on `transformer.h[layer].mlp.c_proj`.
"""
import codecs
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

# Set the cache location before Transformers reads the environment.
os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parents[1] / '.cache' / 'huggingface'))

import torch  # noqa: E402
from transformers import AutoTokenizer, GPT2LMHeadModel  # noqa: E402
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode  # noqa: E402

MODEL = 'openai-community/gpt2'
REVISION = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
LAYERS = 12
NEURONS = 3072
CONTEXT = 1024
PEAK = -1  # The token index that selects the peak activation of each neuron.
BRANCHES = ('baseline', 'modified')
TOP_TOKENS = 8
MAX_THREADS = 8

# Each operation takes the activations of one neuron and the edit value.
OPERATIONS = {
    'add': lambda h, value: h + value,
    'multiply': lambda h, value: h * value,
    'set': lambda h, value: torch.full_like(h, value),
    'ablate': lambda h, value: torch.zeros_like(h),
}

# The GPT-2 vocabulary writes each byte as one printable character.
BYTE_OF_CHAR = {char: byte for byte, char in bytes_to_unicode().items()}


class ModelUnavailable(RuntimeError):
    """The model cannot accept a job now."""


class Cancelled(Exception):
    """The client stopped the run."""


def pretrained(cls, **options):
    """Load from the local cache. Download only when the cache has no complete copy."""
    try:
        return cls.from_pretrained(MODEL, revision=REVISION, local_files_only=True, **options)
    except Exception:
        # A partial cache does not always give OSError. When the cache has
        # config.json but no weights file, Transformers 4.57 gives AttributeError.
        return cls.from_pretrained(MODEL, revision=REVISION, **options)


class Runtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = 'idle'
        self.error = None
        self.tokenizer = None
        self.model = None
        self.edits = []
        self.capture = None
        self.analysis = None
        self.device = 'cpu'
        self.load_seconds = None

    @property
    def busy(self):
        return self.lock.locked()

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            try:
                started = time.perf_counter()
                self.error = None
                self.state = 'Loading tokenizer'
                self.tokenizer = pretrained(AutoTokenizer)
                self.state = 'Loading GPT-2 weights'
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
                torch.set_num_threads(min(MAX_THREADS, os.cpu_count() or MAX_THREADS))
                model = pretrained(GPT2LMHeadModel, dtype=torch.float32)
                model.to(self.device).eval()
                for layer, block in enumerate(model.transformer.h):
                    block.mlp.c_proj.register_forward_pre_hook(self.make_hook(layer))
                self.model = model
                self.load_seconds = time.perf_counter() - started
                self.state = 'ready'
            except Exception as exc:
                self.state = 'error'
                self.error = str(exc)

    def make_hook(self, layer):
        """Return the pre-hook that captures and edits the activations of one layer."""
        def hook(module, inputs):
            h = inputs[0]
            edits = [e for e in self.edits if e['layer'] == layer]
            if edits:
                h = h.clone()
                for e in edits:
                    n = e['neuron']
                    h[..., n] = OPERATIONS[e['mode']](h[..., n], e['value'])
            if self.capture is not None:
                # The capture keeps the activations after the edits.
                self.capture[layer] = h[0].detach().float().cpu()
            return (h,) if edits else None
        return hook

    @contextmanager
    def job(self):
        """Give one caller the model. Clear the request state when the job ends."""
        if self.model is None:
            raise ModelUnavailable(self.error or 'Model is still loading')
        if not self.lock.acquire(blocking=False):
            raise ModelUnavailable('The model is busy. Stop the current run or wait for it to finish.')
        try:
            with torch.inference_mode():
                yield
        finally:
            self.edits = []
            self.capture = None
            self.lock.release()

    def encode(self, prompt, max_new=0):
        ids = self.tokenizer.encode(prompt)
        if not ids:
            raise ValueError('Enter a prompt first.')
        if len(ids) + max_new > CONTEXT:
            raise ValueError(f'{len(ids)} prompt tokens + {max_new} output tokens exceeds the {CONTEXT:,}-token limit.')
        return torch.tensor([ids], device=self.device)

    def token_labels(self, ids):
        """Return the text of each token. The labels join to the decoded prompt.

        One character can span some tokens. The last of these tokens gets the
        character, and the earlier tokens get an empty label.
        """
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        labels = []
        for piece in self.tokenizer.convert_ids_to_tokens(ids):
            if all(c in BYTE_OF_CHAR for c in piece):
                labels.append(decoder.decode(bytes(BYTE_OF_CHAR[c] for c in piece)))
            else:
                labels.append(decoder.decode(b'', final=True) + piece)
        labels[-1] += decoder.decode(b'', final=True)
        return labels

    def capture_run(self, ids, edits):
        """Run the model with `edits` and return the activations of all layers."""
        self.edits = edits
        self.capture = {}
        self.model(ids, use_cache=False)
        return torch.stack([self.capture[layer] for layer in range(LAYERS)])

    def analyze(self, prompt, edits=()):
        """Keep the activations of all layers for the unmodified model.

        When `edits` has an enabled edit, also keep the activations of the edited model.
        """
        with self.job():
            start = time.perf_counter()
            ids = self.encode(prompt)
            edits = [edit for edit in edits if edit.get('enabled', True)]
            acts = {'baseline': self.capture_run(ids, [])}
            if edits:
                acts['modified'] = self.capture_run(ids, edits)
            tokens = self.token_labels(ids[0].tolist())
            self.analysis = {'id': uuid.uuid4().hex, 'tokens': tokens, 'acts': acts}
            return {'id': self.analysis['id'], 'tokens': tokens, 'edited': bool(edits),
                    'seconds': time.perf_counter() - start}

    def branch_activations(self, analysis_id, branch='baseline'):
        """Return the activations of one branch, with the shape (layer, token, neuron)."""
        a = self.analysis
        if not a or a['id'] != analysis_id:
            raise LookupError('This analysis has expired. Analyze the prompt again.')
        if branch not in a['acts']:
            raise LookupError('This analysis has no edited run. Add an edit and analyze again.')
        return a['acts'][branch]

    def layer_activations(self, analysis_id, layer):
        return self.branch_activations(analysis_id)[layer]

    def token_activations(self, analysis_id, token, branch='baseline'):
        """Return the activations of all layers at one token, with the shape (layer, neuron)."""
        acts = self.branch_activations(analysis_id, branch)
        if not 0 <= token < acts.shape[1]:
            raise ValueError('Invalid token index')
        return acts[:, token]

    def layer_summary(self, analysis_id, layer, token=PEAK):
        """Return one value for each neuron: the peak (token = PEAK) or the value at `token`."""
        acts = self.layer_activations(analysis_id, layer)
        if not PEAK <= token < acts.shape[0]:
            raise ValueError('Invalid token index')
        positions = acts.abs().argmax(dim=0) if token == PEAK else torch.full((NEURONS,), token, dtype=torch.long)
        values = acts[positions, torch.arange(NEURONS)]
        return {'values': values.tolist(), 'positions': positions.tolist()}

    def neuron_trace(self, analysis_id, layer, neuron):
        """Return the activation of one neuron at each prompt token."""
        return {'trace': self.layer_activations(analysis_id, layer)[:, neuron].tolist()}

    def generate(self, prompt, edits, max_new, cancel, emit):
        """Decode a baseline branch and a modified branch from the same prompt.

        Send each event to `emit`. Stop without an error when `cancel` is set.
        """
        with self.job():
            ids = self.encode(prompt, max_new)
            emit({'type': 'start', 'prompt_tokens': ids.shape[1], 'model': MODEL, 'revision': REVISION})
            try:
                self.edits = []
                baseline = self.decode('baseline', ids, max_new, cancel, emit)
                self.edits = [edit for edit in edits if edit.get('enabled', True)]
                modified = self.decode('modified', ids, max_new, cancel, emit)
            except Cancelled:
                return
            emit({'type': 'probabilities', 'items': self.probability_changes(baseline, modified)})

    def decode(self, branch, ids, max_new, cancel, emit):
        """Greedy-decode one branch with a new KV cache and the current edits.

        Return the next-token probabilities at the end of the prompt.
        """
        start = time.perf_counter()
        cache, current, output = None, ids, []
        probabilities = first_token_seconds = None
        for step in range(max_new):
            if cancel.is_set():
                raise Cancelled
            result = self.model(current, past_key_values=cache, use_cache=True)
            logits = result.logits[0, -1].float()
            if step == 0:
                probabilities = logits.softmax(-1).cpu()
                first_token_seconds = time.perf_counter() - start
            next_id = int(logits.argmax())
            output.append(next_id)
            emit({'type': 'text', 'branch': branch, 'text': self.tokenizer.decode(output), 'count': len(output)})
            if next_id == self.tokenizer.eos_token_id:
                break
            cache = result.past_key_values
            current = torch.tensor([[next_id]], device=self.device)
        emit({'type': 'timing', 'branch': branch, 'seconds': time.perf_counter() - start,
              'first_token_seconds': first_token_seconds, 'tokens': len(output)})
        return probabilities

    def probability_changes(self, baseline, modified):
        """Compare the top tokens of the two branches. Put the largest gain first."""
        top = torch.cat((baseline.topk(TOP_TOKENS).indices, modified.topk(TOP_TOKENS).indices))
        indices = torch.unique(top)
        order = (modified[indices] - baseline[indices]).argsort(descending=True, stable=True)
        return [{'token': self.tokenizer.decode([i]), 'baseline': float(baseline[i]), 'modified': float(modified[i])}
                for i in indices[order].tolist()]
