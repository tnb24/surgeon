"""The model jobs: load GPT-2, analyze a prompt, and compare two completions."""
import codecs
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

from .gpt2 import CONTEXT, GPT2, LAYERS, NEURONS, Cache

CACHE = Path(os.environ.get('HF_HOME') or Path(__file__).resolve().parents[1] / '.cache' / 'huggingface') / 'hub'
MODEL = 'openai-community/gpt2'
REVISION = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
END_OF_TEXT = '<|endoftext|>'
PEAK = -1  # The token index that selects the peak activation of each neuron.
BRANCHES = ('baseline', 'modified')
TOP_TOKENS = 8
MAX_THREADS = 8

# The GPT-2 vocabulary writes each byte as one printable character. A byte that
# has no printable character uses the next free character from 256.
PRINTABLE = [*range(33, 127), *range(161, 173), *range(174, 256)]
OTHER = [byte for byte in range(256) if byte not in PRINTABLE]
BYTE_OF_CHAR = {chr(byte): byte for byte in PRINTABLE} | {chr(256 + i): byte for i, byte in enumerate(OTHER)}


class ModelUnavailable(RuntimeError):
    """The model cannot accept a job now."""


def model_file(name):
    """Return the path of one model file. Download the file only when the cache does not have it."""
    return hf_hub_download(MODEL, name, revision=REVISION, cache_dir=CACHE)


def enabled(edits):
    return [edit for edit in edits if edit.get('enabled', True)]


class Runtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = 'idle'
        self.error = None
        self.tokenizer = None
        self.model = None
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
                self.tokenizer = Tokenizer.from_file(model_file('tokenizer.json'))
                self.state = 'Loading GPT-2 weights'
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
                torch.set_num_threads(min(MAX_THREADS, os.cpu_count() or MAX_THREADS))
                self.model = GPT2(load_file(model_file('model.safetensors')), self.device)
                self.load_seconds = time.perf_counter() - started
                self.state = 'ready'
            except Exception as exc:
                self.state = 'error'
                self.error = str(exc)

    @contextmanager
    def job(self):
        """Give one caller the model."""
        if self.model is None:
            raise ModelUnavailable(self.error or 'Model is still loading')
        if not self.lock.acquire(blocking=False):
            raise ModelUnavailable('The model is busy. Stop the current run or wait for it to finish.')
        try:
            with torch.inference_mode():
                yield
        finally:
            self.lock.release()

    def encode(self, prompt, max_new=0):
        ids = self.tokenizer.encode(prompt).ids
        if not ids:
            raise ValueError('Enter a prompt first.')
        if len(ids) + max_new > CONTEXT:
            raise ValueError(f'{len(ids)} prompt tokens + {max_new} output tokens exceeds the {CONTEXT:,}-token limit.')
        return torch.tensor([ids], device=self.device)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def token_labels(self, ids):
        """Return the text of each token. The labels join to the decoded prompt.

        One character can span some tokens. The last of these tokens gets the
        character, and the earlier tokens get an empty label.
        """
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        labels = []
        for piece in map(self.tokenizer.id_to_token, ids):
            if all(c in BYTE_OF_CHAR for c in piece):
                labels.append(decoder.decode(bytes(BYTE_OF_CHAR[c] for c in piece)))
            else:
                labels.append(decoder.decode(b'', final=True) + piece)
        labels[-1] += decoder.decode(b'', final=True)
        return labels

    def analyze(self, prompt, edits=()):
        """Keep the activations of all layers for the unmodified model.

        When `edits` has an enabled edit, also keep the activations of the edited model.
        """
        with self.job():
            start = time.perf_counter()
            ids = self.encode(prompt)
            edits = enabled(edits)
            branches = BRANCHES if edits else BRANCHES[:1]
            acts = torch.empty(len(branches), LAYERS, ids.shape[1], NEURONS)
            self.model.forward(ids.expand(len(branches), -1), edits, capture=acts)
            tokens = self.token_labels(ids[0].tolist())
            self.analysis = {'id': uuid.uuid4().hex, 'tokens': tokens, 'acts': dict(zip(branches, acts))}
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

    def token_activations(self, analysis_id, token, branch='baseline'):
        """Return the activations of all layers at one token, with the shape (layer, neuron)."""
        acts = self.branch_activations(analysis_id, branch)
        if not 0 <= token < acts.shape[1]:
            raise ValueError('Invalid token index')
        return acts[:, token]

    def layer_summary(self, analysis_id, layer, token=PEAK):
        """Return one value for each neuron: the peak (token = PEAK) or the value at `token`."""
        acts = self.branch_activations(analysis_id)[layer]
        if not PEAK <= token < acts.shape[0]:
            raise ValueError('Invalid token index')
        positions = acts.abs().argmax(dim=0) if token == PEAK else torch.full((NEURONS,), token)
        values = acts[positions, torch.arange(NEURONS)]
        return {'values': values.tolist(), 'positions': positions.tolist()}

    def neuron_trace(self, analysis_id, layer, neuron):
        """Return the activation of one neuron at each prompt token."""
        return {'trace': self.branch_activations(analysis_id)[layer, :, neuron].tolist()}

    def generate(self, prompt, edits, max_new, cancel, emit):
        """Greedy-decode a baseline branch and a modified branch from the same prompt.

        Send each event to `emit`. Stop without an error when `cancel` is set.
        """
        with self.job():
            ids = self.encode(prompt, max_new)
            emit({'type': 'start', 'prompt_tokens': ids.shape[1], 'model': MODEL, 'revision': REVISION})
            edits = enabled(edits)
            # One batch holds the two branches. PyTorch uses only one CPU core for a
            # batch of one row, so two rows are faster, also without edits.
            rows = {'baseline': 0, 'modified': 1 if edits else 0}
            outputs = {branch: [] for branch in BRANCHES}
            active = list(BRANCHES)
            timing = {}
            end_id = self.tokenizer.token_to_id(END_OF_TEXT)
            cache = Cache(len(BRANCHES), ids.shape[1] + max_new, self.device)
            current = ids.expand(len(BRANCHES), -1)
            start = time.perf_counter()
            for step in range(max_new):
                if cancel.is_set():
                    return
                logits = self.model.logits(self.model.forward(current, edits, cache)[:, -1])
                if step == 0:
                    probabilities = logits.softmax(-1).cpu()
                    first_token_seconds = time.perf_counter() - start
                next_ids = logits.argmax(-1)
                current = next_ids[:, None]
                next_ids = next_ids.tolist()
                for branch in list(active):
                    output = outputs[branch]
                    output.append(next_ids[rows[branch]])
                    emit({'type': 'text', 'branch': branch, 'text': self.decode(output), 'count': len(output)})
                    if output[-1] == end_id or len(output) == max_new:
                        active.remove(branch)
                        timing[branch] = time.perf_counter() - start
                if not active:
                    break
            for branch in BRANCHES:
                emit({'type': 'timing', 'branch': branch, 'seconds': timing[branch],
                      'first_token_seconds': first_token_seconds, 'tokens': len(outputs[branch])})
            changes = self.probability_changes(*(probabilities[rows[branch]] for branch in BRANCHES))
            emit({'type': 'probabilities', 'items': changes})

    def probability_changes(self, baseline, modified):
        """Compare the top tokens of the two branches. Put the largest gain first."""
        top = torch.cat((baseline.topk(TOP_TOKENS).indices, modified.topk(TOP_TOKENS).indices))
        indices = torch.unique(top)
        order = (modified[indices] - baseline[indices]).argsort(descending=True, stable=True)
        return [{'token': self.decode([i]), 'baseline': float(baseline[i]), 'modified': float(modified[i])}
                for i in indices[order].tolist()]
