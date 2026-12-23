import threading

import pytest
import torch
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel

from backend.gpt2 import Cache
from backend.runtime import ModelUnavailable, Runtime, model_file

LAYER = 6
NEURON = 123
PROMPT = 'The city was quiet after the rain.'


def edit(mode, value, neuron=NEURON):
    return {'layer': LAYER, 'neuron': neuron, 'mode': mode, 'value': value}


def assert_logits_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def assert_acts_close(actual, expected):
    # The batch size changes the rounding error of an activation.
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.fixture(scope='module')
def runtime():
    r = Runtime()
    r.load()
    assert r.model is not None, r.error
    return r


@pytest.fixture(scope='module')
def reference():
    """The Transformers implementation with the same weights. The app does not use it."""
    model = GPT2LMHeadModel(GPT2Config()).eval()
    missing = model.transformer.load_state_dict(load_file(model_file('model.safetensors')), strict=False).missing_keys
    assert not missing
    return model


def logits(runtime, ids, edits=(), cache=None):
    return runtime.model.logits(runtime.model.forward(ids, edits, cache))


def reference_logits(reference, ids, mode, value):
    """Apply the edit to the output of `c_proj` instead of its input."""
    def add_delta(module, inputs, output):
        h = inputs[0][..., NEURON]
        delta = {'add': torch.full_like(h, value), 'multiply': h * (value - 1), 'set': value - h, 'ablate': -h}[mode]
        return output + delta.unsqueeze(-1) * module.weight[NEURON]

    hook = reference.transformer.h[LAYER].mlp.c_proj.register_forward_hook(add_delta)
    try:
        return reference(ids).logits
    finally:
        hook.remove()


def test_model_matches_reference(runtime, reference):
    with runtime.job():
        ids = runtime.encode(PROMPT)
        assert_logits_close(logits(runtime, ids), reference(ids).logits)


@pytest.mark.parametrize('mode, value', [('add', 0), ('multiply', 1)])
def test_identity_edit_keeps_logits(runtime, mode, value):
    with runtime.job():
        ids = runtime.encode(PROMPT)
        assert_logits_close(logits(runtime, ids, [edit(mode, value)]), logits(runtime, ids))


@pytest.mark.parametrize('mode, value', [('add', 5), ('multiply', 2), ('set', 3), ('ablate', 0)])
def test_edit_matches_reference(runtime, reference, mode, value):
    with runtime.job():
        ids = runtime.encode(PROMPT)
        edited = logits(runtime, ids, [edit(mode, value)])
        assert_logits_close(edited, reference_logits(reference, ids, mode, value))


def test_edit_changes_only_the_last_row(runtime):
    with runtime.job():
        ids = runtime.encode(PROMPT)
        both = logits(runtime, ids.expand(2, -1), [edit('add', 20)])
        assert_logits_close(both[:1], logits(runtime, ids))
        assert_logits_close(both[1:], logits(runtime, ids, [edit('add', 20)]))
        assert (both[1] - both[0]).abs().max() > 1e-2


@pytest.mark.parametrize('edits', [[], [edit('add', 5)]])
def test_cached_decode_matches_full_pass(runtime, edits):
    with runtime.job():
        ids = runtime.encode('A scientist walked into the quiet laboratory and discovered a strange machine.')
        cache = Cache(1, ids.shape[1], runtime.device)
        for i in range(ids.shape[1]):
            cached = logits(runtime, ids[:, i:i + 1], edits, cache)
            full = logits(runtime, ids[:, :i + 1], edits)
            assert_logits_close(cached[:, -1], full[:, -1])


def test_generate_matches_reference(runtime, reference):
    """The baseline branch equals the greedy output of the reference, also next to an edited branch."""
    events = []
    runtime.generate(PROMPT, [edit('add', 20, neuron=2130)], 12, threading.Event(), events.append)
    text = {e['branch']: e['text'] for e in events if e['type'] == 'text'}
    ids = runtime.encode(PROMPT)
    with torch.inference_mode():
        for _ in range(12):
            ids = torch.cat((ids, reference(ids).logits[:, -1:].argmax(-1)), dim=1)
    assert runtime.decode(ids[0].tolist()) == PROMPT + text['baseline']
    assert text['modified'] != text['baseline']


def test_generate_ignores_disabled_edit(runtime):
    prompt = 'The city was quiet after the rain. In the distance,'
    disabled = {**edit('add', 20, neuron=2130), 'enabled': False}
    events = []
    runtime.generate(prompt, [disabled], 1, threading.Event(), events.append)
    text = {e['branch']: e['text'] for e in events if e['type'] == 'text'}
    assert text['modified'] == text['baseline']
    probabilities = next(e['items'] for e in events if e['type'] == 'probabilities')
    assert all(p['modified'] == p['baseline'] for p in probabilities)


def test_cancelled_run_stops_and_releases_the_model(runtime):
    cancel = threading.Event()
    events = []

    def emit(event):
        events.append(event)
        if event['type'] == 'text':
            cancel.set()

    runtime.generate('The city was quiet', [edit('set', 20)], 30, cancel, emit)
    # The run stops after the first step, which sends one token for each branch.
    assert [e['type'] for e in events] == ['start', 'text', 'text']
    assert not runtime.busy


def test_edits_do_not_leak_into_the_next_job(runtime):
    before = runtime.token_activations(runtime.analyze(PROMPT)['id'], 2)
    runtime.generate(PROMPT, [edit('set', 20)], 2, threading.Event(), lambda event: None)
    runtime.analyze(PROMPT, [edit('set', 20)])
    after = runtime.token_activations(runtime.analyze(PROMPT)['id'], 2)
    torch.testing.assert_close(after, before)


def test_failed_job_releases_the_model(runtime):
    with pytest.raises(ValueError):
        with runtime.job():
            raise ValueError('test failure')
    assert not runtime.busy


def test_busy_model_rejects_job(runtime):
    with runtime.job():
        with pytest.raises(ModelUnavailable):
            runtime.analyze('The model is busy.')


@pytest.mark.parametrize('text', ['The ocean is full of life.', 'Café ☕ 日本語 🙂 naïve\n\tend', 'a<|endoftext|>b �'])
def test_token_labels_join_to_text(runtime, text):
    ids = runtime.tokenizer.encode(text).ids
    labels = runtime.token_labels(ids)
    assert len(labels) == len(ids)
    assert ''.join(labels) == runtime.decode(ids) == text


def test_analysis_summary_and_trace(runtime):
    a = runtime.analyze('The ocean is full of life.')
    summary = runtime.layer_summary(a['id'], LAYER)
    trace = runtime.neuron_trace(a['id'], LAYER, NEURON)['trace']
    assert runtime.analysis['acts']['baseline'].shape[0] == 12
    assert len(summary['values']) == 3072
    assert len(trace) == len(a['tokens'])
    assert trace[summary['positions'][NEURON]] == summary['values'][NEURON]
    with pytest.raises(LookupError):
        runtime.layer_summary('expired', LAYER)


def test_layer_summary_rejects_negative_token_below_peak(runtime):
    analysis = runtime.analyze('The ocean is blue.')
    with pytest.raises(ValueError, match='Invalid token index'):
        runtime.layer_summary(analysis['id'], LAYER, token=-2)


def test_encode_limits(runtime):
    with pytest.raises(ValueError):
        runtime.encode(' hello' * 1024, 1)
    with pytest.raises(ValueError):
        runtime.encode('')


def test_analysis_captures_the_edited_run(runtime):
    prompt = 'The city was quiet after the rain.'
    plain = runtime.analyze(prompt)
    assert plain['edited'] is False
    base = runtime.token_activations(plain['id'], 2, 'baseline')
    with pytest.raises(LookupError):
        runtime.token_activations(plain['id'], 2, 'modified')

    edited = runtime.analyze(prompt, [edit('set', 7), {**edit('add', 50, neuron=1), 'enabled': False}])
    assert edited['edited'] is True
    assert_acts_close(runtime.token_activations(edited['id'], 2, 'baseline'), base)
    modified = runtime.token_activations(edited['id'], 2, 'modified')
    assert modified.shape == (12, 3072)
    # The edited neuron shows the edited value. Earlier layers do not change.
    assert modified[LAYER, NEURON] == 7
    assert_acts_close(modified[:LAYER], base[:LAYER])
    # A disabled edit does not change its neuron.
    assert modified[LAYER, 1] == pytest.approx(base[LAYER, 1].item(), abs=1e-5)
    # The edit changes the activations of later layers.
    assert (modified[LAYER + 1:] - base[LAYER + 1:]).abs().max() > 1e-3
    with pytest.raises(ValueError, match='Invalid token index'):
        runtime.token_activations(edited['id'], len(edited['tokens']), 'baseline')
