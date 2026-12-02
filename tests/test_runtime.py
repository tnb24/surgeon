import threading

import pytest
import torch

from backend.runtime import ModelUnavailable, Runtime

LAYER = 6
NEURON = 123
PROMPT = 'The city was quiet after the rain.'


def edit(mode, value, neuron=NEURON):
    return {'layer': LAYER, 'neuron': neuron, 'mode': mode, 'value': value}


def assert_logits_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.fixture(scope='module')
def runtime():
    r = Runtime()
    r.load()
    assert r.model is not None, r.error
    return r


@pytest.mark.parametrize('mode, value', [('add', 0), ('multiply', 1)])
def test_identity_edit_keeps_logits(runtime, mode, value):
    with runtime.job():
        ids = runtime.encode(PROMPT)
        base = runtime.model(ids).logits
        runtime.edits = [edit(mode, value)]
        assert_logits_close(runtime.model(ids).logits, base)


def reference_logits(runtime, ids, mode, value):
    """Apply the edit to the output of `c_proj` instead of its input."""
    def add_delta(module, inputs, output):
        h = inputs[0][..., NEURON]
        delta = {'add': torch.full_like(h, value), 'multiply': h * (value - 1), 'set': value - h, 'ablate': -h}[mode]
        return output + delta.unsqueeze(-1) * module.weight[NEURON]

    hook = runtime.model.transformer.h[LAYER].mlp.c_proj.register_forward_hook(add_delta)
    try:
        return runtime.model(ids).logits
    finally:
        hook.remove()


@pytest.mark.parametrize('mode, value', [('add', 5), ('multiply', 2), ('set', 3), ('ablate', 0)])
def test_edit_matches_reference(runtime, mode, value):
    with runtime.job():
        ids = runtime.encode(PROMPT)
        runtime.edits = [edit(mode, value)]
        edited = runtime.model(ids).logits
        runtime.edits = []
        assert_logits_close(edited, reference_logits(runtime, ids, mode, value))


@pytest.mark.parametrize('edits', [[], [edit('add', 5)]])
def test_cached_decode_matches_full_pass(runtime, edits):
    with runtime.job():
        runtime.edits = edits
        ids = runtime.encode('A scientist walked into the quiet laboratory and discovered a strange machine.')
        cache = None
        for i in range(ids.shape[1]):
            cached = runtime.model(ids[:, i:i + 1], past_key_values=cache, use_cache=True)
            cache = cached.past_key_values
            full = runtime.model(ids[:, :i + 1], use_cache=False)
            assert_logits_close(cached.logits[:, -1], full.logits[:, -1])


def test_generate_ignores_disabled_edit(runtime):
    prompt = 'The city was quiet after the rain. In the distance,'
    disabled = {**edit('add', 20, neuron=2130), 'enabled': False}
    events = []
    runtime.generate(prompt, [disabled], 1, threading.Event(), events.append)
    text = {e['branch']: e['text'] for e in events if e['type'] == 'text'}
    assert text['modified'] == text['baseline']
    probabilities = next(e['items'] for e in events if e['type'] == 'probabilities')
    assert all(p['modified'] == p['baseline'] for p in probabilities)


def test_cancelled_run_clears_state(runtime):
    cancel = threading.Event()

    def emit(event):
        if event['type'] == 'text':
            cancel.set()

    runtime.generate('The city was quiet', [edit('set', 20)], 30, cancel, emit)
    assert runtime.edits == []
    assert runtime.capture is None
    assert not runtime.busy


def test_failed_job_clears_state(runtime):
    with pytest.raises(ValueError):
        with runtime.job():
            runtime.edits = [edit('ablate', 0, neuron=1)]
            raise ValueError('test failure')
    assert runtime.edits == []
    assert not runtime.busy


def test_busy_model_rejects_job(runtime):
    with runtime.job():
        with pytest.raises(ModelUnavailable):
            runtime.analyze('The model is busy.')


@pytest.mark.parametrize('text', ['The ocean is full of life.', 'Café ☕ 日本語 🙂 naïve\n\tend', 'a<|endoftext|>b �'])
def test_token_labels_join_to_text(runtime, text):
    ids = runtime.tokenizer.encode(text)
    labels = runtime.token_labels(ids)
    assert len(labels) == len(ids)
    assert ''.join(labels) == runtime.tokenizer.decode(ids) == text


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
    assert runtime.edits == [] and runtime.capture is None
    torch.testing.assert_close(runtime.token_activations(edited['id'], 2, 'baseline'), base)
    modified = runtime.token_activations(edited['id'], 2, 'modified')
    assert modified.shape == (12, 3072)
    # The edited neuron shows the edited value. Earlier layers do not change.
    assert modified[LAYER, NEURON] == 7
    torch.testing.assert_close(modified[:LAYER], base[:LAYER])
    # A disabled edit does not change its neuron.
    assert modified[LAYER, 1] == base[LAYER, 1]
    # The edit changes the activations of later layers.
    assert (modified[LAYER + 1:] - base[LAYER + 1:]).abs().max() > 1e-3
    with pytest.raises(ValueError, match='Invalid token index'):
        runtime.token_activations(edited['id'], len(edited['tokens']), 'baseline')
