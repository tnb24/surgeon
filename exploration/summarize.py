"""Write the experiment files, finalists.json, and FINDINGS.md from runs.jsonl."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = 'openai-community/gpt2'
REVISION = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
FINALISTS = ['city-dose-8', 'arithmetic-L11-ablate', 'arithmetic-L6-add', 'code-L6-add', 'positive-L6-add',
             'negative-L6-add', 'french-L6-add']
CITY_DOSES = (0, 5, 7, 8, 9, 10, 20, 50)


def write_json(name, data):
    (ROOT / name).write_text(json.dumps(data, indent=2), encoding='utf8')


def as_experiment(run):
    """Return a run in the format of a Surgeon experiment file."""
    result = {k: v for k, v in run.items() if k != 'name'}
    return dict(version=1, model=MODEL, revision=REVISION, prompt=run['prompt'], edits=run['edits'],
                max_new=run['max_new'], result=result)


def code_block(text):
    return f'```text\n{text}\n```'


def probability_changes(run, token):
    """Return the change in the probability of `token`, as text."""
    return [f'{p["baseline"] * 100:.6f}% -> {p["modified"] * 100:.6f}%'
            for p in run['probabilities'] if p['token'] == token]


def dose_table(by_name):
    rows = ['| Dose | P(first token = ` a`) | P(first token = ` the`) | Beginning of continuation |',
            '|---|---:|---:|---|']
    for dose in CITY_DOSES:
        run = by_name[f'city-dose-{dose}']
        modified = {p['token']: p['modified'] for p in run['probabilities']}
        beginning = run['modified'][:90].replace('\n', ' ')
        rows.append(f'| {dose} | {modified.get(" a", 0) * 100:.4f}% | {modified.get(" the", 0) * 100:.4f}% '
                    f'| {beginning} |')
    return '\n'.join(rows)


def run_log(run):
    texts = ['**Prompt**', code_block(run['prompt']), '**Baseline**', code_block(run['baseline']),
             '**Modified**', code_block(run['modified'])]
    return [f'### {run["name"]}', f'Edit: `{json.dumps(run["edits"])}`', '\n'.join(texts)]


def findings(runs, by_name):
    """Return the blocks of FINDINGS.md. A blank line separates two blocks."""
    return [
        '# Five findings from Surgeon',
        f'Explored on 2026-10-29 using the running local app API: {len(runs)} comparisons, CPU, pinned GPT-2 small, '
        'greedy decoding, 32 generated tokens per branch. Each intervention applied at every prompt and decode '
        'position. Browser reproduction is recorded separately in `browser-verified.json`.',
        'These are observations on the tested prompts, not established semantic labels for neurons. '
        'The selection was exploratory, not a systematic benchmark.',

        '## 1. A one-unit dose change flips the story opening',
        'Prompt: `The city was quiet after the rain. In the distance,`',
        'All edits below add to L6/N2130.',
        dose_table(by_name),
        'Greedy decoding turns a small change in the ranking of next-token probabilities into a different '
        'continuation. This does not establish a general-purpose weather neuron. Larger doses also yield repetition.',

        '## 2. The strongest activation can have almost no visible effect',
        'For `1 + 1 = 2\n2 + 2 = 4\n3 + 3 =`, L11/N2378 peaks at about 33.54 on a newline. Ablating it leaves all '
        '32 output tokens identical. The baseline itself incorrectly begins with ` 5`; the intervention does not '
        'fix that.',
        *[f'Probability of ` 5`: {change}. Identical greedy text does not mean identical model probabilities.'
          for change in probability_changes(by_name['arithmetic-L11-ablate'], ' 5')],

        '## 3. A single edit can overwhelm output formatting in two different tasks',
        'Adding 20 to L6/N2081 changes both arithmetic and Python-code completions into repeated newlines and '
        'fragments. On the arithmetic prompt, first-next-token newline probability changes as follows:',
        *[f'{change}.' for change in probability_changes(by_name['arithmetic-L6-add'], '\n')],
        'This is evidence of a large effect on these two prompts, not proof of an exclusive formatting role.',

        '## 4. The same edit collapses opposite sentiment prompts to identical text',
        'Positive prompt: `The movie was wonderful. The acting was brilliant and the story was`',
        'Negative prompt: `The movie was terrible. The acting was awful and the story was`',
        'Their baselines start ` great` and ` terrible`. Adding 20 to L6/N2374 makes both complete with exactly '
        'the same 32-token sequence:',
        code_block(by_name['positive-L6-add']['modified']),
        'This is a loss of sensitivity to the prompt in these examples, rather than successful sentiment control.',

        '## 5. An edit pushes French output toward German-looking fragments',
        'Prompt: `Le soleil brille dans le ciel. Les oiseaux chantent et`',
        'Adding 20 to L6/N795 changes French-looking continuation into ` die nach dem dem ...`. The output is '
        'repetitive and mixed, not fluent German. Smaller doses and an English prompt were also tested; see the '
        'full log below.',

        '## Full experiment log',
        *[block for run in runs for block in run_log(run)],
    ]


if __name__ == '__main__':
    runs = [json.loads(line) for line in (ROOT / 'runs.jsonl').read_text(encoding='utf8').splitlines()]
    by_name = {run['name']: run for run in runs}
    write_json('finalists.json', [by_name[name] for name in FINALISTS])
    for run in runs:
        write_json(f'{run["name"]}.json', as_experiment(run))
    (ROOT / 'FINDINGS.md').write_text('\n\n'.join(findings(runs, by_name)) + '\n', encoding='utf8')
    print(json.dumps(dict(comparisons=len(runs), browser_cases=FINALISTS)))
