# Surgeon

Surgeon is a local web app for testing how individual GPT-2 small MLP neurons affect a completion. It captures each neuron's post-GELU activation just before `mlp.c_proj`, applies edits at every prompt and decode position, and compares greedy completions from the same prompt.

![Surgeon showing a +20 edit to layer 6, neuron 2130, alongside the original and edited completions and their next-token probabilities](docs/preview-live.png)

## Install

CI uses Python 3.12 and Node.js 22 with npm. The 3D view requires WebGL 2. Run these commands from the repository root. The Python launcher uses the project's `.venv` on Windows, macOS, and Linux.

```sh
python -m venv .venv
node scripts/py.mjs -m pip install -r requirements-lock.txt
npm ci
npm run model
npm run build
```

`npm run model` downloads the pinned `openai-community/gpt2` snapshot on the first run. A complete cache works offline. The default cache is `.cache/huggingface` unless you set `HF_HOME`. Inference uses CUDA when PyTorch detects it and CPU otherwise.

## Usage

```sh
npm start
```

Open [Surgeon on localhost](http://127.0.0.1:8791).

1. Leave the default prompt, `The city was quiet after the rain. In the distance,`, and click **Send through**. The list ranks neurons in the selected layer by their largest absolute activation across the prompt.
2. In layer **L6**, select **N2130** or enter `2130` in the neuron field. Choose **add**, enter `20`, and click **Apply to experiment**.
3. Click **Run comparison**. Each branch generates up to 48 tokens. The probability table compares the first new token, when both branches still have the same context.

In the recorded run, the edit raised the probability of `" the"` from 13.81% to 17.39%. The original completion began `" a man stood"` and the edited completion began `" the wind was blowing."`. [Recorded inputs and output](exploration/city-dose-20.json)

## HTTP API

The server handles one model job at a time and keeps only the latest successful analysis. Prompt tokens plus requested output tokens must fit within GPT-2's 1,024-token context.

| Request | Result |
| --- | --- |
| `GET /api/status` | Model state, device, revision, and busy flag. Wait for `state` to equal `ready`. |
| `POST /api/analyze` | Send `prompt` and optional `edits`. Returns an analysis `id`, token labels, elapsed seconds, and `edited`. |
| `GET /api/analysis/{id}/layers/{layer}` | Each neuron's signed baseline peak and its token position. Add `?token=0` for values at the first token. |
| `GET /api/analysis/{id}/layers/{layer}/neurons/{neuron}` | One neuron's baseline activation at each prompt token. |
| `GET /api/analysis/{id}/tokens/{token}` | A 12 × 3,072 matrix of little-endian float32 values in layer order. Defaults to `baseline`. Use `?branch=modified` after analyzing with enabled edits. |
| `POST /api/generate` | Send `prompt`, `run_id`, optional `edits`, and optional `max_new` (1–256, default 48). Streams newline-delimited JSON. Both branches decode together. Each `text` event contains the full continuation so far for its branch. |
| `POST /api/stop/{run_id}` | Cancel an active comparison. |

An edit has the form `{"layer":6,"neuron":2130,"mode":"add","value":20}`. Layer indices run from 0 to 11 and neuron indices from 0 to 3071. A request accepts up to 16 distinct layer/neuron pairs. Modes are `add`, `multiply`, `set`, and `ablate` (zero the activation). All require a finite `value` from −10,000 to 10,000. Set `enabled` to `false` to skip an edit.

## Development

| Command | Purpose |
| --- | --- |
| `npm run dev` | Start Vite and the API together. Open the local URL Vite prints. It proxies `/api` to port 8791. |
| `npm test` | Run the pytest runtime and HTTP tests against the pinned model. The tests compare `backend/gpt2.py` with the Transformers implementation. |
| `npm run build` | Type-check the frontend and build `dist/` for `npm start`. |
| `npm run format` | Apply Prettier to the frontend, scripts, exploration JavaScript, and HTML entry point. |
| `npm run test:browser` | Run the live Playwright check against a running app (default `http://127.0.0.1:8791`, override with `APP_URL`). Install Chromium first with `npx playwright install chromium`. The check rewrites screenshots and browser results in `docs/`. |

## Credits

The interaction design follows [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer).
Surgeon is a separate, smaller implementation for GPT-2.
