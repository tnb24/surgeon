"""HTTP API for the runtime. The server also serves the built frontend."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path as FilePath
from typing import Literal

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .gpt2 import CONTEXT, LAYERS, NEURONS, OPERATIONS
from .runtime import BRANCHES, MODEL, PEAK, REVISION, ModelUnavailable, Runtime

MAX_PROMPT_CHARS = 100_000
MAX_EDITS = 16
MAX_VALUE = 10_000
MAX_NEW_TOKENS = 256
DEFAULT_NEW_TOKENS = 48

runtime = Runtime()
active_runs = {}  # Run ID -> cancel event of the run.


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=runtime.load, daemon=True).start()
    yield


app = FastAPI(title='Surgeon', lifespan=lifespan)


class Edit(BaseModel):
    layer: int = Field(ge=0, lt=LAYERS)
    neuron: int = Field(ge=0, lt=NEURONS)
    mode: Literal[tuple(OPERATIONS)]
    value: float = Field(allow_inf_nan=False, ge=-MAX_VALUE, le=MAX_VALUE)
    enabled: bool = True


class Prompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    edits: list[Edit] = Field(default_factory=list, max_length=MAX_EDITS)

    @model_validator(mode='after')
    def one_edit_per_neuron(self):
        keys = [(e.layer, e.neuron) for e in self.edits]
        if len(keys) != len(set(keys)):
            raise ValueError('Use one operation per neuron')
        return self


class Experiment(Prompt):
    max_new: int = Field(default=DEFAULT_NEW_TOKENS, ge=1, le=MAX_NEW_TOKENS)
    run_id: str = Field(pattern=r'^[a-zA-Z0-9-]{1,64}$')


def respond(action, *args):
    """Call the runtime and map each runtime error to an HTTP status."""
    try:
        return action(*args)
    except ModelUnavailable as e:
        raise HTTPException(409, str(e))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get('/api/status')
def status():
    return {'state': runtime.state, 'error': runtime.error, 'device': runtime.device, 'model': MODEL,
            'revision': REVISION, 'busy': runtime.busy, 'load_seconds': runtime.load_seconds}


@app.post('/api/analyze')
def analyze(body: Prompt):
    return respond(runtime.analyze, body.prompt, [e.model_dump() for e in body.edits])


@app.get('/api/analysis/{analysis_id}/layers/{layer}')
def layer_summary(analysis_id: str, layer: int = Path(ge=0, lt=LAYERS),
                  token: int = Query(default=PEAK, ge=PEAK, lt=CONTEXT)):
    return respond(runtime.layer_summary, analysis_id, layer, token)


@app.get('/api/analysis/{analysis_id}/layers/{layer}/neurons/{neuron}')
def neuron_trace(analysis_id: str, layer: int = Path(ge=0, lt=LAYERS), neuron: int = Path(ge=0, lt=NEURONS)):
    return respond(runtime.neuron_trace, analysis_id, layer, neuron)


@app.get('/api/analysis/{analysis_id}/tokens/{token}')
def token_activations(analysis_id: str, token: int = Path(ge=0, lt=CONTEXT),
                      branch: Literal[BRANCHES] = 'baseline'):
    """Return the activations of all layers at one token: float32, little-endian, (layer, neuron)."""
    values = respond(runtime.token_activations, analysis_id, token, branch)
    return Response(values.numpy().astype('<f4').tobytes(), media_type='application/octet-stream')


@app.post('/api/stop/{run_id}')
def stop(run_id: str):
    if run_id in active_runs:
        active_runs[run_id].set()
    return {'ok': True}


@app.post('/api/generate')
async def generate(body: Experiment):
    """Stream the events of one comparison as newline-delimited JSON."""
    if body.run_id in active_runs:
        raise HTTPException(409, 'Run ID already active')
    cancel = threading.Event()
    active_runs[body.run_id] = cancel
    edits = [e.model_dump() for e in body.edits]
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()

    def emit(event):
        loop.call_soon_threadsafe(events.put_nowait, event)

    def worker():
        try:
            runtime.generate(body.prompt, edits, body.max_new, cancel, emit)
        except Exception as exc:
            emit({'type': 'error', 'message': str(exc)})
        finally:
            active_runs.pop(body.run_id, None)
            emit({'type': 'done', 'cancelled': cancel.is_set()})

    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        try:
            while True:
                event = await events.get()
                yield json.dumps(event) + '\n'
                if event['type'] == 'done':
                    break
        finally:
            # A closed connection stops the run.
            cancel.set()

    return StreamingResponse(stream(), media_type='application/x-ndjson')


dist = FilePath(__file__).resolve().parents[1] / 'dist'
if dist.exists():
    app.mount('/', StaticFiles(directory=dist, html=True), name='frontend')
