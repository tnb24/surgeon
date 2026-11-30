import { useEffect, useRef, useState } from "react";
import { Activity, Download, Upload, X } from "lucide-react";
import {
  LAYERS,
  NEURONS,
  PEAK,
  api,
  message,
  parseExperiment,
  stream,
  type Analysis,
  type Edit,
  type Experiment,
  type Result,
  type Status,
  type StreamEvent,
} from "./api";
import { Inspector } from "./Inspector";
import { NeuronBrowser } from "./NeuronBrowser";
import { PromptPanel, initialPrompt } from "./PromptPanel";
import { Results } from "./Results";

const POLL_MS = 2000;
const offline: Status = {
  state: "offline",
  device: "",
  error: "Start the local server to connect to GPT-2.",
};

// Return the result after one stream event of its run.
function applyEvent(result: Result, event: StreamEvent): Result {
  switch (event.type) {
    case "text":
      return { ...result, [event.branch]: event.text };
    case "timing":
      return {
        ...result,
        timing: { ...result.timing, [event.branch]: event.seconds },
      };
    case "probabilities":
      return { ...result, probabilities: event.items };
    case "done":
      return { ...result, cancelled: event.cancelled };
    default:
      return result;
  }
}

function downloadJson(fileName: string, data: unknown) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = fileName;
  link.click();
  URL.revokeObjectURL(url);
}

// The App owns the experiment: prompt, selection, edits, and result.
// Each panel owns the state that only that panel uses.
export default function App() {
  const [status, setStatus] = useState<Status>({
    state: "connecting",
    device: "",
    error: null,
  });
  const [prompt, setPrompt] = useState(initialPrompt);
  const [layer, setLayer] = useState(6);
  const [neuron, setNeuron] = useState(123);
  const [token, setToken] = useState(PEAK);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [edits, setEdits] = useState<Edit[]>([]);
  const [maxNew, setMaxNew] = useState(48);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState<"" | "Analyzing" | "Generating">("");
  const [error, setError] = useState("");
  const runId = useRef("");
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let live = true;
    const poll = () =>
      api<Status>("/status")
        .then((s) => live && setStatus(s))
        .catch(() => live && setStatus(offline));
    poll();
    const timer = setInterval(poll, POLL_MS);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);

  const ready = status.state === "ready";
  const blocked = !!busy || !ready || !prompt.trim();
  const stale =
    !!result &&
    JSON.stringify([result.prompt, result.edits, result.max_new]) !==
      JSON.stringify([prompt, edits, maxNew]);

  function select(nextLayer: number, nextNeuron: number) {
    setLayer(nextLayer);
    setNeuron(nextNeuron);
  }
  async function analyze() {
    setError("");
    setBusy("Analyzing");
    const text = prompt;
    try {
      const a = await api<Omit<Analysis, "prompt">>("/analyze", {
        prompt: text,
      });
      setToken(PEAK);
      setAnalysis({ ...a, prompt: text });
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy("");
    }
  }
  async function generate() {
    setBusy("Generating");
    setError("");
    setResult({
      prompt,
      edits: structuredClone(edits),
      max_new: maxNew,
      baseline: "",
      modified: "",
    });
    runId.current = crypto.randomUUID();
    try {
      let finished = false;
      const events = stream("/generate", {
        prompt,
        edits,
        max_new: maxNew,
        run_id: runId.current,
      });
      for await (const event of events) {
        if (event.type === "error") throw Error(event.message);
        if (event.type === "done") finished = true;
        setResult((old) => old && applyEvent(old, event));
      }
      if (!finished) throw Error("The server closed the connection.");
    } catch (e) {
      setResult((old) => old && { ...old, cancelled: true });
      setError(message(e));
    } finally {
      setBusy("");
      runId.current = "";
    }
  }
  function stop() {
    api("/stop/" + runId.current, {}).catch((e) => setError(message(e)));
  }
  function exportExperiment() {
    const experiment: Experiment = {
      version: 1,
      model: status.model,
      revision: status.revision,
      prompt,
      edits,
      max_new: maxNew,
      result,
    };
    downloadJson("surgeon-experiment.json", experiment);
  }
  async function importExperiment(file: File) {
    if (busy) return;
    try {
      const experiment = parseExperiment(JSON.parse(await file.text()));
      setPrompt(experiment.prompt);
      setEdits(experiment.edits);
      setMaxNew(experiment.max_new);
      setResult(experiment.result);
      setAnalysis(null);
      setToken(PEAK);
      setError("");
    } catch (e) {
      setError(message(e));
    }
  }
  return (
    <>
      <header>
        <a className="brand" href="/">
          <Activity size={23} />
          <b>surgeon</b>
          <span>NEURON PLAYGROUND</span>
        </a>
        <div className="header-actions">
          <span className={"status " + (ready ? "ready" : "")}>
            <i />
            {ready
              ? `GPT-2 small · ${status.device.toUpperCase()}`
              : status.state}
          </span>
          <button
            disabled={!!busy}
            onClick={() => fileInput.current?.click()}
            title="Import experiment"
          >
            <Upload size={16} />
            <span>Import</span>
          </button>
          <button onClick={exportExperiment}>
            <Download size={16} />
            <span>Save experiment</span>
          </button>
          <input
            ref={fileInput}
            hidden
            type="file"
            accept=".json"
            onChange={async (e) => {
              const input = e.currentTarget;
              if (input.files?.[0]) await importExperiment(input.files[0]);
              input.value = "";
            }}
          />
        </div>
      </header>
      <main>
        <div className="intro">
          <div>
            <span className="eyebrow">OPEN THE BLACK BOX</span>
            <h1>A small change. A different thought.</h1>
            <p>
              Find a neuron, change its activation, and see what GPT-2 writes.
            </p>
          </div>
          <span className="model-tag">
            {LAYERS} layers <span>×</span> {NEURONS.toLocaleString("en-US")}{" "}
            neurons
          </span>
        </div>
        {(error || status.error) && (
          <div role="alert" className="error">
            {error || status.error}
            <button aria-label="Dismiss error" onClick={() => setError("")}>
              <X size={16} />
            </button>
          </div>
        )}
        <div className="workspace">
          <PromptPanel
            prompt={prompt}
            setPrompt={setPrompt}
            analysis={analysis}
            analyzing={busy === "Analyzing"}
            disabled={blocked}
            onAnalyze={analyze}
          />
          <NeuronBrowser
            analysis={analysis}
            layer={layer}
            setLayer={setLayer}
            neuron={neuron}
            setNeuron={setNeuron}
            token={token}
            setToken={setToken}
            onError={setError}
          />
          <Inspector
            analysis={analysis}
            layer={layer}
            neuron={neuron}
            select={select}
            token={token}
            setToken={setToken}
            edits={edits}
            setEdits={setEdits}
            onError={setError}
          />
          <Results
            result={result}
            stale={stale}
            edits={edits}
            maxNew={maxNew}
            setMaxNew={setMaxNew}
            running={busy === "Generating"}
            disabled={blocked}
            onRun={generate}
            onStop={stop}
          />
        </div>
        <footer>
          <span>SURGEON / GPT-2 SMALL</span>
          <span>Explore a response. Test a hypothesis.</span>
          <span>Local inference · 124M parameters</span>
        </footer>
      </main>
    </>
  );
}
