import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type CSSProperties,
} from "react";
import { X } from "lucide-react";
import {
  NEW_TOKENS,
  PEAK,
  api,
  enabledEdits,
  message,
  stream,
  type Analysis,
  type Edit,
  type Result,
  type Status,
  type StreamEvent,
} from "./api";
import { useApi } from "./hooks";
import { Inspector } from "./Inspector";
import { PromptPanel, initialPrompt } from "./PromptPanel";
import { Results } from "./Results";
import { Stage } from "./Stage";
import { TopNeurons } from "./TopNeurons";

const POLL_MS = 2000;
// At this width and wider, the panels float over a full-screen network.
const WIDE = 1100;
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
    case "probabilities":
      return { ...result, probabilities: event.items };
    case "done":
      return { ...result, cancelled: event.cancelled };
    default:
      return result;
  }
}

// Return the screen space that the left and right panels cover, in CSS pixels.
function useInsets() {
  const left = useRef<HTMLDivElement>(null);
  const right = useRef<HTMLDivElement>(null);
  const [insets, setInsets] = useState({ left: 0, right: 0 });
  useEffect(() => {
    const measure = () => {
      if (innerWidth < WIDE || !left.current || !right.current)
        return setInsets({ left: 0, right: 0 });
      setInsets({
        left: Math.round(left.current.getBoundingClientRect().right),
        right: Math.round(
          innerWidth - right.current.getBoundingClientRect().left,
        ),
      });
    };
    measure();
    addEventListener("resize", measure);
    return () => removeEventListener("resize", measure);
  }, []);
  return { left, right, insets };
}

const sameRun = (a: string, b: Edit[], c: string, d: Edit[]) =>
  JSON.stringify([a, enabledEdits(b)]) === JSON.stringify([c, enabledEdits(d)]);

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
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState<"" | "Analyzing" | "Generating">("");
  const [error, setError] = useState("");
  const runId = useRef("");
  const stopped = useRef(false);
  const { left, right, insets } = useInsets();
  const trace =
    useApi<{ trace: number[] }>(
      analysis && `/analysis/${analysis.id}/layers/${layer}/neurons/${neuron}`,
      setError,
    )?.trace ?? null;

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
    !!result && !sameRun(result.prompt, result.edits, prompt, edits);

  const select = useCallback((nextLayer: number, nextNeuron: number) => {
    setLayer(nextLayer);
    setNeuron(nextNeuron);
  }, []);
  // Capture the activations of the prompt, with and without the enabled edits.
  async function capture() {
    const text = prompt;
    const used = structuredClone(enabledEdits(edits));
    const a = await api<Omit<Analysis, "prompt" | "edits">>("/analyze", {
      prompt: text,
      edits: used,
    });
    setToken(PEAK);
    setAnalysis({ ...a, prompt: text, edits: used });
  }
  async function analyze() {
    setError("");
    setBusy("Analyzing");
    try {
      await capture();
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
      baseline: "",
      modified: "",
    });
    runId.current = crypto.randomUUID();
    stopped.current = false;
    try {
      // The network view shows the same edits as the comparison.
      if (!analysis || !sameRun(analysis.prompt, analysis.edits, prompt, edits))
        await capture();
      // A stop during the capture cancels the run before it starts.
      if (stopped.current) {
        setResult((old) => old && { ...old, cancelled: true });
        return;
      }
      let finished = false;
      const events = stream("/generate", {
        prompt,
        edits,
        max_new: NEW_TOKENS,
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
    stopped.current = true;
    api("/stop/" + runId.current, {}).catch((e) => setError(message(e)));
  }
  return (
    <>
      <header>
        <a className="brand" href="/">
          <h1>surgeon</h1>
        </a>
      </header>
      <main
        className="cockpit"
        style={
          {
            "--inset-left": `${insets.left}px`,
            "--inset-right": `${insets.right}px`,
          } as CSSProperties
        }
      >
        <Stage
          analysis={analysis}
          layer={layer}
          neuron={neuron}
          select={select}
          token={token}
          setToken={setToken}
          edits={edits}
          trace={trace}
          onError={setError}
          insets={insets}
        />
        <div className="left-column" ref={left}>
          <PromptPanel
            prompt={prompt}
            setPrompt={setPrompt}
            analysis={analysis}
            analyzing={busy === "Analyzing"}
            disabled={blocked}
            onAnalyze={analyze}
          />
          <TopNeurons
            analysis={analysis}
            layer={layer}
            neuron={neuron}
            select={select}
            token={token}
            onError={setError}
          />
          <Inspector
            analysis={analysis}
            layer={layer}
            neuron={neuron}
            select={select}
            trace={trace}
            edits={edits}
            setEdits={setEdits}
            onError={setError}
          />
        </div>
        <div className="right-column" ref={right}>
          <Results
            result={result}
            stale={stale}
            edits={edits}
            running={busy === "Generating"}
            disabled={blocked}
            onRun={generate}
            onStop={stop}
          />
        </div>
        {(error || status.error) && (
          <div role="alert" className="error">
            {error || status.error}
            <button aria-label="Dismiss error" onClick={() => setError("")}>
              <X size={14} />
            </button>
          </div>
        )}
      </main>
    </>
  );
}
