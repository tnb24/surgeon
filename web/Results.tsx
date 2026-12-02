import { Play, Square } from "lucide-react";
import {
  NEW_TOKENS,
  enabledEdits,
  neuronKey,
  type Edit,
  type Result,
} from "./api";
import { label } from "./format";

const branches = [
  {
    id: "baseline",
    title: "Original",
    placeholder: "The continuation of the unmodified model.",
  },
  {
    id: "modified",
    title: "Edited",
    placeholder: "The continuation with your interventions.",
  },
] as const;

export function Results(props: {
  result: Result | null;
  stale: boolean;
  edits: Edit[];
  running: boolean;
  disabled: boolean;
  onRun: () => void;
  onStop: () => void;
}) {
  const { result } = props;
  // A result shows the edits of its run, not the current edits.
  const activeEdits = enabledEdits(result?.edits ?? props.edits);
  return (
    <section className="glass results" aria-label="Output">
      <div className="card-head">
        <h2>Output</h2>
        {props.running ? (
          <button className="primary" onClick={props.onStop}>
            <Square size={13} /> Stop
          </button>
        ) : (
          <button
            className="primary"
            disabled={props.disabled}
            onClick={props.onRun}
          >
            <Play size={13} /> Run comparison
          </button>
        )}
      </div>
      <div className="result-meta">
        <span>{NEW_TOKENS} new tokens</span>
        {props.stale && <b>Settings changed — run again</b>}
        {result?.cancelled && <b>Stopped · partial output</b>}
      </div>
      <div className="comparison">
        {branches.map(({ id, title, placeholder }) => (
          <article key={id} className={id}>
            <div className="branch-title">
              <i />
              <h3>{title}</h3>
            </div>
            <div className="completion">
              {result ? (
                <>
                  <span>{result.prompt}</span>
                  {result[id] || <em>Waiting for output…</em>}
                </>
              ) : (
                <p className="placeholder">{placeholder}</p>
              )}
            </div>
            {id === "modified" && result && activeEdits.length > 0 && (
              <div className="run-edits">
                {activeEdits.map((e) => (
                  <span key={neuronKey(e)}>{label(e)}</span>
                ))}
              </div>
            )}
          </article>
        ))}
      </div>
      {result?.probabilities && (
        <div className="probabilities">
          <h3>Next token at the shared prompt</h3>
          <p className="hint">
            The first new token only. Later tokens have different contexts.
          </p>
          <div className="prob-row labels">
            <span>Token</span>
            <span>Original</span>
            <span>Edited</span>
            <span>Change</span>
          </div>
          {result.probabilities.map((p, i) => (
            <div className="prob-row" key={i}>
              <code>{JSON.stringify(p.token)}</code>
              <span>{(p.baseline * 100).toFixed(2)}%</span>
              <span>{(p.modified * 100).toFixed(2)}%</span>
              <span className={p.modified >= p.baseline ? "up" : "down"}>
                {p.modified >= p.baseline ? "+" : ""}
                {((p.modified - p.baseline) * 100).toFixed(2)} pp
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
