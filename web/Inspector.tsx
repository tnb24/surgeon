import { useState, type Dispatch, type SetStateAction } from "react";
import { ArrowRight, Bookmark, RotateCcw, X } from "lucide-react";
import {
  MAX_EDITS,
  MAX_VALUE,
  MODES,
  NEURONS,
  clamp,
  clampInt,
  neuronKey,
  sameNeuron,
  type Analysis,
  type Edit,
  type NeuronId,
} from "./api";
import { label, tokenText } from "./format";
import { useStored } from "./hooks";

const defaultValues: Record<Edit["mode"], number> = {
  add: 5,
  multiply: 2,
  set: 5,
  ablate: 0,
};
const valueLabels: Record<Edit["mode"], string> = {
  add: "Add",
  multiply: "Times",
  set: "Value",
  ablate: "Zero",
};

// The largest activation of the trace and the token of that activation.
function peakOf(trace: number[] | null, tokens: string[] | undefined) {
  if (!trace?.length || trace.length !== tokens?.length) return null;
  let best = 0;
  trace.forEach((v, i) => {
    if (Math.abs(v) > Math.abs(trace[best])) best = i;
  });
  return { value: trace[best], token: tokens[best] };
}

export function Inspector(props: {
  analysis: Analysis | null;
  layer: number;
  neuron: number;
  select: (layer: number, neuron: number) => void;
  trace: number[] | null;
  edits: Edit[];
  setEdits: Dispatch<SetStateAction<Edit[]>>;
  onError: (text: string) => void;
}) {
  const { analysis, layer, neuron, select, edits, setEdits } = props;
  const [mode, setMode] = useState<Edit["mode"]>("add");
  const [value, setValue] = useState(defaultValues.add);
  const [bookmarks, setBookmarks] = useStored<NeuronId[]>(
    "surgeon-bookmarks",
    [],
  );
  const current: NeuronId = { layer, neuron };
  const top = peakOf(props.trace, analysis?.tokens);

  function addEdit() {
    const edit = { ...current, mode, value, enabled: true };
    if (edits.length >= MAX_EDITS && !edits.some((e) => sameNeuron(e, edit))) {
      props.onError(
        `An experiment holds a maximum of ${MAX_EDITS} interventions.`,
      );
      return;
    }
    // A second edit of the same neuron replaces the first edit.
    setEdits((old) => [...old.filter((e) => !sameNeuron(e, edit)), edit]);
  }
  function toggleBookmark() {
    setBookmarks((old) =>
      old.some((b) => sameNeuron(b, current))
        ? old.filter((b) => !sameNeuron(b, current))
        : [...old, current],
    );
  }
  return (
    <section className="glass inspector" aria-label="Make an intervention">
      <div className="card-head">
        <h2>Make an intervention</h2>
        <button
          aria-label="Bookmark neuron"
          className={
            "icon" +
            (bookmarks.some((b) => sameNeuron(b, current)) ? " accent" : "")
          }
          onClick={toggleBookmark}
        >
          <Bookmark size={14} />
        </button>
      </div>
      <div className="neuron-title">
        <span>L{layer}</span>
        <span>/</span>
        <label>
          N
          <input
            aria-label="Neuron ID"
            type="number"
            min={0}
            max={NEURONS - 1}
            value={neuron}
            onChange={(e) =>
              select(layer, clampInt(+e.target.value, 0, NEURONS - 1))
            }
          />
        </label>
        <small>
          {top
            ? `peak ${top.value.toFixed(2)} at ${JSON.stringify(tokenText(top.token))}`
            : "no trace yet"}
        </small>
      </div>
      <div className="modes" role="group" aria-label="Operation">
        {MODES.map((m) => (
          <button
            key={m}
            className={m === mode ? "on" : ""}
            aria-pressed={m === mode}
            onClick={() => {
              setMode(m);
              setValue(defaultValues[m]);
            }}
          >
            {m}
          </button>
        ))}
      </div>
      <div
        className="value-row"
        title="Applies to every prompt token and every new token. Values are raw activation units."
      >
        <label htmlFor="intervention-value">{valueLabels[mode]}</label>
        <input
          aria-label="Activation slider"
          className="slider"
          type="range"
          min={Math.min(-20, value)}
          max={Math.max(20, value)}
          step=".1"
          disabled={mode === "ablate"}
          value={value}
          onChange={(e) => setValue(+e.target.value)}
        />
        <input
          id="intervention-value"
          aria-label="Intervention value"
          type="number"
          step="0.1"
          min={-MAX_VALUE}
          max={MAX_VALUE}
          disabled={mode === "ablate"}
          value={value}
          onChange={(e) =>
            setValue(clamp(+e.target.value || 0, -MAX_VALUE, MAX_VALUE))
          }
        />
      </div>
      <button className="apply" onClick={addEdit}>
        Apply to experiment <ArrowRight size={14} />
      </button>
      {edits.length > 0 && (
        <div className="edits">
          <div className="edits-head">
            <span>
              Interventions <b>{edits.length}</b>
            </span>
            <button
              onClick={() => setEdits([])}
              title="Reset all interventions"
            >
              <RotateCcw size={11} /> Reset
            </button>
          </div>
          {edits.map((e) => (
            <div key={neuronKey(e)} className="edit">
              <input
                aria-label={`Enable ${label(e)}`}
                type="checkbox"
                checked={e.enabled}
                onChange={() =>
                  setEdits((old) =>
                    old.map((x) =>
                      x === e ? { ...x, enabled: !x.enabled } : x,
                    ),
                  )
                }
              />
              <button
                onClick={() => {
                  select(e.layer, e.neuron);
                  setMode(e.mode);
                  setValue(e.value);
                }}
              >
                {label(e)}
              </button>
              <button
                aria-label={`Remove ${label(e)}`}
                onClick={() => setEdits((old) => old.filter((x) => x !== e))}
              >
                <X size={12} />
              </button>
            </div>
          ))}
        </div>
      )}
      {bookmarks.length > 0 && (
        <div className="bookmarks">
          <span>Saved</span>
          {bookmarks.map((b) => (
            <button
              key={neuronKey(b)}
              onClick={() => select(b.layer, b.neuron)}
            >
              L{b.layer}/N{b.neuron}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
