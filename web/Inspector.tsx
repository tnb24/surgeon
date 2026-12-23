import { memo, useState, type Dispatch, type SetStateAction } from "react";
import { ArrowRight, X } from "lucide-react";
import {
  MAX_EDITS,
  MAX_VALUE,
  MODES,
  NEURONS,
  clamp,
  clampInt,
  label,
  neuronKey,
  sameNeuron,
  type Edit,
} from "./api";

const defaultValues: Record<Edit["mode"], number> = {
  add: 5,
  multiply: 2,
  set: 5,
};
const valueLabels: Record<Edit["mode"], string> = {
  add: "Add",
  multiply: "Times",
  set: "Value",
};

export const Inspector = memo(function Inspector(props: {
  layer: number;
  neuron: number;
  select: (layer: number, neuron: number) => void;
  edits: Edit[];
  setEdits: Dispatch<SetStateAction<Edit[]>>;
  onError: (text: string) => void;
}) {
  const { layer, neuron, select, edits, setEdits } = props;
  const [mode, setMode] = useState<Edit["mode"]>("add");
  const [value, setValue] = useState(defaultValues.add);
  // The text in the value field while the user types. Null shows `value`.
  const [draft, setDraft] = useState<string | null>(null);

  function addEdit() {
    const edit = { layer, neuron, mode, value, enabled: true };
    if (edits.length >= MAX_EDITS && !edits.some((e) => sameNeuron(e, edit))) {
      props.onError(
        `An experiment holds a maximum of ${MAX_EDITS} interventions.`,
      );
      return;
    }
    // A second edit of the same neuron replaces the first edit.
    setEdits((old) => [...old.filter((e) => !sameNeuron(e, edit)), edit]);
  }
  return (
    <section className="glass inspector" aria-label="Make an intervention">
      <div className="card-head">
        <h2>Make an intervention</h2>
      </div>
      <div className="neuron-title">
        <span>L{layer}</span>
        <span>/</span>
        <label>
          N
          <input
            aria-label="Neuron ID"
            type="text"
            inputMode="numeric"
            autoComplete="off"
            spellCheck={false}
            value={neuron}
            onChange={(e) => {
              // A text field has no step buttons. Only the digits count.
              const digits = e.target.value.replace(/\D/g, "");
              select(layer, clampInt(+digits, 0, NEURONS - 1));
            }}
          />
        </label>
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
          value={value}
          onChange={(e) => setValue(+e.target.value)}
        />
        <input
          id="intervention-value"
          aria-label="Intervention value"
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          value={draft ?? String(value)}
          onChange={(e) => {
            // A text field has no step buttons. A partial number such as "-" stays as text.
            const text = e.target.value;
            setDraft(text);
            const n = Number(text);
            if (text.trim() && Number.isFinite(n))
              setValue(clamp(n, -MAX_VALUE, MAX_VALUE));
          }}
          onBlur={() => setDraft(null)}
        />
      </div>
      <button className="primary apply" onClick={addEdit}>
        Apply to experiment <ArrowRight size={14} />
      </button>
      {edits.length > 0 && (
        <div className="edits">
          <div className="edits-head">
            <span>
              Interventions <b>{edits.length}</b>
            </span>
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
    </section>
  );
});
