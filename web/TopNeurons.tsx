import { memo, useMemo } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { LAYERS, NEURONS, type Analysis, type Summary } from "./api";
import { useApi } from "./hooks";

const LIST_LENGTH = 40;

// The strongest neurons of one layer. Each value is the peak of the neuron over the prompt.
export const TopNeurons = memo(function TopNeurons(props: {
  analysis: Analysis | null;
  layer: number;
  neuron: number;
  select: (layer: number, neuron: number) => void;
  onError: (text: string) => void;
}) {
  const { analysis, layer, neuron, select } = props;
  const summary = useApi<Summary>(
    analysis && `/analysis/${analysis.id}/layers/${layer}`,
    props.onError,
  );
  const ranked = useMemo(() => {
    if (!summary) return [];
    const ids = Array.from({ length: NEURONS }, (_, i) => i);
    ids.sort(
      (a, b) => Math.abs(summary.values[b]) - Math.abs(summary.values[a]),
    );
    return ids.slice(0, LIST_LENGTH);
  }, [summary]);
  return (
    <section className="glass top-neurons" aria-label="Strongest neurons">
      <div className="card-head">
        <h2>Strongest in</h2>
        <div className="stepper">
          <button
            className="icon"
            aria-label="Previous layer"
            disabled={layer === 0}
            onClick={() => select(layer - 1, neuron)}
          >
            <ChevronLeft size={14} />
          </button>
          <b>L{layer}</b>
          <button
            className="icon"
            aria-label="Next layer"
            disabled={layer === LAYERS - 1}
            onClick={() => select(layer + 1, neuron)}
          >
            <ChevronRight size={14} />
          </button>
        </div>
      </div>
      <div className="list-note">peak over the prompt</div>
      <div className="neuron-list">
        {ranked.length ? (
          ranked.map((n) => (
            <button
              key={n}
              className={n === neuron ? "active" : ""}
              onClick={() => select(layer, n)}
            >
              <span>N{n}</span>
              <span className="token-label">
                {analysis && summary
                  ? JSON.stringify(analysis.tokens[summary.positions[n]])
                  : ""}
              </span>
              <strong>{summary!.values[n].toFixed(2)}</strong>
            </button>
          ))
        ) : (
          <p className="muted">
            {analysis ? "Loading…" : "Send a prompt through to rank neurons."}
          </p>
        )}
      </div>
    </section>
  );
});
