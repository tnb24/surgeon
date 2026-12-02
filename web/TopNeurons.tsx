import { useMemo } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { LAYERS, NEURONS, PEAK, type Analysis, type Summary } from "./api";
import { tokenText } from "./format";
import { useApi } from "./hooks";

const LIST_LENGTH = 40;

// The strongest neurons of one layer, at one token or at the peak of each neuron.
export function TopNeurons(props: {
  analysis: Analysis | null;
  layer: number;
  neuron: number;
  select: (layer: number, neuron: number) => void;
  token: number;
  onError: (text: string) => void;
}) {
  const { analysis, layer, neuron, select, token } = props;
  const summary = useApi<Summary>(
    analysis && `/analysis/${analysis.id}/layers/${layer}?token=${token}`,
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
  const where =
    !analysis || token === PEAK
      ? "peak over the prompt"
      : `at ${JSON.stringify(tokenText(analysis.tokens[token] ?? ""))}`;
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
      <div className="list-note">{where}</div>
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
}
