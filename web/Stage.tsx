import { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import {
  BRANCHES,
  GRID_COLUMNS,
  LAYERS,
  NEURONS,
  PEAK,
  clamp,
  enabledEdits,
  message,
  tokenActivations,
  type Analysis,
  type Branch,
  type Edit,
} from "./api";
import { color, peak, tokenText } from "./format";
import { NeuronSpace, type Link, type Pick } from "./space";

// A change of this size, in activation units, gives a link its full brightness.
const CHANGE_FULL = 0.5;
const LINKS_PER_LAYER = 3;
const SWEEP_SHARE = 0.72; // Share of a token step that the wave uses.
const PLAY_MS = 6500; // Target time for the full prompt.
const STEP_MS = { min: 320, max: 950 };
const PREFETCH = 3; // Tokens to load ahead of the wave.

const keys: Record<string, [number, number]> = {
  ArrowRight: [0, 1],
  ArrowLeft: [0, -1],
  ArrowDown: [0, GRID_COLUMNS],
  ArrowUp: [0, -GRID_COLUMNS],
  "]": [1, 0],
  "[": [-1, 0],
  PageUp: [1, 0],
  PageDown: [-1, 0],
};

// Return the links of one token: from each edit to the neurons that it changes most.
function buildLinks(
  base: Float32Array,
  modified: Float32Array,
  edits: Edit[],
): Link[] {
  const links: Link[] = [];
  // Join each layer's largest changes to the nearest edit before that layer.
  for (let layer = 1; layer < LAYERS; layer++) {
    let source: Edit | undefined;
    for (const e of edits)
      if (e.layer < layer && (!source || e.layer > source.layer)) source = e;
    if (!source) continue;
    const start = layer * NEURONS;
    const top: { index: number; size: number }[] = [];
    for (let i = start; i < start + NEURONS; i++) {
      const size = Math.abs(modified[i] - base[i]);
      if (top.length < LINKS_PER_LAYER || size > top[top.length - 1].size) {
        top.push({ index: i, size });
        top.sort((a, b) => b.size - a.size);
        top.length = Math.min(top.length, LINKS_PER_LAYER);
      }
    }
    for (const { index, size } of top)
      if (size > 1e-3)
        links.push({
          from: source.layer * NEURONS + source.neuron,
          to: index,
          weight: Math.min(1, size / CHANGE_FULL),
        });
  }
  return links;
}

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

export function Stage(props: {
  analysis: Analysis | null;
  layer: number;
  neuron: number;
  select: (layer: number, neuron: number) => void;
  token: number;
  setToken: (token: number) => void;
  edits: Edit[];
  trace: number[] | null;
  onError: (text: string) => void;
  insets: { left: number; right: number };
}) {
  const { analysis, layer, neuron, select, token, trace, onError } = props;
  const host = useRef<HTMLDivElement>(null);
  const space = useRef<NeuronSpace | null>(null);
  const labels = useRef<(HTMLButtonElement | null)[]>([]);
  const selectedTag = useRef<HTMLDivElement>(null);
  const hoverTag = useRef<HTMLDivElement>(null);
  const frames = useRef(new Map<string, Promise<Float32Array>>());
  const current = useRef<{
    base: Float32Array;
    modified: Float32Array | null;
  } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [shown, setShown] = useState(-1);
  const [hover, setHover] = useState<Pick | null>(null);
  const shownRef = useRef(-1);
  const pickRef = useRef(select);
  pickRef.current = select;

  useEffect(() => {
    const s = new NeuronSpace(host.current!, {
      onHover: setHover,
      onPick: (p) => pickRef.current(p.layer, p.neuron),
    });
    s.setLabels(labels.current);
    s.setTag("selected", selectedTag.current);
    s.setTag("hover", hoverTag.current);
    space.current = s;
    return () => s.dispose();
  }, []);

  useEffect(() => space.current?.select(layer, neuron), [layer, neuron]);
  useEffect(
    () => space.current?.setEdits(enabledEdits(props.edits)),
    [props.edits],
  );
  useEffect(
    () => space.current?.setInsets(props.insets.left, props.insets.right),
    [props.insets.left, props.insets.right],
  );

  // A new analysis clears the cache and plays the prompt from the start.
  useEffect(() => {
    frames.current.clear();
    current.current = null;
    shownRef.current = -1;
    setShown(-1);
    if (!analysis) {
      space.current?.show(null, 0);
      setPlaying(false);
      return;
    }
    setPlaying(true);
  }, [analysis]);

  const steps = analysis?.tokens.length ?? 0;
  const stepMs = clamp(PLAY_MS / Math.max(1, steps), STEP_MS.min, STEP_MS.max);

  // Return the activations of one token. Each token loads one time.
  function load(analysis: Analysis, t: number, branch: Branch) {
    const key = `${branch}:${t}`;
    if (!frames.current.has(key))
      frames.current.set(key, tokenActivations(analysis.id, t, branch));
    return frames.current.get(key)!;
  }

  // Load one token, show it, and remember the raw values for the hover tag.
  async function showToken(t: number, sweepMs: number, live: () => boolean) {
    if (!analysis) return;
    const [base, modified] = await Promise.all([
      load(analysis, t, "baseline"),
      analysis.edited ? load(analysis, t, "modified") : null,
    ]);
    if (!live()) return;
    // Load the next tokens before the wave needs them.
    for (let next = t + 1; next < Math.min(steps, t + PREFETCH + 1); next++)
      for (const branch of analysis.edited ? BRANCHES : BRANCHES.slice(0, 1))
        load(analysis, next, branch).catch(() => {});
    current.current = { base, modified };
    space.current?.show(
      modified ? buildLinks(base, modified, enabledEdits(analysis.edits)) : [],
      sweepMs,
    );
    shownRef.current = t;
    setShown(t);
  }

  // Playback: one wave for each token, from the first token to the last.
  useEffect(() => {
    if (!analysis || !playing) return;
    let live = true;
    const isLive = () => live;
    (async () => {
      const first =
        shownRef.current >= 0 && shownRef.current < steps - 1
          ? shownRef.current + 1
          : 0;
      for (let t = first; t < steps && live; t++) {
        await showToken(t, stepMs * SWEEP_SHARE, isLive);
        await wait(stepMs);
      }
      if (live) setPlaying(false);
    })().catch((e) => live && (onError(message(e)), setPlaying(false)));
    return () => {
      live = false;
    };
    // showToken reads the latest analysis through the closure.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis, playing, stepMs, steps]);

  // Without playback, show the chosen token, or the last token shown.
  useEffect(() => {
    if (!analysis || playing) return;
    const t =
      token !== PEAK
        ? token
        : shownRef.current >= 0
          ? shownRef.current
          : steps - 1;
    let live = true;
    showToken(
      t,
      token !== PEAK && t !== shownRef.current ? 420 : 0,
      () => live,
    ).catch((e) => live && onError(message(e)));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis, playing, token]);

  const traceScale = useMemo(() => peak(trace), [trace]);
  // The activation of the hovered neuron. With edits, also the edited activation.
  const hoverValue = (() => {
    const c = current.current;
    if (!hover || !c) return null;
    const i = hover.layer * NEURONS + hover.neuron;
    const base = c.base[i].toFixed(3);
    const edited = c.modified?.[i].toFixed(3);
    return edited && edited !== base ? `${base} → ${edited}` : base;
  })();

  function onKeyDown(e: React.KeyboardEvent) {
    const move = keys[e.key];
    if (!move) return;
    e.preventDefault();
    select(
      clamp(layer + move[0], 0, LAYERS - 1),
      clamp(neuron + move[1], 0, NEURONS - 1),
    );
  }

  function togglePlay() {
    if (playing) return setPlaying(false);
    props.setToken(PEAK);
    if (shownRef.current >= steps - 1) shownRef.current = -1;
    setPlaying(true);
  }

  return (
    <section className="stage" aria-label="Neuron space">
      <div
        ref={host}
        className="space"
        tabIndex={0}
        role="application"
        aria-label={`Neuron space. Layer ${layer}, neuron ${neuron} selected. Arrow keys move the selection. [ and ] change the layer.`}
        onKeyDown={onKeyDown}
      >
        {Array.from({ length: LAYERS }, (_, i) => (
          <button
            key={i}
            ref={(el) => {
              labels.current[i] = el;
            }}
            className={"layer-label" + (i === layer ? " focus" : "")}
            onClick={() => select(i, neuron)}
            aria-label={`Layer ${i}`}
            aria-pressed={i === layer}
            tabIndex={-1}
          >
            L{i}
          </button>
        ))}
        <div ref={selectedTag} className="tag selected-tag">
          L{layer} · N{neuron}
        </div>
        <div ref={hoverTag} className="tag hover-tag">
          {hover && (
            <>
              L{hover.layer} · N{hover.neuron}
              {hoverValue !== null && <b>{hoverValue}</b>}
            </>
          )}
        </div>
      </div>
      <div className="transport">
        <button
          className="round"
          onClick={togglePlay}
          disabled={!analysis}
          aria-label={
            playing ? "Pause" : shown >= steps - 1 ? "Replay" : "Play"
          }
        >
          {playing ? (
            <Pause size={14} />
          ) : shown >= steps - 1 && steps > 0 ? (
            <RotateCcw size={14} />
          ) : (
            <Play size={14} />
          )}
        </button>
        <div className="tokens" aria-label="Prompt tokens">
          {analysis ? (
            analysis.tokens.map((t, i) => (
              <button
                key={i}
                className={
                  (i === shown ? "now " : "") + (i === token ? "chosen" : "")
                }
                title={`Token ${i}${trace ? ` · L${layer}/N${neuron}: ${trace[i]?.toFixed(3)}` : ""}`}
                style={
                  trace?.length === analysis.tokens.length
                    ? {
                        boxShadow: `inset 0 -2px 0 ${color(trace[i], traceScale)}`,
                      }
                    : undefined
                }
                onClick={() => {
                  setPlaying(false);
                  props.setToken(token === i ? PEAK : i);
                }}
              >
                {tokenText(t).replace(/\n/g, "")}
              </button>
            ))
          ) : (
            <span className="muted">Tokens appear here.</span>
          )}
        </div>
      </div>
    </section>
  );
}
