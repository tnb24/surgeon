// Types, limits, and HTTP helpers for the Surgeon API.

export const LAYERS = 12;
export const NEURONS = 3072;
export const GRID_COLUMNS = 64;
export const MAX_EDITS = 16;
// Each branch of a comparison writes this number of new tokens.
export const NEW_TOKENS = 48;
export const MAX_VALUE = 10000;
export const MODES = ["add", "multiply", "set"] as const;
export const BRANCHES = ["baseline", "modified"] as const;

export type NeuronId = { layer: number; neuron: number };
export type Edit = NeuronId & {
  mode: (typeof MODES)[number];
  value: number;
  enabled: boolean;
};
export type Status = {
  state: string;
  device: string;
  error: string | null;
};
export type Branch = (typeof BRANCHES)[number];
// `edited` is true when the server also captured the run with `edits`.
export type Analysis = {
  id: string;
  tokens: string[];
  seconds: number;
  edited: boolean;
  prompt: string;
  edits: Edit[];
};
// One value for each neuron of a layer, and the token position of that value.
export type Summary = { values: number[]; positions: number[] };
export type Probability = { token: string; baseline: number; modified: number };
export type Result = {
  prompt: string;
  edits: Edit[];
  baseline: string;
  modified: string;
  probabilities?: Probability[];
  cancelled?: boolean;
};
export type StreamEvent =
  | { type: "start"; prompt_tokens: number }
  | { type: "text"; branch: Branch; text: string }
  | { type: "timing"; branch: Branch; seconds: number }
  | { type: "probabilities"; items: Probability[] }
  | { type: "error"; message: string }
  | { type: "done"; cancelled: boolean };

export const clamp = (v: number, low: number, high: number) =>
  Math.max(low, Math.min(high, v));
export const clampInt = (v: number, low: number, high: number) =>
  clamp(Math.round(v) || 0, low, high);
export const message = (e: unknown) =>
  e instanceof Error ? e.message : String(e);
// The label of one edit, for the edit list and the output panel.
export const label = (e: Edit) =>
  `L${e.layer} / N${e.neuron} · ${e.mode} ${e.value}`;
export const neuronKey = (n: NeuronId) => `${n.layer}-${n.neuron}`;
export const sameNeuron = (a: NeuronId, b: NeuronId) =>
  a.layer === b.layer && a.neuron === b.neuron;
export const enabledEdits = (edits: Edit[]) => edits.filter((e) => e.enabled);

// Convert an error response to one readable message.
async function fail(r: Response): Promise<never> {
  const text = await r.text();
  let detail: unknown = text;
  try {
    detail = JSON.parse(text).detail ?? text;
  } catch {
    // The body is not JSON. Use the text.
  }
  if (Array.isArray(detail))
    detail = detail.map((d) => d?.msg ?? JSON.stringify(d)).join("; ");
  throw Error(
    typeof detail === "string" && detail
      ? detail
      : `Request failed (${r.status})`,
  );
}

function request(path: string, body?: unknown) {
  return fetch(
    "/api" + path,
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
  );
}

export async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await request(path, body);
  return r.ok ? r.json() : fail(r);
}

// Return the activations of all layers at one token: LAYERS × NEURONS values.
export async function tokenActivations(
  analysisId: string,
  token: number,
  branch: Branch,
): Promise<Float32Array> {
  const r = await request(
    `/analysis/${analysisId}/tokens/${token}?branch=${branch}`,
  );
  if (!r.ok) await fail(r);
  const values = new Float32Array(await r.arrayBuffer());
  if (values.length !== LAYERS * NEURONS)
    throw Error("The server sent an incomplete activation frame.");
  return values;
}

// Read a newline-delimited JSON response one event at a time.
export async function* stream(
  path: string,
  body: unknown,
): AsyncGenerator<StreamEvent> {
  const r = await request(path, body);
  if (!r.ok) await fail(r);
  const reader = r.body!.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    pending += decoder.decode(value, { stream: true });
    let end;
    while ((end = pending.indexOf("\n")) >= 0) {
      yield JSON.parse(pending.slice(0, end));
      pending = pending.slice(end + 1);
    }
  }
}
