import type { Analysis } from "./api";

export const initialPrompt =
  "The city was quiet after the rain. In the distance,";
const examples = [
  ["Story", initialPrompt],
  ["Code", "def fibonacci(n):\n    "],
  ["Science", "The most interesting thing about the ocean is"],
];

export function PromptPanel(props: {
  prompt: string;
  setPrompt: (text: string) => void;
  analysis: Analysis | null;
  analyzing: boolean;
  disabled: boolean;
  onAnalyze: () => void;
}) {
  const { prompt, setPrompt, analysis } = props;
  return (
    <section className="glass prompt-panel" aria-label="Prompt">
      <textarea
        aria-label="Prompt"
        value={prompt}
        rows={2}
        onChange={(e) => setPrompt(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !props.disabled)
            props.onAnalyze();
        }}
        spellCheck={false}
      />
      <div className="prompt-bottom">
        <div className="examples">
          {examples.map(([name, text]) => (
            <button key={name} onClick={() => setPrompt(text)}>
              {name}
            </button>
          ))}
        </div>
        <button
          className="primary"
          onClick={props.onAnalyze}
          disabled={props.disabled}
        >
          {props.analyzing ? "Sending…" : "Send through"}
        </button>
      </div>
      {analysis && (
        <div className="analysis-note">
          {analysis.tokens.length} tokens · {analysis.seconds.toFixed(2)}s
          {analysis.edited ? " · with edits" : ""}
          {analysis.prompt !== prompt ? " · prompt changed, send again" : ""}
        </div>
      )}
    </section>
  );
}
