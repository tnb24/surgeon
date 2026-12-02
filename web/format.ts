// The label of one edit, for the edit list and the output panel.
import type { Edit } from "./api";

export const label = (e: Edit) =>
  `L${e.layer} / N${e.neuron} · ${e.mode} ${e.value}`;
