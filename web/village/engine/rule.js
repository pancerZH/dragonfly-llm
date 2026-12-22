// The rule the model was trained on: what a person's acts add up to. A port of village.attitude in
// dragonfly/npc/village.py with its trained settings (--label_rule 0.5,2,0.5); tests/test_village_web.py compares them.
// The world uses it only to show where the model's memory departs from it, and for the stand-in brain.
// An act is "kind", "cheat" or "violent"; "~" in front: only heard of; "^": seen done to someone else.

const DECAY = 0.5, VIOLENT = 2, MARGIN = 0.5;
const SECONDHAND = { "~": 0.5, "^": 0.7 };
export const STATES = ["trust", "stranger", "wary", "fear"];
const OF_KIND = { kind: "trust", cheat: "wary", violent: "fear" };

export function attitude(acts) {
  if (!acts?.length) return null;
  const s = { kind: 0, cheat: 0, violent: 0 };
  acts.forEach((act, j) => {
    const part = SECONDHAND[act[0]], k = part ? act.slice(1) : act;
    const later = acts.slice(j + 1).filter((x) => part || !SECONDHAND[x[0]]).length; // hearsay does not fade a deed
    s[k] += DECAY ** later * (part ?? 1) * (k === "violent" ? VIOLENT : 1);
  });
  const top = ["violent", "cheat", "kind"].reduce((a, b) => (s[b] > s[a] ? b : a)); // a tie: the more dangerous reading
  if (top === "violent" && s.violent >= (1 + MARGIN) * s.kind) return "violent";
  if (top === "kind" && s.kind >= (1 + MARGIN) * Math.max(s.cheat, s.violent)) return "kind";
  return "cheat";
}

export const stanceOf = (acts) => OF_KIND[attitude(acts)] ?? "stranger";
