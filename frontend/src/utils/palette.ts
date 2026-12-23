export const PALETTE = {
  signal: "#D8451F",
  signalSoft: "rgba(216, 69, 31, 0.14)",
  blue: "#1F5F86",
  blueSoft: "rgba(31, 95, 134, 0.14)",
  amber: "#B07D16",
  amberSoft: "rgba(176, 125, 22, 0.16)",
  green: "#2E6B4A",
  greenSoft: "rgba(46, 107, 74, 0.14)",
  violet: "#6A4C93",
  violetSoft: "rgba(106, 76, 147, 0.14)",
  teal: "#237D78",
  tealSoft: "rgba(35, 125, 120, 0.14)",
  ink: "#161A1D",
  muted: "#6D757C",
  rule: "#D5D1C7",
  ruleStrong: "#B9B4A8",
  good: "#2E6B4A",
  warn: "#A66D10",
  bad: "#B93A2B",
} as const;

export const CHANNEL_COLORS = [
  PALETTE.signal,
  PALETTE.blue,
  PALETTE.amber,
  PALETTE.green,
  PALETTE.violet,
  PALETTE.teal,
];

export const CHANNEL_LABELS = ["CH A", "CH B", "CH C", "CH D", "CH E", "CH F"];

export function colorForName(name: string): string {
  let hash = 0;
  for (let i = 0; i < name.length; i += 1) {
    hash = (hash * 31 + name.charCodeAt(i)) | 0;
  }
  return CHANNEL_COLORS[Math.abs(hash) % CHANNEL_COLORS.length];
}
