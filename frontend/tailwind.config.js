/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        canvas: "#0D0E10",
        surface: "#141619",
        "surface-hover": "#1A1D22",
        hairline: "#23262B",
        "ink-primary": "#F3F4F6",
        "ink-secondary": "#9CA3AF",
        "ink-muted": "#6B7280",
        "team-a": "#38BDF8",
        "team-b": "#F97316",
        "pitch-ok": "#22C55E",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
    },
  },
  plugins: [],
};
