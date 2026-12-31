/** @type {import('tailwindcss').Config} */
const v = (n) => `rgb(var(--${n}) / <alpha-value>)`;
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        bg: v("bg"), surface: v("surface"), subtle: v("subtle"), line: v("line"),
        ink: v("ink"), muted: v("muted"), accent: v("accent"), "accent-solid": v("accent-solid"), "accent-soft": v("accent-soft"),
        episodic: v("episodic"), semantic: v("semantic"), archived: v("archived"),
        danger: v("danger"), "danger-solid": v("danger-solid"), warn: v("warn"), ok: v("ok"),
      },
      fontFamily: { sans: ['"Inter"', '"Noto Sans SC"', '"Microsoft YaHei"', "system-ui", "sans-serif"] },
    },
  },
  plugins: [],
};
