/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        display: ["Plus Jakarta Sans", "Inter", "system-ui", "sans-serif"],
      },
      colors: {
        forest: {
          50: "#eef7f2",
          100: "#d6ede0",
          500: "#248f59",
          600: "#1d7347",
          700: "#175c39",
          800: "#13492e",
        },
        canvas: {
          light: "#f7f8f8",
          dark: "#0c0d0e",
        },
      },
    },
  },
  plugins: [],
};
