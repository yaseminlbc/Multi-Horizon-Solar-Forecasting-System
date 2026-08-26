/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        organicBg: "#F5F2EB",
        organicCard: "#EBE5D9",
        organicText: "#3D3831",
        organicPrimary: "#C05621",
        organicAccent: "#556B2F",
      },
    },
  },
  plugins: [],
}
