import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";

const raw = (process.env.ADVAY_API_BASE || "").trim().replace(/\/+$/, "");
if (!/^(https:\/\/[^/\s"']+|http:\/\/(localhost|127\.0\.0\.1)(:\d+)?)$/.test(raw)) {
  console.error("Set ADVAY_API_BASE to your backend address, e.g. https://name.onrender.com");
  process.exit(1);
}
rmSync("dist", { recursive: true, force: true });
mkdirSync("dist");
cpSync("static", "dist/static", { recursive: true });
writeFileSync("dist/static/config.js", `window.ADVAY_API_BASE = ${JSON.stringify(raw)};\n`);
const csp = `default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self' ${raw}; base-uri 'self'`;
const html = readFileSync("index.html", "utf8")
  .replace("<head>", `<head>\n  <meta http-equiv="Content-Security-Policy" content="${csp}">`);
writeFileSync("dist/index.html", html);
