import { build } from "esbuild";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const distDir = path.join(rootDir, "dist");

await mkdir(distDir, { recursive: true });

// 1. Bundle Figma sandbox controller: src/plugin/code.ts -> dist/code.js
await build({
  entryPoints: [path.join(rootDir, "src/plugin/code.ts")],
  bundle: true,
  platform: "browser",
  format: "iife",
  target: ["es2020"],
  outfile: path.join(distDir, "code.js"),
  logLevel: "info",
});

// 2. Bundle UI script in memory and inline into src/ui/index.html -> dist/index.html
const uiBuild = await build({
  entryPoints: [path.join(rootDir, "src/ui/main.ts")],
  bundle: true,
  write: false,
  platform: "browser",
  format: "iife",
  target: ["es2020"],
  logLevel: "info",
});

const uiJs = uiBuild.outputFiles[0]?.text ?? "";
const htmlTemplate = await readFile(
  path.join(rootDir, "src/ui/index.html"),
  "utf8"
);

const scriptTag = `<script>\n${uiJs.replace(/<\/script>/gi, "<\\/script>")}\n</script>`;
const inlinedHtml = htmlTemplate.includes("<!-- INLINE_SCRIPT -->")
  ? htmlTemplate.replace("<!-- INLINE_SCRIPT -->", scriptTag)
  : htmlTemplate.replace("</body>", `${scriptTag}\n</body>`);

await writeFile(path.join(distDir, "index.html"), inlinedHtml, "utf8");
console.log("Built dist/code.js and dist/index.html");
