// Every fixture under test/fixtures/br/<Rule>.txt must trigger BR.<Rule>
// on every non-empty line; clean.txt must trigger no BR rule at all.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { runVale } from "../../src/lint.mjs";

const dir = new URL("../fixtures/br/", import.meta.url);
const files = fs.readdirSync(dir).filter((f) => f.endsWith(".txt"));

describe("BR styles", () => {
  for (const file of files) {
    const rule = "BR." + path.basename(file, ".txt");
    const text = fs.readFileSync(new URL(file, dir), "utf8");
    const lines = text.split("\n");

    if (file === "clean.txt") {
      describe("clean.txt", () => {
        it("triggers no BR rule except the suggestion-level ones", async () => {
          // Suggestion-level rules flag legitimate English by design, so every BR
          // suggestion is exempt here. Read it from the alert severity, not a name list.
          const issues = (await runVale(text)).filter((i) => i.rule.startsWith("BR.") && i.severity !== "suggestion");
          assert.deepEqual(issues.map((i) => `${i.line}: ${i.rule} '${i.matched}'`), []);
        });
      });
      continue;
    }

    describe(rule, () => {
      it(`fires on every non-empty line of ${file}`, async () => {
        const issues = await runVale(text);
        const missing = /** @type {string[]} */ ([]);
        lines.forEach((line, idx) => {
          if (!line.trim()) return;
          if (!issues.some((i) => i.rule === rule && i.line === idx + 1)) missing.push(`${idx + 1}: ${line}`);
        });
        assert.deepEqual(missing, [], `lines not flagged by ${rule}`);
      });

      it("fires exactly one BR rule per line", async () => {
        const issues = await runVale(text);
        const extra = /** @type {string[]} */ ([]);
        lines.forEach((line, idx) => {
          if (!line.trim()) return;
          const rules = new Set(issues.filter((i) => i.rule.startsWith("BR.") && i.severity !== "suggestion" && i.line === idx + 1).map((i) => i.rule));
          if (rules.size > 1) extra.push(`${idx + 1}: ${[...rules].join(", ")} | ${line}`);
        });
        assert.deepEqual(extra, [], `lines flagged by more than one BR rule`);
      });

      it("never emits a literal $n in a suggestion", async () => {
        const issues = await runVale(text);
        const bad = issues.filter((i) => i.rule.startsWith("BR.") && i.suggestions.some((s) => /\$[0-9]/.test(s)));
        assert.deepEqual(bad.map((i) => `${i.line}: ${i.rule} '${i.matched}' -> ${JSON.stringify(i.suggestions)}`), []);
      });

      it("never suggests the matched text unchanged", async () => {
        const issues = await runVale(text);
        const bad = issues.filter((i) => i.rule.startsWith("BR.") && i.suggestions.some((s) => s === i.matched));
        assert.deepEqual(bad.map((i) => `${i.line}: ${i.rule} '${i.matched}' -> ${JSON.stringify(i.suggestions)}`), []);
      });

      it("never leaves Go format artifacts in a message", async () => {
        const issues = await runVale(text);
        const bad = issues.filter((i) => i.rule.startsWith("BR.") && i.message.includes("%!"));
        assert.deepEqual(bad.map((i) => `${i.line}: ${i.rule} -> ${JSON.stringify(i.message)}`), []);
      });

      it("does not also fire a suggestion-level rule from the same style", async () => {
        // The clean and one-rule gates skip suggestions, so an anchored rule
        // could double-report with BR.<Style>.Words / .Suggestions unnoticed.
        const issues = await runVale(text);
        const style = rule.split(".").slice(0, 2).join(".");
        const extra = /** @type {string[]} */ ([]);
        lines.forEach((line, idx) => {
          if (!line.trim()) return;
          const onLine = issues.filter((i) => i.line === idx + 1);
          const own = onLine.find((i) => i.rule === rule);
          if (!own || own.severity === "suggestion") return;
          const sugg = onLine.filter((i) => i.severity === "suggestion" && i.rule.startsWith(`${style}.`) && i.rule !== rule);
          if (sugg.length) extra.push(`${idx + 1}: ${line} | ${[...new Set(sugg.map((i) => i.rule))].join(",")}`);
        });
        assert.deepEqual(extra, []);
      });
    });
  }
});
