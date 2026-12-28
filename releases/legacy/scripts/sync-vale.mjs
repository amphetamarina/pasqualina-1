#!/usr/bin/env node
// Refreshes the vendored Vale packages (write-good, proselint) into
// styles/ so builds and tests stay offline-reproducible. Run deliberately
// with `npm run vale:sync`, then commit styles/<package>/.
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { getValeBin } from "../src/lint.mjs";

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const bin = await getValeBin();
const r = spawnSync(bin, ["sync", "--config", path.join(root, ".vale.ini")], { stdio: "inherit" });
process.exit(r.status ?? 1);