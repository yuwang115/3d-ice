import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { access, readFile } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, "..");
const distRoot = path.join(repoRoot, "dist");
const bundlePath = path.join(distRoot, "3d-ice-compat.tar.gz");
const checksumPath = `${bundlePath}.sha256`;

const requiredEntries = [
  "tools/3D-interactive-cryosphere-explorer.html",
  "tools/3d-antarctica/index.html",
  "tools/3d-ice-logo-light.jpg",
  "tools/3d-ice-logo.jpg",
  "tools/antarctica-geometry-worker.js",
  "tools/gia-rebound-worker.js",
  "tools/js/polar-features.js",
  "tools/js/polar-feature-search.js",
  "tools/js/polar-feature-label-style.js",
  "tools/js/polar-feature-details.js",
  "tools/js/polar-refined-basins.js",
  "tools/js/gia-rebound.js",
  "tools/js/gia-grid.js",
  "tools/js/fft2d.js",
  "tools/js/data-contract.js",
  "tools/js/editions.js",
  "tools/js/polar-projection.js",
  "tools/js/explore-tour.js",
  "tools/js/vertical-scale.js",
  "tools/js/layer-stats.js",
  "tools/js/overlay-cells.js",
  "tools/js/source-links.js",
  "tools/js/explore-content.js",
  "tools/js/explore-guide.js",
  "tools/js/explorer-app.js",
  "tools/css/explorer.css",
  "tools/css/explore.css",
  "tools/data/antarctica_research_stations.json",
  "tools/data/greenland_research_stations.json",
  "tools/data/antarctica_geographic_names.json",
  "tools/data/greenland_geographic_names.json",
  "tools/data/antarctica_ice_cores.json",
  "tools/data/greenland_ice_cores.json",
  "tools/data/antarctica_refined_basins_search.json",
  "tools/data/greenland_refined_basins_search.json",
  "tools/data/bedmachine_antarctica_v4_480.meta.json",
  "tools/data/bedmap3_antarctica_10km.meta.json",
  "tools/data/bedmap3_antarctica_10km.bin",
  "tools/data/bedmap3_antarctica_4km.meta.json",
  "tools/data/bedmap3_antarctica_4km.bin",
  "tools/data/bedmap3_antarctica_velocity_10km.meta.json",
  "tools/data/bedmap3_antarctica_velocity_10km.bin",
  "tools/data/bedmap3_antarctica_velocity_4km.meta.json",
  "tools/data/bedmap3_antarctica_velocity_4km.bin",
  "tools/data/bedmap3_antarctica_basal_friction_10km.meta.json",
  "tools/data/bedmap3_antarctica_basal_friction_10km.bin",
  "tools/data/bedmap3_antarctica_basal_friction_4km.meta.json",
  "tools/data/bedmap3_antarctica_basal_friction_4km.bin",
  "tools/data/bedmap3_antarctica_subglacial_hydrology_10km.meta.json",
  "tools/data/bedmap3_antarctica_subglacial_hydrology_10km.bin",
  "tools/data/bedmap3_antarctica_subglacial_hydrology_4km.meta.json",
  "tools/data/bedmap3_antarctica_subglacial_hydrology_4km.bin",
  "tools/data/greenland_qrf_2025_3km.meta.json",
  "tools/data/greenland_qrf_2025_3km.bin",
  "tools/data/greenland_qrf_2025_1km.meta.json",
  "tools/data/greenland_qrf_2025_1km.bin",
  "tools/data/antarctica_isostatic_response_480.meta.json",
  "tools/data/antarctica_isostatic_response_480.bin",
  "tools/data/antarctica_isostatic_response_741.meta.json",
  "tools/data/antarctica_isostatic_response_741.bin",
  "tools/data/bedmap3_antarctica_isostatic_response_10km.meta.json",
  "tools/data/bedmap3_antarctica_isostatic_response_10km.bin",
  "tools/data/bedmap3_antarctica_isostatic_response_4km.meta.json",
  "tools/data/bedmap3_antarctica_isostatic_response_4km.bin",
  "tools/data/greenland_isostatic_response_3km.meta.json",
  "tools/data/greenland_isostatic_response_3km.bin",
  "tools/data/greenland_isostatic_response_1km.meta.json",
  "tools/data/greenland_isostatic_response_1km.bin",
  "tools/data/greenland_ocean_currents_cmems_202508.meta.json",
  "tools/media/3d-ice/antarctica-velocity-preview.mp4",
  "tools/vendor/three/three.module.min.js",
  // The public edition and the Chinese research page, served at their 3d-ice.com paths.
  "explore/index.html",
  "zh/explore/index.html",
  "zh/tools/3D-interactive-cryosphere-explorer.html",
  // What the home page loads, and the home pages themselves for hosts that build a copy.
  "js/3d-ice-locale.js",
  "js/3d-ice-home.js",
  // The analytics script the explorer pages load; it counts nothing off 3d-ice.com.
  "js/3d-ice-analytics.js",
  "css/3d-ice-home.css",
  "css/3d-ice-type.css",
  "fonts/playfair-display-latin.woff2",
  "fonts/space-grotesk-latin.woff2",
  // The explorer pages' monospace typeface.
  "fonts/ibm-plex-mono-400-latin.woff2",
  "fonts/ibm-plex-mono-500-latin.woff2",
  "home/en-US.html",
  "home/zh-CN.html",
];

// The bundle is mounted at a site root, so it must never carry a root home page.
const forbiddenEntries = ["index.html", "zh/index.html", "./index.html", "./zh/index.html"];

async function ensureFile(filePath) {
  await access(filePath);
}

async function sha256(filePath) {
  return await new Promise((resolve, reject) => {
    const hash = createHash("sha256");
    const stream = createReadStream(filePath);
    stream.on("error", reject);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("end", () => resolve(hash.digest("hex")));
  });
}

function listArchiveEntries(filePath) {
  const result = spawnSync("tar", ["-tzf", filePath], {
    cwd: repoRoot,
    stdio: "pipe",
    encoding: "utf8",
  });
  if (result.status !== 0) {
    throw new Error(result.stderr || `tar -tzf ${filePath} failed`);
  }
  return new Set(
    result.stdout
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean)
  );
}

async function main() {
  await ensureFile(bundlePath);
  await ensureFile(checksumPath);

  const entries = listArchiveEntries(bundlePath);
  for (const requiredEntry of requiredEntries) {
    if (!entries.has(requiredEntry)) {
      throw new Error(`Bundle is missing required entry: ${requiredEntry}`);
    }
  }

  for (const forbiddenEntry of forbiddenEntries) {
    if (entries.has(forbiddenEntry)) {
      throw new Error(`Bundle must not contain ${forbiddenEntry}: it would replace the host's home page`);
    }
  }

  const checksumContents = await readFile(checksumPath, "utf8");
  const expectedSha = checksumContents.trim().split(/\s+/)[0]?.toLowerCase();
  const actualSha = await sha256(bundlePath);
  if (!expectedSha || expectedSha !== actualSha) {
    throw new Error(`Checksum mismatch for ${bundlePath}`);
  }

  process.stdout.write("[3d-ice] compatibility bundle smoke test passed\n");
}

await main();
