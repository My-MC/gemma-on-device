#!/usr/bin/env bun
/**
 * Stage the Windows x64 ONNX Runtime DLL for Tauri's `load-dynamic` builds
 * (avoiding a CRT mismatch with `esaxx` / `onig`). The shared runtime lock
 * pins Microsoft's NuGet native SDK; its SHA256 is checked before extraction.
 * ORT 1.30.0 remains compatible with the `ort` 2.0.0-rc.13 bindings' 1.28 C API.
 *
 * Usage: bun scripts/download_ort_dll.ts [--force] (no-op on non-Windows)
 */
import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { join } from "node:path";
import runtimeLock from "./runtime_lock.json";

const { ort: ortVersion, ort_native_sdk: sdk } = runtimeLock;

async function main(): Promise<void> {
  if (process.platform !== "win32") {
    console.log(
      `[download_ort_dll] No DLL required on ${process.platform}; nothing to do.`,
    );
    return;
  }

  const targetRoot = join(process.cwd(), "target");
  const targetDir = join(targetRoot, "release");
  const target = join(targetDir, "onnxruntime.dll");
  const licenseDir = join(targetRoot, `onnxruntime-extract-${ortVersion}`);
  const versionMarker = join(targetDir, "onnxruntime.version");
  const cacheKey = `${ortVersion} ${sdk.sha256}`;
  const force = process.argv.includes("--force") || process.argv.includes("-f");
  if (
    !force &&
    existsSync(target) &&
    existsSync(join(licenseDir, "LICENSE")) &&
    existsSync(join(licenseDir, "ThirdPartyNotices.txt")) &&
    existsSync(versionMarker) &&
    (await Bun.file(versionMarker).text()).trim() === cacheKey
  ) {
    console.log(
      `[download_ort_dll] onnxruntime.dll already present at ${target}`,
    );
    return;
  }

  console.log(`[download_ort_dll] Fetching ${sdk.url}`);
  const res = await fetch(sdk.url);
  if (!res.ok) {
    throw new Error(
      `Failed to download ${sdk.url}: ${res.status} ${res.statusText}`,
    );
  }

  const archive = await res.arrayBuffer();
  const sha256 = new Bun.CryptoHasher("sha256").update(archive).digest("hex");
  if (sha256 !== sdk.sha256) {
    throw new Error(
      `SHA256 mismatch: expected ${sdk.sha256}, got ${sha256}. Refusing to stage an unverified DLL.`,
    );
  }
  console.log(`[download_ort_dll] SHA256 verified: ${sha256}`);

  mkdirSync(targetDir, { recursive: true });
  const temporary = mkdtempSync(join(targetRoot, "onnxruntime-nuget-"));
  try {
    const archivePath = join(temporary, "ort.nupkg");
    await Bun.write(archivePath, archive);
    // NuGet is ZIP; read the exact x64 member instead of scanning all architectures.
    const extractProc = Bun.spawn(
      [
        "powershell",
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        `$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead($env:GEMMA_ORT_ARCHIVE)
try {
  foreach ($name in @('runtimes/win-x64/native/onnxruntime.dll', 'LICENSE', 'ThirdPartyNotices.txt')) {
    $entry = $zip.GetEntry($name)
    if ($null -eq $entry) { throw "Missing NuGet archive entry: $name" }
    $path = Join-Path $env:GEMMA_ORT_EXTRACT $entry.Name
    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $path)
  }
} finally {
  $zip.Dispose()
}`,
      ],
      {
        env: {
          ...process.env,
          GEMMA_ORT_ARCHIVE: archivePath,
          GEMMA_ORT_EXTRACT: temporary,
        },
        stdout: "inherit",
        stderr: "inherit",
      },
    );
    const exitCode = await extractProc.exited;
    if (exitCode !== 0) {
      throw new Error(
        `NuGet archive extraction failed with exit code ${exitCode}`,
      );
    }

    rmSync(versionMarker, { force: true });
    rmSync(licenseDir, { recursive: true, force: true });
    mkdirSync(licenseDir, { recursive: true });
    for (const name of ["LICENSE", "ThirdPartyNotices.txt"]) {
      await Bun.write(join(licenseDir, name), Bun.file(join(temporary, name)));
    }
    await Bun.write(target, Bun.file(join(temporary, "onnxruntime.dll")));
    await Bun.write(versionMarker, `${cacheKey}\n`);
  } finally {
    rmSync(temporary, { recursive: true, force: true });
  }
  console.log(`[download_ort_dll] Wrote ${target}`);
}

main().catch((err) => {
  console.error(
    `[download_ort_dll] ${err instanceof Error ? err.message : String(err)}`,
  );
  process.exit(1);
});
