"""Zip `dist/VOXA` into a release archive and checksum it correctly.

There was no script for this. The v1.0.0 archive was produced ad hoc, and doing it by
hand surfaced a real defect that is worth never repeating: **the first two checksums
computed for that archive disagreed with each other**, because both were taken while
`shutil.make_archive` was still flushing the file. Publishing the first digest would have
shipped a checksum that fails verification for every downloader.

So this script does three things a one-liner does not:

1. **Flushes and fsyncs** the archive, then reopens it to hash, so the bytes hashed are
   the bytes on disk rather than whatever is still in a buffer.
2. **Hashes twice and compares.** A single hash of a file that is still settling looks
   exactly like a correct hash. Two that agree is cheap certainty; if they disagree the
   script fails rather than emitting a digest.
3. **Verifies the archive opens and every entry is intact** (`zipfile.testzip`) before
   writing any digest at all, because a checksum over a corrupt archive is a correct
   checksum of the wrong thing.

It also refuses to package a build whose bundled manifest is not the one this working
tree would load, which is the specific failure that prompted it: `dist/VOXA` sat for two
months shipping `bundle_v1` while the repository had moved to `bundle_v3`, so the
distributable had none of the fixes and nothing said so.

Run:
    python -m scripts.package_release
    python -m scripts.package_release --version v1.1.0
    python -m scripts.package_release --check-only     # inspect, package nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = REPO_ROOT / "dist"
BUILD_DIR = DIST_DIR / "VOXA"
CHECKSUM_PATH = DIST_DIR / "CHECKSUMS.sha256"

CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def find_bundled_manifest(build_dir: Path, manifest_name: str) -> Path | None:
    """PyInstaller's one-folder layout has moved between versions (`_internal/` was
    introduced in 6.x), so the manifest is searched for rather than assumed."""
    matches = sorted(build_dir.rglob(manifest_name))
    return matches[0] if matches else None


def check_build(build_dir: Path) -> dict:
    """Confirm the built folder ships the bundle this tree would actually load."""
    from voxa.config import settings

    report: dict = {"build_dir": str(build_dir), "ok": False}

    if not build_dir.is_dir():
        report["error"] = f"{build_dir} does not exist. Run scripts/build.ps1 first."
        return report

    exe = build_dir / "voxa.exe"
    report["exe_present"] = exe.is_file()
    report["expected_manifest"] = settings.bundle_manifest

    source_manifest = Path(settings.models_dir) / settings.bundle_manifest
    report["expected_bundle_version"] = None
    if source_manifest.is_file():
        report["expected_bundle_version"] = json.loads(
            source_manifest.read_text(encoding="utf-8")
        ).get("bundle_version")

    bundled = find_bundled_manifest(build_dir, settings.bundle_manifest)
    if bundled is None:
        # The exact failure this script exists to catch.
        shipped = sorted(p.name for p in build_dir.rglob("bundle_v*.json"))
        report["error"] = (
            f"the build does not contain {settings.bundle_manifest}. "
            f"Bundles found in it: {shipped or 'none'}. "
            "This build is stale -- rebuild with scripts/build.ps1 before packaging."
        )
        return report

    report["bundled_manifest"] = str(bundled.relative_to(build_dir))
    manifest = json.loads(bundled.read_text(encoding="utf-8"))
    report["bundled_bundle_version"] = manifest.get("bundle_version")

    artifacts = manifest.get("artifacts", {})
    missing = [name for name in artifacts.values() if not (bundled.parent / name).is_file()]
    if missing:
        report["error"] = f"bundled manifest references missing artifacts: {missing}"
        return report

    # Compare each bundled artifact byte-for-byte against the one in `models/`.
    #
    # This exists because the obvious proof -- run the frozen exe and scan a known
    # sample -- is unavailable on this host: Application Control refuses `voxa.exe`
    # ("Program 'voxa.exe' failed to run"). Without it, "the build contains a file
    # named bundle_v3.json" would be the only evidence, and a name is not a model. A
    # matching digest on every artifact shows the frozen application will load exactly
    # the weights this tree evaluated, which is the claim that actually matters.
    mismatched: list[str] = []
    for name in sorted(artifacts.values()):
        source = Path(settings.models_dir) / name
        if not source.is_file():
            mismatched.append(f"{name} (absent from models/)")
            continue
        if sha256_file(source) != sha256_file(bundled.parent / name):
            mismatched.append(f"{name} (digest differs)")
    report["artifacts_verified"] = (
        f"{len(artifacts) - len(mismatched)}/{len(artifacts)} match models/"
    )
    if mismatched:
        report["error"] = (
            "bundled artifacts do not match models/: "
            f"{mismatched}. The build is not carrying the models this tree evaluated."
        )
        return report

    files = [p for p in build_dir.rglob("*") if p.is_file()]
    report["file_count"] = len(files)
    report["size_mb"] = round(sum(p.stat().st_size for p in files) / (1024 * 1024), 1)
    report["ok"] = report["exe_present"]
    if not report["exe_present"]:
        report["error"] = "voxa.exe is missing from the build folder"
    return report


def package(version: str, build_dir: Path, dist_dir: Path) -> tuple[Path, str]:
    """Zip the build and return (archive_path, verified_digest)."""
    stem = f"VOXA-{version}-windows-x64"
    archive = dist_dir / f"{stem}.zip"

    if archive.exists():
        archive.unlink()

    print(f"  zipping {build_dir} -> {archive.name} (this takes a few minutes)")
    made = shutil.make_archive(
        base_name=str(dist_dir / stem),
        format="zip",
        root_dir=str(build_dir.parent),
        base_dir=build_dir.name,
    )
    archive = Path(made)

    # Best-effort flush to physical disk. `os.fsync` needs a descriptor opened for
    # WRITING -- on Windows a read handle raises `OSError: [Errno 9] Bad file
    # descriptor`, which is what the first version of this script did. Append mode is
    # used because it cannot truncate or alter the existing bytes.
    #
    # It is also only a durability nicety, not the correctness guard, so it must never
    # be the thing that fails a release: `shutil.make_archive` has already closed the
    # file by the time it returns, so any later `open()` sees the complete contents
    # whether or not they have reached the platter. What actually protects against the
    # v1.0.0 mid-write checksum defect is the entry check and the double hash below.
    try:
        with archive.open("ab") as handle:
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        print(f"    (fsync skipped: {error}; the checks below are what matter)")

    print("  verifying every entry in the archive")
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"archive entry is corrupt: {bad}")
        entries = len(zf.namelist())
    print(f"    {entries:,} entries intact")

    print("  hashing twice")
    first = sha256_file(archive)
    second = sha256_file(archive)
    if first != second:
        raise SystemExit(
            "two hashes of the same archive disagree, so the file is still settling. "
            "Nothing was written. Re-run."
        )
    print(f"    sha256 {first}")
    return archive, first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        default="v1.1.0",
        help="release version for the archive name (default v1.1.0: the shipped models "
        "changed, so it is not the same release as v1.0.0)",
    )
    parser.add_argument("--build-dir", type=Path, default=BUILD_DIR)
    parser.add_argument("--dist-dir", type=Path, default=DIST_DIR)
    parser.add_argument(
        "--check-only", action="store_true", help="report on the build and package nothing"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="package even if the build ships a different bundle than this tree loads",
    )
    args = parser.parse_args(argv)

    print("Checking the build")
    report = check_build(args.build_dir)
    for key in (
        "build_dir",
        "exe_present",
        "expected_manifest",
        "expected_bundle_version",
        "bundled_manifest",
        "bundled_bundle_version",
        "artifacts_verified",
        "file_count",
        "size_mb",
    ):
        if key in report:
            print(f"  {key:<26} {report[key]}")

    stale = (
        report.get("bundled_bundle_version")
        and report.get("expected_bundle_version")
        and report["bundled_bundle_version"] != report["expected_bundle_version"]
    )
    if stale:
        print(
            f"\n  STALE: the build ships {report['bundled_bundle_version']} but this tree "
            f"loads {report['expected_bundle_version']}."
        )

    if "error" in report:
        print(f"\n  ERROR: {report['error']}", file=sys.stderr)
        if not args.force:
            return 1

    if stale and not args.force:
        print("\n  Refusing to package a stale build. Rebuild, or pass --force.", file=sys.stderr)
        return 1

    if args.check_only:
        print("\n--check-only: nothing packaged.")
        return 0 if report.get("ok") and not stale else 1

    print("\nPackaging")
    archive, digest = package(args.version, args.build_dir, args.dist_dir)

    # One line per file, in the format `sha256sum -c` expects, so a downloader can
    # verify with a standard tool rather than trusting a number in a web page.
    CHECKSUM_PATH.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    size_mb = round(archive.stat().st_size / (1024 * 1024), 1)

    print("\nRelease ready")
    print(f"  archive   : {archive}  ({size_mb} MB)")
    print(f"  checksums : {CHECKSUM_PATH}")
    print(f"  bundle    : {report.get('bundled_bundle_version')}")
    # Printed for the platform this actually builds for. The first version printed only
    # `sha256sum -c`, which is a coreutils tool that does not exist on a stock Windows
    # install -- a verification instruction that fails on the only OS the artefact runs
    # on is worse than none, because it looks like the archive is at fault.
    print("\nVerify with, on Windows:")
    print(f'  (Get-FileHash "{archive.name}" -Algorithm SHA256).Hash.ToLower()')
    print(f"  compare against {CHECKSUM_PATH.name}  (expect {digest[:16]}...)")
    print("Or, where coreutils is available (Linux, macOS, Git Bash):")
    print("  sha256sum -c CHECKSUMS.sha256")
    print("Both run from dist\\.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
