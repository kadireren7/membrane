#!/usr/bin/env python3
"""Release readiness for whatever version the source declares (v1.3+).

One verifier replaces the per-release scripts (scripts/verify-release-vX.Y.Z.py,
kept in the repository as history). The version comes from the single source
of truth, MEMBRANE_VERSION in tools/membrane-run/product_cli.h; everything
else must agree with it:

  - CITATION.cff, the package manifest, the README's "latest stable tag",
    the CHANGELOG section and the release notes name the same version
  - results/release-vX.Y.Z/readiness.json uses only legal evidence labels
    and discloses known limitations
  - release-facing docs make no overclaim
  - the server sets no CORS header
  - no attribution trailers in the release notes/evidence
  - earlier releases' notes and evidence are untouched (vs origin/main)
  - if HEAD is tagged vX.Y.Z, the tag matches the version
  - with --artifacts DIR: every file listed in DIR/SHA256SUMS exists, its
    hash matches, and every versioned package name carries this version

Exit code: 0 if every check passes, 1 otherwise.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PRODUCT_CLI_H = REPO / "tools" / "membrane-run" / "product_cli.h"
CITATION = REPO / "CITATION.cff"
MANIFEST = REPO / "results" / "release-artifacts" / "manifest.json"
README = REPO / "README.md"
CHANGELOG = REPO / "CHANGELOG.md"
SERVER_CPP = REPO / "tools" / "membrane" / "server.cpp"

VALID_STATES = {"VALIDATED_REAL", "VALIDATED_CI", "VALIDATED_MAINTAINER",
	"VALIDATED_CI_REAL_HARDWARE", "COMPILE_VALIDATED_CI",
	"CONFIGURATION_ONLY", "NOT_VALIDATED", "UNSUPPORTED", "REAL",
	"SYNTHETIC", "SOURCE_ANALYSIS", "NOT_SHIPPED", "PARTIAL"}

FAILURES = []
RESULTS = []


def record(name, ok, detail):
	RESULTS.append(name)
	print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
	if not ok:
		FAILURES.append((name, detail))


def run(name, fn):
	try:
		ok, detail = fn()
	except Exception as e:  # noqa: BLE001
		ok, detail = False, f"raised {type(e).__name__}: {e}"
	record(name, ok, detail)


def live_version():
	m = re.search(r'#\s*define\s+MEMBRANE_VERSION\s+"([^"]+)"',
		PRODUCT_CLI_H.read_text(encoding="utf-8"))
	if m is None or not re.fullmatch(r"\d+\.\d+\.\d+", m.group(1)):
		raise SystemExit("MEMBRANE_VERSION not found or not X.Y.Z")
	return m.group(1)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--artifacts", help="directory with release assets "
		"and SHA256SUMS")
	args = ap.parse_args()
	v = live_version()
	notes = REPO / "docs" / f"release-v{v}.md"
	readiness = REPO / "results" / f"release-v{v}" / "readiness.json"
	facing = [notes, README, CITATION, CHANGELOG,
		REPO / "docs" / "quickstart.md", REPO / "docs" / "support-matrix.md",
		REPO / "docs" / "security-model.md", REPO / "docs" / "integrations.md",
		REPO / "docs" / "resource-budgets.md",
		REPO / "docs" / "workload-profiles.md",
		REPO / "docs" / "structured-output.md",
		REPO / "docs" / "model-routing.md", REPO / "docs" / "calibration.md"]
	print(f"release version from product_cli.h: {v}\n")

	def c_citation():
		m = re.search(r'^version:\s*"([^"]+)"',
			CITATION.read_text(encoding="utf-8"), re.M)
		return m is not None and m.group(1) == v, \
			f"version={m.group(1) if m else '(not found)'}"

	def c_files():
		missing = [str(p.relative_to(REPO)) for p in (notes, readiness)
			if not p.exists()]
		return not missing, f"missing {missing}" if missing else "present"

	def c_readiness():
		d = json.loads(readiness.read_text(encoding="utf-8"))
		bad = []

		def walk(o, path):
			if isinstance(o, dict):
				for k, val in o.items():
					if k in ("state", "label") and isinstance(val, str) \
							and val not in VALID_STATES:
						bad.append(f"{path}.{k}={val!r}")
					walk(val, f"{path}.{k}")
			elif isinstance(o, list):
				for i, val in enumerate(o):
					walk(val, f"{path}[{i}]")
		walk(d, "readiness")
		lim = d.get("known_limitations", [])
		ok = d.get("schema_version") == 1 and d.get("version") == v \
			and not bad and isinstance(lim, list) and len(lim) >= 3
		return ok, f"illegal={bad} limitations={len(lim)}" if not ok \
			else f"legal labels, {len(lim)} limitations disclosed"

	def c_manifest():
		m = json.loads(MANIFEST.read_text(encoding="utf-8"))
		arts = m.get("portable_artifacts", [])
		ok = m.get("product_version") == v and m.get("debian_version") == v \
			and m.get("stable_release", {}).get("version") == v \
			and all(a.get("signed") is False for a in arts)
		return ok, "consistent, portable artifacts unsigned" if ok \
			else f"product={m.get('product_version')} " \
			f"debian={m.get('debian_version')}"

	def c_readme():
		t = README.read_text(encoding="utf-8")
		ok = f"latest stable tag `v{v}`" in t
		other = [x for x in re.findall(r"latest stable tag `v([\d.]+)`", t)
			if x != v]
		return ok and not other, f"names v{v}={ok} others={other}"

	def c_changelog():
		t = CHANGELOG.read_text(encoding="utf-8")
		ok = re.search(rf"^##\s*\[?v?{re.escape(v)}\]?", t, re.M) is not None
		return ok, "section present" if ok else f"no '## {v}' section"

	def c_overclaim():
		pats = [
			re.compile(r"(?:complete|full|entire)\s+OpenAI(?:\s+API)?\b", re.I),
			re.compile(r"\bproduction[- ]ready\b", re.I),
			re.compile(r"\bmulti[- ]GPU (?:execution|inference) (?:is )?"
				r"(?:supported|available|works)\b", re.I),
			re.compile(r"\bdistributed (?:inference|orchestration) "
				r"(?:is )?(?:supported|available)\b", re.I),
			re.compile(r"\b(?:every|all|any)\s+(?:GPU|NVIDIA|AMD|Intel)\s+"
				r"(?:device|hardware|card)\b", re.I),
			re.compile(r"\bguaranteed? (?:translation )?accura", re.I),
			re.compile(r"\b(?:hard|enforced) (?:system[- ]wide )?(?:RAM|VRAM|"
				r"memory) (?:limit|isolation) (?:is )?(?:supported|"
				r"guaranteed)\b", re.I),
			re.compile(r"\bofficial translate\.js integration\b", re.I),
		]
		neg = re.compile(r"\b(?:not|never|n't|no|nor|without)\b", re.I)
		bad = []
		for p in facing:
			if not p.exists():
				continue
			t = p.read_text(encoding="utf-8")
			for pat in pats:
				for m in pat.finditer(t):
					if not neg.search(t[max(0, m.start() - 80):m.start()]):
						bad.append(f"{p.name}: {m.group(0)!r}")
		return not bad, f"overclaim: {bad}" if bad else "none"

	def c_cors():
		cors = re.search(r"Access-Control-|set_default_headers",
			SERVER_CPP.read_text(encoding="utf-8"))
		return cors is None, "no CORS header in server.cpp" \
			if cors is None else f"found {cors.group(0)!r}"

	def c_attribution():
		pat = re.compile(r"co-authored-by|generated with \[claude|"
			r"noreply@anthropic", re.I)
		bad = [p.name for p in (notes, readiness, CHANGELOG) if p.exists()
			and pat.search(p.read_text(encoding="utf-8"))]
		return not bad, f"found in {bad}" if bad else "none"

	def c_history():
		r = subprocess.run(["git", "diff", "--name-only", "origin/main"],
			cwd=REPO, capture_output=True, text=True, check=False)
		if r.returncode != 0:
			return True, "skipped (no diffable origin/main)"
		mine = (f"results/release-v{v}/", f"docs/release-v{v}.md")
		hist = re.compile(r"^(?:results/release-v[\d.]+(?:-rc\d+)?/|"
			r"docs/release-v[\d.]+\.md$|docs/upgrade-v)")
		touched = [p for p in r.stdout.splitlines()
			if hist.match(p) and not p.startswith(mine)]
		return not touched, f"touched: {touched}" if touched else "untouched"

	def c_tag():
		r = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=REPO,
			capture_output=True, text=True, check=False)
		tags = [t for t in r.stdout.split() if re.fullmatch(r"v\d+\.\d+\.\d+.*", t)]
		if not tags:
			return True, "HEAD is not tagged (pre-tag check)"
		return f"v{v}" in tags, f"tags at HEAD: {tags}"

	def c_artifacts():
		d = Path(args.artifacts)
		sums = d / "SHA256SUMS"
		lines = [ln.split() for ln in sums.read_text().splitlines() if ln.strip()]
		bad = []
		for h, name in ((x[0], x[-1].lstrip("*")) for x in lines):
			f = d / name
			if not f.exists():
				bad.append(f"missing {name}")
				continue
			if hashlib.sha256(f.read_bytes()).hexdigest() != h:
				bad.append(f"hash mismatch {name}")
			if re.search(r"\d+\.\d+\.\d+", name) and v not in name:
				bad.append(f"wrong version in {name}")
		return not bad and lines, f"{len(lines)} files verified" if not bad \
			else f"{bad}"

	run(f"CITATION.cff version == {v}", c_citation)
	run("release notes and readiness.json exist", c_files)
	run("readiness.json: schema 1, version, legal labels, limitations",
		c_readiness)
	run("package manifest names this version; portable artifacts unsigned",
		c_manifest)
	run(f"README names v{v} as the latest stable tag", c_readme)
	run(f"CHANGELOG has a {v} section", c_changelog)
	run("no overclaim in release-facing docs", c_overclaim)
	run("server.cpp sets no CORS header", c_cors)
	run("no attribution trailers in release notes/evidence", c_attribution)
	run("earlier releases' notes and evidence untouched", c_history)
	run("a tag at HEAD matches the version", c_tag)
	if args.artifacts:
		run("artifacts match SHA256SUMS and carry the version", c_artifacts)
	print(f"\n{len(RESULTS) - len(FAILURES)}/{len(RESULTS)} checks passed")
	if FAILURES:
		print("\nFAILURES:")
		for name, detail in FAILURES:
			print(f"  - {name}: {detail}")
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())
