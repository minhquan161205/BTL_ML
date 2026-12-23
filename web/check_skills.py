"""Offline skill audit. Only reads files. --entry writes a converted entrypoint to stdout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

LOCK = Path(__file__).with_name("skills.lock.json")


def normalize(raw):
    return raw if b"\0" in raw else raw.replace(b"\r\n", b"\n")


def entry(name, raw):
    if name not in ("hallmark", "design-taste-frontend"):
        return normalize(raw)
    header, body = normalize(raw).decode().split("\n---\n", 1)
    lines = header.splitlines()
    if name == "hallmark":
        description = json.loads(lines[2].removeprefix("description: ")).replace("<path>", "PATH")
        meta = ["metadata:", "  opencode/slash: 'true'",
                "  upstream-argument-hint: " + json.loads(lines[3].removeprefix("argument-hint: ")),
                "  upstream-version: " + lines[4].removeprefix("version: ")]
    else:
        description = " ".join(" ".join(lines[3:lines.index("hooks:")]).split())
        meta = []
    # Match the line wrapping used for the local Codex frontmatter.
    output = ["---", "name: " + name, "description:"]
    for word in description.split():
        if len(output[-1]) > 80:
            output.append("  " + word)
        else:
            output[-1] += " " + word
    return ("\n".join(output + meta + ["---", body])).encode()


def fingerprint(folder, name, upstream=False):
    files = {}
    for path in folder.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.name == ".DS_Store":
            continue
        rel = path.relative_to(folder).as_posix()
        content = normalize(path.read_bytes())
        if rel == "SKILL.md":
            if upstream:
                content = entry(name, content)
            if ("\nname: " + name + "\n").encode() not in content.split(b"\n---\n")[0]:
                raise ValueError("Wrong skill name: " + name)
        files[rel] = hashlib.sha256(content).hexdigest()
    tree = "".join(f"{files[key]}  {key}\n" for key in sorted(files))
    return dict(count=len(files), entry_lf=files["SKILL.md"], tree_lf=hashlib.sha256(tree.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skills", type=Path, default=Path.home() / ".agents/skills")
    parser.add_argument("--sources", type=Path, help="Directory of the five existing git checkouts")
    parser.add_argument("--entry", help="Print one adjusted SKILL.md from --sources, no file changes")
    args = parser.parse_args()
    items = json.loads(LOCK.read_text(encoding="utf-8"))
    if args.entry and (not args.sources or args.entry not in items):
        parser.error("--entry needs --sources and an exact skill name from the lock")
    failed = False
    for name, record in items.items():
        if args.entry and name != args.entry:
            continue
        folder = args.skills / name
        try:
            if args.sources:
                repo = args.sources / record["source"].split("/")[-1]
                commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
                if commit != record["commit"]:
                    raise ValueError("Unexpected commit " + commit)
                folder = repo / record["source_path"]
            result = fingerprint(folder, name, bool(args.sources))
            if result != record["fingerprint"]:
                raise ValueError(f"Mismatch {result}")
            if args.entry:
                sys.stdout.buffer.write(entry(name, (folder / "SKILL.md").read_bytes()))
                return
            print("OK", name, result["count"])
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
            print("FAIL", name, exc, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
