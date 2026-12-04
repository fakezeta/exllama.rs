"""Keep the newest complete stable GitHub release; never delete Git refs."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ARCHIVES = {
    "exllama-server-linux-x86_64.tar.gz",
    "exllama-server-linux-arm64.tar.gz",
    "exllama-server-macos-arm64.tar.gz",
    "exllama-server-windows-x86_64.zip",
    "exllama-server-linux-x86_64-gpu-cuda.tar.gz",
    "exllama-server-windows-x86_64-gpu-cuda.zip",
}


def version(tag):
    match = re.fullmatch(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", tag)
    return tuple(map(int, match.groups())) if match else None


def archive_sizes(dist):
    paths = {path.name: path for path in dist.iterdir()}
    if paths.keys() != ARCHIVES:
        raise ValueError(f"unexpected release archive set: {sorted(paths)}")
    if any(not p.is_file() or p.stat().st_size == 0 for p in paths.values()):
        raise ValueError("release archives must all be nonempty files")
    return {name: p.stat().st_size for name, p in paths.items()}


def stable(release):
    return not release["draft"] and not release["prerelease"] and bool(release["published_at"])


def retention_targets(releases, tag):
    current = version(tag)
    if current is None:
        raise ValueError(f"expected stable release tag vMAJOR.MINOR.PATCH, got {tag!r}")
    older = []
    for release in releases:
        other_tag = release["tag_name"]
        other = version(other_tag)
        if not stable(release) or other is None:
            continue
        if other > current:
            raise ValueError(f"will not replace newer stable release {other_tag} with {tag}")
        if other < current:
            older.append(release)
    return older


def api(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args]))


def list_releases(endpoint):
    output = subprocess.check_output([
        "gh", "api", "--paginate", f"{endpoint}?per_page=100", "--jq", ".[] | @json",
    ])
    return [json.loads(line) for line in output.splitlines()]


def run(phase, repo, tag, dist, release_id):
    endpoint = f"repos/{repo}/releases"
    sizes = archive_sizes(dist)
    older = retention_targets(list_releases(endpoint), tag)
    if phase == "preflight":
        return

    def assert_latest():
        latest = api(f"{endpoint}/latest")
        if latest["id"] != release_id or latest["tag_name"] != tag or not stable(latest):
            raise ValueError(f"release {tag} ({release_id}) is not GitHub's latest stable release")
        return latest

    latest = assert_latest()
    assets = {a["name"]: a["size"] for a in latest["assets"] if a["state"] == "uploaded"}
    if assets != sizes or len(latest["assets"]) != len(sizes):
        raise ValueError("published assets do not match all six built archives")

    for release in older:
        # Also stop if someone publishes manually while this job is running.
        assert_latest()
        print(f"Deleting release {release['tag_name']} (keeping its Git tag)", flush=True)
        subprocess.run(["gh", "api", "--method", "DELETE", "--silent", f"{endpoint}/{release['id']}"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["preflight", "prune"])
    parser.add_argument("--release-id", type=int)
    args = parser.parse_args()
    if args.phase == "prune" and not args.release_id:
        parser.error("prune requires --release-id")
    try:
        run(args.phase, os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_REF_NAME"], Path("dist"), args.release_id)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as err:
        sys.exit(f"Release retention: {err}")


if __name__ == "__main__":
    main()
