"""Delete the compiler caches of main that a newer one of the same kind supersedes."""

import json
import os
import re
import subprocess

# setup-ccache keys: ccache-<OS>-<arch>-<partition>-<commit>
KEY = re.compile(r"(ccache-.+)-[0-9a-f]{40}")


def superseded(caches):
    """Return every compiler cache of main except the newest of each partition."""
    partitions = {}
    for cache in caches:
        match = KEY.fullmatch(cache["key"])
        if match and cache["ref"] == "refs/heads/main":
            partitions.setdefault(match[1], []).append(cache)
    return [
        cache
        for copies in partitions.values()
        for cache in sorted(copies, key=lambda c: c["created_at"])[:-1]
    ]


def main(repository):
    path = f"repos/{repository}/actions/caches"
    pages = json.loads(
        subprocess.check_output(
            [
                "gh",
                "api",
                "--paginate",
                "--slurp",
                f"{path}?key=ccache-&ref=refs/heads/main&per_page=100",
            ],
            text=True,
        )
    )
    for cache in superseded([c for page in pages for c in page["actions_caches"]]):
        print(f"Deleting {cache['key']} ({cache['size_in_bytes'] >> 20} MiB)")
        result = subprocess.run(
            ["gh", "api", "--method=DELETE", "--silent", f"{path}/{cache['id']}"],
            capture_output=True,
            text=True,
            check=False,
        )
        # GitHub evicts old caches itself while the quota is exceeded.
        if result.returncode and "HTTP 404" not in result.stderr:
            raise RuntimeError(result.stderr.strip())


if __name__ == "__main__":
    main(os.environ["GITHUB_REPOSITORY"])
