"""Check which compiler caches are deleted, without calling GitHub."""

import json
import unittest
from subprocess import CompletedProcess
from unittest.mock import patch

import prune_ccache
import yaml
from prune_ccache import KEY, superseded
from workflow_data import ROOT, load_workflow, steps


def cache(key, created, ref="refs/heads/main"):
    return {"key": key, "created_at": f"2026-12-{created}T00:00:00Z", "ref": ref}


class PruneTest(unittest.TestCase):
    def test_keeps_the_newest_cache_of_each_partition(self):
        old, new, newest = (digit * 40 for digit in "abc")
        sanitizers = "ccache-Linux-X64-gcc-sanitizers"
        portable = "ccache-Linux-ARM64-gcc-portable"
        caches = [
            cache(f"{sanitizers}-{new}", 21),
            cache(f"{sanitizers}-{newest}", 22),
            cache(f"{sanitizers}-{old}", 17),
            cache(f"{portable}-{old}", 17),
        ]
        self.assertEqual(superseded(caches), [caches[2], caches[0]])

    def test_leaves_other_caches_and_refs_alone(self):
        sha = "a" * 40
        for other in (
            cache("consumer-isa-llvm-" + "b" * 64 + "-1", 1),
            cache("macos-openmp-23.1.7_0-" + "b" * 64, 1),
            cache(f"ccache-Linux-X64-gcc-portable-{sha}", 1, "refs/pull/1/merge"),
            cache("ccache-Linux-X64-gcc-portable-latest", 1),
        ):
            with self.subTest(key=other["key"], ref=other["ref"]):
                newer = {**other, "created_at": "2026-12-30T00:00:00Z"}
                self.assertEqual(superseded([other, newer]), [])

    def prune(self, stderr=""):
        copies = [
            {**cache(f"ccache-Linux-X64-gcc-{digit * 40}", day), "id": day}
            for digit, day in (("a", 17), ("b", 21), ("c", 22))
        ]
        for copy in copies:
            copy["size_in_bytes"] = 1 << 20
        pages = json.dumps([{"actions_caches": [copy]} for copy in copies])
        done = CompletedProcess([], 1 if stderr else 0, "", stderr)
        with (
            patch.object(
                prune_ccache.subprocess, "check_output", return_value=pages
            ) as listing,
            patch.object(prune_ccache.subprocess, "run", return_value=done) as delete,
        ):
            prune_ccache.main("owner/repo")
        return listing.call_args.args[0], [c.args[0] for c in delete.call_args_list]

    def test_deletes_by_id_and_tolerates_evicted_caches(self):
        path = "repos/owner/repo/actions/caches"
        for stderr in ("", "gh: Not Found (HTTP 404)"):
            with self.subTest(stderr=stderr):
                listing, deletions = self.prune(stderr)
                self.assertEqual(
                    listing[2:],
                    [
                        "--paginate",
                        "--slurp",
                        f"{path}?key=ccache-&ref=refs/heads/main&per_page=100",
                    ],
                )
                self.assertEqual(
                    deletions,
                    [
                        ["gh", "api", "--method=DELETE", "--silent", f"{path}/{cache}"]
                        for cache in (17, 21)
                    ],
                )
        with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
            self.prune("gh: Forbidden (HTTP 403)")

    def test_key_format_matches_setup_ccache(self):
        action = yaml.safe_load(
            (ROOT / ".github/actions/setup-ccache/action.yml").read_text()
        )
        install, restore = action["runs"]["steps"][:2]
        self.assertIn(
            "CCACHE_KEY_PREFIX=ccache-$RUNNER_OS-$RUNNER_ARCH-$CACHE_PARTITION-",
            install["run"],
        )
        self.assertEqual(
            restore["with"]["key"], "${{ env.CCACHE_KEY_PREFIX }}${{ github.sha }}"
        )
        self.assertTrue(
            KEY.fullmatch("ccache-macOS-ARM64-appleclang-portable-" + "0" * 40)
        )

    def test_runs_only_after_main_pushes(self):
        workflow = load_workflow("prune-ccache.yml")
        self.assertEqual(
            workflow["on"]["workflow_run"],
            {"workflows": ["Test"], "types": ["completed"], "branches": ["main"]},
        )
        self.assertEqual(
            workflow["permissions"], {"actions": "write", "contents": "read"}
        )
        self.assertEqual(
            steps(workflow["jobs"]["prune"])[-1]["run"],
            "python3 .github/scripts/prune_ccache.py",
        )
        # A fork can name its branch main; only a push run comes from this repository.
        self.assertEqual(
            workflow["jobs"]["prune"]["if"],
            "github.event.workflow_run.event == 'push'",
        )


if __name__ == "__main__":
    unittest.main()
