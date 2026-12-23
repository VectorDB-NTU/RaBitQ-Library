"""Exercise the re-run decision without calling GitHub."""

import unittest
from unittest.mock import patch

import rerun_unassigned
from rerun_unassigned import MAX_RERUNS, SUMMARY_STEPS, WORKFLOWS
from workflow_data import job as workflow_job
from workflow_data import load_workflow, needs, steps

REPO = "VectorDB-NTU/RaBitQ-Library"
SHA = "a" * 40
# Annotation texts copied from cancelled jobs of this repository.
NOT_ACQUIRED = (
    "The job was not acquired by Runner of type hosted even after multiple attempts"
)
SUPERSEDED = "Canceling since a higher priority waiting request for 283-Test exists"
CAPACITY = (
    "Due to capacity constraints, jobs targeting macOS arm64 runners may "
    "experience longer queue times."
)


def job(name, conclusion="success", runner_id=1, steps=()):
    return {
        "id": name,
        "name": name,
        "conclusion": conclusion,
        "runner_id": runner_id,
        "steps": [{"name": step, "conclusion": conclusion} for step in steps],
    }


def run(**changes):
    fields = {
        "name": "Release wheels",
        "status": "completed",
        "conclusion": "failure",
        "run_attempt": 1,
        "run_number": 40,
        "workflow_id": 5,
        "event": "pull_request",
        "head_sha": SHA,
        "head_branch": "fix/x",
        "head_repository": {"full_name": REPO, "owner": {"login": "someone"}},
    }
    return {**fields, **changes}


MACOS = job("macOS arm64 wheel builds", "cancelled", 0)
GATE = job("macOS arm64 wheels", "failure", steps=["Require all selected wheels"])
REAL = job("Consumer ISA probe (gcc)", "failure", steps=["Check consumer ISA"])


class SelectionTest(unittest.TestCase):
    def select(self, *jobs, messages=(CAPACITY, NOT_ACQUIRED)):
        return rerun_unassigned.unassigned_jobs(jobs, lambda job_id: list(messages))

    def test_selects_unassigned_jobs_and_ignores_their_summaries(self):
        self.assertEqual(self.select(job("Linux"), MACOS, GATE), [MACOS["name"]])
        self.assertEqual(self.select(job("Linux"), MACOS), [MACOS["name"]])

    def test_real_failure_blocks_the_rerun(self):
        self.assertEqual(self.select(MACOS, GATE, REAL), [])
        self.assertEqual(self.select(REAL, GATE), [])
        both = job("Gate", "failure", steps=["Require all selected wheels", "Build"])
        self.assertEqual(self.select(MACOS, both), [])

    def test_superseded_or_manual_cancellation_is_rejected(self):
        for message in (SUPERSEDED, "The run was canceled by @someone.", CAPACITY):
            with self.subTest(message=message):
                self.assertEqual(self.select(MACOS, messages=[message]), [])

    def test_job_cancelled_or_timed_out_on_a_runner_is_rejected(self):
        for conclusion in ("cancelled", "timed_out"):
            ran = job("ASan and UBSan", conclusion, 7, ["Test"])
            with self.subTest(conclusion=conclusion):
                self.assertEqual(self.select(MACOS, ran), [])


class RunFilterTest(unittest.TestCase):
    def test_covers_only_runs_that_cannot_publish(self):
        def reason(**changes):
            return rerun_unassigned.skip_reason(run(**changes), REPO)

        fork = {"full_name": "someone/RaBitQ-Library"}
        self.assertIsNone(reason())
        self.assertIsNone(reason(head_repository=fork))
        self.assertIsNone(reason(name="Test", event="push", head_branch="main"))
        self.assertIsNone(reason(event="schedule", head_branch="main"))
        # A release run publishes after its wheels; people start its re-runs.
        for event in ("workflow_run", "push", "workflow_dispatch"):
            with self.subTest(event=event):
                self.assertIsNotNone(reason(event=event, head_branch="main"))
        for changes in (
            {"head_branch": "dev/x"},
            {"head_branch": "main", "head_repository": fork},
        ):
            self.assertIsNotNone(reason(name="Test", event="push", **changes))
        self.assertIsNotNone(reason(name="Python Wheel"))
        self.assertIsNotNone(reason(status="in_progress", conclusion=None))
        for conclusion in ("success", "cancelled"):
            self.assertIsNotNone(reason(conclusion=conclusion))

    def test_attempts_end(self):
        self.assertEqual(MAX_RERUNS, 8)
        for attempt, allowed in ((MAX_RERUNS, True), (MAX_RERUNS + 1, False)):
            result = rerun_unassigned.skip_reason(run(run_attempt=attempt), REPO)
            self.assertEqual(result is None, allowed)


class HandleTest(unittest.TestCase):
    def handle(self, pulls, jobs=(MACOS, GATE), newest=40, **changes):
        def api(path, *options):
            if path.endswith("/pulls"):
                self.assertEqual(
                    options, ("--method=GET", "-fstate=open", "-fhead=someone:fix/x")
                )
                return pulls
            if path.endswith("/workflows/5/runs"):
                self.assertIn(f"-fhead_sha={SHA}", options)
                self.assertIn("--method=GET", options)
                return {"workflow_runs": [{"run_number": 40}, {"run_number": newest}]}
            if path.endswith("/annotations"):
                return [{"message": NOT_ACQUIRED}]
            if "/jobs?" in path:
                self.assertEqual(options, ("--paginate", "--slurp"))
                return [{"jobs": [entry]} for entry in jobs]
            return run(**changes)

        with (
            patch.object(rerun_unassigned, "api", side_effect=api),
            patch.object(rerun_unassigned.subprocess, "check_call") as post,
        ):
            message = rerun_unassigned.handle(7, REPO)
        return message, [call.args[0][-1] for call in post.call_args_list]

    def test_reruns_the_current_head_only(self):
        message, posts = self.handle([{"head": {"sha": SHA}}])
        self.assertIn(MACOS["name"], message)
        self.assertEqual(posts, [f"repos/{REPO}/actions/runs/7/rerun-failed-jobs"])
        for pulls in ([], [{"head": {"sha": "b" * 40}}]):
            with self.subTest(pulls=pulls):
                self.assertEqual(self.handle(pulls)[1], [])

    def test_newer_run_of_the_same_commit_is_not_cancelled(self):
        self.assertEqual(self.handle([{"head": {"sha": SHA}}], newest=41)[1], [])

    def test_main_push_needs_no_pull_request(self):
        changes = {"name": "Test", "event": "push", "head_branch": "main"}
        self.assertEqual(len(self.handle([], **changes)[1]), 1)

    def test_real_failure_is_never_rerun(self):
        self.assertEqual(self.handle([{"head": {"sha": SHA}}], (MACOS, REAL))[1], [])


class ContractTest(unittest.TestCase):
    def test_names_match_the_workflows(self):
        handler = load_workflow("rerun-unassigned.yml")
        self.assertEqual(set(handler["on"]["workflow_run"]["workflows"]), WORKFLOWS)
        found = set()
        for filename in ("test.yaml", "release.yml"):
            workflow = load_workflow(filename)
            self.assertIn(workflow["name"], WORKFLOWS)
            for data in workflow["jobs"].values():
                # Summary jobs always run and have a single step.
                if data.get("if") == "${{ always() }}" and needs(data):
                    (verdict,) = steps(data)
                    found.add(verdict["name"])
        self.assertEqual(found, SUMMARY_STEPS)

    def test_handler_runs_the_script_with_the_permissions_it_needs(self):
        handler = load_workflow("rerun-unassigned.yml")
        self.assertEqual(handler["on"]["workflow_run"]["types"], ["completed"])
        self.assertEqual(
            handler["permissions"],
            {
                "actions": "write",
                "checks": "read",
                "contents": "read",
                "pull-requests": "read",
            },
        )
        rerun = workflow_job(handler, "rerun")
        self.assertEqual(
            rerun["if"], "github.event.workflow_run.conclusion == 'failure'"
        )
        checkout, script = steps(rerun)
        self.assertEqual(script["run"], "python3 .github/scripts/rerun_unassigned.py")
        # The tested commit is never checked out.
        self.assertTrue(checkout["uses"].startswith("actions/checkout@"))
        self.assertNotIn("ref", checkout["with"])
        self.assertNotIn("repository", checkout["with"])


if __name__ == "__main__":
    unittest.main()
