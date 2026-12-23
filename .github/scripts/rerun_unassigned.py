"""Re-run jobs that GitHub cancelled because no hosted runner picked them up."""

import json
import os
import subprocess
from pathlib import Path

WORKFLOWS = {"Test", "Release wheels"}
# Each attempt already waits 15 minutes for a machine, so 8 re-runs cover two hours.
MAX_RERUNS = 8
NOT_ACQUIRED = "The job was not acquired by Runner of type hosted"
# Summary jobs only repeat the result of jobs listed next to them.
SUMMARY_STEPS = {
    "Require all selected wheels",
    "Require selected matrix checks",
}


def api(path, *options):
    return json.loads(subprocess.check_output(["gh", "api", *options, path], text=True))


def is_summary_failure(job):
    failed = {s["name"] for s in job["steps"] if s["conclusion"] == "failure"}
    return job["conclusion"] == "failure" and bool(failed) and failed <= SUMMARY_STEPS


def is_unassigned(job, messages):
    return (
        job["conclusion"] == "cancelled"
        and not job["runner_id"]
        and not job["steps"]
        and any(message.startswith(NOT_ACQUIRED) for message in messages)
    )


def skip_reason(run, repository):
    """Reject runs from their own fields, before any further API request."""
    if run["name"] not in WORKFLOWS:
        return "workflow is not covered"
    if run["status"] != "completed" or run["conclusion"] != "failure":
        return "run is active or did not fail"
    if run["run_attempt"] > MAX_RERUNS:
        return "attempt limit reached"
    # Release wheels started by a tag, by hand or by a tested main commit can publish.
    if run["event"] in ("pull_request", "schedule"):
        return None
    if (
        run["name"] == "Test"
        and run["event"] == "push"
        and run["head_branch"] == "main"
        and run["head_repository"]["full_name"] == repository
    ):
        return None
    return "event is not covered"


def unassigned_jobs(jobs, annotations):
    """Return the jobs to re-run, or nothing if any job failed for another reason."""
    selected = []
    for job in jobs:
        if job["conclusion"] in ("success", "skipped") or is_summary_failure(job):
            continue
        if not is_unassigned(job, annotations(job["id"])):
            return []
        selected.append(job["name"])
    return selected


def is_current_head(run, repository):
    """A re-run joins the pull request's concurrency group and would cancel newer runs."""
    owner = run["head_repository"]["owner"]["login"]
    pulls = api(
        f"repos/{repository}/pulls",
        "--method=GET",
        "-fstate=open",
        f"-fhead={owner}:{run['head_branch']}",
    )
    return any(pull["head"]["sha"] == run["head_sha"] for pull in pulls)


def has_newer_run(run, repository):
    """Reopening a pull request starts another run for the same commit."""
    response = api(
        f"repos/{repository}/actions/workflows/{run['workflow_id']}/runs",
        "--method=GET",
        "-fevent=pull_request",
        f"-fhead_sha={run['head_sha']}",
        f"-fbranch={run['head_branch']}",
    )
    return any(
        other["run_number"] > run["run_number"] for other in response["workflow_runs"]
    )


def handle(run_id, repository):
    # Read the run again: it may have been re-run since the event was created.
    run = api(f"repos/{repository}/actions/runs/{run_id}")
    label = f"{run['name']} {run_id} attempt {run['run_attempt']}"
    reason = skip_reason(run, repository)
    if reason:
        return f"{label}: skipped, {reason}"
    pages = api(
        f"repos/{repository}/actions/runs/{run_id}/jobs?filter=latest&per_page=100",
        "--paginate",
        "--slurp",
    )
    names = unassigned_jobs(
        [job for page in pages for job in page["jobs"]],
        lambda job_id: [
            entry["message"]
            for entry in api(f"repos/{repository}/check-runs/{job_id}/annotations")
        ],
    )
    if not names:
        return f"{label}: skipped, a job failed, or was cancelled, for another reason"
    if run["event"] == "pull_request":
        if not is_current_head(run, repository):
            return f"{label}: skipped, not the head of an open pull request"
        if has_newer_run(run, repository):
            return f"{label}: skipped, a newer run tests the same commit"
    subprocess.check_call(
        [
            "gh",
            "api",
            "--method=POST",
            f"repos/{repository}/actions/runs/{run_id}/rerun-failed-jobs",
        ]
    )
    return f"{label}: re-running {', '.join(names)}"


if __name__ == "__main__":
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    print(handle(event["workflow_run"]["id"], os.environ["GITHUB_REPOSITORY"]))
