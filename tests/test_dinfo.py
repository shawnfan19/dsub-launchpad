"""Check cli._render_batch_job on a real stocked-out job (2026-12-25, project renamed):
Batch lists the events out of order, and the summary must put them back in order."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dsub_submit.cli import _render_batch_job

PATH = "projects/123/locations/us-central1/jobs/delphi-smo--jupyter--261225-031825-79-0-0"
JOB = {
    "allocationPolicy": {
        "instances": [
            {
                "policy": {
                    "accelerators": [{"count": "1", "type": "nvidia-tesla-a100"}],
                    "machineType": "a2-highgpu-1g",
                }
            }
        ]
    },
    "status": {
        "runDuration": "77.144471070s",
        "state": "RUNNING",
        "statusEvents": [
            {
                "description": f"Job state is set from QUEUED to SCHEDULED for job {PATH}.",
                "eventTime": "2026-12-25T03:18:32.339090505Z",
            },
            {
                "description": "The zone 'projects/p/zones/us-central1-f' does not have "
                "enough resources available (state:STOCKOUT).",
                "eventTime": "2026-12-25T04:43:50.716Z",
            },
            {
                "description": f"Job state is set from SCHEDULED to SCHEDULED_PENDING_QUEUED for job {PATH}.",
                "eventTime": "2026-12-25T03:39:13.573421624Z",
            },
        ],
    },
}


def test_render_batch_job():
    assert _render_batch_job(JOB).splitlines() == [
        "RUNNING, run time 1m17s",
        "a2-highgpu-1g, 1 x nvidia-tesla-a100",
        "",
        "events (UTC)",
        "12-25 03:18:32  Job state is set from QUEUED to SCHEDULED",
        "12-25 03:39:13  Job state is set from SCHEDULED to SCHEDULED_PENDING_QUEUED",
        "12-25 04:43:50  The zone 'projects/p/zones/us-central1-f' does not have "
        "enough resources available (state:STOCKOUT).",
    ]
    # a CPU job that has only just been submitted: no GPU, no run time, no events
    cpu = {
        "allocationPolicy": {"instances": [{"policy": {"machineType": "n1-standard-8"}}]},
        "status": {"state": "QUEUED"},
    }
    assert _render_batch_job(cpu).startswith("QUEUED, run time 0s\nn1-standard-8\n")


if __name__ == "__main__":
    test_render_batch_job()
    print("OK")
