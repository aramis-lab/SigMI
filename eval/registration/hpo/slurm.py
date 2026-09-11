import logging
from os import environ
import signal
import subprocess


logger = logging.getLogger(__name__)


class SlurmRequeue:
    """requeue HPO on the same advance signal used by lightning training.

    sqlite keeps trial progress; the restarted process retries unfinished work.
    """

    def __init__(self):
        self.original_handlers = {}
        self.job_id = None

    def __enter__(self):
        if "SLURM_JOB_ID" in environ:
            if "SLURM_ARRAY_JOB_ID" in environ:
                self.job_id = f"{environ['SLURM_ARRAY_JOB_ID']}_{environ['SLURM_ARRAY_TASK_ID']}"
            else:
                self.job_id = environ["SLURM_JOB_ID"]
            self.original_handlers = {
                signum: signal.getsignal(signum)
                for signum in (signal.SIGUSR1, signal.SIGTERM)
            }
            signal.signal(signal.SIGUSR1, self.requeue)
        return self

    def requeue(self, signum, frame):
        # avoid a second requeue or termination while scontrol is running.
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        logger.info(f"Requeueing registration HPO job={self.job_id} after signal={signum}")
        subprocess.run(["scontrol", "requeue", self.job_id], check=True)
        # SystemExit leaves Optuna's active trial RUNNING, not a failed observation.
        raise SystemExit(0)

    def __exit__(self, exc_type, exc_value, traceback):
        for signum, handler in self.original_handlers.items():
            signal.signal(signum, handler)
