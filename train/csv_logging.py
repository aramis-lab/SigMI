import csv

from lightning.fabric.loggers.logger import rank_zero_experiment
from lightning.pytorch.loggers.csv_logs import CSVLogger, ExperimentWriter


class ResumableExperimentWriter(ExperimentWriter):
    """append to an existing lightning csv log after a cluster reschedule.

    lightning's default writer deletes metrics.csv when the same log dir is reused.
    """

    def __init__(self, log_dir):
        super().__init__(log_dir=log_dir)
        self._load_existing_metrics_keys()

    def _check_log_dir_exists(self):
        pass

    def _load_existing_metrics_keys(self):
        if not self._fs.isfile(self.metrics_file_path):
            return

        with self._fs.open(self.metrics_file_path, "r", newline="") as file:
            reader = csv.DictReader(file)
            assert (
                reader.fieldnames is not None
            ), "existing csv metrics file must have a header"
            self.metrics_keys = list(reader.fieldnames)


class ResumableCSVLogger(CSVLogger):
    """csv logger that preserves existing metrics.csv rows across hpc restarts."""

    @property
    @rank_zero_experiment
    def experiment(self):
        if self._experiment is not None:
            return self._experiment

        self._fs.makedirs(self.root_dir, exist_ok=True)
        self._experiment = ResumableExperimentWriter(log_dir=self.log_dir)
        return self._experiment
