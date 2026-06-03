import logging
import sys
import traceback
from contextlib import contextmanager

import wandb


@contextmanager
def log_traceback_and_finish_wandb(
    logger: logging.Logger,
    error_message: str,
    finish_wandb: bool,
) -> None:
    """
    prevent hydra + submitit from only printing job exception tracebacks in the root process,
    but also print them in the job's logs
    """
    wandb_exit_code = 0
    try:
        yield
    except Exception:
        wandb_exit_code = 1
        traceback.print_exc(file=sys.stderr)
        logger.exception(error_message)
        raise
    finally:
        if finish_wandb:
            wandb.finish(exit_code=wandb_exit_code)
