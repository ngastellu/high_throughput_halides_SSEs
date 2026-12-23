"""Logging configuration shared by every script of the bundle.

All scripts obtain their logger with ``logger = get_logger(__file__)``. Messages go to the standard
output (which SLURM redirects to the job log). The verbosity is controlled with the ``LOG_LEVEL``
environment variable (``DEBUG``, ``INFO`` (default), ``WARNING`` or ``ERROR``).
"""
import logging
import os
import sys

_LOG_FORMAT = '%(asctime)s %(levelname)-7s %(name)s: %(message)s'
_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'
_ROOT_NAME = 'htsse'


def _configure_root():
    """Attach a single stdout handler to the bundle's root logger (idempotent)."""
    root = logging.getLogger(_ROOT_NAME)
    if root.handlers:
        return root
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
    root.addHandler(handler)
    level_name = os.environ.get('LOG_LEVEL', 'INFO').upper()
    root.setLevel(getattr(logging, level_name, logging.INFO))
    root.propagate = False
    return root


def get_logger(name):
    """Return the logger of a script or module.

    Args:
        name: Either a module name or a file path (typically ``__file__``); only the file stem is kept.

    Returns:
        A ``logging.Logger`` that is a child of the bundle's root logger.
    """
    _configure_root()
    if name.endswith('.py'):
        name = os.path.splitext(os.path.basename(name))[0]
    return logging.getLogger(f'{_ROOT_NAME}.{name}')
