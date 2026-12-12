"""edge_inspect: Python tooling (data prep, training, export, evaluation) for edge-inspect."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("edge-inspect")
except PackageNotFoundError:  # running from a source tree without `pip install -e .`
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
