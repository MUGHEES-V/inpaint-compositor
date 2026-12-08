"""Remove a brushed object from a photo without leaving a patch: the compositing around any inpainting model."""
from .pipeline import RemovalError, Report, Settings, remove

__all__ = ["RemovalError", "Report", "Settings", "remove"]
__version__ = "0.1.0"
