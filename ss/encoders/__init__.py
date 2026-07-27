"""Model wrappers. Both load lazily so importing the package stays cheap."""

from .clip import ClipEncoder
from .faces import DetectedFace, FaceEncoder

__all__ = ["ClipEncoder", "FaceEncoder", "DetectedFace"]
