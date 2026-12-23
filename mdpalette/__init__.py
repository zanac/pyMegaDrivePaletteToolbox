"""Mega Drive / Genesis palette quantizer (Python port of MegaDrivePaletteToolbox)."""
from .core import Result, process_image
from .imageio import read_image

__version__ = '1.2.0'
__all__ = ['Result', 'process_image', 'read_image', '__version__']
