"""cad2scan: realistic single-view depth-camera scans from CAD point clouds."""
from .augment import ScanAugment
from .camera import ALL_CONDITIONS, condition, normalise, random_scan, scan
from .sizeprior import SizePrior, visible_extent

__version__ = "2.0.0"
__all__ = ["scan", "random_scan", "condition", "normalise", "ALL_CONDITIONS", "ScanAugment", "SizePrior", "visible_extent"]
