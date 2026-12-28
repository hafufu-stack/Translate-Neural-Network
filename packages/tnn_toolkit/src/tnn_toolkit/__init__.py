"""tnn-toolkit: Verified white-box morphological circuits, reversible ledgers, and fault shields.

Public subpackages:
  - ``tnn_toolkit.sanity``: 3 automatic empirical sanity gates (Part XIX & Exp 86)
  - ``tnn_toolkit.geonet``: Distance-only white-box 3D circuits, dynamic morphing & offline HTML viewer
  - ``tnn_toolkit.ledger``: Shared-exponent BFP16-Int16 bit-exact SHA-256 reversible weight baking
  - ``tnn_toolkit.rescue``: Frozen-model 4-type deficit probe, Exact-Delta self-rescue & continuous depth
  - ``tnn_toolkit.shield``: Do-No-Harm LiquidRepairGuard (HGv4) & Block256 BFP16-TMR+MSB4 SRAM shield
"""
from __future__ import annotations

from . import geonet, ledger, rescue, sanity, shield
from ._manifest import MONOGRAPH_VERSION, PACKAGE_VERSION as __version__, manifest

__all__ = [
    "__version__",
    "MONOGRAPH_VERSION",
    "manifest",
    "sanity",
    "geonet",
    "ledger",
    "rescue",
    "shield",
]
