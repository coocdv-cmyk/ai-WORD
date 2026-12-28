"""Central, dependency-free configuration for OMEGA core."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "OMEGA-SINGULARITY CORE"
VERSION = "1.0.0"

# Non-negotiable footprint ceiling for the compact reasoning core.
CORE_LIMIT_BYTES = 1024**3  # 1 GiB

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOME = Path(os.environ.get("OMEGA_HOME", str(PROJECT_ROOT / "omega_data")))

# Memory / HDC defaults (bit-packed, CPU friendly).
HDC_DIM = 4096
HEBB_DIM = 2048
HEBB_ACTIVE = 24

# Neural defaults: 524,288 virtual binary weights from 12,288 stored sign bits (42.67x).
BITNET_CONTEXT = 8
BITNET_EMBED_BITS = 32
BITNET_HIDDEN = 512
BITNET_BASE = 64
BITNET_LAYERS = 2
BITNET_VOCAB = 256

# Crawler safety defaults.
CRAWL_USER_AGENT = "OmegaSingularityBot/1.0 (https://github.com/coocdv-cmyk/ai-WORD; local-research@example.org) OmegaCore/2.0"
CRAWL_TIMEOUT = 15.0
CRAWL_MAX_BYTES = 1_500_000
