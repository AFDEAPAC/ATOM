# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ergo's routed-experts host code (``_ergo_experts_host_check.py``), run in a
subprocess because it installs stand-ins for AITER in ``sys.modules``: the
loaders, the layout of the MXFP4 stacks, the split of the experts over the TP
ranks and the per-route RMSNorm, against transformers' eager experts.
"""

import os
import subprocess
import sys
from pathlib import Path

CHECK = Path(__file__).with_name("_ergo_experts_host_check.py")


def test_experts_host_code_matches_the_reference():
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, str(CHECK)],
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [str(root), os.environ.get("PYTHONPATH", "")]
            ),
        },
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip().endswith("ok")
