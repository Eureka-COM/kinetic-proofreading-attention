"""Reproduce predeclared contrasts of the balanced timing replication."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from scripts.summarize_kpa_joint_precision import summarize as screen
from scripts.summarize_kpa_tuned import BASE, GATE, KPA, HASHES, PARAMS, check, contrast, describe, score

SEEDS = (2713, 5087, 7351, 9341)
SPANS, N, BUFFER, SECONDS = 16, 32768, 4096, 1500
LOW, HIGH = "KPA-1.0", "KPA-1.5"
RATES = {LOW: .001, HIGH: .0015, BASE: .001, GATE: .0006}


def order(seed):
    i = SEEDS.index(seed)
    return [list(RATES)[(i+j)%4] for j in (0, 1, 3, 2)]


def validate_data(env):
    check(env["sha256"] == HASHES and "RTX 5090" in env["gpu"], "different data or device")
    check(env["train_n"] == 116466041 and env["valid_starts"] == 116457337 and
          env["hold_sha256"] == "b81cdfb449c5847745106883f07478b19541c370950484ee79d2d4720e4e52ce",
          "changed split")
    starts = [(2*i+1)*117121417//32-16384 for i in range(16)]
    check(env["spans"] == [[a, a+32769] for a in starts], "different held-out ranges")
