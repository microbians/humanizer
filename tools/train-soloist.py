#!/usr/bin/env python3
"""Train the soloist model.

Usage: train-soloist.py <solo.npz> <piano phrases.pt> <out.pkl> [piece to leave out ...]
"""
import sys

from soloist_model import save, train

if len(sys.argv) < 4:
    raise SystemExit(__doc__)
save(train(sys.argv[1], sys.argv[2], sys.argv[4:]), sys.argv[3])
print(f"saved {sys.argv[3]}, without {sys.argv[4:] or 'nothing'}")
