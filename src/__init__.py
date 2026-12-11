"""Merged TrajOpt + Online Learning Control (OLC) package for robotic manipulators."""
import os

# Prevent OpenBLAS/OMP thread oversubscription on small (~150x150) trust-region eigendecompositions
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
