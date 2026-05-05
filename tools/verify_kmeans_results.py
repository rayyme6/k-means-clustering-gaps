#!/usr/bin/env python3
import sys
import math
import os
from typing import List, Tuple

def parse_result(lines: List[str]):
    data = {
        'iterations': None,
        'total_time': None,
        'time_per_iteration': None,
        'centroids': []  # list of (x,y)
    }
    i = 0
    # locate iterations, total_time, and centroids block
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('iterations'):
            try:
                data['iterations'] = float(line.split()[1])
            except Exception:
                data['iterations'] = None
        elif line.startswith('total_time'):
            try:
                data['total_time'] = float(line.split()[1])
            except Exception:
                data['total_time'] = None
        elif line == 'centroids':
            i += 1
            while i < len(lines):
                l = lines[i].strip()
                if not l:
                    i += 1
                    continue
                parts = l.split()
                if len(parts) >= 2:
                    x = float(parts[0]); y = float(parts[1])
                    data['centroids'].append((x, y))
                    i += 1
                    continue
                break
            break
        i += 1
    return data

def load_result(path: str):
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        lines = f.read().splitlines()
    return parse_result(lines)

def compare_centroids(a: List[Tuple[float,float]], b: List[Tuple[float,float]], tol: float = 1e-3) -> bool:
    if len(a) != len(b):
        print(f"Centroid count mismatch: baseline={len(a)} vs mpi={len(b)}")
        return False
    for idx, ((ax, ay), (bx, by)) in enumerate(zip(a, b)):
        dx = abs(ax - bx)
        dy = abs(ay - by)
        if dx > tol or dy > tol:
            print(f"Centroid {idx} differs: baseline=({ax:.6f},{ay:.6f}) vs mpi=({bx:.6f},{by:.6f}) -> diff=({dx:.6f},{dy:.6f})")
            return False
    return True

def main():
    base = load_result('baseline_result.txt')
    mpi  = load_result('mpi_result.txt')
    if base is None:
        print('Baseline results not found: baseline_result.txt')
        return 2
    if mpi is None:
        print('MPI results not found: mpi_result.txt')
        return 3

    print('Verifying results...')
    ok = compare_centroids(base['centroids'], mpi['centroids'], tol=1e-6)
    if not ok:
        print('FAIL: Centroids mismatch between baseline and MPI results.')
        return 1
    # Optional: compare iterations/time with relaxed tolerance
    it_ok = True
    if base['iterations'] is not None and mpi['iterations'] is not None:
        if abs(base['iterations'] - mpi['iterations']) > 1:
            print(f"Warning: iterations differ: baseline={base['iterations']} vs mpi={mpi['iterations']}")
            it_ok = False
    if it_ok:
        print('PASS: Centroids match within tolerance.')
        return 0
    else:
        print('Partial pass: centroid match but iterations differ.')
        return 0

if __name__ == '__main__':
    sys.exit(main())
