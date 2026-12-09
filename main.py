#!/usr/bin/env python3
"""Shortest Path Blitz solver.

Reads one case from the only file in /input (``<id>.in``) and writes
one answer per query to /output/<id>.out. Falls back to stdin/stdout
when /input holds no test file (local use).

Case format: first line N M Q, then M lines "u v w" (directed edge,
non-negative integer weight), then Q lines "s t" (query). Each answer
is the exact least total weight from s to t, or -1 when unreachable.
Weights reach 10^12 and answers pass 2^53, so all arithmetic stays
in exact Python integers.

Method, revised from the baseline (fresh distance list and a binary
heap for every source):

  * Queries are grouped by source and de-duplicated by target, so
    each distinct source is searched once and repeated query pairs
    cost one lookup.
  * Distances live in one array reused across sources. Each search
    records the nodes it touched and resets exactly those, so a
    source whose reach is a small component never pays to clear N
    entries -- where the baseline lost most on many-source shapes --
    and the inner loop keeps a single distance comparison.
  * Each search stops the moment every target asked from that
    source is settled; nothing beyond the last target is explored.
  * When every edge weight is at most 256, a Dial circular bucket
    queue replaces the heap: tentative distances always lie within
    max_weight of the smallest unsettled distance, so max_weight+1
    buckets suffice and the log factor disappears on the
    small-weight shapes. Larger weights keep the binary heap.

Standard library only, deterministic: two runs write the same bytes.
"""

import os
import sys
from heapq import heappop, heappush

DIAL_MAX_WEIGHT = 256


def solve(data: bytes) -> bytes:
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    n = nums[0]
    m = nums[1]
    q = nums[2]
    adj = [[] for _ in range(n)]
    max_w = 0
    i = 3
    for _ in range(m):
        u = nums[i]
        v = nums[i + 1]
        w = nums[i + 2]
        i += 3
        adj[u].append((v, w))
        if w > max_w:
            max_w = w
    answers = [-1] * q
    by_source = {}
    for qi in range(q):
        s = nums[i]
        t = nums[i + 1]
        i += 2
        if s == t:
            answers[qi] = 0
            continue
        targets = by_source.get(s)
        if targets is None:
            by_source[s] = {t: [qi]}
        else:
            idxs = targets.get(t)
            if idxs is None:
                targets[t] = [qi]
            else:
                idxs.append(qi)
    if not by_source:
        return ("\n".join(map(str, answers)) + "\n").encode()

    inf = 10 ** 30
    dist = [inf] * n
    need = bytearray(n)
    use_dial = 0 < max_w <= DIAL_MAX_WEIGHT
    width = max_w + 1
    buckets = [[] for _ in range(width)] if use_dial else None
    settled = bytearray(n) if use_dial else None

    for s, targets in by_source.items():
        need_total = len(targets)
        for t in targets:
            need[t] = 1
        dist[s] = 0
        touched = [s]
        found = 0
        if use_dial:
            for b in buckets:
                del b[:]
            buckets[0].append(s)
            pending = 1
            d_cur = 0
            while pending and found < need_total:
                bucket = buckets[d_cur % width]
                while bucket and found < need_total:
                    u = bucket.pop()
                    pending -= 1
                    if dist[u] != d_cur or settled[u]:
                        continue
                    settled[u] = 1
                    if need[u]:
                        found += 1
                        if found == need_total:
                            break
                    for v, w in adj[u]:
                        nd = d_cur + w
                        if nd < dist[v]:
                            if dist[v] == inf:
                                touched.append(v)
                            dist[v] = nd
                            buckets[nd % width].append(v)
                            pending += 1
                d_cur += 1
        else:
            heap = [(0, s)]
            push = heappush
            pop = heappop
            while heap and found < need_total:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                if need[u]:
                    found += 1
                    if found == need_total:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        if dist[v] == inf:
                            touched.append(v)
                        dist[v] = nd
                        push(heap, (nd, v))
        for t, idxs in targets.items():
            need[t] = 0
            d = dist[t]
            if d != inf:
                for qi in idxs:
                    answers[qi] = d
        for v in touched:
            dist[v] = inf
            if settled is not None:
                settled[v] = 0
    return ("\n".join(map(str, answers)) + "\n").encode()


def main() -> None:
    in_dir = "/input"
    case_path = None
    if os.path.isdir(in_dir):
        names = sorted(os.listdir(in_dir))
        for name in names:
            if name.endswith(".in"):
                case_path = os.path.join(in_dir, name)
                break
        if case_path is None and names:
            case_path = os.path.join(in_dir, names[0])
    if case_path is not None:
        with open(case_path, "rb") as f:
            data = f.read()
        out = solve(data)
        stem = os.path.basename(case_path)
        if stem.endswith(".in"):
            stem = stem[:-3]
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", stem + ".out"), "wb") as f:
            f.write(out)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
