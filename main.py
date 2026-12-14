"""64-Maze Blitz solver: shortest 4-directional S->E path per maze.

Reads every /input/<id>.in batch and writes /output/<id>.out with one
answer line per maze (minimum steps, or -1 when unreachable).  When no
input file is present it falls back to reading the batch from stdin and
writing answers to stdout.

Algorithm: bidirectional breadth-first search where each frontier is a
Python int used as a bitset over a wall-padded grid.  Expanding a whole
level is a handful of bigint shifts/ands executed in C, and the smaller
frontier is expanded first.  The first level whose new cells touch the
other side's visited set yields the optimum: the meeting distance on
the other side is recovered by binary search over that side's stored
per-level visited masks, so no per-cell distance bookkeeping is needed.
The result depends only on the input bytes (no clocks, no randomness),
so repeated runs write identical output.
"""

import os
import sys

# Translation table mapping grid bytes to ASCII '0'/'1': '#' (35) -> '0',
# every other byte -> '1'.  Feeding the translated bytes to int(..., 2)
# builds the open-cell bitmask in C speed.
_TO_BITS = bytes(48 if i == 35 else 49 for i in range(256))


def _solve_one(rows, nrows, ncols):
    """Return the shortest S->E step count for one maze, or -1."""
    width = ncols + 2
    total = (nrows + 2) * width
    grid = bytearray(b"#" * total)
    for r in range(nrows):
        row = rows[r]
        if len(row) < ncols:
            row = row + b"#" * (ncols - len(row))
        base = (r + 1) * width + 1
        grid[base:base + ncols] = row[:ncols]
    start = grid.find(83)  # 'S'
    goal = grid.find(69)   # 'E'
    if start < 0 or goal < 0:
        return -1
    # Bit p of the mask stands for cell index total-1-p (int(...,2) puts
    # the first byte at the most significant bit).  Neighbours of cell i
    # are i-1, i+1, i-width, i+width, i.e. bit shifts +1, -1, +width,
    # -width in p-space.  Border cells are walls, so shifts that cross
    # a row edge land on mask-0 border bits and vanish.
    open_mask = int(bytes(grid).translate(_TO_BITS), 2)
    frontier_a = 1 << (total - 1 - start)
    frontier_b = 1 << (total - 1 - goal)
    seen_a = frontier_a
    seen_b = frontier_b
    levels_a = [seen_a]  # levels_a[k] = cells with dist_a <= k
    levels_b = [seen_b]
    depth_a = 0
    depth_b = 0
    w = width
    while frontier_a and frontier_b:
        if frontier_a.bit_count() <= frontier_b.bit_count():
            depth_a += 1
            f = frontier_a
            nxt = ((f >> 1) | (f << 1) | (f >> w) | (f << w)) & open_mask & ~seen_a
            meet = nxt & seen_b
            if meet:
                # Smallest k with meet & levels_b[k]: the nearest
                # B-side distance among the meeting cells.
                lo, hi = 0, depth_b
                while lo < hi:
                    mid = (lo + hi) // 2
                    if meet & levels_b[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                return depth_a + lo
            seen_a |= nxt
            levels_a.append(seen_a)
            frontier_a = nxt
        else:
            depth_b += 1
            f = frontier_b
            nxt = ((f >> 1) | (f << 1) | (f >> w) | (f << w)) & open_mask & ~seen_b
            meet = nxt & seen_a
            if meet:
                lo, hi = 0, depth_a
                while lo < hi:
                    mid = (lo + hi) // 2
                    if meet & levels_a[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                return depth_b + lo
            seen_b |= nxt
            levels_b.append(seen_b)
            frontier_b = nxt
    return -1


def solve_batch(data):
    """Solve one input batch (bytes) and return the answer bytes."""
    lines = data.split(b"\n")
    pos = 0
    nlines = len(lines)

    def next_line():
        nonlocal pos
        while pos < nlines:
            line = lines[pos]
            pos += 1
            if line.strip():
                return line
        return None

    first = next_line()
    if first is None:
        return b""
    try:
        count = int(first.split()[0])
    except (ValueError, IndexError):
        return b""
    answers = []
    for _ in range(count):
        header = next_line()
        if header is None:
            break
        parts = header.split()
        if len(parts) < 2:
            break
        try:
            nrows = int(parts[0])
            ncols = int(parts[1])
        except ValueError:
            break
        rows = []
        for _ in range(nrows):
            row = next_line()
            if row is None:
                row = b""
            if row.endswith(b"\r"):
                row = row[:-1]
            rows.append(row)
        answers.append(str(_solve_one(rows, nrows, ncols)))
    if not answers:
        return b""
    return ("\n".join(answers) + "\n").encode("ascii")


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        os.makedirs(out_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            result = solve_batch(data)
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "wb") as fh:
                fh.write(result)
    else:
        data = sys.stdin.buffer.read()
        if data:
            sys.stdout.buffer.write(solve_batch(data))


if __name__ == "__main__":
    main()
