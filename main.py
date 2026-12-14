"""64-Maze Blitz solver: shortest 4-directional S->E path per maze.

Reads every /input/<id>.in batch and writes /output/<id>.out with one
answer line per maze (minimum steps, or -1 when unreachable).  When no
input file is present it falls back to reading the batch from stdin and
writing answers to stdout.

Algorithm: bidirectional breadth-first search over a wall-padded grid,
expanding the smaller frontier first.  Each frontier starts life as a
Python int used as a bitset, so expanding a whole level is a handful
of bigint shifts/ands executed in C.  That wins while frontiers are
wide, but in corridor mazes a level holds only a cell or two and the
bigint work dominates, so when a frontier stays narrow without growing
the search converts to a per-cell expansion over the same padded grid
(visited marks in a bytearray, one signed distance list: positive from
S, negative from E).  The first level whose new cells touch the other
side's visited set yields the optimum; in bitset mode the meeting
distance on the other side is recovered by binary search over that
side's stored per-level visited masks.  The result depends only on the
input bytes (no clocks, no randomness), so repeated runs write
identical output.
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
    open_mask = int(grid.translate(_TO_BITS), 2)
    frontier_a = 1 << (total - 1 - start)
    frontier_b = 1 << (total - 1 - goal)
    seen_a = frontier_a
    seen_b = frontier_b
    levels_a = [seen_a]  # levels_a[k] = cells with dist_a <= k
    levels_b = [seen_b]
    depth_a = 0
    depth_b = 0
    size_a = 1
    size_b = 1
    w = width
    # Narrow-frontier tracking for the per-cell switch: a side whose
    # frontier stays at most 14 cells for 4 of its own expansions
    # without net growth is walking corridors, where per-cell expansion
    # is cheaper than bigint levels.  A combined depth past 250 means
    # the same whatever the widths are (an open 120x120 maze meets by
    # depth 238, so the cap never fires there).
    narrow_a = 0
    narrow_b = 0
    anchor_a = 1
    anchor_b = 1
    while frontier_a and frontier_b:
        if depth_a + depth_b >= 250 or narrow_a >= 4 or narrow_b >= 4:
            return _finish_per_cell(
                grid, total, width, levels_a, levels_b,
                frontier_a, frontier_b, depth_a, depth_b)
        if size_a <= size_b:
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
            size_a = nxt.bit_count()
            if size_a <= 14:
                if narrow_a == 0:
                    anchor_a = size_a
                narrow_a += 1
                if size_a > anchor_a + 2:
                    narrow_a = 0
            else:
                narrow_a = 0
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
            size_b = nxt.bit_count()
            if size_b <= 14:
                if narrow_b == 0:
                    anchor_b = size_b
                narrow_b += 1
                if size_b > anchor_b + 2:
                    narrow_b = 0
            else:
                narrow_b = 0
    return -1


def _bits_to_cells(mask, total):
    """Yield cell indices for the set bits of a p-space mask."""
    m = mask
    while m:
        low = m & -m
        yield total - low.bit_length()
        m ^= low


def _finish_per_cell(grid, total, width, levels_a, levels_b,
                     frontier_a, frontier_b, depth_a, depth_b):
    """Continue the search cell by cell from the bitset state.

    Marks: 1 = reached from S, 2 = reached from E; walls stay '#'
    (35) and unreached open cells keep their input byte (> 35), so a
    neighbour is expandable exactly when its byte is > 35.  Distances
    live in one list, positive from S and negative from E.
    """
    dist = [0] * total
    prev = 0
    for depth, seen in enumerate(levels_a):
        for cell in _bits_to_cells(seen ^ prev, total):
            grid[cell] = 1
            dist[cell] = depth
        prev = seen
    prev = 0
    for depth, seen in enumerate(levels_b):
        for cell in _bits_to_cells(seen ^ prev, total):
            grid[cell] = 2
            dist[cell] = -depth
        prev = seen
    list_a = list(_bits_to_cells(frontier_a, total))
    list_b = list(_bits_to_cells(frontier_b, total))
    g = grid
    w = width
    big = total + 1
    while list_a and list_b:
        if len(list_a) <= len(list_b):
            depth_a += 1
            nd = depth_a
            nxt = []
            append = nxt.append
            best = big
            for u in list_a:
                v = u - 1
                c = g[v]
                if c > 35:
                    g[v] = 1
                    dist[v] = nd
                    append(v)
                elif c == 2:
                    t = nd - dist[v]
                    if t < best:
                        best = t
                v = u + 1
                c = g[v]
                if c > 35:
                    g[v] = 1
                    dist[v] = nd
                    append(v)
                elif c == 2:
                    t = nd - dist[v]
                    if t < best:
                        best = t
                v = u - w
                c = g[v]
                if c > 35:
                    g[v] = 1
                    dist[v] = nd
                    append(v)
                elif c == 2:
                    t = nd - dist[v]
                    if t < best:
                        best = t
                v = u + w
                c = g[v]
                if c > 35:
                    g[v] = 1
                    dist[v] = nd
                    append(v)
                elif c == 2:
                    t = nd - dist[v]
                    if t < best:
                        best = t
            if best != big:
                return best
            list_a = nxt
        else:
            depth_b += 1
            nd = depth_b
            nxt = []
            append = nxt.append
            best = big
            for u in list_b:
                v = u - 1
                c = g[v]
                if c > 35:
                    g[v] = 2
                    dist[v] = -nd
                    append(v)
                elif c == 1:
                    t = nd + dist[v]
                    if t < best:
                        best = t
                v = u + 1
                c = g[v]
                if c > 35:
                    g[v] = 2
                    dist[v] = -nd
                    append(v)
                elif c == 1:
                    t = nd + dist[v]
                    if t < best:
                        best = t
                v = u - w
                c = g[v]
                if c > 35:
                    g[v] = 2
                    dist[v] = -nd
                    append(v)
                elif c == 1:
                    t = nd + dist[v]
                    if t < best:
                        best = t
                v = u + w
                c = g[v]
                if c > 35:
                    g[v] = 2
                    dist[v] = -nd
                    append(v)
                elif c == 1:
                    t = nd + dist[v]
                    if t < best:
                        best = t
            if best != big:
                return best
            list_b = nxt
    return -1


def solve_batch(data):
    """Solve one input batch (bytes) and return the answer bytes."""
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    lines = data.split(b"\n")
    pos = 0
    nlines = len(lines)

    def next_line():
        nonlocal pos
        while pos < nlines:
            line = lines[pos]
            pos += 1
            if line and line != b"\r":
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
