"""
Barnes-Hut tree code (Barnes & Hut, Nature 324, 1986).

The bodies are sorted into an octree. Every cell stores its total mass and centre of mass.
For each body the tree is walked from the root: a cell of side s at distance r from the body is
replaced by a point mass at its centre of mass if s / r < theta, otherwise its children are
visited. Cost O(N log N) instead of O(N^2). theta = 0 opens every cell, which is direct summation.

Leaves hold up to leaf_size bodies. Cells containing the body itself are never approximated,
which avoids a self-force for large theta.
"""
import numpy as np
from numba import njit, prange

from nbody_sim.config import BH_LEAF_SIZE, BH_MAX_DEPTH, BH_REMOVE_NET_FORCE, BH_THETA


@njit(cache=True)
def _octant(p, c):
    return (p[0] > c[0]) * 1 + (p[1] > c[1]) * 2 + (p[2] > c[2]) * 4


@njit(cache=True)
def _new_node(geom, child, first, count, depth, n_nodes, cx, cy, cz, half, d):
    # grow the node arrays when full
    if n_nodes == geom.shape[0]:
        size = 2 * geom.shape[0]
        g2 = np.empty((size, 4))
        g2[:n_nodes] = geom
        c2 = np.full((size, 8), -1, dtype=np.int64)
        c2[:n_nodes] = child
        f2 = np.full(size, -1, dtype=np.int64)
        f2[:n_nodes] = first
        n2 = np.zeros(size, dtype=np.int64)
        n2[:n_nodes] = count
        d2 = np.zeros(size, dtype=np.int64)
        d2[:n_nodes] = depth
        geom, child, first, count, depth = g2, c2, f2, n2, d2
    geom[n_nodes, 0] = cx
    geom[n_nodes, 1] = cy
    geom[n_nodes, 2] = cz
    geom[n_nodes, 3] = half
    depth[n_nodes] = d
    return geom, child, first, count, depth, n_nodes + 1


@njit(cache=True)
def build_tree(pos, masses, lo, hi, leaf_size, max_depth):
    """
    Octree as flat arrays. geom: (centre x, y, z, half side); child: 8 child indices or -1;
    first / nxt: linked list of the bodies in a leaf; moments: (mass, centre of mass x, y, z).
    Children always have larger indices than their parent.
    """
    n = pos.shape[0]
    cap = 2 * n + 64
    geom = np.empty((cap, 4))
    child = np.full((cap, 8), -1, dtype=np.int64)
    first = np.full(cap, -1, dtype=np.int64)
    count = np.zeros(cap, dtype=np.int64)
    depth = np.zeros(cap, dtype=np.int64)
    nxt = np.full(n, -1, dtype=np.int64)
    leaf = np.ones(cap, dtype=np.bool_)

    half = 0.5 * (hi - lo).max() * (1 + 1e-9) + 1e-300
    centre = 0.5 * (lo + hi)
    geom, child, first, count, depth, n_nodes = _new_node(
        geom, child, first, count, depth, 0, centre[0], centre[1], centre[2], half, 0)

    for b in range(n):
        node = 0
        while True:
            if leaf.shape[0] < geom.shape[0]:
                l2 = np.ones(geom.shape[0], dtype=np.bool_)
                l2[:leaf.shape[0]] = leaf
                leaf = l2
            if leaf[node]:
                if count[node] < leaf_size or depth[node] >= max_depth:
                    nxt[b] = first[node]
                    first[node] = b
                    count[node] += 1
                    break
                # split the full leaf and move its bodies one level down
                leaf[node] = False
                moving = first[node]
                first[node] = -1
                count[node] = 0
                while moving != -1:
                    following = nxt[moving]
                    o = _octant(pos[moving], geom[node, :3])
                    if child[node, o] == -1:
                        h = 0.5 * geom[node, 3]
                        cx = geom[node, 0] + (h if o & 1 else -h)
                        cy = geom[node, 1] + (h if o & 2 else -h)
                        cz = geom[node, 2] + (h if o & 4 else -h)
                        geom, child, first, count, depth, n_nodes = _new_node(
                            geom, child, first, count, depth, n_nodes, cx, cy, cz, h, depth[node] + 1)
                        child[node, o] = n_nodes - 1
                    c = child[node, o]
                    nxt[moving] = first[c]
                    first[c] = moving
                    count[c] += 1
                    moving = following
                continue
            o = _octant(pos[b], geom[node, :3])
            if child[node, o] == -1:
                h = 0.5 * geom[node, 3]
                cx = geom[node, 0] + (h if o & 1 else -h)
                cy = geom[node, 1] + (h if o & 2 else -h)
                cz = geom[node, 2] + (h if o & 4 else -h)
                geom, child, first, count, depth, n_nodes = _new_node(
                    geom, child, first, count, depth, n_nodes, cx, cy, cz, h, depth[node] + 1)
                child[node, o] = n_nodes - 1
            node = child[node, o]

    if leaf.shape[0] < geom.shape[0]:
        l2 = np.ones(geom.shape[0], dtype=np.bool_)
        l2[:leaf.shape[0]] = leaf
        leaf = l2

    # mass and centre of mass, children before parents (reverse index order)
    moments = np.zeros((n_nodes, 4))
    for node in range(n_nodes - 1, -1, -1):
        if leaf[node]:
            b = first[node]
            while b != -1:
                moments[node, 0] += masses[b]
                moments[node, 1:] += masses[b] * pos[b]
                b = nxt[b]
        else:
            for k in range(8):
                c = child[node, k]
                if c != -1:
                    moments[node, 0] += moments[c, 0]
                    moments[node, 1:] += moments[c, 0] * moments[c, 1:]
        if moments[node, 0] > 0:
            moments[node, 1:] /= moments[node, 0]
    return geom[:n_nodes], child[:n_nodes], first[:n_nodes], nxt, leaf[:n_nodes], moments


@njit(cache=True)
def tree_order(child, first, nxt, leaf, n_bodies):
    """
    Bodies numbered leaf by leaf in depth-first order, and for each leaf the range of its bodies
    in that order. Neighbouring indices are then neighbours in space, which keeps the tree walk
    in the CPU cache; within a leaf the order of the linked list is kept.
    """
    n_nodes = leaf.shape[0]
    order = np.empty(n_bodies, dtype=np.int64)
    start = np.zeros(n_nodes, dtype=np.int64)
    count = np.zeros(n_nodes, dtype=np.int64)
    stack = np.empty(8 * n_nodes + 1, dtype=np.int64)
    stack[0] = 0
    top = 1
    k = 0
    while top > 0:
        top -= 1
        node = stack[top]
        if leaf[node]:
            start[node] = k
            b = first[node]
            while b != -1:
                order[k] = b
                k += 1
                b = nxt[b]
            count[node] = k - start[node]
        else:
            for c in range(7, -1, -1):
                if child[node, c] != -1:
                    stack[top] = child[node, c]
                    top += 1
    return order, start, count


PARALLEL_MIN_BODIES = 500  # below this the tree walk runs on one thread


@njit(cache=True)
def _walk(i, pos, masses, G, tolerance, eps2, theta2, geom, child, start, count, leaf, moments, stack):
    """Acceleration of body i from one walk through the tree (pos, masses in tree order)."""
    stack[0] = 0
    top = 1
    ax = 0.0
    ay = 0.0
    az = 0.0
    while top > 0:
        top -= 1
        node = stack[top]
        if leaf[node]:
            # a leaf holds the bodies start[node] ... start[node] + count[node] - 1
            for b in range(start[node], start[node] + count[node]):
                if b != i:
                    dx = pos[b, 0] - pos[i, 0]
                    dy = pos[b, 1] - pos[i, 1]
                    dz = pos[b, 2] - pos[i, 2]
                    dist = np.sqrt(dx * dx + dy * dy + dz * dz + eps2)
                    dist = max(dist, tolerance)
                    f = G * masses[b] / (dist * dist * dist)
                    ax += f * dx
                    ay += f * dy
                    az += f * dz
            continue
        dx = moments[node, 1] - pos[i, 0]
        dy = moments[node, 2] - pos[i, 1]
        dz = moments[node, 3] - pos[i, 2]
        r2 = dx * dx + dy * dy + dz * dz
        side = 2.0 * geom[node, 3]
        inside = (abs(pos[i, 0] - geom[node, 0]) <= geom[node, 3]
                  and abs(pos[i, 1] - geom[node, 1]) <= geom[node, 3]
                  and abs(pos[i, 2] - geom[node, 2]) <= geom[node, 3])
        if not inside and side * side < theta2 * r2:
            # far enough: the whole cell as one point mass
            dist = np.sqrt(r2 + eps2)
            dist = max(dist, tolerance)
            f = G * moments[node, 0] / (dist * dist * dist)
            ax += f * dx
            ay += f * dy
            az += f * dz
        else:
            for k in range(8):
                c = child[node, k]
                if c != -1:
                    stack[top] = c
                    top += 1
    return ax, ay, az


@njit(cache=True)
def _accelerations_serial(pos, masses, G, tolerance, softening, theta, geom, child, start, count, leaf, moments,
                          max_depth):
    acc = np.zeros((pos.shape[0], 3))
    stack = np.empty(8 * (max_depth + 2), dtype=np.int64)
    for i in range(pos.shape[0]):
        acc[i, 0], acc[i, 1], acc[i, 2] = _walk(i, pos, masses, G, tolerance, softening**2, theta**2,
                                                geom, child, start, count, leaf, moments, stack)
    return acc


@njit(parallel=True, cache=True)
def _accelerations_parallel(pos, masses, G, tolerance, softening, theta, geom, child, start, count, leaf, moments,
                            max_depth):
    acc = np.zeros((pos.shape[0], 3))
    for i in prange(pos.shape[0]):
        # every body walks the tree on its own; each needs its own stack
        stack = np.empty(8 * (max_depth + 2), dtype=np.int64)
        acc[i, 0], acc[i, 1], acc[i, 2] = _walk(i, pos, masses, G, tolerance, softening**2, theta**2,
                                                geom, child, start, count, leaf, moments, stack)
    return acc


def calculate_forces(positions, masses, G=1.0, tolerance=1e-10, softening=0.0,
                     theta=None, leaf_size=None, max_depth=None, remove_net_force=None):
    """
    Accelerations with the Barnes-Hut approximation; theta, leaf_size and max_depth default to config.

    A body feels a distant cell as one point mass, but the cell's bodies feel it individually, so the
    forces do not cancel in pairs and the total momentum drifts. With remove_net_force the mass-weighted
    mean acceleration is subtracted, which restores momentum conservation; it does not change the
    relative motion and does not make single forces more accurate.
    """
    remove_net_force = BH_REMOVE_NET_FORCE if remove_net_force is None else remove_net_force
    theta = BH_THETA if theta is None else theta
    leaf_size = BH_LEAF_SIZE if leaf_size is None else leaf_size
    max_depth = BH_MAX_DEPTH if max_depth is None else max_depth
    pos = np.ascontiguousarray(positions, dtype=np.float64)
    m = np.ascontiguousarray(np.asarray(masses, dtype=np.float64).ravel())
    geom, child, first, nxt, leaf, moments = build_tree(pos, m, pos.min(axis=0), pos.max(axis=0), leaf_size, max_depth)
    order, start, count = tree_order(child, first, nxt, leaf, len(m))
    walk = _accelerations_parallel if len(m) >= PARALLEL_MIN_BODIES else _accelerations_serial
    acc_sorted = walk(np.ascontiguousarray(pos[order]), m[order], float(G), float(tolerance),
                      float(softening), float(theta), geom, child, start, count, leaf, moments, max_depth)
    acc = np.empty_like(acc_sorted)
    acc[order] = acc_sorted
    if remove_net_force:
        acc -= (m @ acc) / m.sum()
    return acc
