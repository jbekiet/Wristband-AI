"""Compact inference representation and independent reference reader."""
import struct
import numpy as np

NODE = struct.Struct("<fBBBx")


def correction(n):
    if n < 3:
        return float(n == 2)
    return 2 * (np.log(n-1) + np.euler_gamma - (n-1)/n)


def pack(model):
    payload = bytearray()
    for tree in model.estimators_:
        t = tree.tree_
        if t.node_count > 255:
            raise ValueError("Child index overflow")
        payload.append(t.node_count)
        for i, f in enumerate(t.feature):
            if f < 0:
                payload.extend(NODE.pack(correction(t.n_node_samples[i]), 255, 0, 0))
            else:
                # Round down so float32 input <= split matches sklearn's double.
                split = np.float32(t.threshold[i])
                if float(split) > t.threshold[i]:
                    split = np.nextafter(split, np.float32(-np.inf))
                payload.extend(NODE.pack(split, f, t.children_left[i], t.children_right[i]))
    return bytes(payload)


def replay(blob, x, samples=64):
    total = np.zeros(len(x))
    pos = trees = 0
    while pos < len(blob):
        count = blob[pos]
        pos += 1
        trees += 1
        stack = [(0, np.arange(len(x)), 0)]
        while stack:
            index, ids, depth = stack.pop()
            value, f, left, right = NODE.unpack_from(blob, pos + NODE.size * index)
            if f == 255:
                total[ids] += depth + value
            else:
                mask = x[ids, f] <= value
                stack.extend([(left, ids[mask], depth+1), (right, ids[~mask], depth+1)])
        pos += NODE.size * count
    return 2 ** (-total / (trees * correction(samples)))
