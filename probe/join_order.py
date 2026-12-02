# verify the join-tree flatten order used by the new kernel
def join(a, b):
    return [a, b]
t = [[f"t{i}"] for i in range(8)]
L1 = join(t[0], t[1]); L2 = join(t[2], t[3]); L3 = join(L1, L2)
L4 = join(t[4], t[5]); L5 = join(t[6], t[7]); L6 = join(L4, L5)
L7 = join(L3, L6)
def flat(x, out):
    if isinstance(x, list):
        for y in x:
            flat(y, out)
    else:
        out.append(x)
    return out
print(flat(L7, []))
