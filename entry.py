"""People in, railway out.  python entry.py city.json network.json

Simulated annealing on a network of straight tracks.  Coverage, directness and breakable track each carry a price that
rises while its target is missed and falls while it is met, so the search settles on the least track that meets all three.
Only numpy and the standard library.  Seeds are fixed and steps are counted, so a city always gives the same answer.
"""
import json, math, random, sys, time
from multiprocessing import get_context
import numpy as np

R = 0.999          # km, a hair inside the 1 km that counts
BOX = 30.0
# What to aim for.  The real railway's marks are hidden and the map of people barely hints at them, so one strict set for
# every city: people near a line (%), detour, share of track where a single break strands a peak.
GOAL, STEPS, SEEDS = (74.0, 1.39, .03), 600_000, (1, 2, 3, 4)


class Net:
    def __init__(s, people, peaks, seed):
        X = np.asarray(people, float); X = X[np.argsort(X[:, 1], kind="stable")]
        s.cx, s.cy, s.w = X[:, 0], X[:, 1], X[:, 2] * 100 / X[:, 2].sum()      # w in % of everyone
        s.cnt = np.zeros(len(X), np.int32); s.cov = 0.0; s.L = 0.0
        s.pos = [tuple(map(float, p)) for p in peaks]; s.K = len(peaks); s.adj = {i: {} for i in range(s.K)}
        P = np.asarray(peaks, float); S = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        np.fill_diagonal(S, 1); s.inv = 1 / S; np.fill_diagonal(s.inv, 0); s.pairs = s.K * (s.K - 1)
        s.rng = random.Random(seed); s.free = []; s.lam, s.beta, s.gam = 12.0, 250.0, 2.0; s.rate = .01; s.ease = .5; s.big = .35; s.mix = (.7, .8, .9); s.every = 100
        s.flow = {}; s.seat = {}; s.nodes = list(range(s.K)); s.where = {i: i for i in range(s.K)}

    # ---- nodes and links -------------------------------------------------------------------------
    def new(s, p):
        i = s.free.pop() if s.free else len(s.pos)
        if i == len(s.pos): s.pos.append(p)
        else: s.pos[i] = p
        s.adj[i] = {}; s.where[i] = len(s.nodes); s.nodes.append(i); return i

    def drop(s, i):
        del s.adj[i]; k = s.where.pop(i); last = s.nodes.pop()
        if last != i: s.nodes[k] = last; s.where[last] = k
        s.free.append(i); s.seat.pop(i, None)

    def cells(s, a, b):
        (ax, ay), (bx, by) = a, b
        lo, hi = np.searchsorted(s.cy, (min(ay, by) - R, max(ay, by) + R)); x = s.cx[lo:hi]
        dx, dy = bx - ax, by - ay; q = dx * dx + dy * dy
        px, py = x - ax, s.cy[lo:hi] - ay
        if q > 0:
            t = (px * dx + py * dy) / q; np.maximum(t, 0, out=t); np.minimum(t, 1, out=t); px = px - t * dx; py = py - t * dy
        return np.flatnonzero(px * px + py * py <= R * R) + lo

    def link(s, a, b, f=None):
        p, q = s.pos[a], s.pos[b]; c = s.cells(p, q); l = math.dist(p, q)
        n = s.cnt[c]; s.cov += float(s.w[c[n == 0]].sum()); s.cnt[c] = n + 1; s.L += l
        s.adj[a][b] = s.adj[b][a] = (l, c)
        if f is not None: s.flow[a, b] = s.flow[b, a] = f
        return l

    def relink(s, a, b, e):
        c = e[1]; n = s.cnt[c]; s.cov += float(s.w[c[n == 0]].sum()); s.cnt[c] = n + 1; s.L += e[0]; s.adj[a][b] = s.adj[b][a] = e

    def cut(s, a, b):
        e = s.adj[a].pop(b); del s.adj[b][a]; c = e[1]
        n = s.cnt[c] - 1; s.cnt[c] = n; s.cov -= float(s.w[c[n == 0]].sum()); s.L -= e[0]; return e

    # ---- the slow, exact part: detours, who uses which track, breakable track -------------------------
    def study(s):
        K, adj = s.K, s.adj
        # dead-end branches without peaks change no trip: peel them off first
        deg = {i: len(adj[i]) for i in s.nodes}; off = []; st = [i for i in s.nodes if i >= K and deg[i] == 1]; gone = {}
        while st:
            u = st.pop()
            for v in adj[u]:
                if v not in gone:
                    gone[u] = v; off.append(u); deg[v] -= 1
                    if v >= K and deg[v] == 1: st.append(v)
                    break
        hub = list(range(K)) + [i for i in s.nodes if i >= K and i not in gone and deg[i] != 2]; at = {h: i for i, h in enumerate(hub)}; n = len(hub)
        M = np.full((n, n), 1e9); np.fill_diagonal(M, 0); ch = []; seen = set(); flow = {}; seat = {h: ((i, 0.0),) for h, i in at.items()}
        for h in hub:
            for b in adj[h]:
                if b in gone or (h, b) in seen: continue
                path = [h, b]; km = adj[h][b][0]; run = [0.0, km]; w = h; u = b
                while u not in at:
                    for v in adj[u]:
                        if v != w and v not in gone: break
                    km += adj[u][v][0]; path.append(v); run.append(km); w, u = u, v
                seen.add((path[0], path[1])); seen.add((path[-1], path[-2])); i, j = at[h], at[path[-1]]
                for u, r in zip(path[1:-1], run[1:-1]): seat[u] = ((i, r), (j, km - r))
                ch.append((i, j, km, path))
                if km < M[i, j]: M[i, j] = M[j, i] = km
        for u in reversed(off):
            v = gone[u]; l = adj[u][v][0]; seat[u] = tuple((i, r + l) for i, r in seat[v])
        for k in range(n): np.minimum(M, M[:, k:k + 1] + M[k:k + 1, :], out=M)
        D = M[:K, :K]
        if D.max() > 1e8: return None
        s.M = M
        s.seat, s.flow = seat, flow; s.det = float((D * s.inv).sum() / s.pairs); E = D + 1e-7
        for i, j, km, path in ch:
            f = 0.0
            if i != j:
                u = (M[:K, i:i + 1] + km + M[j:j + 1, :K]) <= E
                if u.any(): f = 2 * float(s.inv[u].sum()) / s.pairs
            for a, b in zip(path, path[1:]):
                flow[a, b] = flow[b, a] = f
        # breakable track (bridges with peaks on both sides) on the contracted network
        G = [[] for _ in range(n)]
        for k, (i, j, km, _) in enumerate(ch):
            if i != j: G[i].append((j, k)); G[j].append((i, k))
        num, low, cnt = [-1] * n, [0] * n, [0] * n; num[0] = 0; cnt[0] = 1; c = 1; bad = 0.0; st = [(0, -1, iter(G[0]))]
        while st:
            u, pe, it = st[-1]
            for v, k in it:
                if k == pe: continue
                if num[v] >= 0: low[u] = min(low[u], num[v])
                else: num[v] = low[v] = c; c += 1; cnt[v] = int(v < K); st.append((v, k, iter(G[v]))); break
            else:
                st.pop()
                if st:
                    p = st[-1][0]; low[p] = min(low[p], low[u]); cnt[p] += cnt[u]
                    if low[u] > num[p] and 0 < cnt[u] < K: bad += ch[pe][2]
        s.bad = bad
        return s.det

    def cost(s): return s.price(s.L, s.cov, s.det, s.bad)

    def price(s, L, cov, det, bad):
        """Track, plus a charge for every target still missed."""
        a, b, c = s.tn - cov, det - s.td, bad - s.tc * L
        return L + (s.lam * a if a > 0 else 0.0) + (s.beta * b if b > 0 else 0.0) + (s.gam * c if c > 0 else 0.0)

    def tobus(s, u):
        return np.min([s.M[:s.K, i] + r for i, r in s.seat[u]], axis=0)

    # ---- moves -------------------------------------------------------------------------------------
    def fair(s, L0, c0, g, T):
        if s.ok(s.price(s.L, s.cov, s.det + g, s.bad) - s.price(L0, c0, s.det, s.bad), T): s.det += g; return True

    def ok(s, d, T): return d <= 0 or s.rng.random() < math.exp(-d / T)

    def shift(s, u, p, T):
        old = s.pos[u]; nb = list(s.adj[u]); L0, c0 = s.L, s.cov; es = [s.cut(u, v) for v in nb]; s.pos[u] = p; g = 0.0
        for v, e in zip(nb, es): g += s.flow.get((u, v), 0.0) * (s.link(u, v) - e[0])
        if s.fair(L0, c0, g, T): return True
        for v in nb: s.cut(u, v)
        s.pos[u] = old
        for v, e in zip(nb, es): s.relink(u, v, e)

    def split(s, T):
        r = s.rng; a = r.choice(s.nodes)
        if not s.adj[a]: return
        b = r.choice(list(s.adj[a])); (ax, ay), (bx, by) = s.pos[a], s.pos[b]; l = s.adj[a][b][0]
        if l < 1.0: return
        t = r.uniform(.25, .75); h = min(.5 * l, 1.2); p = s.clip(ax + t * (bx - ax) + r.gauss(0, h * .6), ay + t * (by - ay) + r.gauss(0, h * .6))
        L0, c0, f = s.L, s.cov, s.flow.get((a, b), 0.0); e = s.cut(a, b); m = s.new(p); s.link(a, m, f); s.link(m, b, f); d = s.L - L0
        if s.fair(L0, c0, d * f, T): return True
        s.cut(a, m); s.cut(m, b); s.drop(m); s.relink(a, b, e)

    def merge(s, u, T):
        a, b = s.adj[u]
        if b in s.adj[a]: return
        L0, c0, f = s.L, s.cov, s.flow.get((u, a), 0.0); ea, eb = s.cut(u, a), s.cut(u, b); s.link(a, b, f); d = s.L - L0
        if s.fair(L0, c0, d * f, T): s.drop(u); return True
        s.cut(a, b); s.relink(u, a, ea); s.relink(u, b, eb)

    def sprout(s, T):
        r = s.rng; u = r.choice(s.nodes); x, y = s.pos[u]; h, l = r.uniform(0, 6.2832), r.uniform(.5, 2.5)
        p = s.clip(x + l * math.cos(h), y + l * math.sin(h)); L0, c0 = s.L, s.cov; m = s.new(p); s.link(u, m, 0.0)
        if s.fair(L0, c0, 0.0, T): return True
        s.cut(u, m); s.drop(m)

    def prune(s, u, T):
        v, = s.adj[u]; L0, c0 = s.L, s.cov; e = s.cut(u, v)
        if s.fair(L0, c0, 0.0, T): s.drop(u); return True
        s.relink(u, v, e)

    def keep(s): return s.M, s.seat, s.flow, s.det, s.bad

    def back(s, k): s.M, s.seat, s.flow, s.det, s.bad = k

    def try_(s, J0, T):
        """The exact price of a new layout, or everything back as it was."""
        k = s.keep()
        if s.study() is not None and s.ok(s.cost() - J0, T): return True
        s.back(k)

    def join(s, T):
        """A new straight track between 2 nodes."""
        if len(s.M) > 170: return        # enough junctions; more would only slow the search
        r = s.rng; u = r.choice(s.nodes); x, y = s.pos[u]; far = r.choice((2.0, 4.0, 8.0))
        near = [v for v in s.nodes if v != u and v not in s.adj[u] and abs(s.pos[v][0] - x) < far and abs(s.pos[v][1] - y) < far]
        if not near or u not in s.seat: return
        v = r.choice(near)
        if v not in s.seat: return
        J0 = s.cost(); l = s.link(u, v); D = s.M[:s.K, :s.K]; g = 0.0
        if s.ok(s.price(s.L, s.cov, min(s.det, s.td), 0.0) - J0, T):
            a, b = s.tobus(u), s.tobus(v); N = np.minimum(D, np.minimum(a[:, None] + l + b[None], b[:, None] + l + a[None])); g = float(((D - N) * s.inv).sum() / s.pairs)
            if s.ok(s.price(s.L, s.cov, s.det - g, 0.0) - J0, T) and s.try_(J0, T): return True
        s.cut(u, v)

    def tear(s, T, a=None, b=None, J0=None):
        """Take out a whole stretch between junctions."""
        r = s.rng; K = s.K; adj = s.adj; both = a is None
        if both:
            a = r.choice(s.nodes); J0 = s.cost()
            if not adj[a]: return
            b = r.choice(list(adj[a]))
        path = [a, b]
        for _ in range(1 + both):
            while path[-1] >= K and len(adj[path[-1]]) == 2 and path[-1] != path[0]: path.append(next(v for v in adj[path[-1]] if v != path[-2]))
            path.reverse()
        es = [(p, q, s.cut(p, q)) for p, q in zip(path, path[1:])]
        if s.ok(s.price(s.L, s.cov, min(s.det, s.td) if not both else s.det, 0.0) - J0, T) and s.whole(set(path[1:-1])):
            xy = [(u, s.pos[u]) for u in path[1:-1]]; seats = {u: s.seat[u] for u, _ in xy if u in s.seat}
            for u, _ in xy: s.drop(u)
            if s.try_(J0, T): return True
            for u, p in reversed(xy): m = s.new(p); assert m == u
            s.seat.update(seats)
        for p, q, e in es: s.relink(p, q, e)

    def trade(s, T):
        """A new straight track in, a nearby stretch out, priced as one move."""
        r = s.rng; u = r.choice(s.nodes); x, y = s.pos[u]; far = r.choice((1.5, 3.0, 6.0, 10.0))
        near = [v for v in s.nodes if v != u and v not in s.adj[u] and abs(s.pos[v][0] - x) < far and abs(s.pos[v][1] - y) < far]
        if not near: return
        v = r.choice(near); z, o = (u, v) if r.random() < .5 else (v, u); J0 = s.cost()
        if r.random() < .3: z = r.choice(near)
        c = [w for w in s.adj[z] if not (z in (u, v) and w in (u, v))]
        if not c: return
        w = r.choice(c); s.link(u, v)
        if s.tear(T, z, w, J0): return True
        s.cut(u, v)

    def swap(s, T):
        """Hang one end of a track on a neighbouring node, or pull a track through a nearby node."""
        r = s.rng; u = r.choice(s.nodes)
        if not s.adj[u]: return
        v = r.choice(list(s.adj[u]))
        if r.random() < .5:
            o = [w for w in s.adj[v] if w != u and w not in s.adj[u]]
            if not o: return
            w = r.choice(o); new = [(u, w)]
        else:
            (ax, ay), (bx, by) = s.pos[u], s.pos[v]; l = s.adj[u][v][0]
            o = [w for w in s.nodes if w != u and w != v and w not in s.adj[u] and w not in s.adj[v]
                 and math.dist(s.pos[w], (ax, ay)) + math.dist(s.pos[w], (bx, by)) < l + 1.0]
            if not o: return
            w = r.choice(o); new = [(u, w), (w, v)]
        J0 = s.cost(); e = s.cut(u, v)
        for a, b in new: s.link(a, b)
        if s.ok(s.price(s.L, s.cov, min(s.det, s.td), 0.0) - J0, T) and s.whole() and s.try_(J0, T): return True
        for a, b in new: s.cut(a, b)
        s.relink(u, v, e)

    def whole(s, but=()):
        """Is everything, apart from the nodes about to go, still one network?"""
        seen, st = {0}, [0]
        while st:
            for v in s.adj[st.pop()]:
                if v not in seen: seen.add(v); st.append(v)
        return len(seen) == len(s.nodes) - len(but)

    def clip(s, x, y): return (min(BOX, max(-BOX, x)), min(BOX, max(-BOX, y)))

    # ---- start and search ------------------------------------------------------------------------------
    def start(s):
        """Gabriel graph of the peaks: planar, connected, few dead ends."""
        P = np.array(s.pos[:s.K])
        for i in range(s.K):
            for j in range(i + 1, s.K):
                m, q = (P[i] + P[j]) / 2, ((P[i] - P[j]) ** 2).sum() / 4; d = ((P - m) ** 2).sum(1); d[[i, j]] = 9e9
                if d.min() >= q: s.link(i, j)

    def search(s, tn, td, tc, steps, T0=.8, T1=.05, log=None):
        r = s.rng; s.tn, s.td, s.tc = tn, td, tc; s.start(); s.study(); best = None; K = s.K
        for k in range(steps):
            T = T0 * (T1 / T0) ** (k / steps); z = r.random(); q = 0
            if z < s.big:
                q = max(1e-9, z / s.big); (s.trade if q < s.mix[0] else s.join if q < s.mix[1] else s.tear if q < s.mix[2] else s.swap)(T)
            else: z = (z - s.big) / (1 - s.big)
            if q: pass
            elif z < .57:
                u = r.choice(s.nodes)
                if u >= K:
                    h = r.choice((.1, .3, .8)); x, y = s.pos[u]; s.shift(u, s.clip(x + r.gauss(0, h), y + r.gauss(0, h)), T)
            elif z < .70: s.split(T)
            elif z < .91:
                u = r.choice(s.nodes)
                if u >= K: (s.merge if len(s.adj[u]) == 2 else s.prune if len(s.adj[u]) == 1 else lambda *_: 0)(u, T)
            else: s.sprout(T)
            if k % s.every == s.every - 1:
                s.study(); a = s.rate      # a price creeps up while its target is missed, and down while it is met
                s.lam = min(60, max(3, s.lam * math.exp(a if s.cov < tn else -a * s.ease)))
                s.beta = min(5000, max(60, s.beta * math.exp(a if s.det > td else -a * s.ease)))
                s.gam = min(20, max(.5, s.gam * math.exp(a if s.bad > tc * s.L else -a * s.ease)))
                if s.cov >= tn and s.det <= td and s.bad <= tc * s.L and (best is None or s.L < best[0]): best = (s.L, s.out())
                if log and k % log == log - 1: print(f"{k+1:7} T {T:.2f} km {s.L:6.1f} near {s.cov:5.1f} det {s.det:.3f} cut {s.bad/s.L:.3f} | {s.lam:.1f} {s.beta:.0f} {s.gam:.2f} nodes {len(s.nodes)} best {best and round(best[0],1)}", flush=True)
        return best or (s.L + 1000, s.out())      # targets missed: only if nothing better turns up

    def out(s):
        at = {u: i for i, u in enumerate(s.nodes)}; order = [None] * len(s.nodes)
        for u, i in at.items(): order[i] = list(s.pos[u])
        return {"nodes": order, "links": [[at[a], at[b]] for a in s.nodes for b in s.adj[a] if a < b], "peaks": [at[i] for i in range(s.K)]}


def attempt(job):
    people, peaks, seed, steps = job
    n = Net(people, peaks, seed); L, net = n.search(*GOAL, steps); return L, seed, net


def main(src, dst):
    t0 = time.time(); city = json.load(open(src)); jobs = [(city["people"], city["peaks"], k, STEPS) for k in SEEDS]; done = []
    def save():
        done.sort(key=lambda r: r[:2]); json.dump(done[0][2], open(dst, "w"))
    try:
        with get_context("fork").Pool(2) as pool:
            for r in pool.imap(attempt, jobs):
                done.append(r); save()
                # Two rounds of two, 1.5 to 2.5 minutes each.  Only a machine too slow to fit both in 10 minutes stops here.
                if len(done) == 2 and time.time() - t0 > 270: break
    except OSError:                                    # no worker processes here: do fewer, one at a time
        for j in jobs[:2]:
            done.append(attempt(j)); save()
            if time.time() - t0 > 270: break


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
