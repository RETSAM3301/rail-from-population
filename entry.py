"""Population-only rail planner. Run as python entry.py city.json network.json."""
import json
import math
import random
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.sparse.csgraph import floyd_warshall


def ring(D):
    """A no-bridge starting tour. Cheapest insertion from each possible seed."""
    n = len(D)
    best, path = float("inf"), None
    for seed in range(n):
        route = [seed, int(D[seed].argmax())]
        free = np.ones(n, bool)
        free[route] = False
        while free.any():
            a = np.asarray(route)
            b = np.roll(a, -1)
            c = np.flatnonzero(free)
            extra = D[c, :][:, a] + D[c, :][:, b] - D[a, b]
            i, j = divmod(int(extra.argmin()), len(a))
            route.insert(j + 1, int(c[i]))
            free[c[i]] = False
        while True:
            a = np.array(route)
            b = np.roll(a, -1)
            d = D[a, b]
            delta = D[np.ix_(a, a)] + D[np.ix_(b, b)] - d[:, None] - d
            np.fill_diagonal(delta, 0.)
            i, j = sorted(divmod(int(delta.argmin()), n))
            if delta[i, j] > -1e-8:
                break
            route[i + 1:j + 1] = route[i + 1:j + 1][::-1]
        if d.sum() < best:
            best, path = d.sum(), list(zip(a, b))
    return [(int(a), int(b)) for a, b in path]


def connect(P, target):
    """Add interchanges where they save the most passenger detour per km."""
    D = cdist(P, P)
    n = len(P)
    edges = ring(D)
    G = np.zeros_like(D)
    for a, b in edges:
        G[a, b] = G[b, a] = D[a, b]
    t = floyd_warshall(G, directed=False)
    u, v = np.triu_indices(n, 1)
    # Evaluate all trips, with extra weight on trips within the denser core.
    mass = np.linspace(1.35, .65, n)
    w = mass[u] * mass[v]
    w /= w.sum()
    w /= D[u, v]
    threshold = np.quantile(D[u, v], .35)
    while (w * t[u, v]).sum() > target:
        idx = np.where((D[u, v] < threshold) & (t[u, v] > 1.02 * D[u, v]))[0]
        if not len(idx):
            break
        a, b = u[idx, None], v[idx, None]
        via = np.minimum(t[a, u] + t[b, v], t[a, v] + t[b, u]) + D[a, b]
        profit = (np.maximum(0, t[u, v] - via) * w).sum(axis=1) / D[a, b].ravel()
        k = idx[profit.argmax()]
        i, j = u[k], v[k]
        edges.append((int(i), int(j)))
        path = t[:, i, None] + t[j, :] + D[i, j]
        t = np.minimum(t, np.minimum(path, path.T))
    return edges


def improve(P, edges, target, allowance, steps=47000, seed=71422):
    """Trade ring arcs for junctions; retain two paths to the most distant ends."""
    D = cdist(P, P)
    n = len(P)
    a, b = np.triu_indices(n, 1)
    rank = np.linspace(1.30, .7, n)
    w = rank[a] * rank[b]
    w = w / w.sum() / D[a, b]
    radial = np.linalg.norm(P, axis=1)
    central = np.clip(1.8-radial/16, .35, 1.4)
    local = central[a] * central[b]
    local = local / local.sum() / D[a, b]
    candidates = [list(row[1:10].astype(int).tolist()) for row in D.argsort(axis=1)]
    pairs = [(i, j) for i in range(n) for j in candidates[i]]
    randomizer = random.Random(seed)
    graph = np.zeros_like(D)
    L = D.tolist()
    def evaluate(chosen):
        graph.fill(0.0)
        adj = [[] for _ in range(n)]
        total = 0.0
        for i, j in chosen:
            if i == j or graph[i, j]:
                return math.inf
            total += L[i][j]
            adj[i].append(j)
            adj[j].append(i)
            graph[i, j] = graph[j, i] = L[i][j]
        stamp = [0]*n
        clock = 0
        cut = 0.
        def dfs(u, dad):
            nonlocal cut, clock
            clock += 1
            low = stamp[u] = clock
            for v in adj[u]:
                if v == dad:
                    continue
                if stamp[v]:
                    if stamp[v] < low:
                        low = stamp[v]
                else:
                    sub = dfs(v, u)
                    if sub > stamp[u]:
                        cut += L[u][v]
                    if sub < low:
                        low = sub
            return low
        dfs(0, -1)
        if clock < n or cut > allowance*total:
            return math.inf
        walk = floyd_warshall(graph, directed=False)[a, b]
        stretch = max(w @ walk, local @ walk - .015)
        # Bending the routes later uses some of the saved detour margin.
        return total + 59*(stretch - target) + 670*max(0, stretch - target)
    best = current = evaluate(edges)
    record = edges
    for it in range(steps):
        trial = edges.copy()
        m = len(trial)
        k = randomizer.randrange(m)
        i, j = trial[k]
        r = randomizer.random()
        if r < .13:
            trial.pop(k)
        elif r < .23:
            trial.append(randomizer.choice(pairs))
        elif r < .67:
            if r < .45:
                i, j = j, i
            trial[k] = (i, randomizer.choice(candidates[i] if it%3 else candidates[j]))
        elif r < .89:
            h = randomizer.randrange(m)
            if h == k:
                continue
            s,t = trial[h]
            if it%2:
                s,t = t,s
            if L[i][s] + L[j][t] > L[i][j] + L[s][t] + 5:
                continue
            trial[k],trial[h] = (i,s),(j,t)
        else:
            trial[k] = randomizer.choice(pairs)
        val = evaluate(trial)
        if val == math.inf:
            continue
        temp = .015 + 2.37*(1 - it/steps)**2
        if val < current or randomizer.random() < math.exp((current-val)/temp):
            edges, current = trial, val
            if current < best:
                record, best = edges, current
    return record


def project(x, a, b):
    """Squared distance and projection parameter for every cell/segment pair."""
    vec, delta = b - a, x[:, None] - a
    norm = (vec * vec).sum(axis=1).clip(1e-12)
    s = np.einsum("ijk,jk->ij", delta, vec)
    f = np.clip(s / norm, 0, 1)
    return np.einsum("ijk,ijk->ij", delta, delta) + f * (f * norm - 2 * s), f


def curve(P, edges, people, goal):
    """Retain the links, but slide track locally to pick up nearby blocks."""
    nodes = list(P)
    x, w = people[:, :2], people[:, 2].copy()
    w /= w.sum()
    r0 = .998
    a, b = P[np.asarray(edges).T]
    cover = (project(x, a, b)[0] <= r0*r0).astype(int)
    count = cover.sum(1)
    base = np.linalg.norm(a-b, axis=1)
    cost = np.zeros_like(base)
    origins = list(range(len(edges)))
    for turn in range(6):
        quality = []
        for k in range(len(edges)):
            u,v = edges[k]
            length = np.linalg.norm(nodes[u]-nodes[v])
            if length >= .85:
                quality.append((-length, k))
        changed = False
        for _, k in sorted(quality):
            if w[count == 0].sum() < 1-goal:
                break
            src = origins[k]
            u, v = edges[k]
            p, q = nodes[u], nodes[v]
            delta = q - p
            length = np.linalg.norm(delta)
            near = np.flatnonzero(np.all((x >= np.minimum(p,q)-2.6) & (x <= np.maximum(p,q)+2.6),axis=1))
            local = x[near]
            f = ((local - p)*delta).sum(1)/length**2
            side = local - (p + f[:,None]*delta)
            d = np.linalg.norm(side,axis=1)
            ids = np.flatnonzero((f > .02) & (f < .98) & (d > r0) & (d < 2.2) & (count[near] == 0))
            if not len(ids):
                continue
            # Touch a disk, or run through several disks on the same side.
            candidates = local[ids] - .997 * side[ids]/d[ids,None]
            extra = np.linalg.norm(candidates-p,axis=1) + np.linalg.norm(candidates-q,axis=1) - length
            ok = (extra + cost[src] < .072 * base[src]) & (extra < .52)
            if not ok.any():
                continue
            candidates, extra = candidates[ok], extra[ok]
            g = np.broadcast_to(p,candidates.shape)
            h = np.broadcast_to(q,candidates.shape)
            served = (project(local,g,candidates)[0] <= r0*r0) | (project(local,candidates,h)[0] <= r0*r0)
            old = (project(local,p[None,:],q[None,:])[0].ravel() <= r0*r0)
            outside = count[near]-old
            benefit = ((served & (outside[:,None]==0))*w[near,None]).sum(0) - w[near[old & (outside==0)]].sum()
            merit = benefit/(extra+.014)
            j = int(merit.argmax())
            if merit[j] < .0014 or benefit[j] <= 0:
                continue
            z = candidates[j]
            both = project(local,np.stack((p,q)),np.stack((z,z)))[0] <= r0*r0
            count[near] = outside + both.sum(1)
            nodes.append(z)
            edges[k] = (u,len(nodes)-1)
            edges.append((len(nodes)-1,v))
            origins.append(src)
            cost[src] += extra[j]
            changed = True
        if not changed:
            break
    return np.array(nodes), edges


def serve(P, edges, people, goal, peaks):
    """Grow short branches from the current network to unserved clusters."""
    x, mass = people[:, :2], people[:, 2].copy()
    mass /= mass.sum()
    nodes = list(P)
    a, b = P[np.asarray(edges).T]
    r, f = project(x, a, b)
    best = r.argmin(axis=1)
    dist = np.sqrt(np.maximum(0, r[np.arange(len(x)), best]))
    active = dist > .999
        # Focus on the currently unserved population.
    for _ in range(1100):
        if mass[active].sum() <= 1 - goal:
            break
        idx = np.flatnonzero(active)
        rank = mass[idx] / (dist[idx] - .955)
        ids = idx[np.argsort(-rank, kind="stable")[:160]]
        e = np.array([edges[i] for i in best[ids]])
        p, q = np.asarray(nodes)[e.T]
        diff = q - p
        step = (diff * (x[ids] - p)).sum(1) / (diff * diff).sum(1).clip(1e-12)
        step = step.clip(0, 1)
        base = p + step[:, None] * diff
        dest = x[ids] + (base - x[ids]) * (.997 / dist[ids, None])
        length = np.linalg.norm(dest - base, axis=1)
        # Measure neighbouring benefits as well as the primary cell.
        near = idx[dist[idx] <= 1 + max(length)]
        d2, _ = project(x[near], base, dest)
        value = ((d2 <= .998**2) * mass[near, None]).sum(axis=0)
        win = int((value / (length + .045)).argmax())
        k = int(best[ids[win]])
        u, v = edges[k]
        if step[win] < 1.e-7:
            root = u
        elif step[win] > 1 - 1.e-7:
            root = v
        else:
            root = len(nodes)
            nodes.append(base[win])
            edges[k] = (u, root)
            edges.append((root, v))
            # Cells whose closest segment was split must follow the correct half.
            ix = np.where(active & (best == k))[0]
            best[ix[(x[ix] - nodes[root]) @ diff[win] > 0]] = len(edges) - 1
        edges.append((root, len(nodes)))
        nodes.append(dest[win])
        d = np.sqrt(np.maximum(0, d2[:, win]))
        hit = d < dist[near]
        best[near[hit]] = len(edges) - 1
        dist[near[hit]] = d[hit]
        active[near[d <= .999]] = False
        # Update distances even for unserved cells beyond the current strip.
        far = idx[dist[idx] > 1 + length[win]]
        d = np.sqrt(np.maximum(0, project(x[far], base[[win]], dest[[win]])[0].ravel()))
        hit = d < dist[far]
        best[far[hit]] = len(edges) - 1
        dist[far[hit]] = d[hit]
    return {"nodes": np.asarray(nodes).tolist(), "links": edges, "peaks": list(range(peaks))}


def smooth(net, people, goal):
    """Tauten the movable bends while keeping a track point near each served cell."""
    fixed = len(net["peaks"])
    xy = np.asarray(net["nodes"])
    a,b = np.array(net["links"]).T
    # Track that joins peaks matters for journeys as well as length. Peel off
    # the access branches, then assign a higher cost to detours on the spine.
    core = np.ones(len(a), bool)
    for _ in range(len(a)):
        degree = np.bincount(np.r_[a[core], b[core]], minlength=len(xy))
        leaves = degree == 1
        leaves[:fixed] = False
        if not leaves.any():
            break
        core &= ~(leaves[a] | leaves[b])
    cost = np.where(core,1.58,1.)
    x, mass = people[:,:2], people[:,2]
    def nearby(xy):
        # Use the same or slightly coarser spacing than a 50 m survey.
        seg = xy[b]-xy[a]
        steps = np.maximum(1,(np.linalg.norm(seg,axis=1)/.06).astype(int))
        edge = np.repeat(np.arange(len(a)),steps+1)
        start = np.cumsum(steps+1) - steps - 1
        frac = (np.arange(len(edge))-start[edge])/steps[edge]
        loc = xy[a[edge]]+frac[:,None]*seg[edge]
        r, k = cKDTree(loc).query(x)
        served = r <= .9994
        return mass[served].sum()/mass.sum(), x[served], edge[k[served]], frac[k[served],None]
    def length(xy):
        return np.linalg.norm(xy[b]-xy[a],axis=1).sum()
    def add(index, grad):
        return np.column_stack([np.bincount(index, weights=g, minlength=len(xy)) for g in grad.T])
    coverage, X, j, t = nearby(xy)
    best, saved = length(xy), xy.copy()
    for outer in range(8):
        left,right = a[j],b[j]
        def loss(z):
            xy[fixed:]=z.reshape(-1,2)
            v = xy[b]-xy[a]
            d = np.sqrt((v*v).sum(axis=1)+1.e-8)
            direction = v*(cost/d)[:,None]
            grad = add(b,direction)-add(a,direction)
            r = xy[left]*(1-t)+xy[right]*t-X
            dist = np.sqrt((r*r).sum(axis=1)+1.e-10)
            over = np.maximum(0,dist-.995)
            pull = (2*penalty*over/dist)[:,None]*r
            grad += add(left,pull*(1-t))+add(right,pull*t)
            return d@cost+penalty*(over@over), grad[fixed:].ravel()
        for penalty in (15,280,1400):
            sol = minimize(loss,xy[fixed:].ravel().copy(),jac=True,method="L-BFGS-B",
                           options={"maxiter":65,"ftol":2e-11,"maxcor":6})
            xy[fixed:]=sol.x.reshape(-1,2).clip(-30.45,30.45)
        coverage, X, j, t = nearby(xy)
        if coverage < goal-.0001:
            break
        km = length(xy)
        if km < best:
            saved,best = xy.copy(),km
    net["nodes"]=saved.tolist()
    return net


def plan(city):
    P, X = np.asarray(city["peaks"], float), np.asarray(city["people"], float)
    X = X[np.lexsort((X[:,0], -X[:,1]))]
    strength = X[cKDTree(X[:,:2]).query(P)[1],2]
    order = np.lexsort((P[:,0], P[:,1], -strength))
    P = P[order]
    residents = X[:,2].sum()/1e6
    urban = X[np.linalg.norm(X[:,:2],axis=1) < 10,2].sum()/X[:,2].sum()
    goal = np.clip(.419+.033*residents+.315*urban, .667, .751)
    # Judge concentration by where people live relative to the candidate stops.
    # When nearly everyone lives near a peak, the real network may already
    # serve a high share. Avoid long access branches in scattered suburbs.
    fraction = X[:,2] / X[:,2].sum()
    near_stops = fraction[cKDTree(P).query(X[:,:2])[0] <= 2].sum()
    dense = fraction[X[:,2] >= 2500].sum()
    goal = min(.928, max(near_stops + .032, min(goal, .556 + .27*dense)))
    target = float(np.clip(1.508 - residents*.023, 1.324, 1.446))
    bridges = float(np.clip(.39 - residents*.081, .029, .20))
    original = connect(P, target)
    best = math.inf
    for seed in (71422, 345, 91279, 3171, 229901, 427):
        links = improve(P, original, target, bridges, seed=seed)
        nodes, links = curve(P, links.copy(), X, goal)
        design = serve(nodes, links, X, goal, len(P))
        xy = np.array(design["nodes"])
        a, b = np.array(design["links"]).T
        track = np.linalg.norm(xy[a]-xy[b],axis=1).sum()
        if track < best:
            best, result = track, design
    result = smooth(result, X, goal)
    result["peaks"] = np.argsort(order).tolist()
    return result


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as f:
        result = plan(json.load(f))
    with open(sys.argv[2], "w", encoding="utf8") as f:
        json.dump(result, f)
