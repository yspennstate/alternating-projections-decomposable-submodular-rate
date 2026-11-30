"""Douglas-Rachford on the path instance with the true projection onto B (edge clipping), not the linear Phi.
Checks Section 5: from random w0 with ||w0|| <= sqrt2 the error ||w_j - w_inf|| decays at rate sqrt(rho_{N,R}),
rho = 1 - (1 - cos(pi/N))/R, and the shadow P_A w_j tends to 0."""
import numpy as np

rng = np.random.default_rng(20261130)


def matchings(N):
    M1 = [(i, i + 1) for i in range(0, N - 1, 2)]
    M2 = [(i, i + 1) for i in range(1, N - 1, 2)]
    return M1, M2


def proj_box(z, M):
    out = np.zeros_like(z)
    for i, j in M:
        t = np.clip((z[i] - z[j]) / 2.0, -1.0, 1.0)
        out[i] += t
        out[j] -= t
    return out


def P_B(w, N, R, M1, M2):
    x = w.reshape(R, N)
    y = np.zeros_like(x)
    y[0] = proj_box(x[0], M1)
    y[1] = proj_box(x[1], M2)
    return y.reshape(-1)


def P_A(w, N, R):
    x = w.reshape(R, N)
    return (x - x.mean(axis=0, keepdims=True)).reshape(-1)


def run(N, R, w0, iters):
    M1, M2 = matchings(N)
    w = w0.copy()
    hist = [w.copy()]
    clipped = False
    for _ in range(iters):
        a = 2 * P_A(w, N, R) - w
        pb = P_B(a, N, R, M1, M2)
        x = a.reshape(R, N)
        for M, r in ((M1, 0), (M2, 1)):
            for i, j in M:
                if abs((x[r][i] - x[r][j]) / 2.0) > 1.0:
                    clipped = True
        b = 2 * pb - a
        w = 0.5 * (w + b)
        hist.append(w.copy())
    return np.array(hist), clipped


worst = 0.0
fails = 0
cases = 0
for N in range(3, 13):
    for R in (2, 3, 4):
        rho = 1 - (1 - np.cos(np.pi / N)) / R
        target = np.sqrt(rho)
        for trial in range(20):
            w0 = rng.standard_normal(R * N)
            w0 *= np.sqrt(2) * rng.uniform(0.2, 1.0) / np.linalg.norm(w0)
            iters = int(40 / (1 - target)) + 50
            H, clipped = run(N, R, w0, iters)
            winf = H[-1]
            err = np.linalg.norm(H - winf, axis=1)
            # rate from a late window, well above round-off
            j1 = int(5 / (1 - target))
            j2 = int(15 / (1 - target))
            if err[j2] < 1e-12 or err[j1] < 1e-12:
                rate = float('nan')
            else:
                rate = (err[j2] / err[j1]) ** (1.0 / (j2 - j1))
            shadow = np.linalg.norm(P_A(winf, N, R))
            cases += 1
            dev = abs(rate - target)
            worst = max(worst, dev if dev == dev else 0)
            if clipped or not (dev < 2e-3) or shadow > 1e-8:
                fails += 1
                print('FAIL N=%d R=%d rate=%.6f target=%.6f shadow=%.2e clipped=%s' % (N, R, rate, target, shadow, clipped))
print('cases', cases, 'fails', fails, 'max |rate - sqrt(rho)| %.2e' % worst)

# control: the same code must reject a wrong target (cos(2pi/N) instead of cos(pi/N))
N, R = 8, 2
w0 = rng.standard_normal(R * N); w0 *= 1.2 / np.linalg.norm(w0)
H, _ = run(N, R, w0, 3000)
err = np.linalg.norm(H - H[-1], axis=1)
rate = (err[1500] / err[600]) ** (1 / 900)
wrong = np.sqrt(1 - (1 - np.cos(2 * np.pi / N)) / R)
print('control N=8 R=2 rate %.6f sqrt(rho) %.6f wrong %.6f -> distinguishes: %s' % (
    rate, np.sqrt(1 - (1 - np.cos(np.pi / N)) / R), wrong, abs(rate - wrong) > 1e-2))
