"""Exact power of the preregistered primary test: one-sided exact McNemar on paired success (new adapter vs GRPO ckpt-50), plus the correct-when-finished gate.
Model: per seed, (ckpt-50 ok, new ok) ~ 2x2 with marginals p0 (ckpt-50 success) and p1 = p0 + delta and phi correlation (phi = 0.42 observed between base and ckpt-50 on
400000-400099; a continuation of ckpt-50 should be MORE correlated with it, so 0.3 is the pessimistic and 0.55 the plausible row). Reject when P(X >= x | D, 0.5) <= alpha,
X = new-only discordant pairs among D. Pure stdlib, $0.   python3 prereg_power.py [out.json]"""
import json, math, sys
from math import comb


def cells(p0, p1, phi):
    p11 = p0 * p1 + phi * math.sqrt(p0 * (1 - p0) * p1 * (1 - p1))
    p11 = min(p11, p0, p1)
    return p11, p1 - p11, p0 - p11, 1 - p0 - p1 + p11   # both, new-only, old-only, neither


def crit(D, alpha):
    """smallest x with P(Bin(D,.5) >= x) <= alpha (reject when new-only >= x); D+1 if none."""
    tail = 0.0
    for x in range(D, -1, -1):
        tail += comb(D, x) / 2 ** D
        if tail > alpha:
            return x + 1
    return 0


def power(n, p0, delta, phi, alpha):
    p1 = p0 + delta
    both, newo, oldo, nei = cells(p0, p1, phi)
    if min(both, newo, oldo, nei) < -1e-12:
        return None
    q = newo + oldo
    pw = 0.0
    for D in range(0, n + 1):
        pD = comb(n, D) * q ** D * (1 - q) ** (n - D)
        if pD < 1e-14 or D == 0:
            continue
        x = crit(D, alpha); r = newo / q
        pw += pD * sum(comb(D, k) * r ** k * (1 - r) ** (D - k) for k in range(x, D + 1))
    return pw


def type1(n, p0, phi, alpha):
    return power(n, p0, 0.0, phi, alpha)


def cwf_pass(F, c_true, thr=0.76):
    """P(ok/F >= thr) with ok ~ Bin(F, c_true)."""
    need = math.ceil(thr * F - 1e-12)
    return sum(comb(F, k) * c_true ** k * (1 - c_true) ** (F - k) for k in range(need, F + 1))


def main(argv=None):
    out = {"model": __doc__.split("\n")[0], "alpha_one_sided": 0.05, "p0_ckpt50_success": 0.35, "table": {}, "type1": {}, "cwf_gate": {}}
    for n in (100, 150, 200, 300):
        for phi in (0.3, 0.42, 0.55):
            out["type1"][f"n{n}_phi{phi}"] = round(type1(n, 0.35, phi, 0.05), 4)
            for d in (0.03, 0.05, 0.08, 0.10, 0.15, 0.20):
                out["table"][f"n{n}_phi{phi}_delta{int(d*100)}pp"] = round(power(n, 0.35, d, phi, 0.05), 3)
    for alpha in (0.025,):
        for n in (100, 200):
            for d in (0.05, 0.10, 0.15):
                out["table"][f"n{n}_phi0.55_delta{int(d*100)}pp_alpha{alpha}"] = round(power(n, 0.35, d, 0.55, alpha), 3)
    for F in (40, 50, 60, 80, 100, 120):
        for c in (0.70, 0.76, 0.80, 0.85):
            out["cwf_gate"][f"finished{F}_true_cwf{c}"] = round(cwf_pass(F, c), 3)
    # joint primary gate at n=200 (finished ~ 100 when finish ~ 50%): success test power x cwf pass (approximation: independence; both are driven by the same samples, the true joint is positively
    # dependent when success rises through more finished-and-correct samples, so the product is mildly conservative for real improvements)
    out["joint_n200_phi0.55"] = {}
    for d in (0.05, 0.10, 0.15):
        for F, c in ((100, 0.76), (100, 0.80), (100, 0.85), (120, 0.80)):
            out["joint_n200_phi0.55"][f"delta{int(d*100)}pp_finished{F}_true_cwf{c}"] = round(power(200, 0.35, d, 0.55, 0.05) * cwf_pass(F, c), 3)
    if len(argv or sys.argv) > 1:
        json.dump(out, open((argv or sys.argv)[1], "w"), indent=1)
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps(o, indent=1))
