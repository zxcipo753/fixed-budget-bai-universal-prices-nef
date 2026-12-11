"""Certificates and independent finite checks for "Universal Prices in Fixed-Budget Best-Arm Identification: Gaussian, Hyperbolic-Secant, and Tweedie Natural Exponential Families". Python 3.8+."""

import ast
import itertools
import json
import math
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple
from pathlib import Path


Q = Fraction
D = Decimal
getcontext().prec = 72
getcontext().Emax = 10**12
getcontext().Emin = -(10**12)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def dec(value):
    if isinstance(value, Fraction):
        return D(value.numerator) / D(value.denominator)
    return D(value)


def near(x, y, tolerance, label):
    check(abs(x - y) <= tolerance * max(abs(x), abs(y), 1), label)


def ceil_grid(x, scale=10**9):
    return Q(-((-x.numerator * scale) // x.denominator), scale)


def root_box(n, scale=10**8):
    lo = Q(math.isqrt(n * scale**2), scale)
    hi = lo + Q(1, scale)
    check(lo * lo <= n < hi * hi, 'integer square-root enclosure')
    return lo, hi


def gaussian_width():
    """Rational upper sums over all real rho >= 1 and every integer K."""
    tail = Q(1, 64)
    large = sum(1 / (n * (2 + root_box(n)[0])**2) for n in range(2, 65)) + tail
    check(large < Q(176, 1000), 'width, rho >= 2')
    worst = Q(0)
    for k in range(64):
        lo, hi = 1 + Q(k, 64), 1 + Q(k + 1, 64)
        upper = ceil_grid(2 * (hi**2 + 1) / (hi + 1)**2)
        width = Q(0)
        for n in range(2, 65):
            a, b = root_box(n)
            c_lo, c_hi = (lo + a)**2, (hi + b)**2
            increment = 1 / (n * c_lo) - lo**2 / (c_hi * (c_hi * upper - 1))
            check(increment > 0, 'width bound on a partial sum')
            width = ceil_grid(width + increment)
            upper = ceil_grid(upper + (hi**2 + Q(1, n)) / (hi + a)**2)
        worst = max(worst, width + tail)
    check(worst < Q(1991, 10000), 'width on the full compact interval')
    return {'compact_upper': str(worst), 'rho_ge_2_upper': str(ceil_grid(large))}


def gauss_leq(value, n, rho):
    """Exact comparison of a rational to A_n(rho), allowing irrational sqrt(n)."""
    residual = rho**2 + Q(1, n) - value * (rho**2 + n)
    return residual >= 0 and residual**2 >= 4 * rho**2 * n * value**2


def gaussian_cone(gaps, sigmas):
    # Order all breakpoints and solve the derivative on each active suffix.
    ordered = sorted(zip(gaps, sigmas[1:]), reverse=True)
    weighted_gap, precision = Q(0), 1 / sigmas[0]**2
    for index, (gap, sigma) in enumerate(ordered):
        weighted_gap += gap / sigma**2
        precision += 1 / sigma**2
        r = weighted_gap / precision
        if index + 1 == len(ordered) or r >= ordered[index + 1][0]:
            return (r**2 / sigmas[0]**2 + sum(max(g - r, 0)**2 / s**2
                    for g, s in ordered)) / 2
    raise RuntimeError('Gaussian projection failed')


def gaussian_rate(gaps, sigmas, weights):
    return min(g**2 / (2 * (sigmas[0]**2 / weights[0] + s**2 / w))
               for g, s, w in zip(gaps, sigmas[1:], weights[1:]))


def gaussian_oracle_box(gaps, sigmas):
    if len(gaps) == 1:
        rate = gaps[0]**2 / (2 * sum(sigmas)**2)
        return rate, rate
    variance, others = sigmas[0]**2, [s**2 for s in sigmas[1:]]
    amounts = [gap**2 / 2 for gap in gaps]

    def ratios(x):
        return [s * x / (a - variance * x) for s, a in zip(others, amounts)]

    def condition(x):
        return sum(variance * r**2 / s for r, s in zip(ratios(x), others)) - 1
    low, high = bisect_increasing(condition, Q(0), min(amounts) / variance, 70)
    rs = ratios((low + high) / 2)
    v = 1 / (1 + sum(rs))
    lower = gaussian_rate(gaps, sigmas, [v] + [v * r for r in rs])
    costs = []
    for gap, s, r in zip(gaps, others, rs):
        m = -gap * r * variance / (s + r * variance)
        costs.append((m**2 / (2 * variance), (gap + m)**2 / (2 * s)))
    upper = max(1, sum(a / b for a, b in costs)) / sum(1 / b for a, b in costs)
    check(lower <= upper <= (1 + Q(1, 10**14)) * lower, 'rational Gaussian oracle bracket')
    return lower, upper


def gaussian_checks():
    count = 0
    for n in (1, 2, 3, 4, 7, 9):
        for r in (Q(1), Q(5, 4), Q(2), Q(8)):
            for k in range(11):
                gaps = [Q(1 + (i * (k + 1) + k) % 13, 4) for i in range(n)]
                sigmas = [1 + (r - 1) * Q((i + 3 * k) % 5, 4) for i in range(n + 1)]
                w = [Q(1 + (k * i + 3 * i + 2) % 9) for i in range(n + 1)]
                weights = [x / sum(w) for x in w]
                ratio = gaussian_rate(gaps, sigmas, weights) / gaussian_cone(gaps, sigmas)
                check(gauss_leq(ratio, n, r), 'heteroskedastic unequal-gap inequality')
                lower, upper = gaussian_oracle_box(gaps, sigmas)
                check(gauss_leq(upper / gaussian_cone(gaps, sigmas), n, r),
                      'unrestricted optimization over weights for heterogeneous instance')
                zeta = [1 + x for x in gaps]
                h = [(s / sigmas[0])**2 for s in sigmas[1:]]
                rel = [c / (t**2 - 1) for t, c in zip(zeta, h)]
                norm = 1 + sum(rel)
                ww = [1 / norm] + [a / norm for a in rel]
                dd = [sigmas[0] * t for t in zeta]
                check(gaussian_rate(dd, sigmas, ww) == 1 / (2 * norm), 'reciprocal factor')
                check(gauss_leq(1 / (2 * norm * gaussian_cone(dd, sigmas)), n, r),
                      'weighted reciprocal-truncated product')
                count += 1
            if math.isqrt(n)**2 == n:
                v = r / (r + math.isqrt(n))
                weights = [v] + [(1 - v) / n] * n
                sigmas = [r] + [Q(1)] * n
                gaps = [Q(1)] * n
                ratio = gaussian_rate(gaps, sigmas, weights) / gaussian_cone(gaps, sigmas)
                check(ratio == (r**2 + Q(1, n)) / (r + math.isqrt(n))**2, 'attaining geometry')
                if n == 1:
                    check(gaussian_rate(gaps, sigmas[::-1], weights[::-1]) ==
                          gaussian_rate(gaps, sigmas, weights), 'two-arm endpoint reversal')
    for rho in map(D, ('1', '1.01', '1.25', '2', '5.75', '100', '1000000')):
        prev = (rho**2 + 1) / (rho + 1)**2
        c = u = 2 * prev
        for n in range(2, 401):
            cn = (rho + D(n).sqrt())**2
            a = (rho**2 + 1 / D(n)) / cn
            move = rho**2 * c / (cn * c - 1)
            near(cn * c * move / (rho**2 * c + move), D(1), D('1e-68'), 'translation optimizer')
            near(a - move, 1 / (n * cn) - rho**2 / (cn * (cn * c - 1)),
                 D('1e-68'), 'width increment')
            c, u = c + move, u + a
            check(prev > a and 0 < u - c < D('0.2'), 'recursion or stage monotonicity')
            prev = a
        if rho >= 10**6:
            check(c / 401 > D('0.9999'), 'high-rho Gaussian interpolation')
        if rho <= 6:
            n = D(10)**12
            a = (rho**2 + 1 / n) / (rho + n.sqrt())**2
            check(abs(n * a / rho**2 - 1) < D('0.00002'), 'logarithmic Gaussian coefficient')
    return count


def variance_jumps():
    results = {}
    for arms in (2, 3, 8, 16):
        for scale in (1000, 10**6):
            base = [0, -1] + [-scale**5] * (arms - 2)
            total = D(0)
            for i in range(arms):
                move, sd = (-scale**3, scale) if i == 0 else (scale**14, scale**6)
                means = base.copy()
                means[i] = move
                best = means.index(max(means))
                order = [best] + [k for k in range(arms) if k != best]
                sigmas = [Q(sd if k == i else 1) for k in order]
                weights = [1 - Q(arms - 1, scale) if k == i else Q(1, scale) for k in order]
                gaps = [Q(means[best] - means[k]) for k in order[1:]]
                feasible = gaussian_rate(gaps, sigmas, weights)
                kd = (dec(Q((move - base[i])**2 + 1, sd**2)) - 1 + 2 * D(sd).ln()) / 2
                total += dec(feasible) / kd
            check(total > arms * (1 - D(3 * arms) / scale), 'unrestricted Gaussian witness')
            if scale == 10**6:
                results[str(arms)] = str(total.quantize(D('0.000001')))
    return results


def projection(gaps):
    ordered = sorted(gaps, reverse=True)
    total = 0
    for count, distance in enumerate(ordered, 1):
        total += distance
        z = total / (count + 1)
        if count == len(ordered) or z >= ordered[count]:
            return z
    raise RuntimeError('empty natural projection')


def integrate_affine(kernel, knots, segments):
    # All kinks are included. Trapezoid integration is exact on each interval.
    points = sorted(set(knots) | {a for a, b, h in segments} | {b for a, b, h in segments})
    value = Q(0)
    for a, b in zip(points, points[1:]):
        midpoint = (a + b) / 2
        h = next(height for start, stop, height in segments if start <= midpoint <= stop)
        value += h * (b - a) * (kernel(a) + kernel(b)) / 2
    return value


def exact_cone(gaps, segments):
    def cone(s):
        return min(s, sum(max(t - s, 0) for t in gaps))
    return integrate_affine(cone, list(gaps) + [projection(gaps)], segments)


def exact_pair(t, v, w, segments):
    return integrate_affine(lambda s: min(v * s, w * max(t - s, 0)), [t, w * t / (v + w)], segments)


def kernel_checks():
    count = 0
    for n in (1, 2, 3, 4, 7):
        for k in range(1, 9):
            gaps = [Q(1 + (i * (k + 1) + k) % 11, 5) for i in range(n)]
            end = max(gaps)
            cuts = [end * i / 4 for i in range(5)]
            for levels in ((1, 1, 1, 1), (1, 1, 3, 19), (7, 1, 5, 2), (29, 4, 3, 1)):
                segments = list(zip(cuts, cuts[1:], map(Q, levels)))
                cone = exact_cone(gaps, segments)
                pair2 = exact_pair(min(gaps), Q(1), Q(1), segments)
                if sorted(levels) == list(levels):
                    check(cone >= Q(2 * n, n + 1) * pair2, 'exact monotone cone growth')
                kappa = max(Q(levels[i], levels[j]) for i in range(4) for j in range(i, 4))
                for mass in (([1] + [3] * n), ([8] + [1] * n),
                             [1 + (i * k + 3) % 7 for i in range(n + 1)]):
                    v, *weights = [Q(x, sum(mass)) for x in mass]
                    pairs = [exact_pair(t, v, w, segments) for t, w in zip(gaps, weights)]
                    ratio = min(pairs) / cone
                    harmonic = 1 / sum(1 / w for w in weights)
                    if v >= harmonic:
                        t = Q(n + 1, n) * projection(gaps)
                        equal = exact_pair(t, v, (1 - v) / n, segments) / exact_cone([t] * n, segments)
                        check(ratio <= equal, 'equal-gap reduction at a fixed projection')
                    else:
                        check(ratio <= Q(1, n**2), 'small best weight')
                    if n >= 2:
                        check(gauss_leq(ratio / kappa, n, Q(1)), 'one-sided curvature ratio')
                    count += 1
                if levels == (29, 4, 3, 1):
                    for t in gaps:
                        robust = exact_pair(t, Q(3, 4), Q(1, 4), segments)
                        for v in (Q(1, 9), Q(1, 2), Q(2, 3), Q(5, 6), Q(15, 16)):
                            check(robust >= Q(3, 4) * exact_pair(t, v, 1 - v, segments),
                                  'single-baseline ceiling')
    return count


def small_atan(x):
    square, term, total, n = -x * x, x, x, 1
    while abs(term) > D('1e-75'):
        term *= square
        n += 2
        total += term / n
    return total


PI = 16 * small_atan(D(1) / 5) - 4 * small_atan(D(1) / 239)


def atan(x):
    if x < 0:
        return -atan(-x)
    if x > 1:
        return PI / 2 - atan(1 / x)
    if x > D('0.5'):
        return PI / 4 + small_atan((x - 1) / (x + 1))
    return small_atan(x)


def kl_mean(family, x, y):
    if family == 'Bernoulli':
        return x * (x / y).ln() + (1 - x) * ((1 - x) / (1 - y)).ln()
    if family == 'Poisson':
        return x * (x / y).ln() + y - x
    if family == 'NB(3)':
        return x * (x / y).ln() - (3 + x) * ((3 + x) / (3 + y)).ln()
    if family == 'Gamma(2)':
        return 2 * (x / y - 1 - (x / y).ln())
    if family == 'GHS':
        return ((1 + y * y) / (1 + x * x)).ln() / 2 - x * (atan(y) - atan(x))
    p = dec(family)
    return ((y**(2 - p) - x**(2 - p)) / (2 - p)
            - x * (y**(1 - p) - x**(1 - p)) / (1 - p))


def collapse_checks():
    families = ['Bernoulli', 'Poisson', 'NB(3)', 'Gamma(2)', 'GHS', Q(5, 4), Q(3, 2), Q(7, 4)]
    results = {}
    for family in families:
        lower = D(0)
        for size in (10**4, 10**6, 10**8):
            scale = D(size)
            if family in ('Gamma(2)', 'GHS'):
                a = D(1 if family == 'Gamma(2)' else 0)
                b, m = scale.exp(), scale**2
            else:
                a = (-scale).exp()
                b = D('0.5') if family == 'Bernoulli' else D(1)
                if isinstance(family, str):
                    m = 1 / scale.sqrt()
                else:
                    a = D(10)**(-{10**4: 36, 10**6: 64, 10**8: 96}[size])
                    m = a**((dec(family) - 1) / 2)
            cost = kl_mean(family, a, b)
            top = kl_mean(family, m, b)
            challenger = kl_mean(family, m, a)
            w = cost / challenger
            # Feasible allocation at eight arms; meeting on either side of m is covered.
            witness = min((1 - 7 * w) * top, w * challenger) / cost
            check(0 < top <= cost * (1 + D('1e-65')) and challenger > 7 * cost,
                  'boundary split for ' + str(family))
            check(witness >= lower - D('1e-65'), 'boundary approach ' + str(family))
            lower = witness
        check(lower > D('0.997'), 'eight-arm linear-collapse witness ' + str(family))
        check(D('0.124') / lower < D(1) / 8, 'a nontrivial negative-dominance witness')
        results[str(family)] = str(lower.quantize(D('0.000000001')))
    # An actual low-tail pair and a distinct distant spectator for the GHS construction.
    u = D(10)**4
    r, outside = u.exp(), (u**2).exp()
    m, w = -(u**2), 1 / u.sqrt()
    # Weight w on best (-1) and on the spectator (-outside); remainder on tail arm (-r).
    top = w * kl_mean('GHS', m, -D(1))
    first = min(top, (1 - 2 * w) * kl_mean('GHS', m, -r))
    second = min(top, w * kl_mean('GHS', m, -outside))
    check(min(first, second) / kl_mean('GHS', D(0), -r) > D('0.978'), 'two-tailed GHS')
    return results


def model_edges():
    for a, b in [(D('0.02'), D('0.91')), (D('0.7'), D('0.22'))]:
        near(kl_mean('Bernoulli', a, b), kl_mean('Bernoulli', 1 - a, 1 - b),
             D('1e-68'), 'Bernoulli reflection')
        near(kl_mean('GHS', a, -b), kl_mean('GHS', -a, b), D('1e-68'), 'GHS reflection')
    for x, y in ((D('0.02'), D(3)), (D(4), D('0.3'))):
        fisher_poisson = 2 * (x.sqrt() - y.sqrt())**2
        fisher_gamma = (x / y).ln()**2  # shape two
        sign = 1 if x > y else -1
        check(sign * (kl_mean('Poisson', x, y) - fisher_poisson) > 0, 'Poisson Fisher sign')
        check(sign * (kl_mean('Gamma(2)', x, y) - fisher_gamma) > 0, 'gamma Fisher sign')
    a, m, b = D('0.1'), D('0.3'), D('0.7')
    maps = [('Poisson', lambda u: u.ln()), ('GHS', atan),
            ('NB(3)', lambda u: (u / (u + 3)).ln()),
            ('Bernoulli', lambda u: (u / (1 - u)).ln()),
            ('Gamma(2)', lambda u: -2 / u)]
    for family, eta in maps:
        loss = kl_mean(family, a, b) - kl_mean(family, m, b)
        split = kl_mean(family, a, m) + (m - a) * (eta(b) - eta(m))
        near(loss, split, D('1e-68'), 'boundary integral identity')
    for s in map(D, ('0.125', '1', '4')):
        for t in map(D, ('0.125', '1', '4')):
            u, v = D(5), D(-3)
            direct = (s / t).ln() + (t**2 + (v - u)**2) / (2 * s**2) - D('0.5')
            delta = direct - (v - u)**2 / (2 * s**2)
            check((t == s and delta == 0) or (t != s and delta > 0), 'variance profiling')
    # In the two-law counterexample all strict alternatives pay an infinite
    # KL, while the closed-pair cost and the randomized-tie empirical rate are finite.
    p = Q(3, 8)
    laws = [(Q(1), Q(0)), (1 - p, p)]
    for arms in (2, 3, 7):
        base = [1] + [0] * (arms - 1)
        for new_best in range(1, arms):
            alt = [int(i == new_best) for i in range(arms)]
            check(any(laws[a][y] > 0 and laws[b][y] == 0 for a, b in zip(alt, base)
                      for y in (0, 1)), 'strict-alternative support mismatch')
        empirical = Q(arms - 1, arms) * (1 - p)**15
        near(-dec(empirical).ln() / (15 * arms),
             -dec(1 - p).ln() / arms - dec(Q(arms - 1, arms)).ln() / (15 * arms),
             D('1e-68'), 'random tie empirical rate')
    return 'reflections, Fisher signs, variance profiling, discrete strict alternatives'


def bisect_increasing(function, left, right, steps):
    for _ in range(steps):
        mid = (left + right) / 2
        if function(mid) < 0:
            left = mid
        else:
            right = mid
    return left, right


def rational_box(function, start=1, steps=115):
    lo, hi = Q(start), Q(2 * start)
    while function(hi) < 0:
        hi *= 2
    check(function(lo) <= 0 <= function(hi), 'algebraic root bracket')
    return bisect_increasing(function, lo, hi, steps)


@lru_cache(maxsize=None)
def power_constants(p, n):
    # e=a/b, t=Z^(1/b); the exact extremum is an isolated algebraic root.
    e = 1 / (p - 1)
    a, b = e.numerator, e.denominator
    poly = lambda t: (b - a) * t**b - b * t**(b - a) - a * (n - 1)
    t0, t1 = rational_box(poly)
    l0, l1 = 1 / t1**(b - a), 1 / t0**(b - a)
    target = Q(n + 1, n)**a
    r0, r1 = rational_box(lambda x: x**b - target, steps=145 if n < 10**15 else 420)
    b0, b1 = n / e * (r0 - 1), n / e * (r1 - 1)
    check(0 < l0 <= l1 < 1 and 0 < b0 <= b1, 'positive Tweedie enclosures')
    return (l0, l1), (b0, b1)


def decimal_max(function, steps=153):
    lo, hi = D(0), D(1)
    for _ in range(steps):
        a = (2 * lo + hi) / 3
        b = (lo + 2 * hi) / 3
        if function(a) < function(b):
            lo = a
        else:
            hi = b
    return function((lo + hi) / 2)


def lagrange_value(e, n, terms):
    d = 1 - e
    if n == 1:
        return dec(d)**dec(d / e)
    a = dec(e * (n - 1) / d)
    t = a**(-dec(e)) / dec(d)
    total, t_power = D(1), D(1)
    for m in range(1, terms + 1):
        top = d * (m - 1) - 1
        binomial = Q(1)
        for k in range(1, m):
            binomial *= (top + 1 - k) / k
        t_power *= t
        total -= dec(d * binomial / m) * t_power
    return a**(-dec(d)) * total


def tweedie_checks():
    results = {}
    for p in (Q(9, 4), Q(5, 2), Q(3), Q(4), Q(6)):
        e = 1 / (p - 1)
        d = 1 - e
        pe, de, dd = dec(p), dec(e), dec(d)
        limit = 1 / ((pe - 1) * (pe - 2))
        for n in (1, 2, 4, 9, 19):
            (l0, l1), (b0, b1) = power_constants(p, n)
            mid = (dec(l0) + dec(l1)) / 2
            bmid = (dec(b0) + dec(b1)) / 2
            # Independently maximize the natural Jensen gap in the original weights.
            def normalized(v):
                w = (1 - v) / n
                return ((v + w)**de * w**dd - w) / de
            near(decimal_max(normalized), mid, D('1e-30'), 'boundary oracle maximum')
            near(((n + D(1))**de * D(n)**dd - n) / de, bmid, D('1e-32'), 'boundary cone')
            if p == 3:
                near(mid, 1 / (1 + D(n).sqrt()), D('1e-32'), 'inverse-Gaussian radical')
            if n in (1, 2, 9):
                tolerance = D('0.002') if n == 2 else D('1e-18')
                near(mid, lagrange_value(e, n, 120), tolerance, 'generalized-binomial evaluation')
            check(dec(l1 / b0) <= (4 * (pe - 2) / (n + 1))**dd, 'finite power-law envelope')
            z = mid**(-1 / dd)
            v = (z - 1) / (z + n - 1)
            w = (1 - v) / n
            r = D(10)**160
            # Verify a finite mean via the KL projection instead of using its boundary cumulant.
            meeting = ((v * r**(1 - pe) + w) / (v + w))**(-de)
            rate = v * kl_mean(p, meeting, r) + w * kl_mean(p, meeting, D(1))
            near(rate / limit, mid, D('1e-32'), 'finite-to-infinite Tweedie oracle')
            near(kl_mean(p, D(1), r), limit, D('1e-32'), 'finite KL limit')
        huge = 10**70
        (l0, l1), _ = power_constants(p, huge)
        scaled = dec(l0) * D(huge)**dd
        # Independent isolation of c_-^b=(p-2)^(b-a), where e=a/b.
        target = (p - 2)**(d.numerator)
        power = d.denominator
        f = lambda t: t**power - target
        lo, hi = bisect_increasing(f, Q(0), max(Q(1), p), 120)
        cminus = (dec(lo) + dec(hi)) / 2
        near(scaled, cminus, D('2e-12'), 'lower asymptotic coefficient')
        cplus = cminus / de
        near(cplus, (pe - 1) * (pe - 2)**dd, D('1e-32'), 'integrated upper coefficient')
        for xs in ([D(1)] * 7, [D(10), D(3), D(2), D(1), D('0.01')]):
            masses = [x**(pe - 1) for x in xs]
            total = sum(masses)
            terms = [(y / (total - y))**dd for y in masses[1:]]
            check(sum(terms) <= D(len(xs) - 1)**de + dd * D(2)**(dd + 1),
                  'hierarchical single-lift ceiling')
            v = de
            for y in masses[1:]:
                w = dd * y / total
                check((v + w)**de * w**dd - w <= v**de * w**dd, 'boundary pair power envelope')
        results[str(p)] = [str(x.quantize(D('0.00000001'))) for x in (cminus, cplus)]
    return results


class Family:
    def __init__(self, cumulant, mean):
        self.cumulant, self.mean = cumulant, mean

    def kl(self, tilt, source):
        return self.cumulant(source) - self.cumulant(tilt) - self.mean(tilt) * (source - tilt)


def power_family(p):
    if p == 2:
        return Family(lambda t: -math.log(-t), lambda t: -1 / t)
    def mean(t):
        return ((1 - p) * t)**(1 / (1 - p))
    return Family(lambda t: mean(t)**(2 - p) / (2 - p), mean)


def candidate_ratios(family, best, others):
    """Numerical search only; the rational certificates below check its candidates."""
    def costs(t, k):
        m = (1 - k) * best + k * t
        return family.kl(m, best), family.kl(m, t)

    def inverse(t, x):
        def equation(k):
            a, b = costs(t, k)
            return a + k / (1 - k) * b - x
        low, high = bisect_increasing(equation, 0., 1., 42)
        k = (low + high) / 2
        return (k / (1 - k),) + costs(t, k)

    def balance(x):
        values = [inverse(t, x) for t in others]
        return sum(a / b for r, a, b in values) - 1

    left, right = bisect_increasing(balance, 0., min(family.kl(t, best) for t in others), 40)
    rows = [inverse(t, (left + right) / 2) for t in others]
    v = 1 / (1 + sum(r for r, a, b in rows))
    lower = min(v * (a + r * b) for r, a, b in rows)
    # Fix each meeting point and average the resulting linear costs with pi_i proportional to 1/b_i.
    # The maximum coefficient bounds the oracle from above over the entire simplex.
    upper = max(1., sum(a / b for r, a, b in rows)) / sum(1 / b for r, a, b in rows)
    check(lower > 0 and abs(upper - lower) < 2e-7 * lower, 'direct oracle primal/dual agreement')
    return [Q(r).limit_denominator(10**7) for r, a, b in rows]


class Box(NamedTuple):
    lo: Fraction
    hi: Fraction

    def scaled(self, weight):
        a, b = self.lo * weight, self.hi * weight
        return Box(min(a, b), max(a, b))

    def plus(self, other):
        return Box(self.lo + other.lo, self.hi + other.hi)

    def minus(self, other):
        return self.plus(other.scaled(-1))


def const(x):
    return Box(Q(x), Q(x))


GRID = 2**112


def outward(lo, hi):
    return Box(Q((lo * GRID).__floor__(), GRID), ceil_grid(hi, GRID))


@lru_cache(maxsize=None)
def exp_box(x):
    if x < 0:
        pos = exp_box(-x)
        return outward(1 / pos.hi, 1 / pos.lo)
    term = total = Q(1)
    for k in range(1, 49):
        term *= x / k
        total += term
    check(x < 50, 'exponential remainder needs more terms')
    tail = term * x / 49 / (1 - x / 50)
    return outward(total, total + tail)


@lru_cache(maxsize=None)
def log_mantissa(x):
    check(1 <= x <= 2, 'logarithm mantissa outside [1,2]')
    z = (x - 1) / (x + 1)
    power, total = z, Q(0)
    for k in range(36):
        total += power / (2 * k + 1)
        power *= z**2
    tail = power / (73 * (1 - z**2))
    return outward(2 * total, 2 * (total + tail))


@lru_cache(maxsize=None)
def log_exact(x):
    check(x > 0, 'logarithm needs a positive number')
    shift = 0
    while x < 1:
        x *= 2
        shift -= 1
    while x > 2:
        x /= 2
        shift += 1
    return log_mantissa(x).plus(log_mantissa(Q(2)).scaled(shift))


def power_box(base, power):
    check(base > 0, 'positive base needed for real power')
    a, b = power.numerator, power.denominator
    target = base**a * GRID**b
    lo, hi = 0, 1
    while hi**b <= target:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**b <= target:
            lo = mid
        else:
            hi = mid
    return Box(Q(lo, GRID), Q(hi, GRID))


@lru_cache(maxsize=None)
def exact_nef(key, theta):
    if key == 'Poisson':
        return exp_box(theta), exp_box(theta)
    if key == 'negative binomial':
        v = exp_box(theta)
        bottom = const(1).minus(v)
        a = Box(log_exact(bottom.lo).lo, log_exact(bottom.hi).hi).scaled(-3)
        return a, outward(3 * v.lo / bottom.hi, 3 * v.hi / bottom.lo)
    if key == 'concave Bernoulli subinterval':
        v = exp_box(theta)
        a = Box(log_exact(1 + v.lo).lo, log_exact(1 + v.hi).hi)
        return a, outward(v.lo / (1 + v.lo), v.hi / (1 + v.hi))
    p = Q(key)
    if p == 2:
        return log_exact(-theta).scaled(-1), const(-1 / theta)
    base = (1 - p) * theta
    return (power_box(base, (2 - p) / (1 - p)).scaled(1 / (2 - p)),
            power_box(base, 1 / (1 - p)))


def certified_rates(key, family, best, others):
    # Use the printed decimal inputs as exact rationals for the instance.
    ratios = candidate_ratios(family, best, others)
    best = Q(str(best))
    others = [Q(str(t)) for t in others]
    anchor = exact_nef(key, best)[0]
    v = 1 / (1 + sum(ratios))
    lower, dual_rows = [], []
    for t, ratio in zip(others, ratios):
        w = v * ratio
        m = (best + ratio * t) / (1 + ratio)
        cumulant, mean = exact_nef(key, m)
        other = exact_nef(key, t)[0]
        best_cost = anchor.minus(cumulant).minus(mean.scaled(best - m))
        other_cost = other.minus(cumulant).minus(mean.scaled(t - m))
        lower.append(v * best_cost.lo + w * other_cost.lo)
        check(min(best_cost.lo, other_cost.lo) > 0, 'degenerate dual costs')
        dual_rows.append((best_cost.hi, other_cost.hi))
    # For any allocation, evaluating each pair at its fixed m gives a linear
    # upper bound. A convex combination with weights proportional to 1/b
    # bounds its minimum. Maximize the linear form over the simplex exactly.
    upper = max(1, sum(a / b for a, b in dual_rows)) / sum(1 / b for a, b in dual_rows)
    primal = min(lower)
    check(primal <= upper < (1 + Q(1, 10**6)) * primal, 'rational primal/dual oracle bounds')

    def cone(parameters):
        sign = 1 if best > parameters[0] else -1
        distances = [sign * (best - t) for t in parameters]
        m = best - sign * projection(distances)
        pool = [best] + [t for t in parameters if sign * (m - t) > 0]
        check(sum(pool) == len(pool) * m, 'interior natural barycenter')
        value = exact_nef(key, m)[0].scaled(-len(pool))
        for t in pool:
            value = value.plus(exact_nef(key, t)[0])
        check(value.lo > 0, 'cone certificate has zero denominator')
        return value
    nearest = min(others, key=lambda t: abs(t - best))
    return Box(primal, upper), cone(others), cone([nearest])


def unequal_nefs():
    poisson = Family(math.exp, math.exp)
    nb = Family(lambda t: -3 * math.log(-math.expm1(t)), lambda t: 3 / math.expm1(-t))
    bernoulli = Family(lambda t: math.log1p(math.exp(t)), lambda t: 1 / (1 + math.exp(-t)))
    fav = [('Poisson', poisson), ('negative binomial', nb), ('concave Bernoulli subinterval', bernoulli)]
    fav += [(Q(str(p)), power_family(p)) for p in (1.5, 2, 2.5, 3, 4, 7)]
    count = 0
    for n in (2, 4, 9):
        for distances in ([0.65] * n,
                          [0.09 + 1.05 * (i / (n - 1))**2 for i in range(n)],
                          [0.10 if i < n - 1 else 1.16 for i in range(n)]):
            for key, family in fav:
                best = -1.6
                others = [best + t for t in distances]
                oracle, cone, two = certified_rates(key, family, best, others)
                check(gauss_leq(oracle.hi / cone.lo, n, Q(1)), 'favorable oracle ' + str(key))
                check(cone.lo / two.hi >= Q(2 * n, n + 1), 'favorable dominance ' + str(key))
                count += 1
            for p in (Q(5, 2), Q(3), Q(4)):
                family, best = power_family(float(p)), -0.035
                others = [best - t for t in distances]
                oracle, cone, two = certified_rates(p, family, best, others)
                l, b = power_constants(p, n)
                _, b1 = power_constants(p, 1)
                check(oracle.hi / cone.lo <= l[0] / b[1], 'max-Tweedie unequal gaps')
                check(cone.lo / two.hi >= b[1] / b1[0], 'max-Tweedie dominance threshold')
                count += 1
    # Certify a strictly adverse instance directly.
    best, others = 1., [-1., -1.]
    oracle, cone, two = certified_rates('Poisson', poisson, best, others)
    check(not gauss_leq(oracle.lo / cone.hi - Q(1, 100), 2, Q(1)), 'wrong-orientation Poisson oracle')
    check(cone.hi / two.lo < Q(4, 3) - Q(1, 100), 'wrong-orientation Poisson cone')
    return count


def local_program():
    for l in (Q(1, 5), Q(1, 2), Q(3, 5), Q(1)):
        z2 = max(Q(1, 2), l)
        z1 = z2 / (4 * z2 - 1)
        check(4 * z1 * z2 == z1 + z2, 'two-arm local constraint')
        s = dec(z1 + z2)
        for n in range(2, 36):
            cn = (1 + D(n).sqrt())**2
            step = max(dec(l), s / (cn * s - 1))
            check(cn * s * step / (s + step) >= 1 - D('1e-68'), 'hierarchy feasible')
            s += step
            if l == 1:
                near(s, D(n + 1) - D(2) / 3, D('1e-68'), 'K minus two thirds')
    for n in (2, 4, 15):
        _, b = power_constants(Q(3), n)
        _, b1 = power_constants(Q(3), 1)
        arms = n + 1
        first = (1 + b1[1] / b[0]) / (2 * arms)
        final = (1 - first) / n
        check(first < Q(1, arms) < final and first * b[0] > b1[1] / arms,
              'strictly dominating max-IG schedule')
        check(arms * first + n * (final - first) == 1, 'two-batch budget')
    return 'exact rational constraints and strict schedule'


def finite_budget():
    probs = [Q(99, 100), Q(1, 100), Q(2, 100)]
    error = total = Q(0)
    for outcomes in itertools.product(range(2), repeat=6):
        mass = Q(1)
        for i, p in enumerate(probs):
            for y in outcomes[2 * i:2 * i + 2]:
                mass *= p if y else 1 - p
        total += mass
        discarded = min(range(3), key=lambda i: (outcomes[2 * i], i))
        survivors = [i for i in range(3) if i != discarded]
        selected = max(survivors, key=lambda i: (sum(outcomes[2 * i:2 * i + 2]), i))
        if selected != 0:
            error += mass
    check(total == 1, 'Bernoulli latent streams sum to one')

    def affinity(ps):
        m = len(ps)
        a, b = D(1), D(1)
        for p in ps:
            a *= dec(p)
            b *= dec(1 - p)
        return (a**(D(1) / m) + b**(D(1) / m))**m
    # Both challengers bind in the stage-three projection.
    odds = [p / (1 - p) for p in probs]
    check(math.prod(odds) > max(odds[1:])**3, 'triple projection active set')
    rhs = affinity(probs) + 2 * max(affinity((probs[0], p)) for p in probs[1:])**2
    check(dec(error) < rhs < 1, 'nontrivial finite-budget Chernoff bound')
    return {'error_exact': str(error), 'union_bound': str(rhs.quantize(D('0.00000001')))}


def main():
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    count = sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
    check(count == 0, 'optimization-dependent checks found in source')
    report = {
        'ast_assert_nodes': count,
        'bounded_gaussian_width_certificate': gaussian_width(),
        'gaussian_unequal_rational_instances': gaussian_checks(),
        'gaussian_single_change_lower_witnesses': variance_jumps(),
        'integrated_kernel_rational_checks': kernel_checks(),
        'eight_arm_boundary_lower_ratios': collapse_checks(),
        'tweedie_power_coefficients_lower_upper': tweedie_checks(),
        'direct_primal_dual_nef_instances': unequal_nefs(),
        'local_change_of_measure': local_program(),
        'model_edge_cases': model_edges(),
        'finite_budget_bernoulli': finite_budget(),
    }
    print(json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
