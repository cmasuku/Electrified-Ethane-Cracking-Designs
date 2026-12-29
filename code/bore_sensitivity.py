"""Bore sensitivity of the Joule-heated coil (Section 3.4, Table bore).

Suggested by C. M. Masuku (review follow-up, Dec 2026); recomputed here on the paper's own basis:
Cantera properties and Dittus-Boelter h at the actual bore, the same pressure-drop, residence-time,
wall (heat generated in the wall, 6 % outer loss), equal-peak zoning and supply-rating methods as
furnace_model.py and coil_revision.py. For each bore and wall the coil count is the smallest with
4 legs per coil and a pressure drop of at most 1.0 bar, i.e. the highest mass flux allowed.
Writes bore_sensitivity_results.json.
"""
import os, sys, json, runpy, tempfile
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
tmp = os.path.join(tempfile.mkdtemp(), 'base.json')
sys.argv = ['furnace_model.py', tmp]
ns = runpy.run_path(os.path.join(HERE, 'furnace_model.py'))
R, C, K, H = ns['R'], ns['C'], ns['K'], ns['H']
feed, outc = ns['feed'], ns['out']
b_ = R['1_2_basis_and_balance']
p_in, p_out = ns['p_in'], ns['p_out']
m_out, Q_rad, FLUX, TAU = ns['m_out'], ns['Q_rad'], ns['FLUX'], ns['TAU']
XOT, COT, KW = C(ns['XOT']), C(ns['COT']), ns['K_WALL']
F_DARCY, K_BEND = ns['F_DARCY'], ns['K_BEND']
zq, Qv = ns['Qv_profile'](ns['XOT'])
inv_V = np.trapezoid(1 / Qv, zq)                   # s/m3, residence time per unit coil volume
F_ENCL, RHO_EL, LEGS, DP_MAX = 0.06, 1.15e-6, 4, 1.0
N = 800
z = (np.arange(N) + 0.5) / N


def h_DB(G, p, Di):
    return 0.023 * (G * Di / p['mu'])**0.8 * p['Pr']**0.4 * p['k'] / Di


def wall_rise(Di, Do, joule=True, f_out=F_ENCL):
    ri, ro = Di / 2, Do / 2
    if not joule:
        return 1e3 * ro * np.log(ro / ri) / KW
    Q_in = 1e3 * 2 * np.pi * ro
    g = Q_in / (1 - f_out) / (np.pi * (ro**2 - ri**2))
    r = min(np.sqrt(ri**2 + Q_in / (np.pi * g)), ro)
    return -(np.pi * g * ((r**2 - ri**2) / 2 - ri**2 * np.log(r / ri)) - Q_in * np.log(r / ri)) / (2 * np.pi * KW)


def geometry(Di, t, n):
    Do = Di + 2 * t
    Ac = np.pi / 4 * Di**2
    L = Q_rad / (FLUX * np.pi * Do)
    G = m_out / 3600 / (n * Ac)
    rho_m = (p_in['rho'] + p_out['rho']) / 2
    dP = (F_DARCY * (L / n) / Di + K_BEND * (LEGS - 1)) * G**2 / (2 * rho_m) / 1e5
    return dict(Do=Do, Ac=Ac, L=L, G=G, dP=dP, h_in=h_DB(G, p_in, Di), h_out=h_DB(G, p_out, Di))


def peak(q, g, Di, w, h_mult=1.0):
    h = (g['h_in'] + (g['h_out'] - g['h_in']) * z) * h_mult
    Tg = XOT + (COT - XOT) * np.cumsum(q) / q.sum()
    return float(np.max(Tg + q * (g['Do'] / Di) * 1e3 / h + w * q))


hin_, hout_ = H(feed, ns['XOT']) / 1e3, H(outc, ns['COT']) / 1e3
def tgas_local(q):
    """Gas temperature from a local enthalpy balance with conversion rising linearly (Table 5 convention)."""
    frac = np.cumsum(q) / q.sum()
    T = np.empty(N)
    for i, (x, fq) in enumerate(zip(z, frac)):
        mix = {s_: (1 - x) * feed.get(s_, 0) + x * outc.get(s_, 0) for s_ in set(feed) | set(outc)}
        T[i] = C(brentq(lambda TK: H(mix, TK) / 1e3 - (hin_ + (hout_ - hin_) * fq), K(450), K(1200)))
    return T


def peak_local(q, g, Di, w):
    h = g['h_in'] + (g['h_out'] - g['h_in']) * z
    return float(np.max(tgas_local(q) + q * (g['Do'] / Di) * 1e3 / h + w * q))


zz_ = np.linspace(0, 1, 10001)
molar_ = (b_['n_in'] + zz_ * (b_['n_out'] - b_['n_in'])) / 3600
def tau_pressure(L, Ac, dP):
    """Residence time with pressure falling linearly from 2.5 + dP at the inlet to 2.5 bara (Table 4 sensitivity)."""
    p = (2.5 + dP * (1 - zz_)) * 1e5
    V = molar_ * 8314.46 * (ns['XOT'] + (ns['COT'] - ns['XOT']) * zz_) / p
    return 1e3 * L * Ac * np.trapezoid(1 / V, zz_)


def equal_peak(m, g, Di, w):
    h = g['h_in'] + (g['h_out'] - g['h_in']) * z
    a = (COT - XOT) / (FLUX * m)
    q = []
    for j in range(1, m + 1):
        r = 1e3 * (g['Do'] / Di) / h[j * N // m - 1] + w
        q.append((1 - a * sum(q)) / (r + a))
    q = np.array(q)
    return q * FLUX / q.mean()


def case(label, Di, t, n=None):
    if n is None:
        n = next(k for k in range(1, 200) if geometry(Di, t, k)['dP'] <= DP_MAX)
    g = geometry(Di, t, n)
    Do, wJ = g['Do'], wall_rise(Di, g['Do'])
    tau = g['L'] * g['Ac'] * inv_V
    L_tau = TAU / inv_V / g['Ac']
    q2, q4 = equal_peak(2, g, Di, wJ), equal_peak(4, g, Di, wJ)
    zones = lambda v: np.repeat(v, N // len(v))
    leg = g['L'] / (n * LEGS)
    Rpm = RHO_EL / (np.pi / 4 * (Do**2 - Di**2))
    def supply(qu):
        I = np.sqrt(qu * np.pi * Do * 1e3 / (1 - F_ENCL) / Rpm)
        return I, I * Rpm * leg
    IA, VA = supply(q2[0])
    I4 = [supply(v)[0] for v in q4]
    return dict(label=label, Di_mm=1e3 * Di, wall_mm=1e3 * t, Do_mm=1e3 * Do, coils=n, legs=LEGS,
                leg_m=leg, L_total_m=g['L'], L_for_300ms_m=L_tau, phi=g['L'] / L_tau, tau_ms=1e3 * tau,
                G_kgm2s=g['G'], h_in=g['h_in'], h_out=g['h_out'], dP_bar=g['dP'],
                v_in_ms=g['G'] / p_in['rho'], Mach_out=g['G'] / p_out['rho'] / p_out['c'],
                wall_rise_joule_K=100 * wJ, wall_rise_external_K=100 * wall_rise(Di, Do, joule=False),
                TMT_uniform_external_C=peak(zones(np.array([FLUX])), g, Di, wall_rise(Di, Do, joule=False)),
                TMT_uniform_joule_C=peak(zones(np.array([FLUX])), g, Di, wJ),
                TMT_two_zone_joule_C=peak(zones(q2), g, Di, wJ),
                TMT_two_zone_joule_h_minus10_C=peak(zones(q2), g, Di, wJ, 0.9),
                TMT_per_leg_joule_C=peak(zones(q4), g, Di, wJ),
                tau_pressure_ms=tau_pressure(g['L'], g['Ac'], g['dP']),
                TMT_two_zone_local_C=peak_local(zones(q2), g, Di, wJ),
                TMT_per_leg_local_C=peak_local(zones(q4), g, Di, wJ),
                two_zone_fluxes=q2.tolist(), two_zone_leg_A_kA=IA / 1e3, two_zone_leg_A_V=VA,
                two_zone_feed_kA=2 * IA / 1e3, per_leg_max_kA=max(I4) / 1e3,
                two_zone_feed_B_kA=2 * supply(q2[1])[0] / 1e3,
                total_feed_current_kA=n * 2 * (IA + supply(q2[1])[0]) / 1e3,
                R_per_m_mOhm=1e3 * Rpm, total_tube_length_m=g['L'])


rows = [case('100 mm / 10 mm (base)', 0.100, 0.010, 6),
        case('80 mm / 8 mm', 0.080, 0.008),
        case('75 mm / 8 mm', 0.075, 0.008),
        case('60 mm / 7 mm', 0.060, 0.007),
        case('60 mm / 10 mm', 0.060, 0.010),
        case('50 mm / 6 mm', 0.050, 0.006)]
json.dump(dict(dP_max_bar=DP_MAX, rows=rows), open(os.path.join(HERE, 'bore_sensitivity_results.json'), 'w'), indent=1)
hdr = f"{'case':16s}{'N':>4s}{'leg':>6s}{'phi':>6s}{'tau':>6s}{'G':>6s}{'h_o':>6s}{'dP':>6s}{'v_in':>6s}{'Ma':>6s}{'Uext':>7s}{'UJ':>7s}{'2zJ':>7s}{'2zh-':>7s}{'4zJ':>7s}{'IA':>6s}{'feed':>6s}{'VA':>6s}"
print(hdr)
for r in rows:
    print(f"{r['label']:16s}{r['coils']:4d}{r['leg_m']:6.1f}{r['phi']:6.2f}{r['tau_ms']:6.0f}{r['G_kgm2s']:6.0f}{r['h_out']:6.0f}{r['dP_bar']:6.2f}"
          f"{r['v_in_ms']:6.0f}{r['Mach_out']:6.2f}{r['TMT_uniform_external_C']:7.0f}{r['TMT_uniform_joule_C']:7.0f}{r['TMT_two_zone_joule_C']:7.0f}"
          f"{r['TMT_two_zone_joule_h_minus10_C']:7.0f}{r['TMT_per_leg_joule_C']:7.0f}{r['two_zone_leg_A_kA']:6.1f}{r['two_zone_feed_kA']:6.1f}{r['two_zone_leg_A_V']:6.1f}"
          f"  tauP {r['tau_pressure_ms']:5.0f}  2z-local {r['TMT_two_zone_local_C']:6.0f}  4z-local {r['TMT_per_leg_local_C']:6.0f}")
