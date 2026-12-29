"""
Coil revision checks (tube-metal temperature, zone design, electrical ratings, residence time).

Re-uses furnace_model.py unchanged (it is executed in-process) and writes coil_revision_results.json.
It tests the screening assumptions behind Sections 2.5, 3.2-3.4 and 3.6:
  1. wall conduction for an imposed outside flux (fired, SiC, induction approximated at the surface)
     versus heat generated throughout the wall (direct Joule heating), with part of it lost outward;
  2. zone fluxes chosen so that every zone ends at the same peak (equal-peak zoning), for the
     two-zone circuit of Table 5 and for one zone per leg;
  3. two sensitivities: inside film coefficient -10 %, and gas temperature from a local enthalpy
     balance on a prescribed linear conversion path (no kinetics);
  4. supply ratings on the tube-dissipation basis, and the achieved residence time.

Usage:  python coil_revision.py
Needs:  cantera, CoolProp, numpy (>= 2.0), scipy
"""
import os, sys, json, runpy, tempfile
import numpy as np
from scipy.optimize import brentq, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
tmp = os.path.join(tempfile.mkdtemp(), 'base.json')
sys.argv = ['furnace_model.py', tmp]
ns = runpy.run_path(os.path.join(HERE, 'furnace_model.py'))
R, K, C, H = ns['R'], ns['K'], ns['C'], ns['H']
Di, Do, KW = ns['Di'], ns['Do'], ns['K_WALL']
ri, ro = Di / 2, Do / 2
coil = R['4_2_coil_design']
h_i, h_o = coil['h_in'], coil['h_out']
XOT, COT = C(ns['XOT']), C(ns['COT'])
qr = ns['q_in_per_q_out']
EFF = R['7_1_electric']['efficiencies']
out = {}

# ---------------------------------------------------------------- 1. Wall temperature rise per kW/m2 (outside-area basis)
def wall_rise_external():
    """All heat enters at the outer surface and is conducted to the bore: K per kW/m2."""
    return 1e3 * ro * np.log(ro / ri) / KW


def wall_rise_joule(f_out):
    """Uniform generation in the wall; a fraction f_out of it leaves through the outer surface
    (loss to the enclosure), the rest enters the gas. Returns the rise from bore to the hottest
    point of the wall, K per kW/m2 of useful flux on the outside area."""
    Q_in = 1e3 * 2 * np.pi * ro                     # W/m at 1 kW/m2 useful
    G = Q_in / (1 - f_out)
    g = G / (np.pi * (ro**2 - ri**2))               # W/m3
    r_star = np.sqrt(ri**2 + Q_in / (np.pi * g))    # zero-flux radius = hottest point
    def dT(r):
        return -(np.pi * g * ((r**2 - ri**2) / 2 - ri**2 * np.log(r / ri)) - Q_in * np.log(r / ri)) / (2 * np.pi * KW)
    return dT(min(r_star, ro)), r_star


F_ENCL = 0.06            # outer-surface loss of the Joule-heated tubes to the insulated enclosure
F_CONN = 1 - EFF['cracker'] / (1 - F_ENCL)   # rest of the 8 % allowance: busbars, clamps, connections
W = dict(external=wall_rise_external(),
         joule_6pct_loss=wall_rise_joule(F_ENCL)[0],
         joule_adiabatic=wall_rise_joule(0.0)[0])
out['wall_rise_K_at_100kWm2'] = {k: 100 * v for k, v in W.items()}
out['loss_allocation'] = dict(enclosure_loss_fraction=F_ENCL, connection_loss_fraction=F_CONN,
                              eta_cracker=EFF['cracker'])

# ---------------------------------------------------------------- 2. Peak TMT on one axial grid
N = 800
z = (np.arange(N) + 0.5) / N
h_lin = h_i + (h_o - h_i) * z

# Gas temperature, option B: local enthalpy balance with prescribed linear conversion (Cantera)
feed, outc = ns['feed'], ns['out']
Q_rad = R['3_energy_balance']['Q_rad_kW']
hin, hout = H(feed, ns['XOT']) / 1e3, H(outc, ns['COT']) / 1e3
def tgas_local(q):
    frac = np.cumsum(q) / q.sum()
    T = np.empty(N)
    for i, (x, fq) in enumerate(zip(z, frac)):
        mix = {s: (1 - x) * feed.get(s, 0) + x * outc.get(s, 0) for s in set(feed) | set(outc)}
        target = hin + (hout - hin) * fq
        T[i] = C(brentq(lambda TK: H(mix, TK) / 1e3 - target, K(450), K(1200)))
    return T


def peak(q, w, h_mult=1.0, gas='screen'):
    if gas == 'screen':
        Tg = XOT + (COT - XOT) * np.cumsum(q) / q.sum()
    else:
        Tg = tgas_local(q)
    tmt = Tg + q * qr * 1e3 / (h_lin * h_mult) + w * q
    i = int(np.argmax(tmt))
    return float(tmt[i]), float(z[i])


def zones(values):
    return np.repeat(np.asarray(values, float), N // len(values))


def equal_peak(m, w, mean=100.0, h_mult=1.0):
    """Equal-length zones whose end-of-zone peaks are equal (screening gas profile)."""
    hz = h_lin * h_mult
    a = (COT - XOT) / (mean * m)     # gas rise per unit flux per zone (2/m at a mean of 100 kW/m2)
    q = []
    for j in range(1, m + 1):
        r = 1e3 * qr / hz[j * N // m - 1] + w
        q.append((1 - a * sum(q)) / (r + a))
    q = np.array(q)
    return q * mean / q.mean()


def linear(a, mean=100.0):
    return mean * (1 + a * (1 - 2 * z))


wJ = W['joule_6pct_loss']
cases = {
    'uniform 100': zones([100]),
    'Table 5 two zones 120/80': zones([120, 80]),
    'two zones equal-peak (external wall)': zones(equal_peak(2, W['external'])),
    'two zones equal-peak (Joule wall)': zones(equal_peak(2, wJ)),
    'four zones 130/110/90/70': zones([130, 110, 90, 70]),
    'four zones equal-peak, one per leg (Joule wall)': zones(equal_peak(4, wJ)),
    'linear +/-34 %': linear(0.34),
}
rows = []
for name, q in cases.items():
    vals = sorted(set(np.round(q, 2)), reverse=True)
    r = dict(case=name, zone_fluxes_kWm2=[float(v) for v in vals] if len(vals) <= 8 else [float(q[0]), float(q[-1])])
    r['peak_external_wall_C'] = peak(q, W['external'])[0]
    r['peak_joule_wall_C'], r['z_peak_joule'] = peak(q, wJ)
    r['peak_joule_adiabatic_C'] = peak(q, W['joule_adiabatic'])[0]
    r['peak_joule_h_minus10_C'] = peak(q, wJ, h_mult=0.9)[0]
    r['peak_joule_local_balance_C'] = peak(q, wJ, gas='local')[0]
    r['margin_joule_K'] = 1000 - r['peak_joule_wall_C']
    rows.append(r)
out['tmt_cases'] = rows
out['equal_peak_fluxes'] = {'2 zones external': equal_peak(2, W['external']).tolist(),
                            '2 zones Joule': equal_peak(2, wJ).tolist(),
                            '4 zones Joule': equal_peak(4, wJ).tolist(),
                            '4 zones external': equal_peak(4, W['external']).tolist()}
# local-balance mid-coil gas temperatures (uniform and linear +/-34 %), for the text
out['mid_coil_gas_local_C'] = {'uniform': float(tgas_local(zones([100]))[N // 2]),
                               'linear 34': float(tgas_local(linear(0.34))[N // 2])}

# ---------------------------------------------------------------- 3. Supply ratings (tube-dissipation basis)
RHO_EL = 1.15e-6
Am = np.pi / 4 * (Do**2 - Di**2); Rpm = RHO_EL / Am
leg = coil['leg_m']
def leg_supply(q_useful):
    P_m = q_useful * np.pi * Do * 1e3 / (1 - F_ENCL)     # W/m dissipated in the wall
    I = np.sqrt(P_m / Rpm)
    return dict(useful_flux_kWm2=q_useful, dissipated_kW=P_m * leg / 1e3, I_A=I, V=I * Rpm * leg)

q2 = equal_peak(2, wJ)
zA, zB = leg_supply(q2[0]), leg_supply(q2[1])
two = dict(zone_A_legs_1_2=dict(zA, feed_current_A=2 * zA['I_A']),
           zone_B_legs_3_4=dict(zB, feed_current_A=2 * zB['I_A']))
two['tube_dissipation_6_coils_kW'] = 6 * 2 * (zA['dissipated_kW'] + zB['dissipated_kW'])
two['useful_6_coils_kW'] = 6 * 2 * (q2[0] + q2[1]) * np.pi * Do * leg
two['at_cracking_equipment_kW'] = two['tube_dissipation_6_coils_kW'] / (1 - F_CONN)
two['scale_vs_useful_basis'] = 1 / np.sqrt(1 - F_ENCL)

# One zone per leg: inlet and outlet grounded, the two bottom bends and the middle top bend driven.
q4 = equal_peak(4, wJ)
legs4 = [leg_supply(q) for q in q4]
mag = np.array([l['V'] for l in legs4])
def closure(th):  # leg voltage phasors d1..d4 (inlet -> outlet) must sum to zero
    ang = np.concatenate([[0.0], th])
    return np.sum(mag * np.exp(1j * ang))
def nodes(th):
    ang = np.concatenate([[0.0], th]); d = mag * np.exp(1j * ang)
    return np.cumsum(d)[:3]          # bottom bend 1, middle top bend, bottom bend 2
best = None
for g0 in np.linspace(0.5, 3.0, 11):
    for g1 in np.linspace(-1.0, 1.0, 9):
        res = minimize(lambda th: np.max(np.abs(nodes(th))), [g0, g1, g0 + np.pi / 2],
                       constraints=[{'type': 'eq', 'fun': lambda th: closure(th).real},
                                    {'type': 'eq', 'fun': lambda th: closure(th).imag}], method='SLSQP')
        if res.success and abs(closure(res.x)) < 1e-6 and (best is None or res.fun < best.fun):
            best = res
nd = nodes(best.x)
four = dict(legs=legs4, leg_phase_deg=[float((np.degrees(a) + 180) % 360 - 180) for a in np.concatenate([[0.0], best.x])],
            node_voltage_V=[float(abs(v)) for v in nd], node_phase_deg=[float(np.degrees(np.angle(v))) for v in nd],
            tube_dissipation_6_coils_kW=6 * sum(l['dissipated_kW'] for l in legs4))
# Source loads: three driven nodes (inlet and outlet grounded); leg current phasors from node voltages
leg_ohm = Rpm * leg
vnode = np.concatenate([[0], nd, [0]])
i_leg = np.diff(vnode) / leg_ohm                  # inlet -> outlet, leg 1..4
inj = -np.diff(i_leg)                             # current injected at each driven node
S = nd * np.conj(inj) / 1e3                       # kVA
four['sources'] = [dict(node=n_, V=float(abs(v)), feed_kA=float(abs(i) / 1e3), kW=float(s_.real),
                        kvar=float(s_.imag), kVA=float(abs(s_)), pf=float(s_.real / abs(s_)))
                   for n_, v, i, s_ in zip(['first bottom bend', 'middle top bend', 'last bottom bend'], nd, inj, S)]
four['sources_real_kW_per_coil'] = float(sum(S).real)
out['supply'] = dict(two_zone=two, one_zone_per_leg=four, R_ohm_per_m=Rpm, leg_m=leg)

# ---------------------------------------------------------------- 4. Residence time and pressure basis
b = R['1_2_basis_and_balance']
zz = np.linspace(0, 1, 10001)
molar = (b['n_in'] + zz * (b['n_out'] - b['n_in'])) / 3600
Ac = R['4_coil_sizing']['Ac_m2']
res = {}
for label, p_in in [('2.5 bara throughout', 2.5), ('linear from coil-inlet pressure', 2.5 + coil['dP_bar'])]:
    p = (2.5 + (p_in - 2.5) * (1 - zz)) * 1e5
    V = molar * 8314.46 * (ns['XOT'] + (ns['COT'] - ns['XOT']) * zz) / p
    res[label] = dict(p_in_bara=p_in, tau_ms=1e3 * coil['L_total_m'] * Ac * np.trapezoid(1 / V, zz),
                      v_in_ms=coil['v_in'] * 2.5 / p_in)
out['residence'] = dict(res, target_ms=300.0, L_for_300ms_m=R['4_coil_sizing']['L_from_tau_m'],
                        flux_for_300ms_kWm2=R['4_coil_sizing']['avg_flux_to_match_tau_kWm2'])
# TMT if the coil were shortened to meet 300 ms (same arrangement, so the same mass flux and h)
qm = out['residence']['flux_for_300ms_kWm2']
out['tmt_at_300ms'] = dict(mean_flux_kWm2=qm,
                           uniform_joule_C=peak(zones([qm]), wJ)[0],
                           four_zone_equal_peak_joule_C=peak(zones(equal_peak(4, wJ, mean=qm)), wJ)[0],
                           four_zone_fluxes_kWm2=equal_peak(4, wJ, mean=qm).tolist(),
                           four_zone_scaled_100_fluxes_C=peak(zones(equal_peak(4, wJ) * qm / 100), wJ)[0],
                           linear34_joule_C=peak(linear(0.34, mean=qm), wJ)[0])

# Profiles for Fig. 4 (Joule wall, screening gas profile), every 8th point
def prof(q, w):
    Tg = XOT + (COT - XOT) * np.cumsum(q) / q.sum()
    return dict(z=z[::8].tolist(), q=q[::8].tolist(), Tgas=Tg[::8].tolist(),
                TMT=(Tg + q * qr * 1e3 / h_lin + w * q)[::8].tolist())
out['fig4_profiles'] = {k: prof(cases[k], wJ) for k in ['uniform 100', 'two zones equal-peak (Joule wall)',
                                                         'four zones equal-peak, one per leg (Joule wall)', 'linear +/-34 %']}
amps = np.linspace(0, 0.6, 61)
out['amplitude_sweep'] = dict(amplitude=amps.tolist(),
                              external=[peak(linear(a), W['external'])[0] for a in amps],
                              joule=[peak(linear(a), wJ)[0] for a in amps],
                              joule_h_minus10=[peak(linear(a), wJ, h_mult=0.9)[0] for a in amps])
json.dump(out, open(os.path.join(HERE, 'coil_revision_results.json'), 'w'), indent=1, default=float)
print(json.dumps({k: out[k] for k in ['wall_rise_K_at_100kWm2', 'loss_allocation', 'equal_peak_fluxes', 'mid_coil_gas_local_C', 'residence', 'tmt_at_300ms']}, indent=1, default=float))
for r in rows:
    print(f"{r['case']:48s} ext {r['peak_external_wall_C']:7.1f}  J {r['peak_joule_wall_C']:7.1f}  Jad {r['peak_joule_adiabatic_C']:7.1f}  h-10 {r['peak_joule_h_minus10_C']:7.1f}  local {r['peak_joule_local_balance_C']:7.1f}")
print(json.dumps(out['supply'], indent=1, default=float))
