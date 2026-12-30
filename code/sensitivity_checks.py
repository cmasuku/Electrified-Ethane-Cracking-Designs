"""Sensitivity checks on the kinetic coil model: ethylene output of the kinetic cases, TMT at equal production,
coke with the bore narrowing (pressure head), a higher coke conductivity, and the emissions examples.
Run after kinetic_coil.py and literature_designs.py; writes sensitivity_checks_results.json."""
import os, json
import numpy as np
from scipy.optimize import brentq
import kinetic_coil as kc
from kinetic_coil import Coil, solve, zones, linear, IX, MW, BASE

HERE = os.path.dirname(os.path.abspath(__file__))
KC = json.load(open(os.path.join(HERE, 'kinetic_coil_results.json')))
L = json.load(open(os.path.join(HERE, 'literature_results.json')))
HOURS = 8000.0; P_STEAM = 3.5          # bara, dilution-steam supply
R = {}

def eth_t_y(r): return float(r['F_out'][IX['C2H4']] * MW[IX['C2H4']] * 3600 * HOURS / 1e3)

base = Coil(); f2 = KC['fluxes']['two_zone']; fi = KC['fluxes']['four_zone_in_phase']
prof = {'uniform': zones(1), 'two zones (selected)': zones(*f2), 'one zone per leg, in phase': zones(*fi), 'linear 34 %': linear(0.34)}
# 1. ethylene output at the design feed and radiant duty
out = {}
for sch in ('primary', 'full'):
    r = solve(base, prof['two zones (selected)'], scheme=sch)
    out[sch] = dict(X=r['X_out'], sel=r['sel'], COT=r['COT'], ethylene_t_y=eth_t_y(r), tau_ms=r['tau_ms'])
R['output_fixed_duty'] = out
# 2. equal production (65 % conversion, primary): vary the mean flux, length and feed fixed
eq = {}
for n, p in prof.items():
    g = lambda qm: solve(Coil(L_total=base.L_total, q_mean=qm), p)['X_out'] - 0.65
    qm = brentq(g, 98.0, 106.0, xtol=1e-3); r = solve(Coil(L_total=base.L_total, q_mean=qm), p)
    eq[n] = dict(q_mean=qm, duty_MW=qm * np.pi * base.Do * base.L_total / 1e3, COT=r['COT'], peak=r['peak'], ethylene_t_y=eth_t_y(r))
R['equal_production'] = eq
# 3. coke that also narrows the bore: pressure drop and TMT at fixed throughput and 2.5 bara outlet
co = []
for b in KC['bores']:
    c0 = Coil(Di=b['Di_mm'] / 1e3, wall=b['wall_mm'] / 1e3, n_coils=b['coils']); pr = zones(*b['fluxes'])
    def at(d): return solve(Coil(Di=c0.Di, wall=c0.wall, n_coils=c0.n_coils, L_total=c0.L_total, coke=d), pr, N=200)
    def safe(d, key, target):
        try: return at(d)[key] - target
        except (RuntimeError, IndexError, ValueError): return 1e3
    r0 = at(0.0)
    d1 = brentq(lambda d: safe(d, 'dp_bar', 1.0), 0.0, 0.05 * c0.Di, xtol=1e-5) if r0['dp_bar'] < 1.0 else 0.0
    # coke at which the coil inlet reaches the 3.5 bara steam supply (no upstream losses)
    dh = brentq(lambda d: safe(d, 'p_in', P_STEAM), 0.0, 0.05 * c0.Di, xtol=1e-5) if r0['p_in'] < P_STEAM else 0.0
    row = dict(bore=f"{b['Di_mm']:.0f}/{b['wall_mm']:.0f}", dp_clean=r0['dp_bar'], p_in_clean=r0['p_in'], head_left=P_STEAM - r0['p_in'],
               coke_mm_at_1bar=1e3 * d1, coke_mm_at_supply=1e3 * dh, peak_at_1bar=at(d1)['peak'], coke_mm_thermal=b['coke_mm_to_1100'])
    try:
        dT = brentq(lambda d: safe(d, 'peak', 1100.0), 0.0, (0.06 if c0.Di > 0.055 else 0.08) * c0.Di, xtol=1e-5); rT = at(dT)
        row.update(coke_mm_to_1100_hydraulic=1e3 * dT, dp_at_1100=rT['dp_bar'], p_in_at_1100=rT['p_in'])
    except ValueError: pass
    if b['Di_mm'] == 100:
        for d in (0.003, b['coke_mm_to_1100'] / 1e3):
            r = at(d); row[f'at_{1e3*d:.2f}mm'] = dict(dp=r['dp_bar'], p_in=r['p_in'], peak=r['peak'])
    co.append(row)
R['coke_hydraulic'] = co
# 4. thermal-only coke allowance with a higher conductivity
r = solve(base, prof['two zones (selected)'])
f = lambda d, k: float(np.max(r['TMT'] + 1e3 * (base.Do / 2) * np.log(base.Di / 2 / (base.Di / 2 - d)) / k * r['q'])) - 1100
R['coke_conductivity'] = {str(k): 1e3 * brentq(lambda d: f(d, k), 0, 0.02) for k in (6.46, 9.6)}
# 5. coke to a lower TMT limit (1030, 1050 C), gas side fixed and with the bore narrowed
lim = {}
for n, p in (('uniform', zones(1)), ('two zones (selected)', zones(*f2))):
    r = solve(base, p); lim[n] = {}
    for T in (1030.0, 1050.0, 1100.0):
        th = brentq(lambda d: float(np.max(r['TMT'] + base.coke_rise(d, 6.46) * r['q'])) - T, 0.0, 0.02)
        cp = brentq(lambda d: solve(Coil(L_total=base.L_total, coke=d), p, N=200)['peak'] - T, 0.0, 0.006, xtol=1e-5)
        lim[n][str(int(T))] = dict(thermal_mm=1e3 * th, coupled_mm=1e3 * cp)
R['coke_to_TMT_limit'] = lim
# 6. emissions: change against F1 at an example grid intensity, and the heater efficiency in every design
SV = L['F1_steam_valuation']['designs']; Q = BASE['Q_rad'] / 1e3; ETA_SUP = 0.98
ex = {}
for k, v in SV.items():
    E = v['grid_MW'] * 1e3 * HOURS
    ex[k] = dict(grid_MW=v['grid_MW'], breakeven=v['consistent_plus_F1_steam'], change_t_y_at_0190=E * (0.190 - v['consistent_plus_F1_steam']) / 1e3)
R['example_0190'] = ex
sw = {}
for eta in (0.90, 0.92, 1.00):
    sw[str(eta)] = {k: v['consistent_plus_F1_steam'] * v['grid_MW'] / (v['grid_MW'] + Q / ETA_SUP * (1 / eta - 1 / 0.92)) for k, v in SV.items()}
R['heater_efficiency_sweep'] = sw
json.dump(R, open(os.path.join(HERE, 'sensitivity_checks_results.json'), 'w'), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 4)))
