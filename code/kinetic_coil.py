"""
Kinetic coil model: heat, conversion, pressure and tube-metal temperature (TMT) on one axial grid.

Solves, along one coil path of the furnace in furnace_model.py,
  species    dF_i/dV = sum_j nu_ij r_j
  energy     sum(F_i cp_i) dT/dx = q''(x) pi Do - A sum_j r_j dH_j
  momentum   dp/dx = -(f/Di + K_b n_b/L) G^2/(2 rho) - G^2 d(1/rho)/dx
for a prescribed useful-flux profile q''(x), and adds the film, wall and (optional) coke temperature
rises to get the TMT. The inlet pressure is found by iteration so that the outlet is at 2.5 bara.

Kinetics: molecular scheme of Sundaram and Froment (1977) for ethane, with the parameters as tabulated by
Gundur (2015) from Froment and Bischoff (1979). First-order constants in 1/s, second-order in m3/(kmol s).
  scheme='primary'  C2H6 <=> C2H4 + H2 only (the 100 % selective basis of the paper)
  scheme='full'     five reactions, plus propane decomposition (Sundaram and Froment, 1977)
Reverse rates come from the equilibrium constants of the thermodynamic data, not from fitted reverse constants.

Usage:  from kinetic_coil import Coil, solve      (see kinetic_coil_model.ipynb)
        python kinetic_coil.py                    writes kinetic_coil_results.json (about 1-2 min)
Needs:  cantera, CoolProp, numpy (>= 2.0), scipy
"""
import os, sys, io, json, runpy, tempfile, contextlib
from dataclasses import dataclass
import numpy as np
import cantera as ct
from scipy.optimize import minimize, minimize_scalar, least_squares, brentq

HERE = os.path.dirname(os.path.abspath(__file__))
RG = 8.314462618                      # J/mol K
SP = ['C2H6', 'C2H4', 'H2', 'H2O', 'CH4', 'C3H8', 'C3H6', 'C2H2', 'C4H6']
IX = {s: i for i, s in enumerate(SP)}

# ------------------------------------------------------------------ thermodynamic and transport data
_gri = ct.Solution('gri30.yaml'); _gri.transport_model = 'mixture-averaged'
_nasa = {s.name: s for s in ct.Species.list_from_file('nasa_gas.yaml')}
_two = ct.Solution(thermo='ideal-gas', species=[_nasa['C3H6,propylene'], _nasa['C4H6,butadiene']])
MW = np.array([_gri.molecular_weights[_gri.species_index(s)] if s not in ('C3H6', 'C4H6')
               else _two.molecular_weights[0 if s == 'C3H6' else 1] for s in SP]) / 1e3          # kg/mol
_TT = np.arange(280.0, 1700.0, 2.0)
_H, _CP, _S = (np.empty((len(_TT), len(SP))) for _ in range(3))
for _i, _T in enumerate(_TT):
    for _j, _s in enumerate(SP):
        if _s in ('C3H6', 'C4H6'):
            k = 0 if _s == 'C3H6' else 1; _two.TP = _T, 1e5; th = _two
        else:
            _gri.TP = _T, 1e5; th = _gri; k = _gri.species_index(_s)
        _H[_i, _j] = th.standard_enthalpies_RT[k] * RG * _T
        _S[_i, _j] = th.standard_entropies_R[k] * RG
        _CP[_i, _j] = th.standard_cp_R[k] * RG


def _tab(tab, T):
    x = (T - _TT[0]) / 2.0; i = int(x); w = x - i
    return tab[i] * (1 - w) + tab[i + 1] * w


def transport(F, T, p):
    """Viscosity, conductivity and mass cp of the mixture; C3H6 and C4H6 are carried as C3H8."""
    c = {s: F[IX[s]] for s in ('C2H6', 'C2H4', 'H2', 'H2O', 'CH4', 'C2H2')}
    c['C3H8'] = F[IX['C3H8']] + F[IX['C3H6']] + F[IX['C4H6']]
    _gri.TPX = T, p, {k: max(v, 0.0) for k, v in c.items()}
    return _gri.viscosity, _gri.thermal_conductivity, _gri.cp_mass


# ------------------------------------------------------------------ kinetics
def _nu(**kw):
    v = np.zeros(len(SP))
    for s, n in kw.items(): v[IX[s]] = n
    return v


# (stoichiometry, A, E J/mol, order species, reversible)
REACTIONS = [
    (_nu(C2H6=-1, C2H4=1, H2=1),   4.65e13, 273020., ('C2H6',), True),
    (_nu(C2H6=-2, C3H8=1, CH4=1),  3.85e11, 273190., ('C2H6',), False),
    (_nu(C3H6=-1, C2H2=1, CH4=1),  9.81e8,  154580., ('C3H6',), True),
    (_nu(C2H2=-1, C2H4=-1, C4H6=1), 1.03e12, 172750., ('C2H2', 'C2H4'), False),
    (_nu(C2H4=-1, C2H6=-1, C3H6=1, CH4=1), 7.08e13, 253010., ('C2H4', 'C2H6'), False),
    (_nu(C3H8=-1, C2H4=1, CH4=1),  4.692e10, 211710., ('C3H8',), False),
    (_nu(C3H8=-1, C3H6=1, H2=1),   5.888e10, 214597., ('C3H8',), False)]


def rates(F, T, p, scheme, k_mult):
    """Reaction rates, mol/(m3 s)."""
    n = F.sum(); c = F / n * p / (RG * T)                         # mol/m3
    out = np.zeros(len(REACTIONS))
    h = _tab(_H, T); s = _tab(_S, T)
    for j, (nu, A, E, order, rev) in enumerate(REACTIONS):
        if scheme == 'primary' and j > 0: break
        k = A * np.exp(-E / (RG * T)) * k_mult
        if len(order) == 1:
            r = k * c[IX[order[0]]]
        else:
            r = k * c[IX[order[0]]] * c[IX[order[1]]] / 1e3       # m3/(kmol s) -> m3/(mol s)
        if rev:                                                   # Kc in mol/m3 (one mole -> two moles)
            Kc = np.exp(-(nu @ h - T * (nu @ s)) / (RG * T)) * 1e5 / (RG * T)
            r -= k * np.prod([c[i] for i in np.where(nu > 0)[0]]) / Kc
        out[j] = r
    return out, h


# ------------------------------------------------------------------ coil
@dataclass
class Coil:
    """Geometry and heating of the parallel coils. Lengths in m, fluxes in kW/m2 of outside area."""
    Di: float = 0.100
    wall: float = 0.010
    n_coils: int = 6
    legs: int = 4
    L_total: float = None             # default: from the radiant duty at the mean flux
    q_mean: float = 100.0
    k_wall: float = 20.0
    joule: bool = True                # heat generated in the wall (True) or entering at the outside (False)
    f_out: float = 0.06               # share of the generated heat lost from the outer surface
    f_darcy: float = 0.02
    K_bend: float = 0.5
    T_in: float = 923.15
    p_out: float = 2.5e5
    coke: float = 0.0                 # uniform coke layer (m): narrows the flow bore and adds a resistance

    def __post_init__(self):
        self.Do = self.Di + 2 * self.wall
        if self.L_total is None: self.L_total = BASE['Q_rad'] / (self.q_mean * np.pi * self.Do)
        self.L = self.L_total / self.n_coils                      # length of one path
        self.Df = self.Di - 2 * self.coke                         # bore open to flow
        self.A = np.pi / 4 * self.Df**2

    def wall_rise(self):
        """Rise from the bore to the hottest point of the wall, K per kW/m2 of useful flux."""
        ri, ro, k = self.Di / 2, self.Do / 2, self.k_wall
        if not self.joule: return 1e3 * ro * np.log(ro / ri) / k
        Q = 1e3 * 2 * np.pi * ro
        g = Q / (1 - self.f_out) / (np.pi * (ro**2 - ri**2))
        r = min(np.sqrt(ri**2 + Q / (np.pi * g)), ro)
        return -(np.pi * g * ((r**2 - ri**2) / 2 - ri**2 * np.log(r / ri)) - Q * np.log(r / ri)) / (2 * np.pi * k)

    def coke_rise(self, delta, k_coke):
        """Rise across a coke layer of thickness delta (m), K per kW/m2 of useful flux."""
        ri = self.Di / 2
        return 1e3 * (self.Do / 2) * np.log(ri / (ri - delta)) / k_coke


def _base():
    """Base-case flows and duty from furnace_model.py (executed in-process, unchanged)."""
    argv = sys.argv; sys.argv = ['furnace_model.py', os.path.join(tempfile.mkdtemp(), 'b.json')]
    with contextlib.redirect_stdout(io.StringIO()):
        ns = runpy.run_path(os.path.join(HERE, 'furnace_model.py'))
    sys.argv = argv
    return dict(Q_rad=ns['Q_rad'], F_ethane=ns['nE_tot'] / 3.6, F_steam=ns['nW'] / 3.6)          # kW, mol/s


BASE = _base()


def zones(*q):
    """Equal-length zones."""
    q = np.asarray(q, float)
    return lambda z: q[np.minimum((np.asarray(z) * len(q)).astype(int), len(q) - 1)]


def linear(a):
    """Linear profile of relative amplitude a: 1 + a (1 - 2 z)."""
    return lambda z: 1 + a * (1 - 2 * np.asarray(z))


def solve(coil, profile, scheme='primary', k_mult=1.0, h_mult=1.0, N=400, F_in=None, p_ends=None):
    """Integrate one path (RK4). The profile is rescaled to coil.q_mean. Returns a dict of profiles and results.
    p_ends=(inlet, outlet) in Pa imposes a linear pressure profile instead of the momentum balance."""
    N = 4 * round(N / 4)
    zc = (np.arange(N) + 0.5) / N; q = profile(zc); q = q * coil.q_mean / q.mean()
    F0 = np.zeros(len(SP))
    F0[IX['C2H6']], F0[IX['H2O']] = (BASE['F_ethane'], BASE['F_steam']) if F_in is None else F_in
    F0 = F0 / coil.n_coils
    m = F0 @ MW; G = m / coil.A; dx = coil.L / N
    fr = coil.f_darcy / coil.Df + coil.K_bend * (coil.legs - 1) / coil.L

    def rhs(y, qi):
        F, T, p = y[:-2], y[-2], y[-1]
        r, h = rates(F, T, p, scheme, k_mult)
        dF = coil.A * sum(rj * REACTIONS[j][0] for j, rj in enumerate(r) if rj != 0.0)
        dT = (qi * 1e3 * np.pi * coil.Do - dF @ h) / (F @ _tab(_CP, T))
        n = F.sum(); v = n * RG * T / (p * m)
        if p_ends is not None: return np.concatenate([dF, [dT, (p_ends[1] - p_ends[0]) / coil.L]])
        dp = -(fr * G**2 * v / 2 + G**2 * v * (dF.sum() / n + dT / T)) / (1 - G**2 * v / p)
        return np.concatenate([dF, [dT, dp]])

    def march(pin):
        Y = np.empty((N + 1, len(SP) + 2)); Y[0] = np.concatenate([F0, [coil.T_in, pin]])
        for i in range(N):
            y = Y[i]
            k1 = rhs(y, q[i]); k2 = rhs(y + dx / 2 * k1, q[i]); k3 = rhs(y + dx / 2 * k2, q[i]); k4 = rhs(y + dx * k3, q[i])
            Y[i + 1] = y + dx / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return Y

    if p_ends is None:                                            # secant on inlet pressure (on p^2, nearly linear)
        a = coil.p_out + 0.75e5; Ya = march(a); ea = Ya[-1, -1] - coil.p_out
        b = np.sqrt(max(a**2 - (Ya[-1, -1]**2 - coil.p_out**2), 1.02 * coil.p_out**2))
        for _ in range(8):
            Y = march(b); eb = Y[-1, -1] - coil.p_out
            if abs(eb) < 20.0: break
            a, b, ea = b, b - eb * (b - a) / (eb - ea), eb
        else: raise RuntimeError('inlet pressure not converged')
    else: Y = march(p_ends[0])

    Ym = 0.5 * (Y[1:] + Y[:-1]); T = Ym[:, -2]; p = Ym[:, -1]; F = Ym[:, :-2]
    n = F.sum(axis=1); v = n * RG * T / p                         # m3/s
    ks = np.unique(np.linspace(0, N - 1, 21).astype(int)); hk = []
    for i in ks:
        mu, k, cp = transport(F[i], T[i], p[i])
        hk.append(0.023 * (G * coil.Df / mu)**0.8 * (cp * mu / k)**0.4 * k / coil.Df)
    h_i = np.interp(np.arange(N), ks, hk) * h_mult
    # the film and wall act on the end-of-cell gas temperature, so zone-end peaks are not clipped
    Tg = Y[1:, -2] - 273.15
    TMT = Tg + q * (coil.Do / coil.Df) * 1e3 / h_i + coil.wall_rise() * q
    if coil.coke > 0: TMT = TMT + coil.coke_rise(coil.coke, K_COKE) * q
    e = Y[-1]; X = 1 - e[0] / F0[0]
    return dict(z=(np.arange(N) + 1) / N, q=q, Tg=Tg, TMT=TMT, X=1 - Y[1:, 0] / F0[0], p=Y[1:, -1] / 1e5, h=h_i, F_out=e[:-2] * coil.n_coils,
                peak=float(TMT.max()), z_peak=float((np.argmax(TMT) + 1) / N), X_out=float(X), COT=float(e[-2] - 273.15),
                tau_ms=float(1e3 * np.sum(coil.A * dx / v)), dp_bar=float((Y[0, -1] - Y[-1, -1]) / 1e5), p_in=float(Y[0, -1] / 1e5),
                G=float(G), sel=float(e[1] / (F0[0] - e[0])), T_mid=float(Tg[N // 2 - 1]), X_mid=float(1 - Y[N // 2, 0] / F0[0]))


def zone_peaks(res, m):
    return res['TMT'].reshape(m, -1).max(axis=1)


def equal_peak(coil, m, N=120, **kw):
    """Fluxes (kW/m2, mean q_mean) of m equal-length zones whose peak TMTs are equal, with kinetics."""
    def full(v): return np.append(v, m - np.sum(v))
    def err(v): return np.diff(zone_peaks(solve(coil, zones(*full(v)), N=N, **kw), m))
    s = least_squares(err, np.ones(m - 1), diff_step=0.01, x_scale=0.1, xtol=1e-4, ftol=1e-6)
    return full(s.x) * coil.q_mean


def in_phase_fluxes(coil, N=120, **kw):
    """Four leg fluxes with the lowest peak TMT whose leg voltages close without phase shift:
    V1 - V2 - V3 + V4 = 0, with V proportional to sqrt(q)."""
    def full(v):
        a, b = v[0], v[1]                                         # q1, q2; q3 and q4 from the mean and the closure
        f = lambda c: np.sqrt(a) + np.sqrt(max(4 - a - b - c, 1e-9)) - np.sqrt(b) - np.sqrt(c)
        try: c = brentq(f, 0.5, min(1.5, 4 - a - b - 0.3))
        except ValueError: return None
        return np.array([a, b, c, 4 - a - b - c])
    def obj(v):
        q = full(v)
        return 5e3 if q is None else solve(coil, zones(*q), N=N, **kw)['peak']
    s = minimize(obj, [1.12, 1.03], method='Nelder-Mead', options=dict(xatol=1e-3, fatol=0.05, maxfev=70,
                 initial_simplex=[[1.12, 1.03], [1.08, 1.05], [1.12, 0.99]]))
    return full(s.x) * coil.q_mean


def best_amplitude(coil, N=120, **kw):
    s = minimize_scalar(lambda a: solve(coil, linear(a), N=N, **kw)['peak'], bounds=(0.0, 0.35), method='bounded', options=dict(xatol=2e-3))
    return float(s.x)


# ------------------------------------------------------------------ circuit
RHO_EL = 1.15e-6
MU0 = 4e-7 * np.pi


def circuit(coil, q4, spacing=0.5, freq=60.0):
    """Four legs, inlet and outlet grounded; both bottom bends and the middle top bend are driven with leg
    voltages of alternating sign (+ - - +). DC values, and the AC reactance for a given leg spacing (m)."""
    leg = coil.L / coil.legs
    Rm = RHO_EL / (np.pi / 4 * (coil.Do**2 - coil.Di**2)); R = Rm * leg
    P = np.asarray(q4) * 1e3 * np.pi * coil.Do / (1 - coil.f_out) * leg          # W per leg
    I = np.sqrt(P / R); V = I * R
    n1, n3 = V[0], -V[3]; n2 = V[0] - V[1]
    i = np.array([n1, n2 - n1, n3 - n2, -n3]) / R                  # current inlet -> outlet, leg by leg
    inj = -np.diff(i)
    Xm = MU0 * freq * np.log(spacing / (coil.Do / 2))              # ohm/m = 2 pi f mu0/(2 pi) ln(D/r)
    return dict(leg_V=V.tolist(), leg_kA=(I / 1e3).tolist(), leg_kW=(P / 1e3).tolist(), closure_V=float(V[0] - V[1] - V[2] + V[3]),
                node_V=[float(n1), float(n2), float(n3)], feed_kA=(inj / 1e3).tolist(),
                feed_kW=(np.array([n1, n2, n3]) * inj / 1e3).tolist(), R_mohm_m=Rm * 1e3, X_mohm_m=Xm * 1e3,
                X_over_R=Xm / Rm, pf=1 / np.sqrt(1 + (Xm / Rm)**2), V_factor=np.sqrt(1 + (Xm / Rm)**2))


# ------------------------------------------------------------------ paper results
K_COKE = 6.46                         # W/m K, Towfighi et al. (2004)
LIM_CLEAN, LIM_MAX = 1000.0, 1100.0


def brief(r):
    return {k: r[k] for k in ('peak', 'z_peak', 'X_out', 'COT', 'tau_ms', 'dp_bar', 'p_in', 'sel', 'T_mid', 'X_mid', 'G')}


def coke_limit(coil, res):
    """Uniform coke thickness (mm) at which the peak TMT reaches 1100 C, gas side otherwise unchanged."""
    f = lambda d: float(np.max(res['TMT'] + coil.coke_rise(d, K_COKE) * res['q'])) - LIM_MAX
    return 1e3 * brentq(f, 0.0, 0.4 * coil.Di / 2) if f(0) < 0 else 0.0


def case(name, coil, prof, N=400):
    r = solve(coil, prof, N=N); ext = Coil(**{**_geom(coil), 'joule': False})
    full = solve(coil, prof, scheme='full', N=N)
    out = dict(case=name, **brief(r))
    qs = np.unique(np.round(r['q'], 1))[::-1]
    out['fluxes'] = [float(r['q'][int((j + 0.5) * N / 4)]) for j in range(4)] if len(qs) <= 4 else [float(r['q'][0]), float(r['q'][-1])]
    out['peak_screening'] = screening_peak(coil, prof)
    out['peak_external'] = float(np.max(r['TMT'] + (ext.wall_rise() - coil.wall_rise()) * r['q']))
    out['peak_h_minus10'] = solve(coil, prof, h_mult=0.9, N=N)['peak']
    out['peak_k_half'] = solve(coil, prof, k_mult=0.5, N=N)['peak']
    out['peak_k_double'] = solve(coil, prof, k_mult=2.0, N=N)['peak']
    out['peak_coke3'] = float(np.max(r['TMT'] + coil.coke_rise(0.003, K_COKE) * r['q']))
    out['peak_coke5'] = float(np.max(r['TMT'] + coil.coke_rise(0.005, K_COKE) * r['q']))
    out['coke_mm_to_1100'] = coke_limit(coil, r)
    out['full_scheme'] = dict(brief(full))
    return out


def screening_peak(coil, prof, N=800):
    """Peak TMT of the screening model of furnace_model.py: gas temperature proportional to the heat absorbed, 650 to 850 C."""
    d = json.load(open(os.path.join(HERE, 'furnace_model_results.json')))['4_2_coil_design']
    z = (np.arange(N) + 0.5) / N; q = prof(z); q = q * coil.q_mean / q.mean()
    return float(np.max(650 + 200 * np.cumsum(q) / q.sum() + q * (coil.Do / coil.Di) * 1e3 / (d['h_in'] + (d['h_out'] - d['h_in']) * z) + coil.wall_rise() * q))


def _geom(c):
    return dict(Di=c.Di, wall=c.wall, n_coils=c.n_coils, legs=c.legs, L_total=c.L_total, q_mean=c.q_mean)


def validation():
    """Published ethane-coil data, two checks.
    1. Coil of Ramirez Hernandez (2012), Tables 4-5: 0.108 m bore, 86.77 m, 2027.9 kg/h ethane, 0.4 kg/kg steam, 640 C and
       2.35 bar at the inlet; outlet about 1112.6 K (model there, 6 K from the plant), conversion about 62 %. Flux and outlet
       pressure are not tabulated, so a uniform flux is set to reproduce the outlet temperature, a linear pressure profile is
       imposed for outlet pressures of 1.4 to 2.0 bar, and conversion and dry composition are predicted.
    2. Plant yields at 65.8 % conversion from Yancheshmeh et al. (2013), as tabulated by Moreira (2015): the full scheme
       on the paper's coil, read at the same conversion."""
    n = 2027.9 / 3600 / MW[0]; F = (n, 0.4 * 2027.9 / 3600 / MW[3])
    def dry(Fo):
        d = np.delete(Fo, IX['H2O']); return dict(zip([s for s in SP if s != 'H2O'], (100 * d / d.sum()).tolist()))
    out = {}
    for scheme in ('primary', 'full'):
        for po in (1.4, 1.7, 2.0):
            for T in (1106.6, 1112.6, 1118.6):
                def run(q): return solve(Coil(Di=0.108, wall=0.010, n_coils=1, legs=8, L_total=86.77, q_mean=q, T_in=913.15),
                                         zones(1), scheme=scheme, F_in=F, p_ends=(2.35e5, po * 1e5), N=200)
                q = brentq(lambda q: run(q)['COT'] + 273.15 - T, 35, 85, xtol=0.02); r = run(q)
                out[f'{scheme}, {po} bar, {T} K'] = dict(brief(r), q_kWm2=q, dry_molpct=dry(r['F_out']))
    out['industrial_1'] = dict(X_out=0.62, T_out_K=1112.6, dry_molpct=dict(H2=35.15, C2H4=32.71, C2H6=24.74, CH4=5.19, C3H6=0.73, C3H8=0.043, C4H6=0.53))
    q = brentq(lambda q: solve(Coil(L_total=Coil().L_total, q_mean=q), zones(1), scheme='full', N=200)['X_out'] - 0.658, 85, 110, xtol=0.02)
    r = solve(Coil(L_total=Coil().L_total, q_mean=q), zones(1), scheme='full', N=200)
    out['yields at X=0.658'] = dict(brief(r), q_kWm2=q, dry_molpct=dry(r['F_out']))
    out['industrial_2'] = dict(X_out=0.658, sel=0.871, dry_molpct=dict(H2=37.36, CH4=5.81, C2H2=0.27, C2H4=34.56, C2H6=20.6, C3H6=0.51, C3H8=0.08, C4H6=0.44))
    return out


if __name__ == '__main__':
    import time; t0 = time.time(); R = {}
    b = Coil(); R['base'] = dict(Q_rad_kW=BASE['Q_rad'], L_total=b.L_total, wall_rise_joule=100 * b.wall_rise())
    old = json.load(open(os.path.join(HERE, 'coil_revision_results.json')))['equal_peak_fluxes']
    q2, q4, qf, a = equal_peak(b, 2), equal_peak(b, 4), in_phase_fluxes(b), best_amplitude(b)
    R['fluxes'] = dict(two_zone=q2.tolist(), four_zone=q4.tolist(), four_zone_in_phase=qf.tolist(), best_linear_amplitude=a)
    R['cases'] = [case('uniform', b, zones(1)), case('two zones, screening fluxes', b, zones(*old['2 zones Joule'])),
                  case('one zone per leg, screening fluxes', b, zones(*old['4 zones Joule'])), case('linear 34 %', b, linear(0.34)),
                  case('two zones, equal-peak', b, zones(*q2)), case('one zone per leg, equal-peak', b, zones(*q4)),
                  case('one zone per leg, in-phase', b, zones(*qf)), case('best linear', b, linear(a))]
    print('cases', time.time() - t0)
    R['circuit_in_phase'] = {f'{d} m': circuit(b, qf, d) for d in (0.3, 0.5, 1.0)}
    R['circuit_screening_fluxes'] = circuit(b, old['4 zones Joule'])
    R['circuit_two_zone'] = {}
    leg = b.L / 4; Rm = RHO_EL / (np.pi / 4 * (b.Do**2 - b.Di**2))
    for lab, q in zip(('A', 'B'), q2):
        P = q * 1e3 * np.pi * b.Do / 0.94 * leg; I = np.sqrt(P / (Rm * leg))
        R['circuit_two_zone'][lab] = dict(flux=float(q), V=float(I * Rm * leg), leg_kA=float(I / 1e3), feed_kA=float(2 * I / 1e3), kW=float(2 * P / 1e3))
    # bores: geometry and coil count from bore_sensitivity.py, fluxes re-optimized with kinetics
    rows = json.load(open(os.path.join(HERE, 'bore_sensitivity_results.json')))['rows']; R['bores'] = []
    for r in rows:
        c = Coil(Di=r['Di_mm'] / 1e3, wall=r['wall_mm'] / 1e3, n_coils=r['coils'])
        q = equal_peak(c, 2); lg = c.L / 4; Rr = RHO_EL / (np.pi / 4 * (c.Do**2 - c.Di**2))
        I = np.sqrt(q * 1e3 * np.pi * c.Do / 0.94 / Rr)
        u = solve(c, zones(1)); s = solve(c, zones(*q))
        R['bores'].append(dict(Di_mm=r['Di_mm'], wall_mm=r['wall_mm'], coils=r['coils'], leg_m=lg, phi=r['phi'], uniform=u['peak'], fluxes=q.tolist(),
            peak_k_half=solve(c, zones(*q), k_mult=0.5)['peak'], peak_k_double=solve(c, zones(*q), k_mult=2.0)['peak'],
            peak_h_minus10=solve(c, zones(*q), h_mult=0.9)['peak'], coke_mm_to_1100=coke_limit(c, s),
            peak_coke3=float(np.max(s['TMT'] + c.coke_rise(0.003, K_COKE) * s['q'])),
            feed_kA=float(2 * I.max() / 1e3), all_feeds_kA=float(2 * I.sum() / 1e3 * c.n_coils), **brief(s)))
    print('bores', time.time() - t0)
    # coil shortened to the 300 ms length of the residence-time criterion
    base = json.load(open(os.path.join(HERE, 'furnace_model_results.json')))['4_coil_sizing']
    c = Coil(L_total=base['L_from_tau_m'], q_mean=base['avg_flux_to_match_tau_kWm2']); q = equal_peak(c, 4)
    R['short_coil'] = dict(fluxes=q.tolist(), uniform=solve(c, zones(1))['peak'], **brief(solve(c, zones(*q))))
    # dilution steam 0.3 kg/kg, same arrangement (literature_designs.py gives the duty and length)
    sr = json.load(open(os.path.join(HERE, 'literature_results.json')))['steam_ratio']['0.3']
    F03 = (BASE['F_ethane'], 0.6 * BASE['F_steam']); c = Coil(L_total=sr['L_flux_m']); q = equal_peak(c, 2, F_in=F03)
    R['steam_0.3'] = dict(uniform=solve(c, zones(1), F_in=F03)['peak'], fluxes=q.tolist(), **brief(solve(c, zones(*q), F_in=F03)))
    R['amplitude_sweep'] = dict(a=np.linspace(-0.1, 0.4, 26).tolist())
    for lab, km in [('nominal', 1.0), ('half', 0.5), ('double', 2.0)]:
        R['amplitude_sweep'][lab] = [solve(b, linear(x), k_mult=km, N=160)['peak'] for x in R['amplitude_sweep']['a']]
    R['profiles'] = {}
    for lab, pf in [('uniform', zones(1)), ('two_zone', zones(*q2)), ('in_phase', zones(*qf)), ('screening4', zones(*old['4 zones Joule']))]:
        s = solve(b, pf); R['profiles'][lab] = {k: s[k][3::4].tolist() for k in ('z', 'q', 'Tg', 'TMT', 'X', 'p')}
    R['validation'] = validation()
    R['grid_check'] = {str(n): solve(b, zones(*q2), N=n)['peak'] for n in (120, 400, 800)}
    json.dump(R, open(os.path.join(HERE, 'kinetic_coil_results.json'), 'w'), indent=1, default=float)
    print('done', time.time() - t0)
