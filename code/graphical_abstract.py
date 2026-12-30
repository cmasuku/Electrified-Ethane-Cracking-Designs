"""
Draws the graphical abstract from the results files (furnace_model, extended, literature, kinetic_coil).
Usage:  python graphical_abstract.py   (writes ../graphical_abstract.pdf/.png)
Needs:  numpy, matplotlib
Elsevier asks for at least 1328 x 531 px (w x h); this is drawn at 16 x 6.4 in and saved at 150 dpi (2400 x 960 px).
Panel 1 is drawn by the script (no generative image tool). The coil legs and the panel-2 curve share one color scale:
the two-zone tube-metal temperature from the kinetic coil model (kinetic_coil.py).
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'furnace_model_results.json')))
X = json.load(open(os.path.join(HERE, 'extended_results.json')))
L = json.load(open(os.path.join(HERE, 'literature_results.json')))

BLUE, ORANGE, AQUA, YELLOW, GREEN = '#257de0', '#f47230', '#00b894', '#f2a600', '#008a17'
GREY = '#9aa0a6'
INK, INK2, GRID, LOSS = '#191919', '#666666', '#e3e3e3', '#b4b4b4'
plt.rcParams.update({'font.family': 'serif', 'font.size': 15, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.axisbelow': True, 'pdf.fonttype': 42})

fig = plt.figure(figsize=(16, 6.4))
X0, XS = 0.30, 0.685   # charts occupy the right 70 % of the width
def ax_at(x, y, w, h):
    return fig.add_axes([X0 + XS * x, y, XS * w, h])
fig.text(0.5, 0.955, 'Fired vs Electric Ethane Cracking Furnace at Equal Duty (50 kt/y ethylene)',
         ha='center', va='center', fontsize=18, fontweight='bold', color=INK)

def head(ax, n, s, x):
    fig.text(X0 + XS * x, 0.855, f'{n}  {s}', ha='left', va='center', fontsize=16, fontweight='bold', color=INK)

# ---------------- 0. the electric furnace: drawn schematic
_KCJ = json.load(open(os.path.join(HERE, 'kinetic_coil_results.json')))
CR = _KCJ['profiles']
TWO = 'two_zone'
from matplotlib import cm, colors as mcolors
TMAP = mcolors.LinearSegmentedColormap.from_list('tmt', ['#2c3e91', '#7b3fa0', '#d9475a', '#f47230', '#ffd23f'])
TNORM = mcolors.Normalize(880, 1040)
def tmt_two_zone(s):
    d = CR[TWO]; return np.interp(s, np.array(d['z']), np.array(d['TMT']))

from matplotlib.patches import Rectangle, FancyArrowPatch
ax0 = fig.add_axes([0.005, 0.03, 0.29, 0.80]); ax0.set_xlim(0, 10); ax0.set_ylim(0, 11.2); ax0.set_axis_off()
fig.text(0.012, 0.855, '1  Electric furnace (E1)', ha='left', va='center', fontsize=16, fontweight='bold', color=INK)
# insulated box
ax0.add_patch(Rectangle((3.0, 1.6), 4.6, 6.6, fc='#f6efe4', ec=INK2, lw=2.0))
ax0.text(5.5, 5.0, 'Insulated enclosure', ha='center', va='center', rotation=90, fontsize=11, color=INK2)
# one serpentine coil, 4 legs: inlet top-left, outlet top-right
xs = [3.7, 4.9, 6.1, 7.3]; top, bot = 7.7, 2.3
zc = [ORANGE, ORANGE, YELLOW, YELLOW]
for k, x in enumerate(xs):     # legs colored by the two-zone TMT (kinetic, re-optimized), as in panel 2
    f = np.linspace(0, 1, 60)
    sfrac = (k + (f if k % 2 == 0 else 1 - f)) / 4          # f from the top of the leg
    yy = top - f * (top - bot)
    for j in range(59):
        ax0.plot([x, x], [yy[j], yy[j + 1]], color=TMAP(TNORM(tmt_two_zone(0.5 * (sfrac[j] + sfrac[j + 1])))), lw=7, solid_capstyle='butt')
for (x1, x2, y) in [(xs[0], xs[1], bot), (xs[1], xs[2], top), (xs[2], xs[3], bot)]:
    ax0.plot([x1, x2], [y, y], color=INK2, lw=4)
# grounded top nodes
for x in (xs[0], (xs[1] + xs[2]) / 2, xs[3]):
    ax0.plot([x, x], [top, top + 0.35], color=INK, lw=1.2)
    for dy, w in [(0.35, 0.22), (0.47, 0.14), (0.57, 0.07)]:
        ax0.plot([x - w, x + w], [top + dy, top + dy], color=INK, lw=1.2)
# feeds at the two bottom bends
for (xm, lab, c) in [((xs[0] + xs[1]) / 2, 'Zone A', ORANGE), ((xs[2] + xs[3]) / 2, 'Zone B', YELLOW)]:
    ax0.plot([xm, xm], [bot, 1.0], color=c, lw=3)
    ax0.text(xm - 0.12, 1.25, lab, ha='right', va='center', fontsize=10.5, color=INK)
ax0.plot([(xs[0] + xs[1]) / 2, 7.95], [1.0, 1.0], color=INK2, lw=1.2, ls=':')
ax0.add_patch(Rectangle((7.95, 0.45), 2.0, 1.4, fc='#e8eef7', ec=INK2, lw=1.5))
ax0.text(8.95, 1.15, 'Thyristors,\ntransformer', ha='center', va='center', fontsize=9.5, color=INK)
# feed preparation and outlet
ax0.add_patch(Rectangle((0.2, 6.6), 2.3, 1.6, fc='#fde3d6', ec=INK2, lw=1.5))
ax0.text(1.35, 7.4, 'Electric feed\npreparation\n25 → 650 °C', ha='center', va='center', fontsize=10.5, color=INK)
ax0.add_patch(FancyArrowPatch((2.5, 7.9), (xs[0], 7.9), arrowstyle='-|>', mutation_scale=14, color=INK, lw=1.5))
ax0.add_patch(FancyArrowPatch((xs[3], 8.0), (xs[3] + 0.0, 9.0), arrowstyle='-|>', mutation_scale=14, color=INK, lw=1.5))
ax0.text(xs[3] - 0.2, 9.1, 'Cracked gas, 850 °C,\nto quench exchanger', ha='right', va='bottom', fontsize=10.5, color=INK)
ax0.text(0.2, 4.6, 'One of 6 coils,\n4 legs × 13.1 m,\n100 mm bore,\nheated in the\ntube wall;\ncolored by TMT', ha='left', va='center', fontsize=11, color=INK)
ax0.text(0.2, 2.2, 'Top nodes\ngrounded;\npower fed at\nbottom bends', ha='left', va='center', fontsize=10, color=INK2)
fig.text(0.012, 0.035, 'Schematic illustration of E1; not to scale', fontsize=10, color=INK2)

# ---------------- 2. tube-metal temperature (kinetic coil model), linked to the coil in panel 1
ax = ax_at(0.075, 0.29, 0.235, 0.44)
from matplotlib.collections import LineCollection
for k, c, ls, lab in [('uniform', GREY, '-', 'Uniform flux'),
                      ('screening4', ORANGE, '--', 'Steep zones (screening model)'),
                      (TWO, None, '-', 'Two gentle zones (selected)'),
                      ('in_phase', BLUE, '-', 'One zone per leg, in phase')]:
    d = CR[k]; z = np.array(d['z']); T = np.array(d['TMT'])
    ip = int(np.argmax(T))
    if c is None:   # the two-zone curve carries the same colors as the coil in panel 1
        pts = np.array([z, T]).T.reshape(-1, 1, 2); segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        brk = np.abs(np.diff(T)) < 8; segs = segs[brk]
        lc = LineCollection(segs, cmap=TMAP, norm=TNORM, lw=4.5, zorder=4); lc.set_array(0.5 * (T[:-1] + T[1:])[brk]); ax.add_collection(lc)
        ax.plot([], [], color='#d9475a', lw=4.5, label=lab)
        ax.plot([z[ip]], [T[ip]], 'o', ms=9, color=TMAP(TNORM(T[ip])), mec='white', mew=1.5, zorder=5)
        pk2 = T[ip]
        continue
    ax.plot(z, T, color=c, lw=2.2, ls=ls, label=lab, zorder=3)
    ax.plot([z[ip]], [T[ip]], 'o', ms=8, color=c, mec='white', mew=1.5, zorder=5)
pk_u = max(CR['uniform']['TMT']); _Ts = np.array(CR['screening4']['TMT']); pk_s = _Ts.max(); zs_ = CR['screening4']['z'][int(_Ts.argmax())]
ax.text(0.97, pk_u + 5, f'{pk_u:.0f} °C', ha='right', va='bottom', fontsize=12.5, color=INK, fontweight='bold')
ax.text(zs_ + 0.03, pk_s + 4, f'{pk_s:.0f} °C', ha='left', va='bottom', fontsize=12.5, color=ORANGE, fontweight='bold')
ax.text(0.275, pk2 + 5, f'{pk2:.0f} °C', ha='left', va='bottom', fontsize=12.5, color='#d9475a', fontweight='bold')
ax.axhline(1000, color=INK, lw=1.5, ls=':', label='Clean-tube target, 1000 °C')
for xb in (0.25, 0.5, 0.75): ax.axvline(xb, color=GRID, lw=1.2, zorder=0)
ax.set_xlim(0, 1.0); ax.set_ylim(780, 1080)
ax.set_xlabel('Fraction of coil length', fontsize=13); ax.set_ylabel('Tube-metal temperature (°C)', fontsize=13)
ax.tick_params(labelsize=12); ax.grid(axis='y', color=GRID, lw=0.8)
ax.legend(loc='lower right', fontsize=9.5, frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.2, ncol=1)
# leg strip above the plot: the four legs of one coil, in flow order
from matplotlib.patches import Rectangle as _R
legs_lab = ['Leg 1', 'Leg 2', 'Leg 3', 'Leg 4']
for j in range(4):
    ax.add_patch(_R((j * 0.25 + 0.004, 1.015), 0.242, 0.06, transform=ax.get_xaxis_transform(), clip_on=False,
                    fc=TMAP(TNORM(tmt_two_zone(j * 0.25 + 0.2))), ec='white', lw=1))
    ax.text(j * 0.25 + 0.125, 1.045, legs_lab[j], transform=ax.get_xaxis_transform(), ha='center', va='center', fontsize=10.5, color='white', fontweight='bold')
for xa, xb_, lab in [(0.0, 0.5, 'Zone A'), (0.5, 1.0, 'Zone B')]:
    ax.annotate('', xy=(xa + 0.01, 1.10), xytext=(xb_ - 0.01, 1.10), xycoords=ax.get_xaxis_transform(),
                arrowprops=dict(arrowstyle='|-|', color=INK2, lw=1.0, mutation_scale=4))
    ax.text((xa + xb_) / 2, 1.13, lab, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=11, color=INK)
# color scale shared by the coil in panel 1 and this curve, set against the temperature axis
cax = fig.add_axes([X0 + XS * 0.075 - 0.0065, 0.29 + 0.44 * (880 - 780) / 300, 0.005, 0.44 * 160 / 300])
cax.imshow(np.linspace(1040, 880, 100)[:, None], aspect='auto', cmap=TMAP, norm=TNORM); cax.set_axis_off()
fig.text(X0 + XS * 0.02, 0.035, f'Kinetic coil model: gentle zones give {pk2:.0f} °C,\nsteep zones are worse than uniform', fontsize=11.5, color=INK)
head(ax, '2', 'Gentle zoning lowers TMT', 0.02)

# ---------------- 1. where the energy goes
ax = ax_at(0.46, 0.29, 0.19, 0.44)
e3, c52, e7 = R['3_energy_balance'], R['5_2_convection'], R['7_1_electric']['load_kW']
fired = R['8_comparison']['fired_LHV_MW'] * 1e3
rad, prep = e3['Q_rad_kW'], e3['Q_feed_prep_kW']
rows = [('Gas-fired', [rad, prep, c52['Q_surplus_kW'], fired - rad - prep - c52['Q_surplus_kW']], fired),
        ('Electric', [rad, prep, 0.0, e7['grid'] - rad - prep], e7['grid'])]
cols = [BLUE, ORANGE, AQUA, LOSS]
for i, (lab, vals, tot) in enumerate(rows):
    y = 1 - i; left = 0
    for v, c in zip(vals, cols):
        if v > 0:
            ax.barh(y, v / 1e3, left=left / 1e3, height=0.58, color=c, edgecolor='white', linewidth=2)
        left += v
    ax.text(tot / 1e3 + 0.5, y, f'{tot/1e3:.1f} MW', va='center', fontsize=13, color=INK, fontweight='bold')
ax.text(rad / 2e3, 1, 'Reaction\n+ coil', ha='center', va='center', fontsize=10, color='white')
ax.text((rad + prep / 2) / 1e3, 1, 'Feed\nprep', ha='center', va='center', fontsize=10, color=INK)
ax.text((rad + prep + c52['Q_surplus_kW'] / 2) / 1e3, 1.45, 'steam\nexport', ha='center', va='center', fontsize=11, color=INK2)
ax.text((e7['grid'] + rad + prep) / 2e3, -0.44, 'losses', ha='center', va='center', fontsize=11, color=INK2)
ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows], fontsize=15, color=INK)
ax.set_xlim(0, 38); ax.set_ylim(-0.62, 1.75); ax.set_xlabel('Energy input (MW)', fontsize=13)
ax.tick_params(axis='x', labelsize=12); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
ax.grid(axis='x', color=GRID, lw=0.8)
fig.text(X0 + XS * 0.385, 0.035, f'Feed preparation is {100*prep/(rad+prep):.0f}% of process heat:\nrecovered from flue gas when fired,\nsupplied as power when electric', fontsize=11.5, color=INK)
head(ax, '3', 'Where the energy goes', 0.385)

# ---------------- 3. break-even
ax = ax_at(0.82, 0.29, 0.165, 0.44)
e2 = L['E2_interchange']; h1 = L['H1_hybrid']['ideal']; cmp_ = R['8_comparison']
names = ['E1 electric', 'E2 interchange', 'H1 hybrid']
plant = [cmp_['breakeven_grid_intensity_t_MWh'], e2['breakeven_CI_fuel_basis'], h1['breakeven_CI']]
SV = L['F1_steam_valuation']['designs']
cons = [SV[k]['consistent_basis'] for k in ('E1', 'E2', 'H1')]
stm = [SV[k]['consistent_plus_F1_steam'] for k in ('E1', 'E2', 'H1')]
grid_MW = [R['7_1_electric']['load_kW']['grid'] / 1e3, e2['grid_kW'] / 1e3, h1['grid_kW'] / 1e3]
y = np.arange(3)[::-1]
for off, vals, col, lab in [(0.27, plant, BLUE, 'Plant boundary'), (0.0, cons, ORANGE, 'Steam & H$_2$ valued as fuel'),
                            (-0.27, stm, GREY, '+ fired-furnace steam replaced')]:
    ax.barh(y + off, vals, height=0.26, color=col, edgecolor='white', lw=1.2, label=lab)
    for yi, v in zip(y, vals):
        ax.text(v + 0.008, yi + off, f'{v:.2f}', va='center', fontsize=11.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([f'{n}\n{g:.1f} MW grid' for n, g in zip(names, grid_MW)], fontsize=12, color=INK)
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_xlim(0, 0.55); ax.set_ylim(-0.6, 3.6); ax.set_xlabel('Break-even CO$_2$ (t/MWh)', fontsize=12)
ax.tick_params(axis='x', labelsize=12); ax.grid(axis='x', color=GRID, lw=0.8)
ax.legend(loc='upper center', bbox_to_anchor=(0.35, 1.0), ncol=1, fontsize=11, frameon=False, handlelength=1.2)
head(ax, '4', 'When electric cuts CO$_2$', 0.70)

fig.text(0.985, 0.035, 'Integration lifts the plant-boundary\nbreak-even; valuing steam and H$_2$\nconsistently gives 0.18–0.26 t CO$_2$/MWh', ha='right', fontsize=11.5, color=INK)
out = os.path.join(HERE, '..', 'graphical_abstract')
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=150)
print('written', os.path.abspath(out) + '.pdf/.png')
