"""
Draws the graphical abstract from the results files (furnace_model, extended, literature).
Usage:  python graphical_abstract.py [--schematic]   (writes ../graphical_abstract[_schematic].pdf and .png)
Needs:  numpy, matplotlib
Elsevier asks for at least 1328 x 531 px (w x h); this is drawn at 16 x 6.4 in and saved at 150 dpi (2400 x 960 px).
The furnace picture (../figures/furnace_3d.png) is a render of the conceptual 3D model of the electric furnace (design E1),
made with Claude 3D Builds; it is schematic, not a detailed equipment drawing.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.image as mpimg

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
fig.text(0.5, 0.955, 'Fired vs electric ethane cracking furnace at equal duty (50 kt/y ethylene)',
         ha='center', va='center', fontsize=18, fontweight='bold', color=INK)

def head(ax, n, s, x):
    fig.text(X0 + XS * x, 0.855, f'{n}  {s}', ha='left', va='center', fontsize=16, fontweight='bold', color=INK)

# ---------------- 0. the electric furnace: 3D render (default) or drawn schematic (--schematic)
import sys
SCHEMATIC = '--schematic' in sys.argv
if not SCHEMATIC:
    img = mpimg.imread(os.path.join(HERE, '..', 'figures', 'furnace_3d.png'))
    h_px, w_px = img.shape[:2]
    axr = fig.add_axes([0.0, 0.03, 0.30, 0.80]); axr.imshow(img); axr.set_axis_off()
    axr.set_xlim(-330, w_px + 40); axr.set_ylim(h_px + 10, -10)
    fig.text(0.012, 0.855, '1  Electric furnace (E1)', ha='left', va='center', fontsize=16, fontweight='bold', color=INK)
    callouts = [  # (text, point on picture in px, text position in px)
        ('Steam drum and\nquench exchangers', (250, 95), (-320, 60)),
        ('6 Joule-heated coils\n× 4 legs, 100 mm bore', (270, 410), (-320, 300)),
        ('Electric feed\npreparation\n(boiler, heaters)', (165, 500), (-320, 520)),
        ('Two-zone busbars\n(falling flux)', (375, 700), (-320, 740)),
        ('Thyristors and\ntransformer', (505, 600), (470, 470)),
    ]
    for txt, pt, tp in callouts:
        axr.annotate(txt, xy=pt, xytext=tp, fontsize=12, color=INK, va='center', ha='left',
                     arrowprops=dict(arrowstyle='-', color=INK2, lw=1.0, shrinkA=2, shrinkB=2))

    fig.text(0.012, 0.035, 'Conceptual 3D model, rendered with an AI-assisted CAD tool\n(Claude 3D Builds); schematic, not to detailed design', fontsize=10, color=INK2)

else:
    from matplotlib.patches import Rectangle, FancyArrowPatch
    ax0 = fig.add_axes([0.005, 0.03, 0.29, 0.80]); ax0.set_xlim(0, 10); ax0.set_ylim(0, 11.2); ax0.set_axis_off()
    fig.text(0.012, 0.855, '1  Electric furnace (E1)', ha='left', va='center', fontsize=16, fontweight='bold', color=INK)
    # insulated box
    ax0.add_patch(Rectangle((3.0, 1.6), 4.6, 6.6, fc='#f6efe4', ec=INK2, lw=2.0))
    ax0.text(5.5, 5.0, 'Insulated enclosure', ha='center', va='center', rotation=90, fontsize=11, color=INK2)
    # one serpentine coil, 4 legs: inlet top-left, outlet top-right
    xs = [3.7, 4.9, 6.1, 7.3]; top, bot = 7.7, 2.3
    zc = [ORANGE, ORANGE, YELLOW, YELLOW]
    for k, x in enumerate(xs):
        ax0.plot([x, x], [bot, top], color=zc[k], lw=7, solid_capstyle='butt')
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
    ax0.text(0.2, 4.6, 'One of 6 coils,\n4 legs × 13.1 m,\n100 mm bore,\nheated in the\ntube wall', ha='left', va='center', fontsize=11, color=INK)
    ax0.text(0.2, 2.2, 'Top nodes\ngrounded;\npower fed at\nbottom bends', ha='left', va='center', fontsize=10, color=INK2)
    fig.text(0.012, 0.035, 'Schematic by the authors; not to scale', fontsize=10, color=INK2)

# ---------------- 1. where the energy goes
ax = ax_at(0.085, 0.29, 0.215, 0.5)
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
    ax.text(tot / 1e3 + 0.5, y, f'{tot/1e3:.1f} MW', va='center', fontsize=14, color=INK, fontweight='bold')
ax.text(rad / 2e3, 1, 'Reaction\n+ coil', ha='center', va='center', fontsize=11, color='white')
ax.text((rad + prep / 2) / 1e3, 1, 'Feed\nprep', ha='center', va='center', fontsize=11, color=INK)
ax.text((rad + prep + c52['Q_surplus_kW'] / 2) / 1e3, 1.45, 'steam\nexport', ha='center', va='center', fontsize=11, color=INK2)
ax.text((e7['grid'] + rad + prep) / 2e3, -0.42, 'losses', ha='center', va='center', fontsize=11, color=INK2)
ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in rows], fontsize=15, color=INK)
ax.set_xlim(0, 38); ax.set_ylim(-0.45, 1.75); ax.set_xlabel('Energy input (MW)', fontsize=13)
ax.tick_params(axis='x', labelsize=12); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
ax.grid(axis='x', color=GRID, lw=0.8)
fig.text(X0 + XS * 0.02, 0.035, f'Feed preparation is {100*prep/(rad+prep):.0f}% of process heat: recovered\nfrom flue gas when fired, supplied as power when electric', fontsize=12, color=INK)
head(ax, '2', 'Where the energy goes', 0.02)

# ---------------- 2. tube-metal temperature
ax = ax_at(0.415, 0.29, 0.235, 0.5)
_CRJ = json.load(open(os.path.join(HERE, 'coil_revision_results.json')))
CR = _CRJ['fig4_profiles']; TC = _CRJ['tmt_cases']
for k, c, lab, dy in [('uniform 100', ORANGE, 'Uniform flux', 8),
                      ('two zones equal-peak (Joule wall)', GREEN, 'Two zones', 8),
                      ('four zones equal-peak, one per leg (Joule wall)', BLUE, 'One zone per leg', -58)]:
    d = CR[k]; z = np.array(d['z']); z = z / z[-1]; T = np.array(d['TMT'])
    ip = int(np.argmax(T))
    ax.plot(z, T, color=c, lw=3, label=lab)
    ax.plot([z[ip]], [T[ip]], 'o', ms=9, color=c, mec='white', mew=1.5, zorder=5)
    pk = next((c_['peak_joule_wall_C'] for c_ in TC if c_['case'] == k), T[ip])
    if k.startswith('uni') or k.startswith('four'):
        ax.text(z[ip] - 0.03, T[ip] + dy, f"peak {pk:.0f} °C", ha='right', fontsize=13.5, color=INK, fontweight='bold')
ax.axhline(1000, color=INK, lw=1.5, ls='--'); ax.text(0.02, 1003, 'TMT limit 1000 °C', fontsize=12, color=INK, va='bottom')
ax.set_xlim(0, 1.0); ax.set_ylim(880, 1085)
ax.set_xlabel('Fraction of coil length', fontsize=13); ax.set_ylabel('Tube-metal temperature (°C)', fontsize=13)
ax.tick_params(labelsize=12); ax.grid(color=GRID, lw=0.8)
ax.legend(loc='upper left', fontsize=10.5, frameon=False, handlelength=1.5, borderaxespad=0.2, labelspacing=0.3)
head(ax, '3', 'Zoning lowers TMT', 0.36)

# ---------------- 3. break-even
ax = ax_at(0.8, 0.29, 0.18, 0.5)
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

fig.text(0.985, 0.035, 'Integration lifts the plant-boundary break-even; valuing steam\nand H$_2$ consistently brings all designs to 0.18–0.26 t CO$_2$/MWh', ha='right', fontsize=12, color=INK)
out = os.path.join(HERE, '..', 'graphical_abstract' + ('_schematic' if SCHEMATIC else ''))
fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=150)
print('written', os.path.abspath(out) + '.pdf/.png')
