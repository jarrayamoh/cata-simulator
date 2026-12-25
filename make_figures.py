"""Figures of the paper, written as vector PDF and as 300 dpi PNG.
fig1_frontier: DMR versus dispatcher utilization of every estimator in the Phase 1 pilot, with 95% bootstrap
               intervals over seeds on both axes (10 and 25 nodes, P = 2 s).
fig3_forest:   Phase 2 confirmation, adaptive minus each other arm in DMR (pp), mean and 95% paired bootstrap interval,
               per scenario, with the noninferiority margin.
fig2_paired:   per-seed paired differences behind the primary analysis."""
import os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('results/figures', exist_ok=True)
TXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, GREEN, GREY = '#257de0', '#f47230', '#00b894', '#8a8a8a'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT,
                     'xtick.color': MUTED, 'ytick.color': MUTED})
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})   # embed TrueType fonts
rng = np.random.default_rng(3)


def save(fig, name):
    fig.savefig(f'results/figures/{name}.pdf', metadata={'CreationDate': None})
    fig.savefig(f'results/figures/{name}.png', dpi=300); plt.close(fig)


def bci(v):
    v = np.asarray(v, float); b = rng.choice(v, (10000, len(v))).mean(1)
    return np.quantile(b, .025), np.quantile(b, .975)


# ---------------------------------------------------------------------------------------------------------- figure 1
d = pd.read_csv('results/phase1/pilot_r2.csv')   # r5 (review M12): the file a full rebuild writes
FAM = {'Risk-K32': ('fixed', 'K32'), 'Risk-K128': ('fixed', 'K128'), 'Risk-K512': ('fixed', 'K512'),
       'Risk-K2048': ('fixed', 'K2048'), 'Empirical-exact': ('exact', 'Exact'),
       'Prog-stat-z2': ('stat', 'Stat2'), 'Prog-stat': ('stat', 'Stat3'), 'Prog-cert': ('cert', 'Cert')}
COL = {'fixed': BLUE, 'exact': ORANGE, 'stat': GREEN, 'cert': GREEN}
MK = {'fixed': 'o', 'exact': 's', 'stat': '^', 'cert': 'v'}
OFF = json.load(open('fig1_offsets.json')) if os.path.exists('fig1_offsets.json') else {}
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
for ax, sc, title, ylim in [(axes[0], 'stale_P2', '(a) 10 nodes, P = 2 s', (-3.2, 1.2)),
                            (axes[1], 'scale25_P2', '(b) 25 nodes, P = 2 s', (-3.2, 1.2))]:
    x = d[d.scenario == sc]; k32 = x[x.policy == 'Risk-K32'].set_index('seed'); off = []; xmax = 0
    for pol, (fam, lab) in FAM.items():
        y = x[x.policy == pol].set_index('seed')
        if y.empty:
            continue
        dd = 100 * (y.DMR - k32.DMR.loc[y.index]); m_d, m_u = dd.mean(), 100 * y.sched_util.mean()
        if m_d > ylim[1]:
            off.append(f'{lab}: +{m_d:.0f} pp at {m_u:.0f}% util.'); continue
        lo_u, hi_u = bci(100 * y.sched_util)
        if pol != 'Risk-K32':
            lo_d, hi_d = bci(dd)
            ax.errorbar(m_u, m_d, yerr=[[m_d - lo_d], [hi_d - m_d]], xerr=[[m_u - lo_u], [hi_u - m_u]], fmt='none',
                        ecolor=COL[fam], elinewidth=1, alpha=0.6, zorder=2)
        ax.plot(m_u, m_d, MK[fam], ms=7, mfc=COL[fam], mec='white', mew=1.5, zorder=3)
        dx, dy, ha = OFF.get(f'{sc}|{pol}', (7, 5, 'left'))
        ax.annotate(lab, (m_u, m_d), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color=TXT, ha=ha,
                    va='center', zorder=4)
        xmax = max(xmax, hi_u)
    if off:
        ax.text(0.97, 0.97, 'Off scale:\n' + '\n'.join(off), transform=ax.transAxes, ha='right', va='top',
                fontsize=7, color=MUTED)
    ax.axhline(0, color='#bbbbbb', lw=0.8, zorder=0)
    ax.set_ylim(*ylim); ax.set_xlim(0, xmax * 1.18)
    ax.set_title(title, fontsize=9.5, color=TXT, loc='left')
    ax.set_xlabel('Dispatcher utilization (%)'); ax.set_ylabel('DMR − DMR of K32 (pp)')
    ax.grid(color=GRID, lw=0.6, zorder=0); ax.spines[['top', 'right']].set_visible(False)
ax = axes[2]; x = d[d.scenario == 'scale25_P2']; k32 = x[x.policy == 'Risk-K32'].set_index('seed')
for pol, (fam, lab) in FAM.items():
    y = x[x.policy == pol].set_index('seed')
    if y.empty:
        continue
    dd = 100 * (y.DMR - k32.DMR.loc[y.index]); m_d, m_u = dd.mean(), 100 * y.sched_util.mean()
    ax.plot(m_u, m_d, MK[fam], ms=6, mfc=COL[fam], mec='white', mew=1.2, zorder=3)
    if m_d > 5:
        ax.annotate(lab, (m_u, m_d), xytext=(-6, 0), textcoords='offset points', fontsize=7, color=TXT, ha='right', va='center')
ax.axhline(0, color='#bbbbbb', lw=0.8, zorder=0); ax.set_xlim(0, 105); ax.set_ylim(-8, 95)
ax.set_title('(c) 25 nodes, full range', fontsize=9.5, color=TXT, loc='left')
ax.set_xlabel('Dispatcher utilization (%)'); ax.grid(color=GRID, lw=0.6, zorder=0); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); save(fig, 'fig1_frontier')

# ---------------------------------------------------------------------------------------------------------- figure 2
if os.path.exists('results/phase2/confirm_secondary.csv'):
    s = pd.read_csv('results/phase2/confirm_secondary.csv')
    NM = {'M10_P2': '10 / 2 s', 'M10_P2_rho70': '10 / 2 s, ρ = 0.7', 'M25_P2': '25 / 2 s', 'M50_P2': '50 / 2 s',
          'M10_P1': '10 / 1 s (held out)', 'M25_P2_rho70': '25 / 2 s, ρ = 0.7 (held out)'}
    ARMS = [('best_fixed', 'Best fixed K / K(M)'), ('global_fixed', 'Global fixed K'), ('kcap', 'Util.-target K'),
            ('risk_gap', 'Risk-gap'), ('slack_only', 'Slack-only'), ('backlog_only', 'Backlog-only'), ('k32', 'K32')]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.6), sharey=True, sharex=True)
    for ax, sc in zip(axes.flat, NM):
        x = s[s.scenario == sc].set_index('arm'); ys = np.arange(len(ARMS))[::-1]
        XL = (-2.6, 0.9)
        for yv, (a, lab) in zip(ys, ARMS):
            r = x.loc[a]; c = BLUE if a == 'best_fixed' else GREY
            if r.dDMR_hi < XL[0]:
                ax.annotate(f'◂ {r.dDMR:.1f} [{r.dDMR_lo:.1f}, {r.dDMR_hi:.1f}]'.replace('-', '−'), (XL[0], yv),
                            xytext=(2, 0), textcoords='offset points', fontsize=7, color=MUTED, va='center')
                continue
            ax.plot([max(r.dDMR_lo, XL[0]), r.dDMR_hi], [yv, yv], color=c, lw=1.6, solid_capstyle='round')
            ax.plot(r.dDMR, yv, 'o', ms=5.5, mfc=c, mec='white', mew=1.2, zorder=3)
        ax.set_xlim(*XL)
        ax.axvline(0, color='#bbbbbb', lw=0.8, zorder=0)
        if 'held out' not in NM[sc]:
            yb = ys[0]
            ax.plot([0.5, 0.5], [yb - 0.45, yb + 0.45], color=ORANGE, lw=1.4, ls=(0, (2, 1.5)), zorder=1)
        ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in ARMS], fontsize=7.5)
        ax.set_title(NM[sc], fontsize=8.5, color=TXT, loc='left')
        ax.grid(axis='x', color=GRID, lw=0.6, zorder=0); ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', labelsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel('Adaptive − arm, DMR (pp)', fontsize=8)
    fig.tight_layout(); save(fig, 'fig3_forest')
if os.path.exists('results/r4a/A3_primary_per_seed.csv'):
    v = pd.read_csv('results/r4a/A3_primary_per_seed.csv'); S = json.load(open('results/phase2/summary.json'))
    order = ['M10_P2', 'M10_P2_rho70', 'M25_P2', 'M50_P2']
    NM3 = {'M10_P2': '10 / 2 s', 'M10_P2_rho70': '10 / 2 s, ρ = 0.7', 'M25_P2': '25 / 2 s', 'M50_P2': '50 / 2 s'}
    fig, ax = plt.subplots(figsize=(7.0, 2.9)); r3 = np.random.default_rng(1)
    for i, sc in enumerate(order):
        x = v[v.scenario == sc]['diff'].values; yv = len(order) - 1 - i
        ax.plot(x, yv + r3.uniform(-0.18, 0.18, len(x)), 'o', ms=4, mfc=BLUE, mec='white', mew=0.6, alpha=0.85, zorder=3)
        pr = next(r for r in S['primary'] if r['scenario'] == sc)
        ax.plot([pr['hl']] * 2, [yv - 0.32, yv + 0.32], color=TXT, lw=1.6, zorder=4)
        ax.plot([x.mean()] * 2, [yv - 0.32, yv + 0.32], color=GREY, lw=1.6, ls=(0, (1.5, 1)), zorder=4)
    ax.axvline(0, color='#bbbbbb', lw=0.8, zorder=0); ax.axvline(0.5, color=ORANGE, lw=1.1, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(len(order))[::-1]); ax.set_yticklabels([NM3[s_] for s_ in order], fontsize=8)
    ax.set_xlabel('Adaptive − best fixed K, DMR per confirmation seed (pp)', fontsize=8.5)
    ax.grid(axis='x', color=GRID, lw=0.6, zorder=0); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); save(fig, 'fig2_paired')
print('ok')
