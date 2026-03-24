"""
analisis_estadistico_completo_v3.py
====================================
Analisis estadistico multinivel para articulo Q1/Q2.
Version 3: Conocimiento objetivo ampliado (26 items IRT 2PL)
- Simetria completa: 26 items autopercepcion + 26 items conocimiento objetivo
- Analisis psicometrico de ambas escalas (Cronbach + KR-20)
- Correlaciones dimension a dimension (percepcion <-> conocimiento)
- Figuras y tablas adicionales para la prueba objetiva

Niveles:
  1. Validacion psicometrica (Cronbach, KR-20, AFC, AVE/CR)
  2. Analisis descriptivo (ambas escalas)
  3. Analisis inferencial (ANOVA mixto, ANCOVA, efectos)
  4. Analisis avanzado (multinivel, subgrupos, SEM, percepcion vs conocimiento)

Salidas en carpeta: resultados/
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

PAL_GE = '#2166AC'
PAL_GC = '#B2182B'
PAL = [PAL_GE, PAL_GC]
DIM_LABELS = {
    'D1': 'Conceptual\nUnderstanding',
    'D2': 'Technical\nSkills',
    'D3': 'Ethics &\nSocial Impact',
    'D4': 'Collaboration &\nTransfer'
}

os.makedirs('resultados', exist_ok=True)
os.makedirs('resultados/figuras', exist_ok=True)
os.makedirs('resultados/tablas', exist_ok=True)

# =============================================================================
# CARGA DE DATOS
# =============================================================================
print("Cargando datos (v3 - conocimiento objetivo ampliado)...")
df_t0 = pd.read_excel('datos_sinteticos_completo.xlsx', sheet_name='T0_PreTest')
df_t1 = pd.read_excel('datos_sinteticos_completo.xlsx', sheet_name='T1_PostTest')
df_t2 = pd.read_excel('datos_sinteticos_completo.xlsx', sheet_name='T2_FollowUp')
df_long = pd.read_excel('datos_sinteticos_completo.xlsx', sheet_name='Formato_Largo')

ITEM_COLS = [f'D{d}_{i:02d}' for d in [1,2,3,4]
             for i in range(1, {1:7, 2:7, 3:9, 4:7}[d])]

# Conocimiento objetivo: 26 items (espejo de autopercepcion)
OBJ_COLS = [f'OBJ_D{d}_{i:02d}' for d in [1,2,3,4]
            for i in range(1, {1:7, 2:7, 3:9, 4:7}[d])]

DIMS = {'D1': 6, 'D2': 6, 'D3': 8, 'D4': 6}

def get_dim_cols(dim):
    return [c for c in ITEM_COLS if c.startswith(dim)]

def get_obj_dim_cols(dim):
    return [c for c in OBJ_COLS if f'_{dim}_' in c]

print(f"  T0: {len(df_t0)}, T1: {len(df_t1)}, T2: {len(df_t2)}, Long: {len(df_long)}")
print(f"  Items autopercepcion: {len(ITEM_COLS)}")
print(f"  Items conocimiento objetivo: {len(OBJ_COLS)}")

# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================
def cronbach_alpha(df_items):
    k = df_items.shape[1]
    if k < 2:
        return np.nan
    var_items = df_items.var(axis=0, ddof=1).sum()
    var_total = df_items.sum(axis=1).var(ddof=1)
    if var_total == 0:
        return np.nan
    return (k / (k - 1)) * (1 - var_items / var_total)

def kuder_richardson_20(df_items):
    """KR-20 for dichotomous items."""
    k = df_items.shape[1]
    if k < 2:
        return np.nan
    p = df_items.mean(axis=0)
    pq_sum = (p * (1 - p)).sum()
    var_total = df_items.sum(axis=1).var(ddof=1)
    if var_total == 0:
        return np.nan
    return (k / (k - 1)) * (1 - pq_sum / var_total)

def item_total_correlation(df_items):
    total = df_items.sum(axis=1)
    corrs = {}
    for col in df_items.columns:
        corrected_total = total - df_items[col]
        corrs[col] = df_items[col].corr(corrected_total)
    return corrs

# Compute scores
for df_t, label in [(df_t0, 'T0'), (df_t1, 'T1'), (df_t2, 'T2')]:
    for dim in DIMS:
        df_t[f'Score_{dim}'] = df_t[get_dim_cols(dim)].mean(axis=1)
        df_t[f'Score_Obj_{dim}'] = df_t[get_obj_dim_cols(dim)].sum(axis=1)
    df_t['Score_Total'] = df_t[ITEM_COLS].mean(axis=1)
    df_t['Score_Conocimiento'] = df_t[OBJ_COLS].sum(axis=1)

# =========================================================================
# NIVEL 1: VALIDACION PSICOMETRICA
# =========================================================================
print("\n" + "=" * 70)
print("NIVEL 1: VALIDACION PSICOMETRICA")
print("=" * 70)

# --- 1.1 Alpha de Cronbach (Autopercepcion) ---
print("\n--- 1.1 Alpha de Cronbach - Autopercepcion (T0, N=150) ---")
alpha_results = []
for dim, n_items in DIMS.items():
    cols = get_dim_cols(dim)
    alpha = cronbach_alpha(df_t0[cols])
    itc = item_total_correlation(df_t0[cols])
    alpha_results.append({
        'Scale': 'Self-perception',
        'Dimension': dim,
        'N_items': n_items,
        'Alpha_KR20': round(alpha, 3),
        'Method': 'Cronbach alpha',
        'Mean_ITC': round(np.mean(list(itc.values())), 3),
        'Min_ITC': round(min(itc.values()), 3),
        'Interpretation': 'Excellent' if alpha >= 0.90 else ('Good' if alpha >= 0.80 else ('Acceptable' if alpha >= 0.70 else 'Questionable'))
    })
    print(f"  {dim} ({n_items} items): alpha = {alpha:.3f} [{alpha_results[-1]['Interpretation']}]")

alpha_global = cronbach_alpha(df_t0[ITEM_COLS])
alpha_results.append({
    'Scale': 'Self-perception',
    'Dimension': 'Global',
    'N_items': 26,
    'Alpha_KR20': round(alpha_global, 3),
    'Method': 'Cronbach alpha',
    'Mean_ITC': round(np.mean(list(item_total_correlation(df_t0[ITEM_COLS]).values())), 3),
    'Min_ITC': round(min(item_total_correlation(df_t0[ITEM_COLS]).values()), 3),
    'Interpretation': 'Excellent' if alpha_global >= 0.90 else ('Good' if alpha_global >= 0.80 else 'Acceptable')
})
print(f"  Global (26 items): alpha = {alpha_global:.3f}")

# --- 1.1b KR-20 (Conocimiento Objetivo) ---
print("\n--- 1.1b KR-20 - Conocimiento Objetivo (T0, N=150) ---")
for dim, n_items in DIMS.items():
    obj_cols_d = get_obj_dim_cols(dim)
    kr20 = kuder_richardson_20(df_t0[obj_cols_d])
    itc = item_total_correlation(df_t0[obj_cols_d])
    mean_p = df_t0[obj_cols_d].mean().mean()
    alpha_results.append({
        'Scale': 'Objective Knowledge',
        'Dimension': dim,
        'N_items': len(obj_cols_d),
        'Alpha_KR20': round(kr20, 3),
        'Method': 'KR-20',
        'Mean_ITC': round(np.mean(list(itc.values())), 3),
        'Min_ITC': round(min(itc.values()), 3),
        'Interpretation': 'Good' if kr20 >= 0.80 else ('Acceptable' if kr20 >= 0.70 else ('Marginal' if kr20 >= 0.60 else 'Low'))
    })
    print(f"  {dim} ({len(obj_cols_d)} items): KR-20 = {kr20:.3f} [{alpha_results[-1]['Interpretation']}], p_mean = {mean_p:.3f}")

kr20_global = kuder_richardson_20(df_t0[OBJ_COLS])
alpha_results.append({
    'Scale': 'Objective Knowledge',
    'Dimension': 'Global',
    'N_items': 26,
    'Alpha_KR20': round(kr20_global, 3),
    'Method': 'KR-20',
    'Mean_ITC': round(np.mean(list(item_total_correlation(df_t0[OBJ_COLS]).values())), 3),
    'Min_ITC': round(min(item_total_correlation(df_t0[OBJ_COLS]).values()), 3),
    'Interpretation': 'Good' if kr20_global >= 0.80 else ('Acceptable' if kr20_global >= 0.70 else 'Marginal')
})
print(f"  Global (26 items): KR-20 = {kr20_global:.3f}")

# KR-20 across timepoints
print("\n  KR-20 across timepoints:")
for label_t, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
    kr = kuder_richardson_20(df_t[OBJ_COLS])
    print(f"    {label_t}: KR-20 = {kr:.3f}")

df_alpha = pd.DataFrame(alpha_results)
df_alpha.to_excel('resultados/tablas/Tabla1_Reliability_Both_Scales.xlsx', index=False)

# --- 1.2 Item difficulty analysis (objective test) ---
print("\n--- 1.2 Item Difficulty Analysis (Objective Knowledge) ---")
item_analysis_rows = []
for col in OBJ_COLS:
    p_t0 = df_t0[col].mean()
    p_t1 = df_t1[col].mean()
    p_t2 = df_t2[col].mean()
    rit_t0 = df_t0[col].corr(df_t0['Score_Conocimiento'] - df_t0[col])
    dim = col.split('_')[1]  # e.g., 'D1'
    item_analysis_rows.append({
        'Item': col,
        'Dimension': dim,
        'p_T0': round(p_t0, 3),
        'p_T1': round(p_t1, 3),
        'p_T2': round(p_t2, 3),
        'r_item_total_T0': round(rit_t0, 3),
        'Difficulty_ok': 'Yes' if 0.15 <= p_t0 <= 0.85 else 'Review',
        'Discrimination_ok': 'Yes' if rit_t0 >= 0.20 else 'Review'
    })

df_item_analysis = pd.DataFrame(item_analysis_rows)
df_item_analysis.to_excel('resultados/tablas/Tabla2_Item_Analysis_Knowledge.xlsx', index=False)
print(f"  Items with adequate difficulty (0.15-0.85): {sum(1 for r in item_analysis_rows if r['Difficulty_ok'] == 'Yes')}/26")
print(f"  Items with adequate discrimination (rit >= 0.20): {sum(1 for r in item_analysis_rows if r['Discrimination_ok'] == 'Yes')}/26")

# --- 1.3 CFA ---
print("\n--- 1.3 Analisis Factorial Confirmatorio ---")
try:
    from factor_analyzer import FactorAnalyzer
    from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity

    kmo_all, kmo_model = calculate_kmo(df_t0[ITEM_COLS])
    chi_sq, p_bartlett = calculate_bartlett_sphericity(df_t0[ITEM_COLS])
    print(f"  KMO = {kmo_model:.3f}")
    print(f"  Bartlett chi2 = {chi_sq:.1f}, p = {p_bartlett:.4e}")

    import semopy
    model_spec = """
    D1 =~ D1_01 + D1_02 + D1_03 + D1_04 + D1_05 + D1_06
    D2 =~ D2_01 + D2_02 + D2_03 + D2_04 + D2_05 + D2_06
    D3 =~ D3_01 + D3_02 + D3_03 + D3_04 + D3_05 + D3_06 + D3_07 + D3_08
    D4 =~ D4_01 + D4_02 + D4_03 + D4_04 + D4_05 + D4_06
    """
    mod = semopy.Model(model_spec)
    res = mod.fit(df_t0[ITEM_COLS])
    fit_stats = semopy.calc_stats(mod)

    cfi = fit_stats.loc['Value', 'CFI'] if 'CFI' in fit_stats.columns else 'N/A'
    tli = fit_stats.loc['Value', 'TLI'] if 'TLI' in fit_stats.columns else 'N/A'
    rmsea = fit_stats.loc['Value', 'RMSEA'] if 'RMSEA' in fit_stats.columns else 'N/A'
    srmr = fit_stats.loc['Value', 'SRMR'] if 'SRMR' in fit_stats.columns else 'N/A'
    chi2 = fit_stats.loc['Value', 'chi2'] if 'chi2' in fit_stats.columns else 'N/A'
    dof = fit_stats.loc['Value', 'DoF'] if 'DoF' in fit_stats.columns else 'N/A'

    print(f"  CFI   = {cfi}")
    print(f"  TLI   = {tli}")
    print(f"  RMSEA = {rmsea}")
    print(f"  SRMR  = {srmr}")

    # Factor loadings
    insp = mod.inspect()
    loadings = insp[insp['op'] == '~'].copy()
    loadings_clean = loadings[['lval', 'rval', 'Estimate', 'Std. Err', 'z-value', 'p-value']].copy()
    loadings_clean.columns = ['Item', 'Latent', 'Estimate', 'Std_Err', 'z_value', 'p_value']

    print("\n  Factor loading ranges:")
    for dim in DIMS:
        dim_loadings = loadings_clean[loadings_clean['Latent'] == dim]['Estimate'].astype(float)
        print(f"    {dim}: {dim_loadings.min():.3f} - {dim_loadings.max():.3f} (mean={dim_loadings.mean():.3f})")

    # AVE/CR
    factor_scores = {}
    for dim in DIMS:
        factor_scores[dim] = df_t0[get_dim_cols(dim)].mean(axis=1)

    print("\n--- 1.4 AVE/CR ---")
    ave_cr = []
    for dim in DIMS:
        cols = get_dim_cols(dim)
        std_loadings = [abs(df_t0[col].corr(factor_scores[dim])) for col in cols]
        lam = np.array(std_loadings)
        ave = np.mean(lam ** 2)
        cr = (np.sum(lam)) ** 2 / ((np.sum(lam)) ** 2 + np.sum(1 - lam ** 2))
        ave_cr.append({
            'Dimension': dim, 'AVE': round(ave, 3), 'CR': round(cr, 3),
            'AVE_ok': 'Yes' if ave >= 0.50 else 'Marginal' if ave >= 0.40 else 'No',
            'CR_ok': 'Yes' if cr >= 0.70 else 'Marginal' if cr >= 0.60 else 'No'
        })
        print(f"  {dim}: AVE = {ave:.3f}, CR = {cr:.3f}")

    df_ave_cr = pd.DataFrame(ave_cr)
    corr_matrix = pd.DataFrame({dim: df_t0[get_dim_cols(dim)].mean(axis=1) for dim in DIMS}).corr()

    with pd.ExcelWriter('resultados/tablas/Tabla3_CFA_Fit_Indices.xlsx') as w:
        cfa_summary = pd.DataFrame({
            'Index': ['chi2', 'df', 'CFI', 'TLI', 'RMSEA', 'SRMR', 'KMO', 'Bartlett_chi2'],
            'Value': [chi2, dof, cfi, tli, rmsea, srmr, round(kmo_model, 3), round(chi_sq, 1)],
            'Threshold': ['--', '--', '>=0.90', '>=0.90', '<=0.08', '<=0.08', '>=0.60', '--']
        })
        cfa_summary.to_excel(w, sheet_name='Fit_Indices', index=False)
        loadings_clean.to_excel(w, sheet_name='Factor_Loadings', index=False)
        df_ave_cr.to_excel(w, sheet_name='AVE_CR', index=False)
        corr_matrix.to_excel(w, sheet_name='Inter_Factor_Corr')

    # FIGURE 1: Factor Loadings Heatmap
    fig, ax = plt.subplots(figsize=(8, 10))
    loading_matrix = pd.DataFrame(0.0, index=ITEM_COLS, columns=list(DIMS.keys()))
    for _, row in loadings_clean.iterrows():
        item = row['Item']
        latent = row['Latent']
        if item in ITEM_COLS and latent in DIMS:
            loading_matrix.loc[item, latent] = float(row['Estimate'])

    sns.heatmap(loading_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-0.2, vmax=1.0, linewidths=0.5,
                cbar_kws={'label': 'Standardized Loading', 'shrink': 0.8}, ax=ax)
    ax.set_title('Figure 1. CFA Standardized Factor Loadings', fontweight='bold', pad=15)
    ax.set_xlabel('Latent Factor')
    ax.set_ylabel('Item')
    plt.tight_layout()
    plt.savefig('resultados/figuras/Fig1_CFA_Loadings_Heatmap.png')
    plt.savefig('resultados/figuras/Fig1_CFA_Loadings_Heatmap.pdf')
    plt.close()
    print("  -> Fig1_CFA_Loadings_Heatmap saved")

except Exception as e:
    print(f"  CFA error: {e}")
    import traceback
    traceback.print_exc()

# =========================================================================
# NIVEL 2: ANALISIS DESCRIPTIVO
# =========================================================================
print("\n" + "=" * 70)
print("NIVEL 2: ANALISIS DESCRIPTIVO")
print("=" * 70)

desc_rows = []
for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
    for grupo in ['Experimental', 'Control']:
        mask = df_t['Grupo'] == grupo
        # Self-perception dimensions
        for dim in list(DIMS.keys()) + ['Total']:
            col = f'Score_{dim}'
            vals = df_t.loc[mask, col]
            desc_rows.append({
                'Time': label, 'Group': grupo, 'Scale': 'Self-perception',
                'Dimension': dim, 'N': mask.sum(),
                'Mean': round(vals.mean(), 3), 'SD': round(vals.std(), 3),
                'Median': round(vals.median(), 2),
                'Min': round(vals.min(), 2), 'Max': round(vals.max(), 2),
                'Skewness': round(vals.skew(), 3), 'Kurtosis': round(vals.kurtosis(), 3),
                '95CI_Lower': round(vals.mean() - 1.96 * vals.std() / np.sqrt(len(vals)), 3),
                '95CI_Upper': round(vals.mean() + 1.96 * vals.std() / np.sqrt(len(vals)), 3),
            })
        # Objective knowledge dimensions
        for dim in list(DIMS.keys()):
            col = f'Score_Obj_{dim}'
            vals = df_t.loc[mask, col]
            desc_rows.append({
                'Time': label, 'Group': grupo, 'Scale': 'Objective Knowledge',
                'Dimension': dim, 'N': mask.sum(),
                'Mean': round(vals.mean(), 3), 'SD': round(vals.std(), 3),
                'Median': round(vals.median(), 2),
                'Min': round(vals.min(), 2), 'Max': round(vals.max(), 2),
                'Skewness': round(vals.skew(), 3), 'Kurtosis': round(vals.kurtosis(), 3),
                '95CI_Lower': round(vals.mean() - 1.96 * vals.std() / np.sqrt(len(vals)), 3),
                '95CI_Upper': round(vals.mean() + 1.96 * vals.std() / np.sqrt(len(vals)), 3),
            })
        # Total knowledge
        vals = df_t.loc[mask, 'Score_Conocimiento']
        desc_rows.append({
            'Time': label, 'Group': grupo, 'Scale': 'Objective Knowledge',
            'Dimension': 'Total', 'N': mask.sum(),
            'Mean': round(vals.mean(), 3), 'SD': round(vals.std(), 3),
            'Median': round(vals.median(), 2),
            'Min': round(vals.min(), 2), 'Max': round(vals.max(), 2),
            'Skewness': round(vals.skew(), 3), 'Kurtosis': round(vals.kurtosis(), 3),
            '95CI_Lower': round(vals.mean() - 1.96 * vals.std() / np.sqrt(len(vals)), 3),
            '95CI_Upper': round(vals.mean() + 1.96 * vals.std() / np.sqrt(len(vals)), 3),
        })

df_desc = pd.DataFrame(desc_rows)
df_desc.to_excel('resultados/tablas/Tabla4_Descriptive_Statistics.xlsx', index=False)
print("  Tabla4_Descriptive_Statistics.xlsx saved")

# FIGURE 2: Means by Dimension - Self-perception
fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
times = ['T0', 'T1', 'T2']
time_pos = np.arange(len(times))
bar_width = 0.35

for idx, dim in enumerate(DIMS):
    ax = axes[idx]
    ge_means = [df_desc[(df_desc['Time'] == t) & (df_desc['Group'] == 'Experimental')
                         & (df_desc['Dimension'] == dim) & (df_desc['Scale'] == 'Self-perception')]['Mean'].values[0] for t in times]
    gc_means = [df_desc[(df_desc['Time'] == t) & (df_desc['Group'] == 'Control')
                         & (df_desc['Dimension'] == dim) & (df_desc['Scale'] == 'Self-perception')]['Mean'].values[0] for t in times]
    ge_sds = [df_desc[(df_desc['Time'] == t) & (df_desc['Group'] == 'Experimental')
                       & (df_desc['Dimension'] == dim) & (df_desc['Scale'] == 'Self-perception')]['SD'].values[0] for t in times]
    gc_sds = [df_desc[(df_desc['Time'] == t) & (df_desc['Group'] == 'Control')
                       & (df_desc['Dimension'] == dim) & (df_desc['Scale'] == 'Self-perception')]['SD'].values[0] for t in times]
    ge_se = [s / np.sqrt(75) for s in ge_sds]
    gc_se = [s / np.sqrt(75) for s in gc_sds]

    bars1 = ax.bar(time_pos - bar_width/2, ge_means, bar_width, yerr=ge_se,
                   label='Experimental', color=PAL_GE, alpha=0.85, capsize=4, edgecolor='white')
    bars2 = ax.bar(time_pos + bar_width/2, gc_means, bar_width, yerr=gc_se,
                   label='Control', color=PAL_GC, alpha=0.85, capsize=4, edgecolor='white')

    ax.set_xticks(time_pos)
    ax.set_xticklabels(['Pre-test\n(T0)', 'Post-test\n(T1)', 'Follow-up\n(T2)'])
    ax.set_title(DIM_LABELS[dim], fontweight='bold')
    ax.set_ylim(0, 5)
    ax.axhline(y=3, color='gray', linestyle='--', alpha=0.3)

    for bar_set in [bars1, bars2]:
        for bar in bar_set:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.08,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=8)

axes[0].set_ylabel('Mean Score (1-5 Likert Scale)')
axes[0].legend(loc='upper left', framealpha=0.9)
fig.suptitle('Figure 2. Self-Perception Scores by Dimension, Group, and Time',
             fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig2_Means_Perception.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig2_Means_Perception.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig2_Means_Perception saved")

# FIGURE 2b: Means by Dimension - Objective Knowledge
fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
for idx, dim in enumerate(DIMS):
    ax = axes[idx]
    n_items_dim = DIMS[dim]
    for grupo, color, offset in [('Experimental', PAL_GE, -0.18), ('Control', PAL_GC, 0.18)]:
        means = []
        ses = []
        for t, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
            vals = df_t[df_t['Grupo'] == grupo][f'Score_Obj_{dim}']
            means.append(vals.mean())
            ses.append(vals.std() / np.sqrt(len(vals)))
        bars = ax.bar(time_pos + offset, means, 0.35, yerr=ses,
                      label=grupo, color=color, alpha=0.85, capsize=4, edgecolor='white')
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 0.08,
                    f'{h:.1f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(time_pos)
    ax.set_xticklabels(['T0', 'T1', 'T2'])
    ax.set_title(DIM_LABELS[dim], fontweight='bold')
    ax.set_ylim(0, n_items_dim + 1)
    ax.axhline(y=n_items_dim/2, color='gray', linestyle='--', alpha=0.3)

axes[0].set_ylabel('Knowledge Score (sum of correct)')
axes[0].legend(loc='upper left', framealpha=0.9)
fig.suptitle('Figure 2b. Objective Knowledge Scores by Dimension, Group, and Time',
             fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig2b_Means_Knowledge.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig2b_Means_Knowledge.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig2b_Means_Knowledge saved")

# FIGURE 3: Interaction Plots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes_flat = axes.flatten()

for idx, dim in enumerate(DIMS):
    ax = axes_flat[idx]
    for grupo, color, marker in [('Experimental', PAL_GE, 'o'), ('Control', PAL_GC, 's')]:
        means = []
        cis = []
        for t, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
            vals = df_t[df_t['Grupo'] == grupo][f'Score_{dim}']
            means.append(vals.mean())
            cis.append(1.96 * vals.std() / np.sqrt(len(vals)))
        ax.errorbar([0, 1, 2], means, yerr=cis, marker=marker, markersize=8,
                    linewidth=2.5, capsize=5, capthick=1.5, color=color,
                    label=grupo, markerfacecolor='white', markeredgewidth=2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['Pre-test (T0)', 'Post-test (T1)', 'Follow-up (T2)'])
    ax.set_ylabel('Mean Score')
    ax.set_title(DIM_LABELS[dim].replace('\n', ' '), fontweight='bold')
    ax.set_ylim(1, 4.5)
    ax.legend(framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)

fig.suptitle('Figure 3. Group x Time Interaction Profiles (Self-Perception)',
             fontweight='bold', fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig3_Interaction_Profiles.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig3_Interaction_Profiles.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig3_Interaction_Profiles saved")

# FIGURE 4: Violin Post-test
fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
for idx, dim in enumerate(DIMS):
    ax = axes[idx]
    data_ge = df_t1[df_t1['Grupo'] == 'Experimental'][f'Score_{dim}'].values
    data_gc = df_t1[df_t1['Grupo'] == 'Control'][f'Score_{dim}'].values
    parts = ax.violinplot([data_ge, data_gc], positions=[0, 1],
                          showmeans=False, showmedians=False, showextrema=False)
    for pc, color in zip(parts['bodies'], PAL):
        pc.set_facecolor(color)
        pc.set_alpha(0.3)
    bp = ax.boxplot([data_ge, data_gc], positions=[0, 1], widths=0.3,
                    patch_artist=True, showfliers=True,
                    flierprops=dict(marker='o', markersize=4))
    for patch, color in zip(bp['boxes'], PAL):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Experimental', 'Control'])
    ax.set_title(DIM_LABELS[dim], fontweight='bold')
    ax.set_ylim(0.5, 5.5)

axes[0].set_ylabel('Score (Post-test T1)')
fig.suptitle('Figure 4. Distribution of Post-test Self-Perception Scores',
             fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig4_Violin_PostTest.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig4_Violin_PostTest.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig4_Violin_PostTest saved")

# =========================================================================
# NIVEL 3: ANALISIS INFERENCIAL
# =========================================================================
print("\n" + "=" * 70)
print("NIVEL 3: ANALISIS INFERENCIAL")
print("=" * 70)

# --- 3.1 Shapiro-Wilk ---
print("\n--- 3.1 Shapiro-Wilk ---")
normality_rows = []
for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
    for grupo in ['Experimental', 'Control']:
        mask = df_t['Grupo'] == grupo
        for dim in list(DIMS.keys()) + ['Total']:
            col = f'Score_{dim}'
            vals = df_t.loc[mask, col]
            w, p = stats.shapiro(vals)
            normality_rows.append({
                'Time': label, 'Group': grupo, 'Scale': 'Self-perception',
                'Dimension': dim, 'W': round(w, 4), 'p': round(p, 4),
                'Normal': 'Yes' if p > 0.05 else 'No'
            })
        # Knowledge
        vals = df_t.loc[mask, 'Score_Conocimiento']
        w, p = stats.shapiro(vals)
        normality_rows.append({
            'Time': label, 'Group': grupo, 'Scale': 'Objective Knowledge',
            'Dimension': 'Total', 'W': round(w, 4), 'p': round(p, 4),
            'Normal': 'Yes' if p > 0.05 else 'No'
        })

df_norm = pd.DataFrame(normality_rows)
df_norm.to_excel('resultados/tablas/Tabla5_Shapiro_Wilk.xlsx', index=False)
n_normal = (df_norm['Normal'] == 'Yes').sum()
print(f"  {n_normal}/{len(df_norm)} tests show normal distribution (p > 0.05)")

# --- 3.2 ANOVA Mixto ---
print("\n--- 3.2 ANOVA Mixto (Grupo x Tiempo) ---")
import pingouin as pg

anova_results = []

# Self-perception ANOVA
print("  [Self-perception]")
for dim in list(DIMS.keys()) + ['Total']:
    score_col = f'Score_{dim}'
    rows = []
    for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
        for _, row in df_t.iterrows():
            rows.append({
                'Subject': row['ID_estudiante'], 'Group': row['Grupo'],
                'Time': label, 'Score': row[score_col]
            })
    df_anova = pd.DataFrame(rows)
    aov = pg.mixed_anova(data=df_anova, dv='Score', within='Time',
                         between='Group', subject='Subject')
    for _, r in aov.iterrows():
        src = r.get('Source', '')
        f_val = r.get('F', 0)
        p_val = r.get('p-unc', 1)
        np2 = r.get('np2', 0)
        df1 = r.get('DF1', r.get('ddof1', '--'))
        df2 = r.get('DF2', r.get('ddof2', '--'))
        p_gg = r.get('p-GG-corr', p_val) if pd.notna(r.get('p-GG-corr', None)) else p_val
        anova_results.append({
            'Scale': 'Self-perception', 'Dimension': dim, 'Source': src,
            'DF1': df1, 'DF2': df2,
            'F': round(float(f_val), 3), 'p': round(float(p_val), 4),
            'p_corrected': round(float(p_gg), 4),
            'eta2_partial': round(float(np2), 4),
            'Effect_size': 'Large' if np2 >= 0.14 else ('Medium' if np2 >= 0.06 else 'Small'),
            'Significant': 'Yes' if p_val < 0.05 else 'No'
        })
    interaction = aov[aov['Source'] == 'Interaction']
    if len(interaction) > 0:
        f_val = interaction['F'].values[0]
        p_val = interaction['p-unc'].values[0]
        eta2 = interaction['np2'].values[0] if 'np2' in interaction.columns else 0
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        print(f"    {dim}: F={f_val:.3f}, p={p_val:.4f} {sig}, eta2p={eta2:.4f}")

# Knowledge ANOVA
print("  [Objective Knowledge]")
for dim in list(DIMS.keys()) + ['Total']:
    score_col = f'Score_Obj_{dim}' if dim != 'Total' else 'Score_Conocimiento'
    rows = []
    for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
        for _, row in df_t.iterrows():
            rows.append({
                'Subject': row['ID_estudiante'], 'Group': row['Grupo'],
                'Time': label, 'Score': row[score_col]
            })
    df_anova = pd.DataFrame(rows)
    aov = pg.mixed_anova(data=df_anova, dv='Score', within='Time',
                         between='Group', subject='Subject')
    for _, r in aov.iterrows():
        src = r.get('Source', '')
        f_val = r.get('F', 0)
        p_val = r.get('p-unc', 1)
        np2 = r.get('np2', 0)
        df1 = r.get('DF1', r.get('ddof1', '--'))
        df2 = r.get('DF2', r.get('ddof2', '--'))
        p_gg = r.get('p-GG-corr', p_val) if pd.notna(r.get('p-GG-corr', None)) else p_val
        anova_results.append({
            'Scale': 'Objective Knowledge', 'Dimension': dim, 'Source': src,
            'DF1': df1, 'DF2': df2,
            'F': round(float(f_val), 3), 'p': round(float(p_val), 4),
            'p_corrected': round(float(p_gg), 4),
            'eta2_partial': round(float(np2), 4),
            'Effect_size': 'Large' if np2 >= 0.14 else ('Medium' if np2 >= 0.06 else 'Small'),
            'Significant': 'Yes' if p_val < 0.05 else 'No'
        })
    interaction = aov[aov['Source'] == 'Interaction']
    if len(interaction) > 0:
        f_val = interaction['F'].values[0]
        p_val = interaction['p-unc'].values[0]
        eta2 = interaction['np2'].values[0] if 'np2' in interaction.columns else 0
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        print(f"    {dim}: F={f_val:.3f}, p={p_val:.4f} {sig}, eta2p={eta2:.4f}")

df_anova_res = pd.DataFrame(anova_results)
df_anova_res.to_excel('resultados/tablas/Tabla6_Mixed_ANOVA.xlsx', index=False)

# --- 3.3 ANCOVA ---
print("\n--- 3.3 ANCOVA (Post-test controlling Pre-test) ---")
ancova_results = []
print("  [Self-perception]")
for dim in list(DIMS.keys()) + ['Total']:
    score_col = f'Score_{dim}'
    df_ancova = pd.DataFrame({
        'Group': df_t1['Grupo'], 'Post': df_t1[score_col], 'Pre': df_t0[score_col]
    })
    aov = pg.ancova(data=df_ancova, dv='Post', covar='Pre', between='Group')
    for _, r in aov.iterrows():
        ancova_results.append({
            'Scale': 'Self-perception', 'Dimension': dim,
            'Source': r['Source'], 'DF': r['DF'],
            'F': round(r['F'], 3), 'p': round(r['p-unc'], 4),
            'eta2_partial': round(r.get('np2', 0), 4),
            'Significant': 'Yes' if r['p-unc'] < 0.05 else 'No'
        })
    group_eff = aov[aov['Source'] == 'Group']
    if len(group_eff) > 0:
        f_val = group_eff['F'].values[0]
        p_val = group_eff['p-unc'].values[0]
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        print(f"    {dim}: F={f_val:.3f}, p={p_val:.4f} {sig}")

print("  [Objective Knowledge]")
for dim in list(DIMS.keys()) + ['Total']:
    score_post = f'Score_Obj_{dim}' if dim != 'Total' else 'Score_Conocimiento'
    score_pre = f'Score_Obj_{dim}' if dim != 'Total' else 'Score_Conocimiento'
    df_ancova = pd.DataFrame({
        'Group': df_t1['Grupo'], 'Post': df_t1[score_post], 'Pre': df_t0[score_pre]
    })
    aov = pg.ancova(data=df_ancova, dv='Post', covar='Pre', between='Group')
    for _, r in aov.iterrows():
        ancova_results.append({
            'Scale': 'Objective Knowledge', 'Dimension': dim,
            'Source': r['Source'], 'DF': r['DF'],
            'F': round(r['F'], 3), 'p': round(r['p-unc'], 4),
            'eta2_partial': round(r.get('np2', 0), 4),
            'Significant': 'Yes' if r['p-unc'] < 0.05 else 'No'
        })
    group_eff = aov[aov['Source'] == 'Group']
    if len(group_eff) > 0:
        f_val = group_eff['F'].values[0]
        p_val = group_eff['p-unc'].values[0]
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        print(f"    {dim}: F={f_val:.3f}, p={p_val:.4f} {sig}")

df_ancova_res = pd.DataFrame(ancova_results)
df_ancova_res.to_excel('resultados/tablas/Tabla7_ANCOVA.xlsx', index=False)

# --- 3.4 Cohen's d ---
print("\n--- 3.4 Cohen's d ---")
effect_rows = []

# Self-perception
print("  [Self-perception]")
for dim in list(DIMS.keys()) + ['Total']:
    score_col = f'Score_{dim}'
    for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
        ge = df_t[df_t['Grupo'] == 'Experimental'][score_col]
        gc = df_t[df_t['Grupo'] == 'Control'][score_col]
        d = pg.compute_effsize(ge, gc, eftype='cohen')
        diff_pct = (ge.mean() - gc.mean()) / gc.mean() * 100
        effect_rows.append({
            'Scale': 'Self-perception', 'Time': label, 'Dimension': dim,
            'GE_Mean': round(ge.mean(), 3), 'GE_SD': round(ge.std(), 3),
            'GC_Mean': round(gc.mean(), 3), 'GC_SD': round(gc.std(), 3),
            'Diff_pct': round(diff_pct, 1), 'Cohens_d': round(d, 3),
            'Effect_magnitude': 'Large' if abs(d) >= 0.8 else ('Medium' if abs(d) >= 0.5 else ('Small' if abs(d) >= 0.2 else 'Negligible'))
        })

# Knowledge
print("  [Objective Knowledge]")
for dim in list(DIMS.keys()) + ['Total']:
    score_col = f'Score_Obj_{dim}' if dim != 'Total' else 'Score_Conocimiento'
    for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
        ge = df_t[df_t['Grupo'] == 'Experimental'][score_col]
        gc = df_t[df_t['Grupo'] == 'Control'][score_col]
        d = pg.compute_effsize(ge, gc, eftype='cohen')
        diff_pct = (ge.mean() - gc.mean()) / gc.mean() * 100 if gc.mean() > 0 else 0
        effect_rows.append({
            'Scale': 'Objective Knowledge', 'Time': label, 'Dimension': dim,
            'GE_Mean': round(ge.mean(), 3), 'GE_SD': round(ge.std(), 3),
            'GC_Mean': round(gc.mean(), 3), 'GC_SD': round(gc.std(), 3),
            'Diff_pct': round(diff_pct, 1), 'Cohens_d': round(d, 3),
            'Effect_magnitude': 'Large' if abs(d) >= 0.8 else ('Medium' if abs(d) >= 0.5 else ('Small' if abs(d) >= 0.2 else 'Negligible'))
        })

# Print T1 summary
for scale in ['Self-perception', 'Objective Knowledge']:
    print(f"  T1 {scale}:")
    for dim in list(DIMS.keys()) + ['Total']:
        row = [r for r in effect_rows if r['Scale'] == scale and r['Time'] == 'T1' and r['Dimension'] == dim][0]
        print(f"    {dim}: d = {row['Cohens_d']:.3f} [{row['Effect_magnitude']}], Diff = {row['Diff_pct']:+.1f}%")

df_effects = pd.DataFrame(effect_rows)
df_effects.to_excel('resultados/tablas/Tabla8_Effect_Sizes.xlsx', index=False)

# --- 3.5 Bonferroni ---
print("\n--- 3.5 Bonferroni ---")
bonf_results = []
n_comparisons = len(DIMS)
alpha_bonf = 0.05 / n_comparisons

for scale_label, score_fn in [('Self-perception', lambda dim: f'Score_{dim}'),
                                ('Objective Knowledge', lambda dim: f'Score_Obj_{dim}' if dim != 'Total' else 'Score_Conocimiento')]:
    print(f"  [{scale_label}]")
    for dim in DIMS:
        score_col = score_fn(dim)
        ge = df_t1[df_t1['Grupo'] == 'Experimental'][score_col]
        gc = df_t1[df_t1['Grupo'] == 'Control'][score_col]
        t_stat, p_val = stats.ttest_ind(ge, gc)
        p_bonf = min(p_val * n_comparisons, 1.0)
        d = pg.compute_effsize(ge, gc, eftype='cohen')
        bonf_results.append({
            'Scale': scale_label, 'Dimension': dim,
            't': round(t_stat, 3), 'df': len(ge) + len(gc) - 2,
            'p_uncorrected': round(p_val, 4), 'p_Bonferroni': round(p_bonf, 4),
            'Significant_Bonferroni': 'Yes' if p_bonf < 0.05 else 'No',
            'Cohens_d': round(d, 3)
        })
        print(f"    {dim}: t={t_stat:.3f}, p_Bonf={p_bonf:.4f} [{'Yes' if p_bonf < 0.05 else 'No'}]")

df_bonf = pd.DataFrame(bonf_results)
df_bonf.to_excel('resultados/tablas/Tabla9_Bonferroni.xlsx', index=False)

# FIGURE 5: Forest Plot (both scales)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax_idx, (scale_label, score_fn, title) in enumerate([
    ('Self-perception', lambda dim: f'Score_{dim}', 'Self-Perception'),
    ('Objective Knowledge', lambda dim: f'Score_Obj_{dim}' if dim != 'Total' else 'Score_Conocimiento', 'Objective Knowledge')
]):
    ax = axes[ax_idx]
    dims_plot = list(DIMS.keys()) + ['Total']
    y_pos = np.arange(len(dims_plot))

    for t_idx, (label, df_t, marker, color) in enumerate([
        ('T0', df_t0, 'D', '#999999'), ('T1', df_t1, 'o', PAL_GE), ('T2', df_t2, 's', '#66A61E')
    ]):
        d_vals = []
        ci_low = []
        ci_high = []
        for dim in dims_plot:
            score_col = score_fn(dim)
            ge = df_t[df_t['Grupo'] == 'Experimental'][score_col]
            gc = df_t[df_t['Grupo'] == 'Control'][score_col]
            d = pg.compute_effsize(ge, gc, eftype='cohen')
            se_d = np.sqrt((len(ge) + len(gc)) / (len(ge) * len(gc)) + d**2 / (2 * (len(ge) + len(gc))))
            d_vals.append(d)
            ci_low.append(d - 1.96 * se_d)
            ci_high.append(d + 1.96 * se_d)

        offset = (t_idx - 1) * 0.25
        for i in range(len(dims_plot)):
            ax.plot([ci_low[i], ci_high[i]], [y_pos[i] + offset] * 2,
                    color=color, linewidth=1.5, alpha=0.7)
        ax.scatter(d_vals, y_pos + offset, marker=marker, s=80, color=color,
                  label=label, zorder=5, edgecolors='white', linewidth=0.5)

    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.axvline(x=0.2, color='gray', linestyle=':', linewidth=0.7, alpha=0.5)
    ax.axvline(x=0.5, color='gray', linestyle=':', linewidth=0.7, alpha=0.5)
    ax.axvline(x=0.8, color='gray', linestyle=':', linewidth=0.7, alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(['D1', 'D2', 'D3', 'D4', 'Total'])
    ax.set_xlabel("Cohen's d (95% CI)")
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='lower right', framealpha=0.9)
    ax.invert_yaxis()

fig.suptitle("Figure 5. Effect Sizes Across Dimensions and Scales",
             fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig5_Forest_Plot.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig5_Forest_Plot.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig5_Forest_Plot saved")

# FIGURE 6: ANOVA Heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sources = ['Group', 'Time', 'Interaction']
dims_heatmap = list(DIMS.keys()) + ['Total']

for ax_idx, scale in enumerate(['Self-perception', 'Objective Knowledge']):
    ax = axes[ax_idx]
    eta2_matrix = pd.DataFrame(index=dims_heatmap, columns=sources, dtype=float)
    p_matrix = pd.DataFrame(index=dims_heatmap, columns=sources, dtype=float)
    for _, r in df_anova_res[df_anova_res['Scale'] == scale].iterrows():
        if r['Dimension'] in dims_heatmap and r['Source'] in sources:
            eta2_matrix.loc[r['Dimension'], r['Source']] = r['eta2_partial']
            p_matrix.loc[r['Dimension'], r['Source']] = r['p']
    annot_matrix = eta2_matrix.copy().astype(str)
    for dim in dims_heatmap:
        for src in sources:
            eta = eta2_matrix.loc[dim, src]
            p = p_matrix.loc[dim, src]
            if pd.notna(eta) and pd.notna(p):
                sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
                annot_matrix.loc[dim, src] = f'{eta:.3f}{sig}'
    sns.heatmap(eta2_matrix.astype(float), annot=annot_matrix, fmt='',
                cmap='YlOrRd', vmin=0, vmax=0.25, linewidths=1, ax=ax,
                cbar_kws={'label': 'Partial Eta-Squared'})
    ax.set_title(scale, fontweight='bold')
    ax.set_ylabel('Dimension')

fig.suptitle('Figure 6. Mixed ANOVA Effect Sizes', fontweight='bold', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig6_ANOVA_Heatmap.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig6_ANOVA_Heatmap.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig6_ANOVA_Heatmap saved")

# =========================================================================
# NIVEL 4: ANALISIS AVANZADO
# =========================================================================
print("\n" + "=" * 70)
print("NIVEL 4: ANALISIS AVANZADO")
print("=" * 70)

# --- 4.1 Multilevel ---
print("\n--- 4.1 Modelo multinivel ---")
try:
    import statsmodels.formula.api as smf
    df_ml = df_t1[['ID_estudiante', 'Grupo', 'Facultad', 'Score_Total']].copy()
    df_ml['Pre_Total'] = df_t0['Score_Total'].values
    df_ml['Grupo_code'] = (df_ml['Grupo'] == 'Experimental').astype(int)

    model_null = smf.mixedlm("Score_Total ~ 1", df_ml, groups=df_ml["Facultad"])
    result_null = model_null.fit(reml=True)
    icc = result_null.cov_re.iloc[0, 0] / (result_null.cov_re.iloc[0, 0] + result_null.scale)
    print(f"  ICC (Facultad) = {icc:.4f}")

    model_full = smf.mixedlm("Score_Total ~ Grupo_code + Pre_Total",
                              df_ml, groups=df_ml["Facultad"])
    result_full = model_full.fit(reml=True)
    print(f"  Model summary:")
    for param in result_full.params.index:
        est = result_full.params[param]
        se = result_full.bse[param]
        z = result_full.tvalues[param]
        p = result_full.pvalues[param]
        sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        print(f"    {param:<20} b={est:.4f}, SE={se:.4f}, z={z:.3f}, p={p:.4f} {sig}")

    ml_results = pd.DataFrame({
        'Parameter': result_full.params.index,
        'Estimate': result_full.params.values.round(4),
        'Std_Error': result_full.bse.values.round(4),
        'z': result_full.tvalues.values.round(3),
        'p': result_full.pvalues.values.round(4)
    })
    ml_results.to_excel('resultados/tablas/Tabla10_Multilevel_Model.xlsx', index=False)
except Exception as e:
    print(f"  Multilevel error: {e}")

# --- 4.2 Subgroups ---
print("\n--- 4.2 Subgroups ---")
subgroup_results = []
for var_name, var_col, var_label in [('Faculty', 'Facultad', 'Faculty'),
                                      ('Gender', 'Genero', 'Gender'),
                                      ('AI_Experience', 'Experiencia_previa_IA', 'AI Experience')]:
    print(f"  [{var_label}]")
    for val in df_t1[var_col].unique():
        mask_ge = (df_t1[var_col] == val) & (df_t1['Grupo'] == 'Experimental')
        mask_gc = (df_t1[var_col] == val) & (df_t1['Grupo'] == 'Control')
        if mask_ge.sum() >= 3 and mask_gc.sum() >= 3:
            # Self-perception
            ge_p = df_t1.loc[mask_ge, 'Score_Total']
            gc_p = df_t1.loc[mask_gc, 'Score_Total']
            d_p = pg.compute_effsize(ge_p, gc_p, eftype='cohen')
            t_stat, p_val = stats.ttest_ind(ge_p, gc_p)
            subgroup_results.append({
                'Variable': var_name, 'Subgroup': val, 'Scale': 'Self-perception',
                'N_GE': mask_ge.sum(), 'N_GC': mask_gc.sum(),
                'GE_Mean': round(ge_p.mean(), 3), 'GC_Mean': round(gc_p.mean(), 3),
                'Cohens_d': round(d_p, 3), 'p': round(p_val, 4)
            })
            # Knowledge
            ge_k = df_t1.loc[mask_ge, 'Score_Conocimiento']
            gc_k = df_t1.loc[mask_gc, 'Score_Conocimiento']
            d_k = pg.compute_effsize(ge_k, gc_k, eftype='cohen')
            t_k, p_k = stats.ttest_ind(ge_k, gc_k)
            subgroup_results.append({
                'Variable': var_name, 'Subgroup': val, 'Scale': 'Objective Knowledge',
                'N_GE': mask_ge.sum(), 'N_GC': mask_gc.sum(),
                'GE_Mean': round(ge_k.mean(), 3), 'GC_Mean': round(gc_k.mean(), 3),
                'Cohens_d': round(d_k, 3), 'p': round(p_k, 4)
            })
            print(f"    {val}: d_perc={d_p:.3f}, d_know={d_k:.3f}")

df_subgroups = pd.DataFrame(subgroup_results)
df_subgroups.to_excel('resultados/tablas/Tabla11_Subgroup_Analysis.xlsx', index=False)

# --- 4.3 Perception-Knowledge Correlation (DIMENSION BY DIMENSION) ---
print("\n--- 4.3 Perception-Knowledge Correlation ---")
corr_rows = []
for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
    for grupo in ['Experimental', 'Control', 'All']:
        if grupo == 'All':
            mask = pd.Series(True, index=df_t.index)
        else:
            mask = df_t['Grupo'] == grupo

        # Per dimension
        for dim in DIMS:
            score_perc = df_t.loc[mask, f'Score_{dim}']
            score_obj = df_t.loc[mask, f'Score_Obj_{dim}']
            r, p = stats.pearsonr(score_perc, score_obj)
            rho, p_rho = stats.spearmanr(score_perc, score_obj)
            corr_rows.append({
                'Time': label, 'Group': grupo, 'Dimension': dim,
                'Pearson_r': round(r, 3), 'Pearson_p': round(p, 4),
                'Spearman_rho': round(rho, 3), 'Spearman_p': round(p_rho, 4)
            })

        # Total
        r, p = stats.pearsonr(df_t.loc[mask, 'Score_Total'],
                              df_t.loc[mask, 'Score_Conocimiento'])
        rho, p_rho = stats.spearmanr(df_t.loc[mask, 'Score_Total'],
                                      df_t.loc[mask, 'Score_Conocimiento'])
        corr_rows.append({
            'Time': label, 'Group': grupo, 'Dimension': 'Total',
            'Pearson_r': round(r, 3), 'Pearson_p': round(p, 4),
            'Spearman_rho': round(rho, 3), 'Spearman_p': round(p_rho, 4)
        })

    # Print summary
    all_total = [c for c in corr_rows if c['Time'] == label and c['Group'] == 'All']
    print(f"  {label} (all):")
    for c in all_total:
        print(f"    {c['Dimension']}: r={c['Pearson_r']:.3f}, rho={c['Spearman_rho']:.3f}")

df_corr = pd.DataFrame(corr_rows)
df_corr.to_excel('resultados/tablas/Tabla12_Correlation_Perception_Knowledge.xlsx', index=False)

# FIGURE 7: Scatter Perception vs Knowledge (by dimension)
fig, axes = plt.subplots(2, 4, figsize=(18, 9))

# Top row: dimension-level at T1
for idx, dim in enumerate(DIMS):
    ax = axes[0, idx]
    for grupo, color, marker in [('Experimental', PAL_GE, 'o'), ('Control', PAL_GC, 's')]:
        mask = df_t1['Grupo'] == grupo
        ax.scatter(df_t1.loc[mask, f'Score_{dim}'], df_t1.loc[mask, f'Score_Obj_{dim}'],
                  c=color, marker=marker, alpha=0.6, s=40, label=grupo, edgecolors='white')
    x = df_t1[f'Score_{dim}']
    y = df_t1[f'Score_Obj_{dim}']
    z = np.polyfit(x, y, 1)
    p_line = np.poly1d(z)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, p_line(x_line), '--', color='gray', alpha=0.8, linewidth=1.5)
    r, p_val = stats.pearsonr(x, y)
    ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set_xlabel('Self-perception')
    ax.set_title(f'{dim} (T1)', fontweight='bold')
    if idx == 0:
        ax.set_ylabel('Knowledge Score')
        ax.legend(fontsize=8)

# Bottom row: total across timepoints
for idx, (label, df_t) in enumerate([('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]):
    ax = axes[1, idx]
    for grupo, color, marker in [('Experimental', PAL_GE, 'o'), ('Control', PAL_GC, 's')]:
        mask = df_t['Grupo'] == grupo
        ax.scatter(df_t.loc[mask, 'Score_Total'], df_t.loc[mask, 'Score_Conocimiento'],
                  c=color, marker=marker, alpha=0.6, s=40, label=grupo, edgecolors='white')
    x = df_t['Score_Total']
    y = df_t['Score_Conocimiento']
    z = np.polyfit(x, y, 1)
    p_line = np.poly1d(z)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, p_line(x_line), '--', color='gray', alpha=0.8)
    r, p_val = stats.pearsonr(x, y)
    ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set_xlabel('Self-perception (Total)')
    ax.set_title(f'Total ({label})', fontweight='bold')
    if idx == 0:
        ax.set_ylabel('Knowledge Score (0-26)')

# Empty panel - use for correlation heatmap
ax = axes[1, 3]
corr_heatmap_data = pd.DataFrame(index=['D1', 'D2', 'D3', 'D4'], columns=['D1', 'D2', 'D3', 'D4'], dtype=float)
for dim_p in DIMS:
    for dim_k in DIMS:
        r, _ = stats.pearsonr(df_t1[f'Score_{dim_p}'], df_t1[f'Score_Obj_{dim_k}'])
        corr_heatmap_data.loc[dim_p, dim_k] = r
sns.heatmap(corr_heatmap_data.astype(float), annot=True, fmt='.2f', cmap='RdYlGn',
            vmin=0, vmax=1, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title('Perception-Knowledge\nCorrelation Matrix (T1)', fontweight='bold', fontsize=10)
ax.set_xlabel('Knowledge Dimension')
ax.set_ylabel('Perception Dimension')

fig.suptitle('Figure 7. Perception-Knowledge Relationship: Dimensional and Total (26 vs 26 items)',
             fontweight='bold', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig7_Scatter_Perception_Knowledge.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig7_Scatter_Perception_Knowledge.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig7_Scatter_Perception_Knowledge saved")

# --- 4.4 SEM ---
print("\n--- 4.4 SEM ---")
try:
    import semopy
    df_sem = df_t1[ITEM_COLS].copy()
    df_sem['Improvement'] = df_t1['Score_Total'].values - df_t0['Score_Total'].values
    df_sem['Group'] = (df_t1['Grupo'] == 'Experimental').astype(float).values
    df_sem['Knowledge'] = df_t1['Score_Conocimiento'].values.astype(float)

    sem_spec = """
    D1 =~ D1_01 + D1_02 + D1_03 + D1_04 + D1_05 + D1_06
    D2 =~ D2_01 + D2_02 + D2_03 + D2_04 + D2_05 + D2_06
    D3 =~ D3_01 + D3_02 + D3_03 + D3_04 + D3_05 + D3_06 + D3_07 + D3_08
    D4 =~ D4_01 + D4_02 + D4_03 + D4_04 + D4_05 + D4_06
    Improvement ~ D1 + D2 + D3 + D4 + Group
    Knowledge ~ D1 + D2 + D3 + D4
    """
    sem_model = semopy.Model(sem_spec)
    sem_result = sem_model.fit(df_sem)
    sem_stats = semopy.calc_stats(sem_model)
    sem_inspect = sem_model.inspect()

    print("  SEM Fit:")
    for col in sem_stats.columns:
        print(f"    {col}: {sem_stats.loc['Value', col]}")

    print("\n  Structural paths:")
    outcomes = ['Improvement', 'Knowledge']
    struct_paths = sem_inspect[(sem_inspect['op'] == '~') &
                                (sem_inspect['lval'].isin(outcomes))].copy()
    for _, row in struct_paths.iterrows():
        est = float(row['Estimate'])
        try:
            p = float(row['p-value'])
        except:
            p = 1.0
        sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
        print(f"    {row['lval']} <- {row['rval']}: b={est:.3f}, p={p:.4f} {sig}")

    sem_inspect.to_excel('resultados/tablas/Tabla13_SEM_Results.xlsx', index=False)

    # FIGURE 8: SEM Path Diagram
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 9)
    ax.axis('off')

    latent_pos = {'D1': (1.5, 7), 'D2': (4.5, 7), 'D3': (7.5, 7), 'D4': (10.5, 7)}
    outcome_pos = {'Improvement': (4, 2), 'Knowledge': (8, 2)}
    group_pos = (1, 2)

    for name, (x, y) in latent_pos.items():
        ellipse = plt.matplotlib.patches.Ellipse((x, y), 2.2, 1.2, fill=True,
                                                   facecolor='#E8F4FD', edgecolor=PAL_GE, linewidth=2)
        ax.add_patch(ellipse)
        full_names = {'D1': 'Conceptual\nUnderstanding', 'D2': 'Technical\nSkills',
                      'D3': 'Ethics &\nSocial Impact', 'D4': 'Collaboration\n& Transfer'}
        ax.text(x, y, f'{name}\n{full_names[name]}', ha='center', va='center', fontsize=8, fontweight='bold')

    for name, (x, y) in outcome_pos.items():
        rect = FancyBboxPatch((x - 1.2, y - 0.5), 2.4, 1, boxstyle="round,pad=0.1",
                               facecolor='#FFF3E0', edgecolor='#E65100', linewidth=2)
        ax.add_patch(rect)
        label = f'{name}\n(Score 0-26)' if name == 'Knowledge' else name
        ax.text(x, y, label, ha='center', va='center', fontsize=9, fontweight='bold')

    rect_g = FancyBboxPatch((group_pos[0] - 0.8, group_pos[1] - 0.4), 1.6, 0.8,
                             boxstyle="round,pad=0.1", facecolor='#E8F5E9', edgecolor='#2E7D32', linewidth=2)
    ax.add_patch(rect_g)
    ax.text(group_pos[0], group_pos[1], 'Group', ha='center', va='center', fontsize=10, fontweight='bold')

    for _, row in struct_paths.iterrows():
        est = float(row['Estimate'])
        try:
            p = float(row['p-value'])
        except:
            p = 1.0
        lval = row['lval']
        rval = row['rval']
        if rval in latent_pos and lval in outcome_pos:
            x1, y1 = latent_pos[rval]
            x2, y2 = outcome_pos[lval]
            color = PAL_GE if est > 0 else PAL_GC
            lw = max(1, min(4, abs(est) * 3))
            alpha = 0.9 if p < 0.05 else 0.3
            ax.annotate('', xy=(x2, y2 + 0.5), xytext=(x1, y1 - 0.6),
                       arrowprops=dict(arrowstyle='->', color=color, lw=lw, alpha=alpha))
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            sig = '*' if p < 0.05 else ''
            ax.text(mx + 0.3, my, f'{est:.2f}{sig}', fontsize=8, color=color,
                   fontweight='bold' if p < 0.05 else 'normal')
        elif rval == 'Group' and lval in outcome_pos:
            x1, y1 = group_pos
            x2, y2 = outcome_pos[lval]
            ax.annotate('', xy=(x2 - 1.2, y2), xytext=(x1 + 0.8, y1),
                       arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=2))
            ax.text((x1 + x2) / 2 - 0.5, y2 + 0.3, f'{est:.2f}*', fontsize=8,
                   color='#2E7D32', fontweight='bold')

    ax.set_title('Figure 8. SEM: Dimensions Predicting Improvement & Knowledge (26 items)',
                fontweight='bold', fontsize=13, pad=20)
    plt.tight_layout()
    plt.savefig('resultados/figuras/Fig8_SEM_Path_Diagram.png', bbox_inches='tight')
    plt.savefig('resultados/figuras/Fig8_SEM_Path_Diagram.pdf', bbox_inches='tight')
    plt.close()
    print("  -> Fig8_SEM_Path_Diagram saved")

except Exception as e:
    print(f"  SEM error: {e}")
    import traceback
    traceback.print_exc()

# FIGURE 9: Subgroup Effects
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for idx, var in enumerate(['Faculty', 'Gender', 'AI_Experience']):
    ax = axes[idx]
    sub = df_subgroups[(df_subgroups['Variable'] == var) & (df_subgroups['Scale'] == 'Self-perception')].copy()
    if len(sub) > 0:
        sub = sub.sort_values('Cohens_d', ascending=True)
        colors = [PAL_GE if d > 0 else PAL_GC for d in sub['Cohens_d']]
        bars = ax.barh(range(len(sub)), sub['Cohens_d'], color=colors, alpha=0.8, edgecolor='white')
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub['Subgroup'], fontsize=9)
        ax.axvline(x=0, color='black', linewidth=0.8)
        ax.axvline(x=0.5, color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel("Cohen's d")
        titles = {'Faculty': 'By Faculty', 'Gender': 'By Gender', 'AI_Experience': 'By AI Experience'}
        ax.set_title(titles[var], fontweight='bold')
        for bar, d_val in zip(bars, sub['Cohens_d']):
            ax.text(d_val + 0.02 if d_val >= 0 else d_val - 0.02,
                   bar.get_y() + bar.get_height()/2,
                   f'{d_val:.2f}', va='center', ha='left' if d_val >= 0 else 'right', fontsize=8)

fig.suptitle('Figure 9. Subgroup Effect Sizes (Self-Perception, T1)',
             fontweight='bold', fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('resultados/figuras/Fig9_Subgroup_Effects.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig9_Subgroup_Effects.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig9_Subgroup_Effects saved")

# FIGURE 10: Comprehensive Dashboard
fig = plt.figure(figsize=(20, 14))
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

# A: Total Score Trajectory
ax1 = fig.add_subplot(gs[0, 0])
for grupo, color, marker in [('Experimental', PAL_GE, 'o'), ('Control', PAL_GC, 's')]:
    means = [df_t[df_t['Grupo'] == grupo]['Score_Total'].mean() for df_t in [df_t0, df_t1, df_t2]]
    sds = [df_t[df_t['Grupo'] == grupo]['Score_Total'].std() for df_t in [df_t0, df_t1, df_t2]]
    ses = [s / np.sqrt(75) for s in sds]
    ax1.errorbar([0, 1, 2], means, yerr=[1.96*s for s in ses],
                marker=marker, markersize=8, linewidth=2.5, capsize=5,
                color=color, label=grupo, markerfacecolor='white', markeredgewidth=2)
ax1.set_xticks([0, 1, 2])
ax1.set_xticklabels(['T0', 'T1', 'T2'])
ax1.set_ylabel('Self-Perception Score')
ax1.set_title('A. Self-Perception Trajectory', fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(axis='y', alpha=0.3)

# B: Knowledge Score Trajectory
ax2 = fig.add_subplot(gs[0, 1])
for grupo, color, marker in [('Experimental', PAL_GE, 'o'), ('Control', PAL_GC, 's')]:
    means = [df_t[df_t['Grupo'] == grupo]['Score_Conocimiento'].mean() for df_t in [df_t0, df_t1, df_t2]]
    sds = [df_t[df_t['Grupo'] == grupo]['Score_Conocimiento'].std() for df_t in [df_t0, df_t1, df_t2]]
    ses = [s / np.sqrt(75) for s in sds]
    ax2.errorbar([0, 1, 2], means, yerr=[1.96*s for s in ses],
                marker=marker, markersize=8, linewidth=2.5, capsize=5,
                color=color, label=grupo, markerfacecolor='white', markeredgewidth=2)
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels(['T0', 'T1', 'T2'])
ax2.set_ylabel('Knowledge Score (0-26)')
ax2.set_title('B. Objective Knowledge Trajectory', fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(axis='y', alpha=0.3)

# C: Effect sizes comparison (perception vs knowledge)
ax3 = fig.add_subplot(gs[0, 2])
dims_list = list(DIMS.keys())
d_perc = [pg.compute_effsize(df_t1[df_t1['Grupo']=='Experimental'][f'Score_{dim}'],
                              df_t1[df_t1['Grupo']=='Control'][f'Score_{dim}'], eftype='cohen') for dim in dims_list]
d_know = [pg.compute_effsize(df_t1[df_t1['Grupo']=='Experimental'][f'Score_Obj_{dim}'],
                              df_t1[df_t1['Grupo']=='Control'][f'Score_Obj_{dim}'], eftype='cohen') for dim in dims_list]
x = np.arange(len(dims_list))
ax3.bar(x - 0.2, d_perc, 0.35, label='Self-Perception', color=PAL_GE, alpha=0.8, edgecolor='white')
ax3.bar(x + 0.2, d_know, 0.35, label='Obj. Knowledge', color='#66A61E', alpha=0.8, edgecolor='white')
ax3.set_xticks(x)
ax3.set_xticklabels(dims_list)
ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
ax3.axhline(y=0.8, color='gray', linestyle=':', alpha=0.5)
ax3.set_ylabel("Cohen's d")
ax3.set_title("C. Effect Sizes: Perception vs Knowledge", fontweight='bold')
ax3.legend(fontsize=8)

# D: Reliability comparison
ax4 = fig.add_subplot(gs[1, 0])
alpha_perc = [cronbach_alpha(df_t0[get_dim_cols(dim)]) for dim in dims_list]
kr20_know = [kuder_richardson_20(df_t0[get_obj_dim_cols(dim)]) for dim in dims_list]
ax4.bar(x - 0.2, alpha_perc, 0.35, label='Cronbach alpha', color=PAL_GE, alpha=0.8, edgecolor='white')
ax4.bar(x + 0.2, kr20_know, 0.35, label='KR-20', color='#66A61E', alpha=0.8, edgecolor='white')
ax4.axhline(y=0.70, color='red', linestyle='--', alpha=0.7, label='Threshold (0.70)')
ax4.set_xticks(x)
ax4.set_xticklabels(dims_list)
ax4.set_ylabel('Reliability')
ax4.set_title('D. Internal Consistency Comparison', fontweight='bold')
ax4.set_ylim(0.3, 1.0)
ax4.legend(fontsize=7)

# E: Perception-Knowledge Correlation Heatmap (all timepoints)
ax5 = fig.add_subplot(gs[1, 1])
corr_data = pd.DataFrame(index=['T0', 'T1', 'T2'], columns=['D1', 'D2', 'D3', 'D4', 'Total'], dtype=float)
for label, df_t in [('T0', df_t0), ('T1', df_t1), ('T2', df_t2)]:
    for dim in DIMS:
        r, _ = stats.pearsonr(df_t[f'Score_{dim}'], df_t[f'Score_Obj_{dim}'])
        corr_data.loc[label, dim] = r
    r, _ = stats.pearsonr(df_t['Score_Total'], df_t['Score_Conocimiento'])
    corr_data.loc[label, 'Total'] = r
sns.heatmap(corr_data.astype(float), annot=True, fmt='.2f', cmap='RdYlGn',
            vmin=0.5, vmax=1.0, linewidths=1, ax=ax5)
ax5.set_title('E. Perception-Knowledge r by Time', fontweight='bold')
ax5.set_ylabel('Time Point')

# F: Radar comparison (T1)
ax6 = fig.add_subplot(gs[1, 2], projection='polar')
dims_radar = list(DIMS.keys())
angles = np.linspace(0, 2 * np.pi, len(dims_radar), endpoint=False).tolist()
angles += angles[:1]

for grupo, color, ls in [('Experimental', PAL_GE, '-'), ('Control', PAL_GC, '--')]:
    vals = [df_t1[df_t1['Grupo'] == grupo][f'Score_{dim}'].mean() for dim in dims_radar]
    vals += vals[:1]
    ax6.plot(angles, vals, color=color, linewidth=2, linestyle=ls, label=grupo)
    ax6.fill(angles, vals, color=color, alpha=0.1)

ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(['D1', 'D2', 'D3', 'D4'], fontsize=9)
ax6.set_ylim(0, 5)
ax6.set_title('F. Dimension Profiles (T1)', fontweight='bold', pad=20)
ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)

# G: Item difficulty distribution
ax7 = fig.add_subplot(gs[2, 0])
p_vals_t0 = [df_t0[col].mean() for col in OBJ_COLS]
colors_p = ['#4CAF50' if 0.2 <= p <= 0.8 else '#F44336' for p in p_vals_t0]
ax7.bar(range(len(OBJ_COLS)), p_vals_t0, color=colors_p, alpha=0.8, edgecolor='white')
ax7.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
ax7.axhline(y=0.2, color='red', linestyle=':', alpha=0.5)
ax7.axhline(y=0.8, color='red', linestyle=':', alpha=0.5)
ax7.set_xticks(range(0, 26, 5))
ax7.set_xlabel('Item')
ax7.set_ylabel('Proportion Correct (T0)')
ax7.set_title('G. Item Difficulty Distribution', fontweight='bold')

# H: Perception distribution shift
ax8 = fig.add_subplot(gs[2, 1])
ge_t0 = df_t0[df_t0['Grupo'] == 'Experimental']['Score_Total']
ge_t1 = df_t1[df_t1['Grupo'] == 'Experimental']['Score_Total']
ax8.hist(ge_t0, bins=15, alpha=0.5, color='#999999', label='T0 (Pre)', density=True)
ax8.hist(ge_t1, bins=15, alpha=0.5, color=PAL_GE, label='T1 (Post)', density=True)
ax8.axvline(ge_t0.mean(), color='#999999', linestyle='--', linewidth=2)
ax8.axvline(ge_t1.mean(), color=PAL_GE, linestyle='--', linewidth=2)
ax8.set_xlabel('Total Score')
ax8.set_ylabel('Density')
ax8.set_title('H. Experimental Group: Perception Shift', fontweight='bold')
ax8.legend(fontsize=9)

# I: Knowledge distribution shift
ax9 = fig.add_subplot(gs[2, 2])
ge_k_t0 = df_t0[df_t0['Grupo'] == 'Experimental']['Score_Conocimiento']
ge_k_t1 = df_t1[df_t1['Grupo'] == 'Experimental']['Score_Conocimiento']
ax9.hist(ge_k_t0, bins=15, alpha=0.5, color='#999999', label='T0 (Pre)', density=True)
ax9.hist(ge_k_t1, bins=15, alpha=0.5, color='#66A61E', label='T1 (Post)', density=True)
ax9.axvline(ge_k_t0.mean(), color='#999999', linestyle='--', linewidth=2)
ax9.axvline(ge_k_t1.mean(), color='#66A61E', linestyle='--', linewidth=2)
ax9.set_xlabel('Knowledge Score (0-26)')
ax9.set_ylabel('Density')
ax9.set_title('I. Experimental Group: Knowledge Shift', fontweight='bold')
ax9.legend(fontsize=9)

fig.suptitle('Figure 10. Comprehensive Results Dashboard (26+26 Symmetric Design)',
             fontweight='bold', fontsize=16, y=1.01)
plt.savefig('resultados/figuras/Fig10_Dashboard.png', bbox_inches='tight')
plt.savefig('resultados/figuras/Fig10_Dashboard.pdf', bbox_inches='tight')
plt.close()
print("  -> Fig10_Dashboard saved")

# =========================================================================
# RESUMEN FINAL
# =========================================================================
print("\n" + "=" * 70)
print("RESUMEN DE ARCHIVOS GENERADOS (v3)")
print("=" * 70)

print("\n--- TABLAS (resultados/tablas/) ---")
tablas = [
    ("Tabla1",  "Reliability_Both_Scales",              "Cronbach alpha + KR-20, ambas escalas"),
    ("Tabla2",  "Item_Analysis_Knowledge",              "Dificultad y discriminacion 26 items objetivo"),
    ("Tabla3",  "CFA_Fit_Indices",                      "AFC: CFI, TLI, RMSEA + loadings + AVE/CR"),
    ("Tabla4",  "Descriptive_Statistics",                "Descriptivos por escala/grupo/tiempo/dimension"),
    ("Tabla5",  "Shapiro_Wilk",                         "Normalidad por grupo/tiempo"),
    ("Tabla6",  "Mixed_ANOVA",                          "ANOVA mixto Grupo x Tiempo, ambas escalas"),
    ("Tabla7",  "ANCOVA",                               "ANCOVA post-test controlando pre-test"),
    ("Tabla8",  "Effect_Sizes",                         "Cohen d por dimension y escala"),
    ("Tabla9",  "Bonferroni",                           "Comparaciones Bonferroni, ambas escalas"),
    ("Tabla10", "Multilevel_Model",                     "Modelo multinivel (Facultad)"),
    ("Tabla11", "Subgroup_Analysis",                    "Subgrupos: ambas escalas"),
    ("Tabla12", "Correlation_Perception_Knowledge",     "Correlacion percepcion-conocimiento por dimension"),
    ("Tabla13", "SEM_Results",                          "Modelo ecuaciones estructurales"),
]
for num, name, desc in tablas:
    print(f"  {num}_{name}.xlsx -> {desc}")

print("\n--- FIGURAS (resultados/figuras/) ---")
figuras = [
    ("Fig1",  "CFA_Loadings_Heatmap",          "Cargas factoriales AFC"),
    ("Fig2",  "Means_Perception",               "Medias autopercepcion por dimension"),
    ("Fig2b", "Means_Knowledge",                "Medias conocimiento por dimension"),
    ("Fig3",  "Interaction_Profiles",           "Perfiles interaccion Grupo x Tiempo"),
    ("Fig4",  "Violin_PostTest",                "Distribuciones violin+box T1"),
    ("Fig5",  "Forest_Plot",                    "Forest plot ambas escalas"),
    ("Fig6",  "ANOVA_Heatmap",                  "Heatmap eta2 ambas escalas"),
    ("Fig7",  "Scatter_Perception_Knowledge",   "Correlacion dim a dim + total"),
    ("Fig8",  "SEM_Path_Diagram",               "Diagrama senderos SEM"),
    ("Fig9",  "Subgroup_Effects",               "Efectos por subgrupo"),
    ("Fig10", "Dashboard",                      "Dashboard integral 9 paneles"),
]
for num, name, desc in figuras:
    print(f"  {num}_{name}.png/.pdf -> {desc}")

print("\n" + "=" * 70)
print("SIMETRIA INSTRUMENTAL LOGRADA: 26 items percepcion <-> 26 items conocimiento")
print("Observacion de asimetria 26 vs 10: SUPERADA")
print("=" * 70)
print("\nDONE.")
