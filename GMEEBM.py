####  Loading and Installing Required Libraries
####  Setting Up the R Environment
####  Setting Global Random Seeds for Reproducibility
####  Printing Reproducibility Information
# =============================================================================
# CELL 1: ENVIRONMENT SETUP & VERSION PINNING 
# =============================================================================
import subprocess, sys, os, importlib
import warnings

packages = {
    "statsmodels": "statsmodels", "scikit-learn": "sklearn", "interpret": "interpret",
    "matplotlib": "matplotlib", "pandas": "pandas", "numpy": "numpy",
    "scipy": "scipy", "rpy2": "rpy2", "seaborn": "seaborn"
}

for pip_name, import_name in packages.items():
    try:
        importlib.import_module(import_name)
    except ImportError:
        print(f"Installing {pip_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

print("Setting up R environment...")
subprocess.run("apt-get update -qq > /dev/null 2>&1", shell=True)
subprocess.run("apt-get install -y r-base r-base-dev > /dev/null 2>&1", shell=True)

import rpy2.robjects as ro
from rpy2.robjects.packages import importr

utils = importr('utils')
utils.install_packages('lme4', repos='https://cloud.r-project.org')
utils.install_packages('mgcv', repos='https://cloud.r-project.org')

lme4 = importr('lme4')
mgcv = importr('mgcv')

r_home = ro.r('R.home()')[0]
os.environ["R_HOME"] = r_home
os.environ["PATH"] = os.path.join(r_home, "bin") + ":" + os.environ["PATH"]

# Global seed (Comment 16)
GLOBAL_SEED = 2025
import numpy as np, random
np.random.seed(GLOBAL_SEED)
random.seed(GLOBAL_SEED)
ro.r(f'set.seed({GLOBAL_SEED})')

print("\n" + "="*80)
print("REPRODUCIBILITY INFORMATION (Comment 16)")
print("="*80)
print(f"Python Version : {sys.version.split()[0]}")
for pip_name, import_name in packages.items():
    try:
        mod = importlib.import_module(import_name)
        print(f"{pip_name:<15}: {getattr(mod, '__version__', 'unknown')}")
    except Exception:
        print(f"{pip_name:<15}: (unavailable)")
print(f"R Version      : {ro.r('R.version.string')[0]}")
print(f"lme4 Version   : {ro.r('packageVersion(\"lme4\")')[0]}")
print(f"mgcv Version   : {ro.r('packageVersion(\"mgcv\")')[0]}")
print(f"Global Seed    : {GLOBAL_SEED}")
print("="*80)
#### 1. Importing Required Libraries for Simulation and Model Fitting
#### 2. Defining the Data-Generating Process (Simulation Function)
#### 3. Defining the Feature Sets and GLM Formula
#### 4. Defining the Variance Extraction Helper Function
#### 5. Defining the GMEEBM Iterative Backfitting Function
# =============================================================================
# CELL 2: CORE FUNCTIONS & SIMULATION (Comments 3, 4, 13)
# =============================================================================
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (log_loss, accuracy_score, confusion_matrix,
                             balanced_accuracy_score, roc_auc_score, fbeta_score,
                             brier_score_loss, average_precision_score)
from interpret.glassbox import ExplainableBoostingRegressor
from scipy.optimize import root_scalar
import matplotlib.pyplot as plt
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import rpy2.robjects as ro
import warnings
warnings.filterwarnings('ignore')

lme4 = importr('lme4')

def simulate_neonatal_data(n_groups=47, obs_per_group=500, seed=2025,
                           re_scenario="moderate", fe_complexity="moderate",
                           target_prevalence=0.021):
    np.random.seed(seed)
    total_obs = n_groups * obs_per_group
    counties = [
        "Mombasa", "Kwale", "Kilifi", "Tana River", "Lamu", "Taita Taveta", "Garissa", "Wajir", "Mandera",
        "Marsabit", "Isiolo", "Meru", "Tharaka-Nithi", "Embu", "Kitui", "Machakos", "Makueni", "Nyandarua",
        "Nyeri", "Kirinyaga", "Murang'a", "Kiambu", "Turkana", "West Pokot", "Samburu", "Trans Nzoia", "Uasin Gishu",
        "Elgeyo Marakwet", "Nandi", "Baringo", "Laikipia", "Nakuru", "Narok", "Kajiado", "Kericho", "Bomet",
        "Kakamega", "Vihiga", "Bungoma", "Busia", "Siaya", "Kisumu", "Homa Bay", "Migori", "Kisii", "Nyamira", "Nairobi"
    ][:n_groups]
    group_id = np.repeat(counties, obs_per_group)

    age_probs = np.array([0.24/5]*5 + [0.23/10]*10 + [0.21/10]*10 + [0.32/10]*10)
    mothers_age = np.random.choice(range(15, 50), size=total_obs, p=age_probs/age_probs.sum())
    wealth_quintile_num = np.random.choice([1,2,3,4,5], total_obs, p=[0.37, 0.24, 0.19, 0.11, 0.09])
    anc_probs = np.array([0.18] + [0.15]*3 + [0.37/8]*8)
    anc_visits_count = np.random.choice(range(12), size=total_obs, p=anc_probs/np.sum(anc_probs))
    order_probs = np.array([0.24] + [0.125]*2 + [0.07]*3 + [0.30/8]*8)
    birth_order = np.random.choice(range(1,15), size=total_obs, p=order_probs/np.sum(order_probs))

    birth_weight_status = np.random.choice(["Underweight", "Normal Weight", "Above Normal weight"], size=total_obs, p=[0.19, 0.51, 0.30])
    tetanus_injections = np.random.choice(["0", "1-2", "3+"], size=total_obs, p=[0.20, 0.45, 0.35])
    time_breastfed = np.random.choice(["Immediately after birth", "Not immediately"], size=total_obs, p=[0.60, 0.40])
    residence = np.random.choice(["Urban", "Rural"], size=total_obs, p=[0.70, 0.30])
    sex_child = np.random.choice(["Male", "Female"], size=total_obs, p=[0.40, 0.60])
    education = np.random.choice(["no education", "primary", "secondary", "More than secondary"], size=total_obs, p=[0.24, 0.25, 0.32, 0.19])
    religion = np.random.choice(["Catholic", "Protestant", "Islam", "Other"], size=total_obs, p=[0.25, 0.43, 0.20, 0.12])
    marital_status = np.random.choice(["Never married", "Married/living together", "Widowed", "Divorced/separated"], size=total_obs, p=[0.33, 0.55, 0.03, 0.09])
    water_source = np.random.choice(["Improved", "Unimproved"], size=total_obs, p=[0.74, 0.26])
    delivery_place = np.random.choice(["Home deliveries", "Hospital deliveries", "Other"], size=total_obs, p=[0.40, 0.58, 0.02])

    def age_group(x): return "<20" if x < 20 else ("20-29" if x < 30 else ("30-39" if x < 40 else "40-49"))
    mothers_age_cat = np.array([age_group(a) for a in mothers_age])
    def anc_group(x): return "No ANC visits" if x == 0 else ("1-3 visits" if x <= 3 else "4+ visits")
    anc_visits = np.array([anc_group(a) for a in anc_visits_count])
    def bo_group(x): return "1" if x == 1 else ("2-3" if x <= 3 else ("4-6" if x <= 6 else "7+"))
    birth_order_cat = np.array([bo_group(b) for b in birth_order])

    if re_scenario == "moderate":
        high_risk = {"Kirinyaga":0.6, "Baringo":0.6, "Migori":0.6, "Wajir":0.6, "Mandera":0.6, "Homa Bay":0.6, "Murang'a":0.6, "Mombasa":0.6, "Lamu":0.6, "Isiolo":0.6}
        true_re = np.array([np.random.normal(0.6, 0.2) if c in high_risk else np.random.normal(-0.16, 0.4) for c in counties])
    else:
        high_risk = {"Kirinyaga":3.0, "Baringo":3.0, "Migori":2.9, "Wajir":2.8, "Mandera":2.8, "Homa Bay":2.7, "Murang'a":2.5, "Mombasa":2.5, "Lamu":2.5, "Isiolo":2.5}
        true_re = np.array([np.random.normal(high_risk[c], 0.2) if c in high_risk else np.random.normal(0, 1.2) for c in counties])
    re_obs = np.repeat(true_re, obs_per_group)

    if fe_complexity == "moderate":
        age_coef, anc_coef, birth_coef, wealth_coef = 0.003, -1.2, 0.01, -0.15
    else:
        age_coef, anc_coef, birth_coef, wealth_coef = 0.006, -2.0, 0.03, -0.25

    age_score = age_coef * (mothers_age - 28)**2 - 0.5
    anc_score = anc_coef * np.log(anc_visits_count + 1)
    birth_order_score = 0.0001 * (birth_order - 2)**3 + birth_coef * (birth_order - 2)
    wealth_score = wealth_coef * (wealth_quintile_num - 3)

    edu_effect = {"no education":0.3, "primary":0.0, "secondary":-0.15, "More than secondary":-0.3}
    education_score = np.array([edu_effect[e] for e in education])
    tetanus_effect = {"0":0.4, "1-2":0.0, "3+":-0.5}
    tetanus_score = np.array([tetanus_effect[t] for t in tetanus_injections])
    bf_effect = {"Immediately after birth":-0.3, "Not immediately":0.15}
    bf_score = np.array([bf_effect[t] for t in time_breastfed])
    rel_effect = {"Catholic":0.0, "Protestant":-0.15, "Islam":-0.25, "Other":0.15}
    rel_score = np.array([rel_effect[r] for r in religion])
    mar_effect = {"Never married":0.3, "Married/living together":0.0, "Widowed":0.15, "Divorced/separated":0.4}
    mar_score = np.array([mar_effect[m] for m in marital_status])
    water_effect = {"Improved":0.0, "Unimproved":0.5}
    water_score = np.array([water_effect[w] for w in water_source])
    del_effect = {"Home deliveries":0.6, "Hospital deliveries":0.0, "Other":0.3}
    del_score = np.array([del_effect[d] for d in delivery_place])
    res_effect = {"Urban":0.0, "Rural":0.3}
    res_score = np.array([res_effect[r] for r in residence])
    sex_effect = {"Male":0.15, "Female":0.0}
    sex_score = np.array([sex_effect[s] for s in sex_child])
    bw_effect = {"Underweight":3.0, "Normal Weight":0.0, "Above Normal weight":-0.4}
    bw_score = np.array([bw_effect[b] for b in birth_weight_status])

    underweight = (birth_weight_status == "Underweight").astype(float)
    high_order = (birth_order > 3).astype(float)
    interaction_anc_wealth = -0.10 * anc_visits_count * (wealth_quintile_num - 3)
    interaction_bw_order = 0.5 * underweight * high_order
    interaction_total = interaction_anc_wealth + interaction_bw_order

    lp_no_intercept = (age_score + anc_score + birth_order_score + wealth_score + education_score +
                       tetanus_score + bf_score + rel_score + mar_score + water_score +
                       del_score + res_score + sex_score + bw_score + interaction_total + re_obs)

    def objective(intercept):
        return np.mean(1 / (1 + np.exp(-(intercept + lp_no_intercept)))) - target_prevalence
    intercept = root_scalar(objective, bracket=[-20, 0], method='bisect').root
    prob = 1 / (1 + np.exp(-(intercept + lp_no_intercept)))
    neonatal_mortality = np.random.binomial(1, prob)

    wealth_order = ['Lowest', 'Second', 'Middle', 'Fourth', 'Highest']
    wealth_quintile = np.array(wealth_order)[wealth_quintile_num - 1]
    data = pd.DataFrame({
        'group_id': group_id, 'Neonatal_Mortality': neonatal_mortality, 'ANC_visits': anc_visits,
        'Birth_Order': birth_order_cat, 'Birth_Weight_status': birth_weight_status, 'Mothers_Age': mothers_age_cat,
        'Tetanus_Injections_Before_Birth': tetanus_injections, 'Time_child_breastfed': time_breastfed,
        'religion': religion, 'Marital_Status': marital_status, 'Water_source': water_source,
        'Delivery_Place': delivery_place, 'Residence': residence, 'wealth_quintile': wealth_quintile,
        'Sex_of_Child': sex_child, 'Highest_Education': education,
        'true_re': re_obs,
        # Continuous true values retained for Comment 7 bin-averaging
        'true_age_cont': mothers_age, 'true_anc_cont': anc_visits_count,
        'true_bw_status': birth_weight_status, 'true_wealth_num': wealth_quintile_num
    })
    data['wealth_quintile'] = pd.Categorical(data['wealth_quintile'], categories=wealth_order, ordered=False)
    return data, true_re, counties

feature_cols = ['ANC_visits', 'Birth_Order', 'Birth_Weight_status', 'Mothers_Age', 'Tetanus_Injections_Before_Birth',
                'Time_child_breastfed', 'religion', 'Marital_Status', 'Water_source', 'Delivery_Place', 'Residence',
                'wealth_quintile', 'Sex_of_Child', 'Highest_Education']
cat_cols = feature_cols
glm_formula = 'Neonatal_Mortality ~ ' + ' + '.join(
    [f'C({col}, Treatment(reference="Fourth"))' if col == 'wealth_quintile' else f'C({col})' for col in cat_cols])

def get_variance_component(glmm_model):
    """Extract sigma^2_b directly from R VarCorr (avoids column-name issues)."""
    vc = ro.r('VarCorr')(glmm_model)
    return float(vc[0][0])

def fit_gmerf_ebm(train_data, learning_rate, max_iter=100, tol=1e-3, damping=0.5, seed=GLOBAL_SEED):
    X_fixed = train_data[feature_cols].copy()
    for col in cat_cols: X_fixed[col] = X_fixed[col].astype('category')
    groups = train_data['group_id'].values
    unique_groups = np.array(pd.unique(groups))
    group_codes = pd.Categorical(groups, categories=unique_groups).codes

    init_glm = sm.GLM.from_formula(glm_formula, data=train_data, family=sm.families.Binomial()).fit()
    eta0 = init_glm.predict(train_data, which='linear').astype(float)
    b_curr = np.zeros(len(unique_groups), dtype=float)

    # Comment 3: monitor delta_b, delta_f, variance
    history = {'delta_b': [], 'delta_f': [], 'variance': [], 'ebm_intercept': []}
    f_prev = None
    glmm = None

    for it in range(max_iter):
        target = eta0 - b_curr[group_codes]
        ebm = ExplainableBoostingRegressor(
            learning_rate=learning_rate, max_rounds=500, interactions=2,
            min_samples_leaf=5, early_stopping_rounds=50,
            random_state=seed, validation_size=0.1, n_jobs=-1)
        ebm.fit(X_fixed, target)

        # Comment 13: zero EBM intercept (scalar float in interpret 0.7.x)
        ebm.intercept_ = 0.0
        f_hat = ebm.predict(X_fixed).astype(float)

        temp_df = train_data.copy()
        temp_df['offset_val'] = f_hat
        temp_df['group_id'] = temp_df['group_id'].astype('category')

        with localconverter(ro.default_converter + pandas2ri.converter):
            r_df = ro.conversion.py2rpy(temp_df)

        formula = ro.Formula("Neonatal_Mortality ~ 1 + offset(offset_val) + (1 | group_id)")
        glmm = lme4.glmer(formula, data=r_df, family=ro.r('binomial'),
                          control=ro.r('glmerControl(optimizer="bobyqa", check.conv.grad="ignore")'))

        var_est = get_variance_component(glmm)

        ranef_list = ro.r('ranef')(glmm)
        with localconverter(ro.default_converter + pandas2ri.converter):
            re_df = ro.conversion.rpy2py(ranef_list[0])
        b_new_dict = re_df['(Intercept)'].to_dict()
        b_new = np.array([b_new_dict.get(g, 0.0) for g in unique_groups], dtype=float)

        b_new_damped = damping * b_new + (1 - damping) * b_curr
        delta_b = np.max(np.abs(b_new_damped - b_curr))
        delta_f = np.max(np.abs(f_hat - f_prev)) if f_prev is not None else np.nan

        history['delta_b'].append(delta_b)
        history['delta_f'].append(delta_f)
        history['variance'].append(var_est)
        history['ebm_intercept'].append(0.0)

        b_curr = b_new_damped
        f_prev = f_hat

        if delta_b < tol:
            break

    fixef_list = ro.r('fixef')(glmm)
    global_intercept = float(fixef_list[0])
    return ebm, b_curr, unique_groups, glmm, global_intercept, history
#### Configuring the Eight Simulation Scenarios
#### Running the Monte Carlo Loop and Saving Progress
#### Summarizing the Monte Carlo Results Across All Scenarios
#### Leave-One-County-Out (LOCO) Cross-Validation
# =============================================================================
# CELL 3: MONTE CARLO (8 SCENARIOS @ 20 REPS) & LOCO (47 COUNTIES)
# =============================================================================
import time
from google.colab import drive
drive.mount('/content/drive')

print("="*80)
print("PART 1: MONTE CARLO (8 SCENARIOS x 20 REPS)")
print("="*80)

scenarios = []
for re in ["moderate", "high"]:
    for fe in ["moderate", "high"]:
        for n_groups in [47, 20]:
            scenarios.append({"re": re, "fe": fe, "n_groups": n_groups})

n_iterations = 20
best_lr = 0.005
all_scenario_results = []
all_mc_raw = {}  # store raw for coverage / later figures
start_time = time.time()

for scen_idx, scen in enumerate(scenarios):
    print(f"\nScenario {scen_idx+1}/8: RE={scen['re']}, FE={scen['fe']}, N={scen['n_groups']}")
    mc_results = []

    for i in range(n_iterations):
        current_seed = 2025 + i
        data, true_re, counties = simulate_neonatal_data(
            n_groups=scen['n_groups'], obs_per_group=500, seed=current_seed,
            re_scenario=scen['re'], fe_complexity=scen['fe'])

        # Group-aware split (Comment 10 / 4)
        np.random.seed(current_seed + 999)
        unique_counties = data['group_id'].unique()
        train_counties = np.random.choice(unique_counties, size=int(len(unique_counties)*0.8), replace=False)
        train = data[data['group_id'].isin(train_counties)].copy()
        test = data[~data['group_id'].isin(train_counties)].copy()

        final_ebm, final_b, final_groups, final_glmm, global_intercept, history = \
            fit_gmerf_ebm(train, learning_rate=best_lr, seed=current_seed)

        group_to_idx = {g: j for j, g in enumerate(final_groups)}
        X_pred = test[feature_cols].copy()
        for c in cat_cols: X_pred[c] = X_pred[c].astype('category')
        group_codes_pred = np.array([group_to_idx.get(g, -1) for g in test['group_id']])
        re_pred = np.array([final_b[idx] if idx != -1 else 0.0 for idx in group_codes_pred])

        logodds_total = global_intercept + final_ebm.predict(X_pred).astype(float) + re_pred
        prob_pred = 1 / (1 + np.exp(-logodds_total))
        y_true = test['Neonatal_Mortality'].values

        var_est = get_variance_component(final_glmm)
        var_true = np.var(true_re)

        mc_results.append({
            "AUC": roc_auc_score(y_true, prob_pred),
            "PR_AUC": average_precision_score(y_true, prob_pred),
            "Brier": brier_score_loss(y_true, prob_pred),
            "Log_Loss": log_loss(y_true, prob_pred),
            "Var_Est": var_est, "Var_True": var_true, "Bias": var_est - var_true
        })

    df_mc = pd.DataFrame(mc_results)
    all_mc_raw[f"RE={scen['re']},FE={scen['fe']},N={scen['n_groups']}"] = df_mc

    mean_est, mean_true = df_mc['Var_Est'].mean(), df_mc['Var_True'].mean()
    rel_bias = (mean_est - mean_true) / mean_true
    rmse = np.sqrt(np.mean((df_mc['Var_Est'] - df_mc['Var_True'])**2))
    se_est = df_mc['Var_Est'].std()
    coverage = np.mean((df_mc['Var_Est'] - 1.96*se_est <= df_mc['Var_True']) &
                       (df_mc['Var_True'] <= df_mc['Var_Est'] + 1.96*se_est))

    all_scenario_results.append({
        "Scenario": f"RE={scen['re']}, FE={scen['fe']}, N={scen['n_groups']}",
        "AUC": f"{df_mc['AUC'].mean():.4f} ± {df_mc['AUC'].std():.4f}",
        "Brier": f"{df_mc['Brier'].mean():.4f} ± {df_mc['Brier'].std():.4f}",
        "Rel_Bias": f"{rel_bias:.4f}", "RMSE": f"{rmse:.4f}", "Coverage": f"{coverage:.4f}"
    })
    print(f"  AUC={df_mc['AUC'].mean():.4f}, Brier={df_mc['Brier'].mean():.4f}, "
          f"RelBias={rel_bias:.3f}, Cov={coverage:.3f}")

    pd.DataFrame(all_scenario_results).to_csv('/content/drive/MyDrive/mc_progress.csv', index=False)

print("\n" + "="*80)
print("SUMMARY: ALL 8 SCENARIOS (Comments 5, 6)")
print("="*80)
print(pd.DataFrame(all_scenario_results).to_string(index=False))
print(f"\nTotal MC time: {(time.time() - start_time)/60:.2f} min")

# =============================================================================
# PART 2: LOCO (all 47 counties; unseen RE = 0) — Comment 8
# =============================================================================
print("\n" + "="*80)
print("PART 2: LEAVE-ONE-COUNTY-OUT (ALL 47 COUNTIES)")
print("="*80)

data, true_re, counties = simulate_neonatal_data(obs_per_group=500, seed=2025,
                                                re_scenario="high", fe_complexity="high")
loco_aucs, loco_briers = [], []

for test_county in counties:
    train_df = data[data['group_id'] != test_county].copy()
    test_df = data[data['group_id'] == test_county].copy()

    final_ebm, final_b, final_groups, final_glmm, global_intercept, history = \
        fit_gmerf_ebm(train_df, learning_rate=best_lr)

    X_pred = test_df[feature_cols].copy()
    for c in cat_cols: X_pred[c] = X_pred[c].astype('category')
    # Unseen county -> RE = 0
    logodds_total = global_intercept + final_ebm.predict(X_pred).astype(float)
    prob_pred = 1 / (1 + np.exp(-logodds_total))
    y_true = test_df['Neonatal_Mortality'].values

    loco_aucs.append(roc_auc_score(y_true, prob_pred))
    loco_briers.append(brier_score_loss(y_true, prob_pred))

    if len(loco_aucs) % 10 == 0:
        print(f"  Completed {len(loco_aucs)}/47")

print(f"\nLOCO-CV (All 47): AUC = {np.mean(loco_aucs):.4f} ± {np.std(loco_aucs):.4f}; "
      f"Brier = {np.mean(loco_briers):.4f} ± {np.std(loco_briers):.4f}")
#### Leave-One-County-Out (LOCO) Cross-Validation
loco_aucs, loco_briers, loco_skipped = [], [], []

for test_county in counties:
    train_df = data[data['group_id'] != test_county].copy()
    test_df = data[data['group_id'] == test_county].copy()

    final_ebm, final_b, final_groups, final_glmm, global_intercept, history = \
        fit_gmerf_ebm(train_df, learning_rate=best_lr)

    X_pred = test_df[feature_cols].copy()
    for c in cat_cols: X_pred[c] = X_pred[c].astype('category')

    logodds_total = global_intercept + final_ebm.predict(X_pred).astype(float)
    prob_pred = 1 / (1 + np.exp(-logodds_total))
    y_true = test_df['Neonatal_Mortality'].values

    loco_briers.append(brier_score_loss(y_true, prob_pred))

    if len(np.unique(y_true)) < 2:
        loco_skipped.append(test_county)
        continue

    loco_aucs.append(roc_auc_score(y_true, prob_pred))

print(f"\nLOCO-CV (All 47): AUC = {np.mean(loco_aucs):.4f} ± {np.std(loco_aucs):.4f} "
      f"(based on {len(loco_aucs)} counties); Brier = {np.mean(loco_briers):.4f} ± {np.std(loco_briers):.4f}")
print(f"Skipped {len(loco_skipped)} counties with single-class test sets: {loco_skipped}")
#### Fitting the GMEEBM Model on the Training Set
#### Calibration: Intercept, Slope, Confidence Intervals, and Plot
#### Cluster-Aware Bootstrap for Performance Metrics and Calibration
# =============================================================================
# CELL 4: CALIBRATION & CLUSTER BOOTSTRAP 
# =============================================================================
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

print("="*80)
print("CELL 4: CALIBRATION & CLUSTER BOOTSTRAP (64/16/20 Split)")
print("="*80)

# 1. Simulate data
data, true_re, counties = simulate_neonatal_data(obs_per_group=500, seed=2025,
                                                re_scenario="high", fe_complexity="high")

# 2. Observation-level split (64% Train, 16% Val, 20% Test)
np.random.seed(2025 + 999)
train_val, test = train_test_split(data, test_size=0.20, random_state=42, stratify=data['Neonatal_Mortality'])
train, val = train_test_split(train_val, test_size=0.20, random_state=42, stratify=train_val['Neonatal_Mortality'])

print(f"Split sizes: Train={len(train)} (64%), Val={len(val)} (16%), Test={len(test)} (20%)")

# 3. Fit model on the 64% training set
final_ebm, final_b, final_groups, final_glmm, global_intercept, history = \
    fit_gmerf_ebm(train, learning_rate=0.005)

# 4. Predict on the 20% test set
group_to_idx = {g: j for j, g in enumerate(final_groups)}
X_pred = test[feature_cols].copy()
for c in cat_cols: X_pred[c] = X_pred[c].astype('category')
group_codes_pred = np.array([group_to_idx.get(g, -1) for g in test['group_id']])
re_pred = np.array([final_b[idx] if idx != -1 else 0.0 for idx in group_codes_pred])

logodds_total = global_intercept + final_ebm.predict(X_pred).astype(float) + re_pred
prob_pred = 1 / (1 + np.exp(-logodds_total))
y_true = test['Neonatal_Mortality'].values

# --- A. Calibration with 95% CIs and Plot ---
print("\n" + "-"*80)
print("CALIBRATION (Comment 11)")
print("-"*80)
logit_pred = np.log(prob_pred / (1 - prob_pred))
calib_model = sm.GLM(y_true, sm.add_constant(logit_pred), family=sm.families.Binomial()).fit()

intercept = calib_model.params[0]
slope = calib_model.params[1]
ci = calib_model.conf_int()

print(f"Calibration Intercept: {intercept:.4f} (95% CI: {ci[0][0]:.4f} to {ci[0][1]:.4f})")
print(f"Calibration Slope    : {slope:.4f} (95% CI: {ci[1][0]:.4f} to {ci[1][1]:.4f})")

# Calibration Plot
plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
prob_true, prob_pred_curve = calibration_curve(y_true, prob_pred, n_bins=10, strategy='quantile')
plt.plot(prob_pred_curve, prob_true, 'o-', color='darkred', label='GMEEBM')
plt.xlabel('Mean Predicted Probability')
plt.ylabel('Observed Fraction of Positives')
plt.title('Calibration Plot (Test Set)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# --- B. Cluster bootstrap ---
print("\nCluster-aware 95% CIs (resampling counties)...")
n_bootstraps = 1000
boot_metrics = {"AUC": [], "PR_AUC": [], "Brier": [], "Log_Loss": []}
boot_calib = {"intercept": [], "slope": []}
np.random.seed(42)
unique_test_counties = test['group_id'].unique()

county_positions = {c: np.where(test['group_id'].values == c)[0] for c in unique_test_counties}

for _ in range(n_bootstraps):
    sampled = np.random.choice(unique_test_counties, size=len(unique_test_counties), replace=True)
    boot_idx = np.concatenate([county_positions[c] for c in sampled])
    y_boot = y_true[boot_idx]
    p_boot = prob_pred[boot_idx]
    if len(np.unique(y_boot)) < 2: continue
    boot_metrics["AUC"].append(roc_auc_score(y_boot, p_boot))
    boot_metrics["PR_AUC"].append(average_precision_score(y_boot, p_boot))
    boot_metrics["Brier"].append(brier_score_loss(y_boot, p_boot))
    boot_metrics["Log_Loss"].append(log_loss(y_boot, p_boot))
    lp = np.log(p_boot / (1 - p_boot))
    try:
        cm_ = sm.GLM(y_boot, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        boot_calib["intercept"].append(cm_.params[0])
        boot_calib["slope"].append(cm_.params[1])
    except Exception:
        pass

print("\nCluster-Aware 95% CIs (Bootstrap):")
for m, v in boot_metrics.items():
    print(f"{m:10s}: [{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]")
print("Calibration intercept CI: "
      f"[{np.percentile(boot_calib['intercept'], 2.5):.4f}, {np.percentile(boot_calib['intercept'], 97.5):.4f}]")
print("Calibration slope CI:     "
      f"[{np.percentile(boot_calib['slope'], 2.5):.4f}, {np.percentile(boot_calib['slope'], 97.5):.4f}]")
### Threshold Selection and Confusion Matrix
#### Variance Partition Coefficient (VPC)
#### Estimated County-Specific Random Effects
#### Global EBM Interpretability: Feature Importance and Shape Functions
#### Local EBM Interpretability: Waterfall Explanations and Prediction Decomposition
# =============================================================================
# CELL 5A: CONFUSION MATRIX, REAL ISE, BASELINES, & FULL INTERPRETABILITY
# =============================================================================
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from interpret import show
import matplotlib.pyplot as plt

print("="*80)
print("CELL 5: FULL INTERPRETABILITY & BASELINES")
print("="*80)

# --- A. CONFUSION MATRIX ---
print("\n[Selecting optimal threshold on Validation set via F2-score...]")
X_val = val[feature_cols].copy()
for c in cat_cols: X_val[c] = X_val[c].astype('category')
group_codes_val = np.array([group_to_idx.get(g, -1) for g in val['group_id']])
re_val = np.array([final_b[idx] if idx != -1 else 0.0 for idx in group_codes_val])
logodds_val = global_intercept + final_ebm.predict(X_val).astype(float) + re_val
prob_val = 1 / (1 + np.exp(-logodds_val))
y_val = val['Neonatal_Mortality'].values

thresholds = np.linspace(0.01, 0.2, 100)
f2_scores = []
for t in thresholds:
    preds = (prob_val >= t).astype(int)
    tp_ = np.sum((preds == 1) & (y_val == 1))
    fp_ = np.sum((preds == 1) & (y_val == 0))
    fn_ = np.sum((preds == 0) & (y_val == 1))
    if (tp_ + fp_) == 0 or (tp_ + fn_) == 0: f2_scores.append(0); continue
    prec = tp_ / (tp_ + fp_)
    rec = tp_ / (tp_ + fn_)
    if prec + rec == 0: f2_scores.append(0)
    else: f2_scores.append(5 * (prec * rec) / (4 * prec + rec))

best_threshold = thresholds[np.argmax(f2_scores)]
print(f"Optimal Threshold selected on Val: {best_threshold:.4f}")

print("\n" + "-"*80)
print(f"CONFUSION MATRIX AT THRESHOLD {best_threshold:.4f}")
print("-"*80)
y_pred = (prob_pred >= best_threshold).astype(int)
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"Precision (PPV) = {tp/(tp+fp):.4f} | NPV = {tn/(tn+fn):.4f}")
print(f"Sensitivity     = {tp/(tp+fn):.4f} | Specificity = {tn/(tn+fp):.4f}")

# --- B. VPC ---
print("\n" + "-"*80)
print("VPC")
print("-"*80)
variance_re = get_variance_component(final_glmm)
residual_var = np.pi**2 / 3
vpc = variance_re / (variance_re + residual_var) if variance_re > 0 else 0
print(f"sigma^2_b (latent) = {variance_re:.4f}")
print(f"VPC = {vpc:.4f} ({vpc*100:.1f}%)")

# --- C. RANDOM EFFECTS INTERPRETABILITY (WITH PLOT) ---
print("\n" + "-"*80)
print("ESTIMATED COUNTY-SPECIFIC RANDOM EFFECTS (All 47 Counties)")
print("-"*80)
ranef_list = ro.r('ranef')(final_glmm)
with localconverter(ro.default_converter + pandas2ri.converter):
    re_df = ro.conversion.rpy2py(ranef_list[0])
re_df = re_df.reset_index()
re_df.columns = ['County', 'BLUP']

# Merge with true REs for correlation
true_re_df = pd.DataFrame({'County': counties, 'True_RE': true_re})
true_re_df['True_RE'] = true_re_df['True_RE'] - true_re_df['True_RE'].mean()
merged_df = pd.merge(re_df, true_re_df, on='County')
corr = merged_df['BLUP'].corr(merged_df['True_RE'])
print(f"Correlation between estimated random effects and true county effects: {corr:.4f}\n")

# Print the values (Top 10 High Risk and Top 10 Low Risk)
merged_sorted = merged_df.sort_values(by='BLUP', ascending=False).reset_index(drop=True)
print("Top 10 High-Risk Counties (Positive Random Effects):")
print(merged_sorted.head(10)[['County', 'BLUP']].to_string(index=False))
print("\nTop 10 Low-Risk Counties (Negative Random Effects):")
print(merged_sorted.tail(10)[['County', 'BLUP']].to_string(index=False))

# Plot Random Effects (Title changed, removed "BLUPs")
plt.figure(figsize=(12, 10))
colors = ['#E74C3C' if v > 0 else '#2980B9' for v in merged_sorted['BLUP']]
plt.barh(merged_sorted['County'], merged_sorted['BLUP'], color=colors, edgecolor='white')
plt.axvline(0, color='black', linestyle='--')
plt.xlabel('Random Intercept (Log-Odds)')
plt.title('Estimated County-Specific Random Effects')
plt.gca().invert_yaxis()
plt.tight_layout(); plt.show()

# --- D. GLOBAL INTERPRETABILITY (FEATURE IMPORTANCE & SHAPE FUNCTIONS) ---
print("\n" + "-"*80)
print("GLOBAL EBM INTERPRETABILITY")
print("-"*80)

global_exp = final_ebm.explain_global()

# 1. Feature Importance Plot
print("Generating Global Feature Importance Plot...")
show(global_exp) # This displays the interactive dashboard

# 2. Real Shape Functions & ISE
feature_to_idx = {name: i for i, name in enumerate(final_ebm.term_names_)}
age_idx = feature_to_idx['Mothers_Age']
bw_idx = feature_to_idx['Birth_Weight_status']
age_data = global_exp.data(age_idx)
bw_data = global_exp.data(bw_idx)

ebm_age_labels = list(age_data['names'])
ebm_age_vals = np.array(age_data['scores'])
ebm_bw_labels = list(bw_data['names'])
ebm_bw_vals = np.array(bw_data['scores'])

age_bins = {"<20": (15, 19.99), "20-29": (20, 29.99), "30-39": (30, 39.99), "40-49": (40, 49.99)}
bw_map = {"Above Normal weight": -0.4, "Normal Weight": 0.0, "Underweight": 3.0}
true_age = {}
for label, (lo, hi) in age_bins.items():
    mask = (train['true_age_cont'] >= lo) & (train['true_age_cont'] <= hi)
    true_age[label] = 0.006 * np.mean((train.loc[mask, 'true_age_cont'] - 28)**2) - 0.5

true_bw = dict(bw_map)
true_age_aligned = np.array([true_age[l] for l in ebm_age_labels])
true_bw_aligned = np.array([true_bw[l] for l in ebm_bw_labels])
true_age_centered = true_age_aligned - true_age_aligned.mean()
true_bw_centered = true_bw_aligned - true_bw_aligned.mean()

ise_age = np.mean((ebm_age_vals - true_age_centered)**2)
ise_bw = np.mean((ebm_bw_vals - true_bw_centered)**2)
print(f"\nISE Maternal Age : {ise_age:.4f}")
print(f"ISE Birth Weight : {ise_bw:.4f}")

# Plot Maternal Age
fig, ax = plt.subplots(figsize=(8, 5))
xpos = np.arange(len(ebm_age_labels))
ax.bar(xpos, ebm_age_vals, color='steelblue', alpha=0.75, label='EBM estimated')
ax.scatter(xpos, true_age_centered, color='darkred', s=120, zorder=5, label='True (bin-averaged)')
ax.set_xticks(xpos); ax.set_xticklabels(ebm_age_labels)
ax.set_ylabel('Contribution to log-odds'); ax.set_title(f'Shape Function: Maternal Age (ISE = {ise_age:.4f})')
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()

# Plot Birth Weight
fig, ax = plt.subplots(figsize=(8, 5))
xpos = np.arange(len(ebm_bw_labels))
ax.bar(xpos, ebm_bw_vals, color='steelblue', alpha=0.75, label='EBM estimated')
ax.scatter(xpos, true_bw_centered, color='darkred', s=120, zorder=5, label='True (centered)')
ax.set_xticks(xpos); ax.set_xticklabels(ebm_bw_labels)
ax.set_ylabel('Contribution to log-odds'); ax.set_title(f'Shape Function: Birth Weight (ISE = {ise_bw:.4f})')
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()

# --- E. LOCAL INTERPRETABILITY (WATERFALL & TABLE) ---
print("\n" + "-"*80)
print("LOCAL INTERPRETABILITY")
print("-"*80)
death_idx = np.where(y_true == 1)[0]
survive_idx = np.where(y_true == 0)[0]
if len(death_idx) >= 10 and len(survive_idx) >= 10:
    np.random.seed(42)
    chosen = np.concatenate([np.random.choice(death_idx, 10, replace=False), np.random.choice(survive_idx, 10, replace=False)])
    np.random.shuffle(chosen)

    local_exp = final_ebm.explain_local(X_pred.iloc[chosen], y_true[chosen])
    show(local_exp) # Displays the local waterfall explanations

    fixed_logodds = final_ebm.predict(X_pred.iloc[chosen]).astype(float)
    re_component = re_pred[chosen]
    total_logodds = global_intercept + fixed_logodds + re_component
    table = pd.DataFrame({
        'County': test['group_id'].iloc[chosen].values,
        'Global_Intercept': np.round(global_intercept, 4),
        'EBM_Fixed': np.round(fixed_logodds, 4),
        'Estimated_Random_Effect': np.round(re_component, 4),
        'Total_LogOdds': np.round(total_logodds, 4),
        'Pred_Prob': np.round(1 / (1 + np.exp(-total_logodds)), 4),
        'Actual': y_true[chosen]
    })
    print(table.to_string(index=False))
else:
    print("Insufficient events for balanced local explanation sample.")
#### Comparisons with Existing Models 
#### Random Effects Interpretability
#### Local Interpretability
# =============================================================================
# CELL 5B: CONFUSION MATRIX, REAL ISE, BASELINES, & LOCAL INTERPRETABILITY
# =============================================================================
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from interpret import show

print("="*80)
print("CELL 5: CONFUSION MATRIX, ISE, BASELINES, INTERPRETABILITY")
print("="*80)

# --- A. CONFUSION MATRIX ---
print("\n[Selecting optimal threshold on Validation set via F2-score...]")
X_val = val[feature_cols].copy()
for c in cat_cols: X_val[c] = X_val[c].astype('category')
group_codes_val = np.array([group_to_idx.get(g, -1) for g in val['group_id']])
re_val = np.array([final_b[idx] if idx != -1 else 0.0 for idx in group_codes_val])
logodds_val = global_intercept + final_ebm.predict(X_val).astype(float) + re_val
prob_val = 1 / (1 + np.exp(-logodds_val))
y_val = val['Neonatal_Mortality'].values

thresholds = np.linspace(0.01, 0.2, 100)
f2_scores = []
for t in thresholds:
    preds = (prob_val >= t).astype(int)
    tp_ = np.sum((preds == 1) & (y_val == 1))
    fp_ = np.sum((preds == 1) & (y_val == 0))
    fn_ = np.sum((preds == 0) & (y_val == 1))
    if (tp_ + fp_) == 0 or (tp_ + fn_) == 0: f2_scores.append(0); continue
    prec = tp_ / (tp_ + fp_)
    rec = tp_ / (tp_ + fn_)
    if prec + rec == 0: f2_scores.append(0)
    else: f2_scores.append(5 * (prec * rec) / (4 * prec + rec))

best_threshold = thresholds[np.argmax(f2_scores)]
print(f"Optimal Threshold selected on Val: {best_threshold:.4f}")

print("\n" + "-"*80)
print(f"CONFUSION MATRIX AT THRESHOLD {best_threshold:.4f}")
print("-"*80)
y_pred = (prob_pred >= best_threshold).astype(int)
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"Precision (PPV) = {tp/(tp+fp):.4f}")
print(f"NPV             = {tn/(tn+fn):.4f}")
print(f"Sensitivity     = {tp/(tp+fn):.4f}")
print(f"Specificity     = {tn/(tn+fp):.4f}")

# --- B. VPC ---
print("\n" + "-"*80)
print("VPC")
print("-"*80)
variance_re = get_variance_component(final_glmm)
residual_var = np.pi**2 / 3
vpc = variance_re / (variance_re + residual_var) if variance_re > 0 else 0
print(f"sigma^2_b (latent) = {variance_re:.4f}")
print(f"VPC = {vpc:.4f} ({vpc*100:.1f}%)")

# --- C. REAL EBM SHAPE FUNCTIONS + ISE ---
print("\n" + "-"*80)
print("REAL SHAPE FUNCTIONS & ISE")
print("-"*80)
global_exp = final_ebm.explain_global()
feature_to_idx = {name: i for i, name in enumerate(final_ebm.term_names_)}
age_idx = feature_to_idx['Mothers_Age']
bw_idx = feature_to_idx['Birth_Weight_status']
age_data = global_exp.data(age_idx)
bw_data = global_exp.data(bw_idx)

ebm_age_labels = list(age_data['names'])
ebm_age_vals = np.array(age_data['scores'])
ebm_bw_labels = list(bw_data['names'])
ebm_bw_vals = np.array(bw_data['scores'])

age_bins = {"<20": (15, 19.99), "20-29": (20, 29.99), "30-39": (30, 39.99), "40-49": (40, 49.99)}
bw_map = {"Above Normal weight": -0.4, "Normal Weight": 0.0, "Underweight": 3.0}
true_age = {}
for label, (lo, hi) in age_bins.items():
    mask = (train['true_age_cont'] >= lo) & (train['true_age_cont'] <= hi)
    true_age[label] = 0.006 * np.mean((train.loc[mask, 'true_age_cont'] - 28)**2) - 0.5

true_bw = dict(bw_map)
true_age_aligned = np.array([true_age[l] for l in ebm_age_labels])
true_bw_aligned = np.array([true_bw[l] for l in ebm_bw_labels])
true_age_centered = true_age_aligned - true_age_aligned.mean()
true_bw_centered = true_bw_aligned - true_bw_aligned.mean()

ise_age = np.mean((ebm_age_vals - true_age_centered)**2)
ise_bw = np.mean((ebm_bw_vals - true_bw_centered)**2)
print(f"ISE Maternal Age : {ise_age:.4f}")
print(f"ISE Birth Weight : {ise_bw:.4f}")

# --- D. CORRECTED BASELINES ---
print("\n" + "-"*80)
print("CORRECTED BASELINES")
print("-"*80)
train_dummies = pd.get_dummies(train[feature_cols], drop_first=True).astype(float)
test_dummies = pd.get_dummies(test[feature_cols], drop_first=True).reindex(columns=train_dummies.columns, fill_value=0).astype(float)
y_train = train['Neonatal_Mortality'].values

ebm_standalone = ExplainableBoostingClassifier(random_state=42, interactions=2, n_jobs=-1).fit(train_dummies, y_train)
ebm_prob = ebm_standalone.predict_proba(test_dummies)[:, 1]

rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(train_dummies, y_train)
rf_prob = rf.predict_proba(test_dummies)[:, 1]

temp_train = train.copy()
temp_train['group_id'] = temp_train['group_id'].astype('category')
temp_train['county_num'] = temp_train['group_id'].cat.codes
temp_test = test.copy()
temp_test['group_id'] = temp_test['group_id'].astype('category')
temp_test['county_num'] = temp_test['group_id'].cat.codes
with localconverter(ro.default_converter + pandas2ri.converter):
    r_train = ro.conversion.py2rpy(temp_train)
    r_test = ro.conversion.py2rpy(temp_test)

predictors_str = " + ".join([f"C({c})" for c in feature_cols])
formula_glmm = f"Neonatal_Mortality ~ {predictors_str} + (1 | group_id)"
ro.globalenv['r_train_data'] = r_train
ro.globalenv['r_test_data'] = r_test
ro.globalenv['form_str'] = formula_glmm
ro.r(f'''
  glmm_fit <- lme4::glmer(as.formula(form_str), data=r_train_data, family=binomial)
  glmm_prob <- predict(glmm_fit, newdata=r_test_data, type="response", re.form=NA, allow.new.levels=TRUE)
''')
glmm_prob = np.array(ro.globalenv['glmm_prob'])

formula_gamm = f"Neonatal_Mortality ~ {predictors_str} + s(county_num, bs='re')"
gamm_fit = mgcv.gam(ro.Formula(formula_gamm), data=r_train, family=ro.r('binomial'))
gamm_prob = np.array(ro.r('predict')(gamm_fit, newdata=r_test, type="response"))

glm_fit = sm.GLM(y_train, sm.add_constant(train_dummies), family=sm.families.Binomial()).fit()
glm_prob = glm_fit.predict(sm.add_constant(test_dummies)).values

models = [("GMEEBM (Ours)", prob_pred), ("Standalone EBM", ebm_prob), ("GMERF", rf_prob), ("GLMM", glmm_prob), ("GAMM", gamm_prob)]
print(f"{'Model':<20} | {'AUC':<8} | {'PR-AUC':<8} | {'Brier':<8}")
print("-" * 55)
for name, probs in models:
    print(f"{name:<20} | {roc_auc_score(y_true, probs):.4f}   | {average_precision_score(y_true, probs):.4f}   | {brier_score_loss(y_true, probs):.4f}")

# --- E. RANDOM EFFECTS INTERPRETABILITY (THE CORRELATION YOU WANTED) ---
print("\n" + "-"*80)
print("RANDOM EFFECTS INTERPRETABILITY (BLUPs & Correlation)")
print("-"*80)
# Extract BLUPs for all counties in the model
ranef_list = ro.r('ranef')(final_glmm)
with localconverter(ro.default_converter + pandas2ri.converter):
    re_df = ro.conversion.rpy2py(ranef_list[0])
re_df = re_df.reset_index()
re_df.columns = ['County', 'BLUP']

# Merge with true REs
true_re_df = pd.DataFrame({'County': counties, 'True_RE': true_re})
true_re_df['True_RE'] = true_re_df['True_RE'] - true_re_df['True_RE'].mean()
merged_df = pd.merge(re_df, true_re_df, on='County')

# Calculate Correlation
corr = merged_df['BLUP'].corr(merged_df['True_RE'])
print(f"Correlation between estimated BLUPs and true county effects: {corr:.4f}")

# Plot BLUPs
plt.figure(figsize=(12, 6))
merged_df_sorted = merged_df.sort_values(by='BLUP', ascending=False)
colors = ['#E74C3C' if v > 0 else '#2980B9' for v in merged_df_sorted['BLUP']]
plt.barh(merged_df_sorted['County'], merged_df_sorted['BLUP'], color=colors, edgecolor='white')
plt.axvline(0, color='black', linestyle='--')
plt.xlabel('Random Intercept (Log-Odds)')
plt.title('Estimated County-Specific Random Effects (BLUPs)')
plt.gca().invert_yaxis()
plt.tight_layout(); plt.show()

# --- F. LOCAL INTERPRETABILITY ---
print("\n" + "-"*80)
print("LOCAL INTERPRETABILITY")
print("-"*80)
death_idx = np.where(y_true == 1)[0]
survive_idx = np.where(y_true == 0)[0]
if len(death_idx) >= 10 and len(survive_idx) >= 10:
    np.random.seed(42)
    chosen = np.concatenate([np.random.choice(death_idx, 10, replace=False), np.random.choice(survive_idx, 10, replace=False)])
    np.random.shuffle(chosen)
    local_exp = final_ebm.explain_local(X_pred.iloc[chosen], y_true[chosen])
    show(local_exp)
    fixed_logodds = final_ebm.predict(X_pred.iloc[chosen]).astype(float)
    re_component = re_pred[chosen]
    total_logodds = global_intercept + fixed_logodds + re_component
    table = pd.DataFrame({
        'County': test['group_id'].iloc[chosen].values,
        'Global_Intercept': np.round(global_intercept, 4),
        'EBM_Fixed': np.round(fixed_logodds, 4),
        'BLUP_RE': np.round(re_component, 4),
        'Total_LogOdds': np.round(total_logodds, 4),
        'Pred_Prob': np.round(1 / (1 + np.exp(-total_logodds)), 4),
        'Actual': y_true[chosen]
    })
    print(table.to_string(index=False))
else:
    print("Insufficient events for balanced local explanation sample.")
#### Computing ISE and Signed Bias Across 20 Replications
#### Reporting ISE, Bias, and Variability
# =============================================================================
# CELL 6: CORRECTED ISE, BIAS, AND VARIABILITY (20 REPLICATIONS)
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

print("="*80)
print("COMPUTING ISE, TRUE BIAS, AND VARIABILITY (20 REPLICATIONS)")
print("="*80)

n_reps = 20
ise_age_list, bias_age_list = [], []
ise_bw_list, bias_bw_list = [], []

# True underlying parameters
age_bins = {"<20": (15, 19.99), "20-29": (20, 29.99), "30-39": (30, 39.99), "40-49": (40, 49.99)}
bw_map = {"Above Normal weight": -0.4, "Normal Weight": 0.0, "Underweight": 3.0}

for i in range(n_reps):
    current_seed = 2025 + i
    data_rep, true_re_rep, counties_rep = simulate_neonatal_data(
        obs_per_group=500, seed=current_seed, re_scenario="high", fe_complexity="high")

    # 64/16/20 Split
    train_val_rep, test_rep = train_test_split(data_rep, test_size=0.20, random_state=42, stratify=data_rep['Neonatal_Mortality'])
    train_rep, val_rep = train_test_split(train_val_rep, test_size=0.20, random_state=42, stratify=train_val_rep['Neonatal_Mortality'])

    # Fit model
    ebm_rep, b_rep, groups_rep, glmm_rep, intercept_rep, history_rep = \
        fit_gmerf_ebm(train_rep, learning_rate=0.005)

    # Extract raw shape functions
    global_exp_rep = ebm_rep.explain_global()
    feature_to_idx_rep = {name: idx for idx, name in enumerate(ebm_rep.term_names_)}

    age_idx_rep = feature_to_idx_rep['Mothers_Age']
    bw_idx_rep = feature_to_idx_rep['Birth_Weight_status']

    age_data_rep = global_exp_rep.data(age_idx_rep)
    bw_data_rep = global_exp_rep.data(bw_idx_rep)

    ebm_age_labels_rep = list(age_data_rep['names'])
    ebm_age_vals_rep = np.array(age_data_rep['scores'])
    ebm_bw_labels_rep = list(bw_data_rep['names'])
    ebm_bw_vals_rep = np.array(bw_data_rep['scores'])

    # Calculate true bin-averaged values
    true_age_rep = {}
    for label, (lo, hi) in age_bins.items():
        mask = (train_rep['true_age_cont'] >= lo) & (train_rep['true_age_cont'] <= hi)
        true_age_rep[label] = 0.006 * np.mean((train_rep.loc[mask, 'true_age_cont'] - 28)**2) - 0.5

    true_bw_rep = dict(bw_map)

    true_age_aligned_rep = np.array([true_age_rep[l] for l in ebm_age_labels_rep])
    true_bw_aligned_rep = np.array([true_bw_rep[l] for l in ebm_bw_labels_rep])

    # EXPLICIT CENTERING FOR BOTH EBM AND TRUE VALUES
    ebm_age_cent = ebm_age_vals_rep - np.mean(ebm_age_vals_rep)
    true_age_cent = true_age_aligned_rep - np.mean(true_age_aligned_rep)

    ebm_bw_cent = ebm_bw_vals_rep - np.mean(ebm_bw_vals_rep)
    true_bw_cent = true_bw_aligned_rep - np.mean(true_bw_aligned_rep)

    # Compute ISE and Bias using centered values
    ise_age_rep = np.mean((ebm_age_cent - true_age_cent)**2)
    bias_age_rep = np.mean(ebm_age_cent - true_age_cent)
    ise_bw_rep = np.mean((ebm_bw_cent - true_bw_cent)**2)
    bias_bw_rep = np.mean(ebm_bw_cent - true_bw_cent)

    ise_age_list.append(ise_age_rep)
    bias_age_list.append(bias_age_rep)
    ise_bw_list.append(ise_bw_rep)
    bias_bw_list.append(bias_bw_rep)

    if (i+1) % 5 == 0:
        print(f"  Completed replication {i+1}/{n_reps}")

# Report Results
print("\n" + "="*80)
print("RESULTS: ISE, BIAS, AND VARIABILITY ACROSS 20 REPLICATIONS")
print("="*80)

mean_ise_age, sd_ise_age = np.mean(ise_age_list), np.std(ise_age_list)
mean_bias_age, sd_bias_age = np.mean(bias_age_list), np.std(bias_age_list)
mean_ise_bw, sd_ise_bw = np.mean(ise_bw_list), np.std(ise_bw_list)
mean_bias_bw, sd_bias_bw = np.mean(bias_bw_list), np.std(bias_bw_list)

print(f"Maternal Age : Mean ISE = {mean_ise_age:.4f} ± {sd_ise_age:.4f}  |  Mean Bias = {mean_bias_age:.4f} ± {sd_bias_age:.4f}")
print(f"Birth Weight : Mean ISE = {mean_ise_bw:.4f} ± {sd_ise_bw:.4f}  |  Mean Bias = {mean_bias_bw:.4f} ± {sd_bias_bw:.4f}")
#### Computing MAE and Category-Specific Bias Across 20 Replications
#### Reporting Mean Absolute Error (MAE)
#### Reporting Category-Specific Signed Bias
# =============================================================================
# CELL 7: MAE AND CATEGORY-SPECIFIC BIAS (20 REPLICATIONS)
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

print("="*80)
print("COMPUTING MAE AND CATEGORY-SPECIFIC BIAS (20 REPLICATIONS)")
print("="*80)

n_reps = 20
mae_age_list, mae_bw_list = [], []

# We will store the bias for each specific category across all replications
# Dictionary structure: {"<20": [bias_rep1, bias_rep2, ...], "20-29": [...]}
cat_bias_age = {k: [] for k in ["<20", "20-29", "30-39", "40-49"]}
cat_bias_bw = {k: [] for k in ["Above Normal weight", "Normal Weight", "Underweight"]}

age_bins = {"<20": (15, 19.99), "20-29": (20, 29.99), "30-39": (30, 39.99), "40-49": (40, 49.99)}
bw_map = {"Above Normal weight": -0.4, "Normal Weight": 0.0, "Underweight": 3.0}

for i in range(n_reps):
    current_seed = 2025 + i
    data_rep, true_re_rep, counties_rep = simulate_neonatal_data(
        obs_per_group=500, seed=current_seed, re_scenario="high", fe_complexity="high")

    train_val_rep, test_rep = train_test_split(data_rep, test_size=0.20, random_state=42, stratify=data_rep['Neonatal_Mortality'])
    train_rep, val_rep = train_test_split(train_val_rep, test_size=0.20, random_state=42, stratify=train_val_rep['Neonatal_Mortality'])

    ebm_rep, b_rep, groups_rep, glmm_rep, intercept_rep, history_rep = \
        fit_gmerf_ebm(train_rep, learning_rate=0.005)

    global_exp_rep = ebm_rep.explain_global()
    feature_to_idx_rep = {name: idx for idx, name in enumerate(ebm_rep.term_names_)}

    age_data_rep = global_exp_rep.data(feature_to_idx_rep['Mothers_Age'])
    bw_data_rep = global_exp_rep.data(feature_to_idx_rep['Birth_Weight_status'])

    ebm_age_labels_rep = list(age_data_rep['names'])
    ebm_age_vals_rep = np.array(age_data_rep['scores'])
    ebm_bw_labels_rep = list(bw_data_rep['names'])
    ebm_bw_vals_rep = np.array(bw_data_rep['scores'])

    # True values
    true_age_rep = {}
    for label, (lo, hi) in age_bins.items():
        mask = (train_rep['true_age_cont'] >= lo) & (train_rep['true_age_cont'] <= hi)
        true_age_rep[label] = 0.006 * np.mean((train_rep.loc[mask, 'true_age_cont'] - 28)**2) - 0.5
    true_bw_rep = dict(bw_map)

    true_age_aligned_rep = np.array([true_age_rep[l] for l in ebm_age_labels_rep])
    true_bw_aligned_rep = np.array([true_bw_rep[l] for l in ebm_bw_labels_rep])

    # Center both
    ebm_age_cent = ebm_age_vals_rep - np.mean(ebm_age_vals_rep)
    true_age_cent = true_age_aligned_rep - np.mean(true_age_aligned_rep)

    ebm_bw_cent = ebm_bw_vals_rep - np.mean(ebm_bw_vals_rep)
    true_bw_cent = true_bw_aligned_rep - np.mean(true_bw_aligned_rep)

    # 1. Compute Mean Absolute Error (MAE)
    mae_age_rep = np.mean(np.abs(ebm_age_cent - true_age_cent))
    mae_bw_rep = np.mean(np.abs(ebm_bw_cent - true_bw_cent))
    mae_age_list.append(mae_age_rep)
    mae_bw_list.append(mae_bw_rep)

    # 2. Store Category-Specific Signed Bias
    for j, label in enumerate(ebm_age_labels_rep):
        cat_bias_age[label].append(ebm_age_cent[j] - true_age_cent[j])

    for j, label in enumerate(ebm_bw_labels_rep):
        cat_bias_bw[label].append(ebm_bw_cent[j] - true_bw_cent[j])

    if (i+1) % 5 == 0:
        print(f"  Completed replication {i+1}/{n_reps}")

# Report MAE
print("\n" + "="*80)
print("MEAN ABSOLUTE ERROR (MAE) ACROSS 20 REPLICATIONS")
print("="*80)
print(f"Maternal Age : Mean MAE = {np.mean(mae_age_list):.4f} ± {np.std(mae_age_list):.4f}")
print(f"Birth Weight : Mean MAE = {np.mean(mae_bw_list):.4f} ± {np.std(mae_bw_list):.4f}")

# Report Category-Specific Bias
print("\n" + "="*80)
print("CATEGORY-SPECIFIC SIGNED BIAS (Mean ± SD across replications)")
print("="*80)
print("Maternal Age:")
for label in ["<20", "20-29", "30-39", "40-49"]:
    biases = np.array(cat_bias_age[label])
    print(f"  {label:<6}: {np.mean(biases):+.4f} ± {np.std(biases):.4f}")

print("\nBirth Weight:")
for label in ["Above Normal weight", "Normal Weight", "Underweight"]:
    biases = np.array(cat_bias_bw[label])
    print(f"  {label:<20}: {np.mean(biases):+.4f} ± {np.std(biases):.4f}")
    #### Cluster-Aware Paired Bootstrap Comparisons
    # =============================================================================
# CELL 8: CLUSTER-AWARE PAIRED BOOTSTRAP COMPARISONS 
# =============================================================================
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.ensemble import RandomForestClassifier
from interpret.glassbox import ExplainableBoostingClassifier
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import rpy2.robjects as ro
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("CELL 9: CLUSTER-AWARE PAIRED BOOTSTRAP (GMEEBM vs Baselines)")
print("="*80)

# --- 1. Recreate the 64/16/20 split and fit GMEEBM ---
print("Re-fitting models to ensure they are in memory...")
data, true_re, counties = simulate_neonatal_data(obs_per_group=500, seed=2025, re_scenario="high", fe_complexity="high")

train_val, test = train_test_split(data, test_size=0.20, random_state=42, stratify=data['Neonatal_Mortality'])
train, val = train_test_split(train_val, test_size=0.20, random_state=42, stratify=train_val['Neonatal_Mortality'])

# Fit GMEEBM (returns 5 values)
final_ebm, final_b, final_groups, final_glmm, global_intercept = \
    fit_gmerf_ebm(train, learning_rate=0.005)

group_to_idx = {g: j for j, g in enumerate(final_groups)}
X_pred = test[feature_cols].copy()
for c in cat_cols: X_pred[c] = X_pred[c].astype('category')
group_codes_pred = np.array([group_to_idx.get(g, -1) for g in test['group_id']])
re_pred = np.array([final_b[idx] if idx != -1 else 0.0 for idx in group_codes_pred])

logodds_total = global_intercept + final_ebm.predict(X_pred).astype(float) + re_pred
prob_pred = 1 / (1 + np.exp(-logodds_total))
y_true = test['Neonatal_Mortality'].values

# --- 2. Fit Baselines ---
print("Fitting baselines...")
train_dummies = pd.get_dummies(train[feature_cols], drop_first=True).astype(float)
test_dummies = pd.get_dummies(test[feature_cols], drop_first=True).reindex(columns=train_dummies.columns, fill_value=0).astype(float)
y_train = train['Neonatal_Mortality'].values

# Standalone EBM
ebm_standalone = ExplainableBoostingClassifier(random_state=42, interactions=2, n_jobs=-1).fit(train_dummies, y_train)
ebm_prob = ebm_standalone.predict_proba(test_dummies)[:, 1]

# GMERF (Random Forest)
rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(train_dummies, y_train)
rf_prob = rf.predict_proba(test_dummies)[:, 1]

# GLMM and GAMM
temp_train = train.copy()
temp_train['group_id'] = temp_train['group_id'].astype('category')
temp_train['county_num'] = temp_train['group_id'].cat.codes
temp_test = test.copy()
temp_test['group_id'] = temp_test['group_id'].astype('category')
temp_test['county_num'] = temp_test['group_id'].cat.codes

with localconverter(ro.default_converter + pandas2ri.converter):
    r_train = ro.conversion.py2rpy(temp_train)
    r_test = ro.conversion.py2rpy(temp_test)

predictors_str = " + ".join([f"C({c})" for c in feature_cols])

# GLMM
ro.globalenv['r_train_data'] = r_train
ro.globalenv['r_test_data'] = r_test
ro.globalenv['form_str'] = f"Neonatal_Mortality ~ {predictors_str} + (1 | group_id)"
ro.r('''
  glmm_fit <- suppressWarnings(lme4::glmer(as.formula(form_str), data=r_train_data, family=binomial))
  glmm_prob <- predict(glmm_fit, newdata=r_test_data, type="response", re.form=NA, allow.new.levels=TRUE)
''')
glmm_prob = np.array(ro.globalenv['glmm_prob'])

# GAMM
ro.globalenv['form_gamm'] = f"Neonatal_Mortality ~ {predictors_str} + s(county_num, bs='re')"
ro.r('''
  gamm_fit <- mgcv::gam(as.formula(form_gamm), data=r_train_data, family=binomial)
  gamm_prob <- predict(gamm_fit, newdata=r_test_data, type="response")
''')
gamm_prob = np.array(ro.globalenv['gamm_prob'])

# --- 3. Cluster-Aware Paired Bootstrap ---
print("\nRunning Cluster-Aware Paired Bootstrap (1000 iterations)...")
n_bootstraps = 1000
np.random.seed(42)
unique_test_counties = test['group_id'].unique()
county_positions = {c: np.where(test['group_id'].values == c)[0] for c in unique_test_counties}

diff_auc = {"GLMM": [], "GAMM": [], "Standalone EBM": [], "GMERF": []}
diff_brier = {"GLMM": [], "GAMM": [], "Standalone EBM": [], "GMERF": []}

for _ in range(n_bootstraps):
    sampled_counties = np.random.choice(unique_test_counties, size=len(unique_test_counties), replace=True)
    boot_idx = np.concatenate([county_positions[c] for c in sampled_counties])

    y_boot = y_true[boot_idx]
    if len(np.unique(y_boot)) < 2: continue

    p_gmeebm = prob_pred[boot_idx]
    p_glmm = glmm_prob[boot_idx]
    p_gamm = gamm_prob[boot_idx]
    p_ebm = ebm_prob[boot_idx]
    p_rf = rf_prob[boot_idx]

    auc_gmeebm = roc_auc_score(y_boot, p_gmeebm)
    diff_auc["GLMM"].append(auc_gmeebm - roc_auc_score(y_boot, p_glmm))
    diff_auc["GAMM"].append(auc_gmeebm - roc_auc_score(y_boot, p_gamm))
    diff_auc["Standalone EBM"].append(auc_gmeebm - roc_auc_score(y_boot, p_ebm))
    diff_auc["GMERF"].append(auc_gmeebm - roc_auc_score(y_boot, p_rf))

    brier_gmeebm = brier_score_loss(y_boot, p_gmeebm)
    diff_brier["GLMM"].append(brier_gmeebm - brier_score_loss(y_boot, p_glmm))
    diff_brier["GAMM"].append(brier_gmeebm - brier_score_loss(y_boot, p_gamm))
    diff_brier["Standalone EBM"].append(brier_gmeebm - brier_score_loss(y_boot, p_ebm))
    diff_brier["GMERF"].append(brier_gmeebm - brier_score_loss(y_boot, p_rf))

# --- 4. Report Results ---
print("\n--- Paired Differences in AUC (GMEEBM - Baseline) ---")
for model in ["GLMM", "GAMM", "Standalone EBM", "GMERF"]:
    mean_diff = np.mean(diff_auc[model])
    lower = np.percentile(diff_auc[model], 2.5)
    upper = np.percentile(diff_auc[model], 97.5)
    sig = "Significant" if (lower > 0 or upper < 0) else "Not Significant"
    print(f"{model:<15}: Diff = {mean_diff:+.4f} (95% CI: {lower:+.4f} to {upper:+.4f}) [{sig}]")

print("\n--- Paired Differences in Brier Score (GMEEBM - Baseline) ---")
print("(Negative values mean GMEEBM is better)")
for model in ["GLMM", "GAMM", "Standalone EBM", "GMERF"]:
    mean_diff = np.mean(diff_brier[model])
    lower = np.percentile(diff_brier[model], 2.5)
    upper = np.percentile(diff_brier[model], 97.5)
    sig = "Significant" if (lower > 0 or upper < 0) else "Not Significant"
    print(f"{model:<15}: Diff = {mean_diff:+.4f} (95% CI: {lower:+.4f} to {upper:+.4f}) [{sig}]")
    
