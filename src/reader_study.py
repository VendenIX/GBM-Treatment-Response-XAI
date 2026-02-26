import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve, CalibrationDisplay
from typing import List, Dict, Tuple, Any, Optional, Literal

def load_data_manifest(filepath: str, PHASE_ORDER) -> pd.DataFrame:
    """
    loads the 'long-format' concatenated expert data manifest.
    
    prepares the dataframe for analysis by:
    - calculating the 'is_correct' binary outcome variable.
    - setting 'phase' and 'expert_id' as categorical types.
    """
    print(f"--- 2. loading full data manifest from {filepath} ---")
    try:
        df_long = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"error: file not found at {filepath}")
        raise
    
    # feature engineering: create the primary binary outcome for experts
    df_long['is_correct'] = (
        df_long['y_pred_expert'] == df_long['y_true']
    ).astype(int)
    
    # set categorical types for statistical models
    df_long['phase'] = pd.Categorical(
        df_long['phase'],
        categories=[p for p in PHASE_ORDER if p != 'AI Model Alone'],
        ordered=True
    )
    df_long['expert_id'] = pd.Categorical(df_long['expert_id'])
    
    print(f"✅ manifest loaded. {len(df_long)} total observations.")
    print(f"   experts found: {list(df_long['expert_id'].unique())}")
    print(f"   patients found: {df_long['patient_id'].nunique()}")
    print(f"   observations per patient: {len(df_long) / df_long['patient_id'].nunique()}")
    
    return df_long

def get_bootstrap_sample(
    df: pd.DataFrame,
    cluster_col: str,
    strap_type: Literal['clustered', 'standard']
) -> pd.DataFrame:
    """
    generates a single bootstrap sample. (with replacement) (remise)
    
    - 'clustered': samples cluster_ids (e.g., patient_id) with replacement
                   and returns all rows for those clusters.
    - 'standard': samples rows with replacement (for non-clustered data).
    """
    if strap_type == 'clustered':
        # clustered bootstrap
        cluster_ids = df[cluster_col].unique() # identify unique entities (37 patients list)
        # sample cluster ids with replacement
        boot_cluster_ids = np.random.choice(     # random sampling with replacement on this list of unique patient ids
            cluster_ids,
            size=len(cluster_ids),
            replace=True
        )
        
        # build the bootstrap sample
        boot_df = pd.concat(             
            [df[df[cluster_col] == cid] for cid in boot_cluster_ids],
            ignore_index=True
        )
        return boot_df
    
    else: # naive bootstrap : n random rows with replacement -> problem of independance 
        # standard (non-clustered) bootstrap
        # old code
        print(f"WARNING: using standard bootstrap (non-clustered). Independence assumption may be violated.")
        indices = np.random.choice(
            df.index,
            size=len(df),
            replace=True
        )
        return df.loc[indices]

def calculate_metrics_from_sample(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """calculates all metrics for a single bootstrap sample."""
    
    # handle edge case: bootstrap sample has only one class
    if len(np.unique(y_true)) < 2:
        return {
            'accuracy': np.nan, 'precision': np.nan, 'recall': np.nan,
            'f1': np.nan, 'auc': np.nan, 'brier': np.nan
        }

    try:
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'auc': roc_auc_score(y_true, y_score),
            'brier': brier_score_loss(y_true, y_score)
        }
    except ValueError as e:
        print(f"warning: metric calculation failed. {e}")
        metrics = {
            'accuracy': np.nan, 'precision': np.nan, 'recall': np.nan,
            'f1': np.nan, 'auc': np.nan, 'brier': np.nan
        }
    return metrics

def run_bootstrap_analysis(
    df: pd.DataFrame,
    y_true_col: str,
    y_score_col: str,
    y_pred_col: str,
    cluster_col: Optional[str] = None,
    N_BOOTSTRAP_ITERATIONS: int = 1000,
    CI_LEVEL: float = 95.0
) -> Dict[str, Any]:
    """
    performs bootstrap analysis to calculate 95% cis for key metrics.
    
    uses clustered bootstrap if cluster_col is provided,
    otherwise uses standard bootstrap.
    """
    strap_type: Literal['clustered', 'standard'] = \
        'clustered' if cluster_col else 'standard'
    
    metric_lists: Dict[str, List[float]] = {
        'accuracy': [], 'precision': [], 'recall': [],
        'f1': [], 'auc': [], 'brier': []
    }
    
    for _ in range(N_BOOTSTRAP_ITERATIONS):
        df_boot = get_bootstrap_sample(df, cluster_col, strap_type)
        
        y_true_boot = df_boot[y_true_col].values
        y_score_boot = df_boot[y_score_col].values
        y_pred_boot = df_boot[y_pred_col].values
        
        iter_metrics = calculate_metrics_from_sample(
            y_true_boot, y_score_boot, y_pred_boot
        )
        
        for key, value in iter_metrics.items():
            metric_lists[key].append(value)
            
    # calculate point estimate (mean) and 95% ci from bootstrap distribution
    results = {}
    low_p = (100.0 - CI_LEVEL) / 2.0
    high_p = 100.0 - low_p
    
    for key, values in metric_lists.items():
        valid_values = [v for v in values if not np.isnan(v)]
        if not valid_values:
            results[key] = {'mean': np.nan, 'std': np.nan, 'ci': (np.nan, np.nan)}
            continue
            
        mean_val = np.mean(valid_values)
        std_val = np.std(valid_values)
        ci_low = np.percentile(valid_values, low_p)
        ci_high = np.percentile(valid_values, high_p)
        
        results[key] = {
            'mean': mean_val,
            'std': std_val,
            'ci': (ci_low, ci_high)
        }
        
    # also calculate single-point-estimate roc curve for plotting
    y_true_full = df[y_true_col].values
    y_score_full = df[y_score_col].values
    fpr, tpr, _ = roc_curve(y_true_full, y_score_full)
    
    results['roc_curve'] = {'fpr': fpr, 'tpr': tpr}
    
    return results

# --- inferential statistics (gee) ---
def print_verbose_gee_summary(
    gee_results,
    model_title: str,
    outcome_var: str,
    family: str,
    baseline: str,
    STATISTICAL_ALPHA: float = 0.05
) -> None:
    """
    prints a verbose, human-readable summary of GEE results.
    """
    print(f"\n--- {model_title} ---")
    print(f"    Outcome Variable: {outcome_var}")
    print(f"    Baseline for comparison: {baseline}\n")
    
    params = gee_results.params
    pvalues = gee_results.pvalues
    conf_ints = gee_results.conf_int()
    
    # check if any parameters were estimated (besides intercept)
    param_count = 0
    
    for param_name in params.index:
        if 'intercept' in param_name.lower():
            continue
        
        param_count += 1
        coef = params[param_name]
        pval = pvalues[param_name]
        ci_low, ci_high = conf_ints.loc[param_name, 0], conf_ints.loc[param_name, 1]
        
        print(f"    Testing Parameter: {param_name}")
        
        # display the correct metric based on the family
        if family == 'binomial':
            metric_name = "Odds Ratio (OR)"
            metric_val = np.exp(coef)
            ci_val = f"[{np.exp(ci_low):.3f} - {np.exp(ci_high):.3f}]"
            print(f"    > {metric_name}: {metric_val:.3f} (95% CI: {ci_val})")
        
        else: # gaussian
            metric_name = "Coefficient (Coef.)"
            metric_val = coef
            ci_val = f"[{ci_low:.3f} - {ci_high:.3f}]"
            print(f"    > {metric_name}: {metric_val:.3f} (95% CI: {ci_val})")
            
        print(f"    > P-Value: {pval:.4f}")
        
        if pval < STATISTICAL_ALPHA:
            print(f"    > Conclusion: Statistically Significant (p < {STATISTICAL_ALPHA})")
        else:
            print(f"    > Conclusion: NOT Significant (p >= {STATISTICAL_ALPHA})")
        print("-" * 40)

    if param_count == 0:
        print("    no parameters (besides intercept) were found for this model.")

def run_gee_analysis(df_long: pd.DataFrame, STATISTICAL_ALPHA: float = 0.05) -> None:
    """
    performs a comprehensive generalized estimating equations (gee) analysis.
    
    prints a verbose summary for each of the 6 models.
    """
    print("\n" + "="*80)
    print(" 4. INFERENTIAL STATISTICAL MODELING (GENERALIZED ESTIMATING EQUATIONS)")
    print("="*80)
    
    # define common settings
    bin_family = sm.families.Binomial() # for binary outcomes (is_correct)
    gauss_family = sm.families.Gaussian() # for continuous outcomes (score_expert)
    cov_struct = sm.cov_struct.Exchangeable() # composed symmetry structure : same correlation between any two observations from the same cluster
    
    # --- models 1 & 2: baseline vs. phase 1 (expert alone) ---
    
    try:
        print("\n--- Running GEE Models 1 & 2: Comparison to Baseline (Phase 1) ---")
        
        # model 1: accuracy
        # do AI P2 and AI + XAI P3 upgrade accuracy vs expert alone P1?
        # modelize is_correct in function of phase, with phase 1 as reference
        formula_acc_p1 = "is_correct ~ C(phase, Treatment(reference='Phase 1 (Expert)'))"      # C is for categorical variable                     Treatment(reference=...) sets the reference level for comparison
        model_acc_p1 = smf.gee( 
            formula=formula_acc_p1, data=df_long, groups=df_long["patient_id"], # not independent bc same expert reads multiple cases, so we group by patient_id
            family=bin_family, cov_struct=cov_struct
        )
        results_acc_p1 = model_acc_p1.fit()
        print_verbose_gee_summary(
            results_acc_p1, "Test 1: Accuracy (vs P1)",
            "is_correct", "binomial", "Phase 1 (Expert)", STATISTICAL_ALPHA=STATISTICAL_ALPHA
        )
        
        # model 2: confidence
        # do AI P2 and AI + XAI P3 upgrade confidence vs expert alone P1?
        # modelize score_expert in function of phase, with phase 1 as reference
        formula_conf_p1 = "score_expert ~ C(phase, Treatment(reference='Phase 1 (Expert)'))"
        model_conf_p1 = smf.gee(
            formula=formula_conf_p1, data=df_long, groups=df_long["patient_id"],
            family=gauss_family, cov_struct=cov_struct
        )
        results_conf_p1 = model_conf_p1.fit()
        print_verbose_gee_summary(
            results_conf_p1, "Test 2: Confidence (vs P1)",
            "score_expert", "gaussian", "Phase 1 (Expert)", STATISTICAL_ALPHA=STATISTICAL_ALPHA
        )
        
    except Exception as e:
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")
        print(f"   error: GEE models vs phase 1 failed. {e}")

    # --- models 3 & 4: critical comparison (phase 3 vs. phase 2) ---
    # do expert + ai +  xai (phase 3) improve accuracy and confidence vs expert + ai (phase 2)?
    df_long_p2_p3 = df_long[  
        df_long['phase'].isin(['Phase 2 (Expert+AI)', 'Phase 3 (Expert+AI+XAI)'])
    ].copy() # we exclude phase 1 and ai alone for this comparison
    
    df_long_p2_p3['phase'] = pd.Categorical(
        df_long_p2_p3['phase'],
        categories=['Phase 2 (Expert+AI)', 'Phase 3 (Expert+AI+XAI)'],
        ordered=True
    )

    try:
        print("\n--- Running GEE Models 3 & 4: Critical Comparison (Phase 3 vs. Phase 2) ---")
        
        # model 3: accuracy
        # do expert + ai +  xai (phase 3) improve accuracy vs expert + ai (phase 2)?
        # modelize is_correct in function of phase, with phase 2 as reference
        formula_acc_p2 = "is_correct ~ C(phase, Treatment(reference='Phase 2 (Expert+AI)'))"
        model_acc_p2 = smf.gee(
            formula=formula_acc_p2, data=df_long_p2_p3, groups=df_long_p2_p3["patient_id"],
            family=bin_family, cov_struct=cov_struct
        )
        results_acc_p2 = model_acc_p2.fit()
        print_verbose_gee_summary(
            results_acc_p2, "Test 3: Accuracy (P3 vs P2)",
            "is_correct", "binomial", "Phase 2 (Expert+AI)", STATISTICAL_ALPHA=STATISTICAL_ALPHA
        )

        # model 4: confidence
        # do expert + ai +  xai (phase 3) improve confidence vs expert + ai (phase 2)?
        # modelize score_expert in function of phase, with phase 2 as reference
        formula_conf_p2 = "score_expert ~ C(phase, Treatment(reference='Phase 2 (Expert+AI)'))"
        model_conf_p2 = smf.gee(
            formula=formula_conf_p2, data=df_long_p2_p3, groups=df_long_p2_p3["patient_id"],
            family=gauss_family, cov_struct=cov_struct
        )
        results_conf_p2 = model_conf_p2.fit()
        print_verbose_gee_summary(
            results_conf_p2, "Test 4: Confidence (P3 vs P2)",
            "score_expert", "gaussian", "Phase 2 (Expert+AI)", STATISTICAL_ALPHA=STATISTICAL_ALPHA
        )
        
    except Exception as e:
        print(f"   error: GEE models vs phase 2 failed. {e}")
        
    # --- models 5 & 6: interaction analysis (impact of xai on ai usage) ---
    
    try:
        print("\n--- Running GEE Models 5 & 6: Interaction Analysis (Phase * AI Score) ---")
        
        # model 5: interaction on accuracy
        # do expert + ai +  xai (phase 3) improve accuracy vs expert + ai (phase 2)?
        # modelize is_correct in function of phase, with phase 2 as reference
        formula_acc_int = "is_correct ~ C(phase, Treatment(reference='Phase 2 (Expert+AI)')) * y_score_model"
        model_acc_int = smf.gee(
            formula=formula_acc_int, data=df_long_p2_p3, groups=df_long_p2_p3["patient_id"],
            family=bin_family, cov_struct=cov_struct
        )
        results_acc_int = model_acc_int.fit()
        print_verbose_gee_summary(
            results_acc_int, "Test 5: Interaction on Accuracy",
            "is_correct", "binomial", "Phase 2 (Expert+AI)", STATISTICAL_ALPHA=STATISTICAL_ALPHA
        )

        # model 6: interaction on confidence
        # do expert + ai +  xai (phase 3) improve confidence vs expert + ai (phase 2)?
        # modelize score_expert in function of phase, with phase 2 as reference
        # this tests if the effect of the ai score on expert confidence changes between phase 2 and phase 3 meanwhile previous tests tested only main effects of phase
        formula_conf_int = "score_expert ~ C(phase, Treatment(reference='Phase 2 (Expert+AI)')) * y_score_model"
        model_conf_int = smf.gee(
            formula=formula_conf_int, data=df_long_p2_p3, groups=df_long_p2_p3["patient_id"],
            family=gauss_family, cov_struct=cov_struct
        )
        results_conf_int = model_conf_int.fit()
        print_verbose_gee_summary(
            results_conf_int, "Test 6: Interaction on Confidence",
            "score_expert", "gaussian", "Phase 2 (Expert+AI)", STATISTICAL_ALPHA=STATISTICAL_ALPHA
        )
        
    except Exception as e:
        print(f"   error: GEE interaction models failed. {e}")

    print("\n" + "="*80)
    print(" 4B. GEE STATISTICAL TEST SUMMARY (VERBOSE)")
    print("="*80)
    print("   interpretation guide:")
    print("   - an 'Odds Ratio' (or) > 1.0 means increased chances of being correct.")
    print("   - a 'Coefficient' (coef) > 0.0 means increased confidence score.")
    print("   - 'interaction' terms (e.g., 'phase:y_score_model') test if the")
    print("     effect of the ai score *changes* between phase 2 and phase 3.")

# --- visualization functions ---
def plot_comparative_roc(
    results_dict: Dict[str, Any],
    filename: str,
    PHASE_ORDER : List[str] = None
) -> None:
    """plots and saves the comparative roc curves."""
    print(f"\n--- 5a. generating comparative roc curve plot ---")
    plt.figure(figsize=(10, 8))
    
    for phase in PHASE_ORDER:
        res = results_dict.get(phase)
        if not res:
            continue
            
        auc_val = res['auc']['mean']
        ci_low, ci_high = res['auc']['ci']
        fpr = res['roc_curve']['fpr']
        tpr = res['roc_curve']['tpr']
        
        label = (
            f"{phase}\n"
            f"auc = {auc_val:.3f} (95% ci: {ci_low:.3f} - {ci_high:.3f})"
        )
        plt.plot(fpr, tpr, lw=2, label=label)

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Chance (AUC = 0.500)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    plt.title('Comparative Receiver Operating Characteristic (ROC) Curves', fontsize=16)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.savefig(filename)
    plt.show()
    print(f"✅ plot saved: {filename}")

def plot_comparative_calibration(
    data_dict: Dict[str, pd.DataFrame],
    filename: str,
    PHASE_ORDER : List[str] = None
) -> None:
    """plots and saves the 4-panel comparative calibration plots."""
    print(f"\n--- 5b. generating comparative calibration plots ---")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Comparative Calibration Plots (Reliability Diagrams)', fontsize=18)
    axes = axes.flatten()

    for i, phase in enumerate(PHASE_ORDER):
        ax = axes[i]
        df = data_dict.get(phase)
        
        # --- modified: robust check for empty data ---
        if df is None or df.empty:
            ax.text(0.5, 0.5, f'{phase}\nData Not Available', 
                    ha='center', va='center', fontsize=12, color='grey')
            ax.set_title(phase, fontsize=14)
            continue
        # --- end modified ---

        y_true = df['y_true']
        y_score = df['y_score']

        # ---  tabular output ---
        print("\n" + "="*70)
        print(f"       detailed calibration data for: {phase}       ")
        print("="*70)
        
        try:
            # calculate the plot points manually
            prob_true, prob_pred = calibration_curve(
                y_true, 
                y_score, 
                n_bins=10,
                strategy='quantile' # must match the plot strategy
            )
            
            # create a dataframe for clean printing
            calibration_data = pd.DataFrame({
                "mean_predicted_probability": prob_pred,
                "observed_fraction_of_positives": prob_true
            })
            
            print(calibration_data.to_string(index=False, float_format="%.4f"))
        
        except ValueError as e:
            print(f"   ...could not calculate calibration data (e.g., only one class present): {e}")
        
        print("\n" + "="*70)
        print("                   generating plot...                   ")
        print("="*70)
        
        CalibrationDisplay.from_predictions(
            y_true, 
            y_score, 
            n_bins=10,
            strategy='quantile',
            ax=ax,
            name=phase
        )
        
        ax.set_title(phase, fontsize=14)
        ax.set_xlabel('Predicted Probability (Mean)', fontsize=11)
        ax.set_ylabel('Observed Proportion (Fraction of Positives)', fontsize=11)
        ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename)
    plt.show()
    print(f"✅ plot saved: {filename}")

def plot_decision_curve(
    data_dict: Dict[str, pd.DataFrame],
    filename: str,
    PHASE_ORDER : List[str] = None,
    DECISION_CURVE_THRESHOLD_RANGE: np.ndarray = np.linspace(0.01, 0.50, 100)
) -> None:
    """calculates and plots the decision curve analysis."""
    print(f"\n--- 5c. generating decision curve analysis plot ---")
    plt.figure(figsize=(12, 8))
    
    all_nb_data = []
    
    # --- fix: n and prevalence must be calculated *inside* the loop,
    # --- as n is different for 'ai model alone' (n=37)
    # --- vs. expert phases (n=148).
    
    # first, plot reference lines based on patient-level prevalence (n=37)
    # (this assumes all strategies use the same patient cohort)
    if 'AI Model Alone' not in data_dict or data_dict['AI Model Alone'].empty:
        print("   error: cannot calculate base prevalence from ai model. skipping dca.")
        plt.close() # close the empty figure
        return
        
    y_true_sample = data_dict['AI Model Alone']['y_true']
    base_prevalence = np.sum(y_true_sample) / len(y_true_sample)
    
    # plot 'treat all'
    nb_treat_all = base_prevalence - (1 - base_prevalence) * \
                   (DECISION_CURVE_THRESHOLD_RANGE / (1 - DECISION_CURVE_THRESHOLD_RANGE))
    plt.plot(DECISION_CURVE_THRESHOLD_RANGE, nb_treat_all, 
             color='black', linestyle='--', lw=2, label='Treat All (Patient Prevalence)')
    
    # plot 'treat none'
    plt.plot(DECISION_CURVE_THRESHOLD_RANGE, 
             np.zeros_like(DECISION_CURVE_THRESHOLD_RANGE), 
             color='grey', linestyle=':', lw=2, label='Treat None')
    # --- end fix ---

    for phase in PHASE_ORDER:
        df = data_dict.get(phase)
        
        if df is None or df.empty:
            print(f"   ... skipping dca for {phase} (no data).")
            continue
        
        y_true = df['y_true']
        y_score = df['y_score']
        n = len(y_true) # n=37 for ai, n=148 for experts
        if n == 0:
            continue
        
        nb_values = []
        for t in DECISION_CURVE_THRESHOLD_RANGE:
            y_pred = (y_score >= t).astype(int)
            
            # handle case where all preds are 0 or 1
            if len(np.unique(y_pred)) < 2:
                if y_pred.empty:
                    tp, fp = 0, 0
                elif y_pred.iloc[0] == 0: # all negative
                    tp, fp = 0, 0
                else: # all positive
                    tp = np.sum(y_true)
                    fp = np.sum(1 - y_true)
            else:
                cm = confusion_matrix(y_true, y_pred)
                tn, fp, fn, tp = cm.ravel()
            
            # standard net benefit formula using the correct n
            net_benefit = (tp / n) - (fp / n) * (t / (1 - t))
            nb_values.append(net_benefit)
            
            all_nb_data.append(
                {'Threshold': t, 'Net Benefit': net_benefit, 'Strategy': phase}
            )

    if not all_nb_data:
        print("   ... no data to plot for dca. skipping plot generation.")
        plt.close()
        return
        
    nb_df = pd.DataFrame(all_nb_data)
    
    # ---  tabular output ---
    print("\n" + "="*70)
    print("      detailed net benefit analysis for key thresholds      ")
    print("="*70)
    
    major_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50]
    
    # find the closest available thresholds in our np.linspace
    available_thresholds = nb_df['Threshold'].unique()
    closest_thresholds = []
    for t in major_thresholds:
        closest_t = available_thresholds[np.abs(available_thresholds - t).argmin()]
        closest_thresholds.append(closest_t)
        
    # filter the dataframe for these thresholds
    nb_summary_df = nb_df[nb_df['Threshold'].isin(closest_thresholds)].copy()
    
    # round for clean pivoting
    nb_summary_df['Threshold'] = nb_summary_df['Threshold'].apply(lambda x: round(x, 2))
    
    try:
        summary_pivot = nb_summary_df.pivot_table(
            index='Strategy', 
            columns='Threshold', 
            values='Net Benefit',
            aggfunc='mean'
        )
        
        # re-order index to match plot order
        summary_pivot = summary_pivot.reindex(
            [p for p in PHASE_ORDER if p in summary_pivot.index]
        )
        
        print("\nnet benefit for each strategy at specific decision thresholds:\n")
        print(summary_pivot.to_string(float_format="%.4f"))
        
    except exception as e:
        print(f"   ...could not generate net benefit summary table: {e}")

    print("\n" + "="*70)
    print("                   generating plot...                   ")
    print("="*70)
    
    # plot the strategies
    sns.lineplot(data=nb_df, x='Threshold', y='Net Benefit', hue='Strategy', lw=2, 
                 hue_order=PHASE_ORDER)
    
    #plt.title('Decision Curve Analysis (DCA)', fontsize=18)
    plt.xlabel('Decision Threshold (Probability)', fontsize=12)
    plt.ylabel('Net Benefit', fontsize=12)
    # y-limit should be based on the base prevalence
    plt.ylim(-0.05, base_prevalence + 0.05) 
    plt.xlim(DECISION_CURVE_THRESHOLD_RANGE.min(), DECISION_CURVE_THRESHOLD_RANGE.max())
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title='Strategy', fontsize=11)
    
    plt.savefig(filename)
    plt.show()
    print(f"✅ plot saved: {filename}")


def plot_confidence_flow(df_long: pd.DataFrame, filename: str, PHASE_ORDER : List[str] = None) -> None:
    """
    plots the evolution of expert confidence scores across phases,
    grouped by the final outcome (tp, tn, fp, fn) in phase 3.
    """
    print(f"\n--- 5d. generating confidence flow plot ---")
    
    # determine final outcome based on phase 3
    df_p3 = df_long[df_long['phase'] == 'Phase 3 (Expert+AI+XAI)'].copy()
    
    conditions = [
        (df_p3['y_true'] == 1) & (df_p3['y_pred_expert'] == 1), # true positive
        (df_p3['y_true'] == 0) & (df_p3['y_pred_expert'] == 0), # true negative
        (df_p3['y_true'] == 0) & (df_p3['y_pred_expert'] == 1), # false positive
        (df_p3['y_true'] == 1) & (df_p3['y_pred_expert'] == 0)  # false negative
    ]
    outcomes = ['True Positive (VP)', 'True Negative (VN)', 
                'False Positive (FP)', 'False Negative (FN)']
    
    # map patient_id+expert_id to its final outcome
    # --- must group by patient *and* expert ---
    df_p3['final_outcome'] = np.select(conditions, outcomes, default='Unknown')
    outcome_map = df_p3.set_index(['patient_id', 'expert_id'])['final_outcome']

    # map this outcome back to the full long dataframe
    # .copy() to avoid settingwithcopywarning
    df_plot = df_long.copy()
    # --- modified: map using the multi-index ---
    df_plot['final_outcome'] = df_plot.set_index(
        ['patient_id', 'expert_id']
    ).index.map(outcome_map)
    
    # --- tabular output ---
    print("\n" + "="*70)
    print("       detailed analysis of confidence evolution (mean scores)       ")
    print("="*70)
    
    try:
        # calculate the mean scores per group and phase
        # df_plot is already the long-form data we need
        confidence_summary = df_plot.groupby(['final_outcome', 'phase'])['score_expert'].mean().unstack()
        
        # re-order columns for logical flow (p1, p2, p3)
        ordered_columns = [
            p for p in PHASE_ORDER if p in confidence_summary.columns and p != 'AI Model Alone'
        ]
        confidence_summary = confidence_summary[ordered_columns]
        
        print("\nmean confidence scores (probability of 'responder'):\n")
        print(confidence_summary.to_string(float_format="%.4f"))
    
    except exception as e:
        print(f"   ...could not generate confidence flow summary: {e}")
        
    print("\n" + "="*70)
    print("                   generating plot...                   ")
    print("="*70)

    plt.figure(figsize=(14, 9))
    sns.lineplot(
        data=df_plot,
        x='phase',
        y='score_expert',
        hue='final_outcome',
        style='final_outcome',
        markers=True,
        dashes=True,
        lw=2.5,
        markersize=10,
        palette={
            'True Positive (VP)': 'green', 
            'True Negative (VN)': 'blue', 
            'False Positive (FP)': 'orange', 
            'False Negative (FN)': 'red'
        },
        errorbar=('ci', 95) # this ci is across experts/patients
    )
    
    plt.title('Expert Confidence Flow by Final Outcome', fontsize=20)
    plt.ylabel('Confidence Score (Probability of "Responder")', fontsize=14)
    plt.xlabel('Analysis Phase', fontsize=14)
    plt.ylim(0, 1)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title='Final Outcome (in Phase 3)', fontsize=12)
    
    plt.savefig(filename)
    plt.show()
    print(f"✅ plot saved: {filename}")