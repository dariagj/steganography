# Main worker: Daria Gj

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy import stats
from pathlib import Path
from MLstatkit import Delong_test

def load_and_group_results(run_dir: Path) -> pd.DataFrame:
    """Load detection scores and align plain/encrypted results by image group.

    Proposal alignment:
    - Reference specification: ``docs/proposals/proposal_updated_3.tex``,
      Section ``Experiments -> Exp. 5 (RQ5)``.

    Intended implementation:
    - Read ``predictions/predictions.csv`` from the selected run folder.
    - Pivot the ``encryption`` column so that ``plain`` and ``encrypted`` scores
      are side-by-side for the same ``group_id``, detector, source, method,
      payload level, and label.
    - Drop incomplete pairs where either the plain or encrypted score is
      missing.

    Inputs:
    - ``run_dir``: path to a completed pipeline run folder.

    Output:
    - DataFrame containing matched plain/encrypted score pairs.
    """
    predictions_path = run_dir / "predictions" / "predictions.csv"
    result_data = pd.read_csv(predictions_path)

    arranged_data = result_data.pivot(
        index = ['group_id', 'detector', 'source', 'method', 'payload_level', 'label'],
        columns = 'encryption',
        values = 'score'
    ).dropna(subset=['plain', 'encrypted']).reset_index()
    return arranged_data

def calculate_auc_delta_with_delong(
    plain_scores: np.ndarray, 
    encrypted_scores: np.ndarray, 
    labels: np.ndarray
) -> dict:
    """Compare plain vs encrypted detector AUC using a paired DeLong test.

    Proposal alignment:
    - Reference specification: ``docs/proposals/proposal_updated_3.tex``,
      Section ``Experiments -> Exp. 5 (RQ5)``.

    Intended implementation:
    - Convert labels and detector scores to NumPy arrays.
    - Compute AUC for plain and encrypted branches.
    - Use the paired DeLong test to compare correlated ROC curves.
    - Estimate the 95% confidence interval for the AUC difference.
    - Handle degenerate cases where labels, scores, or AUC differences do not
      support a meaningful DeLong variance estimate.

    Inputs:
    - ``plain_scores``: detector scores for the non-encrypted branch.
    - ``encrypted_scores``: detector scores for the encrypted branch.
    - ``labels``: binary ground-truth labels for the matched score pairs.

    Output:
    - Dictionary with plain AUC, encrypted AUC, AUC difference, p-value, and
      confidence interval bounds.
    """
    labels = np.asarray(labels)
    plain_scores = np.asarray(plain_scores, dtype=float)
    encrypted_scores = np.asarray(encrypted_scores, dtype=float)

    if len(np.unique(labels)) < 2:
        return {
            "auc_plain": float("nan"),
            "auc_encrypted": float("nan"),
            "auc_diff": 0.0,
            "p_value": 1.0,
            "lower_ci": 0.0,
            "upper_ci": 0.0,
        }
    
    if np.allclose(plain_scores, encrypted_scores, atol=1e-12):
        auc_p = roc_auc_score(labels, plain_scores)
        auc_e = roc_auc_score(labels, encrypted_scores)
        return {
            "auc_plain": float(auc_p),
            "auc_encrypted": float(auc_e),
            "auc_diff": 0.0,
            "p_value": 1.0,
            "lower_ci": 0.0,
            "upper_ci": 0.0,
        }

    z, p_value, _ci_plain, _ci_enc, auc_p, auc_e, info = Delong_test(labels, plain_scores, encrypted_scores)

    auc_diff = float(auc_e - auc_p)
    if abs(auc_diff) < 1e-12:
        return {
            "auc_plain": float(auc_p),
            "auc_encrypted": float(auc_e),
            "auc_diff": 0.0,
            "p_value": 1.0,
            "lower_ci": 0.0,
            "upper_ci": 0.0,
        }
    
    var_diff = info.get("var_diff")
    if var_diff is not None and var_diff > 0:
        se_delta = float(np.sqrt(var_diff))
    elif abs(z) > 1e-10:
        se_delta = abs(auc_diff / z)
    else:
        se_delta = 0.0

    z_95 = stats.norm.ppf(0.975)   
    lower_ci = auc_diff - z_95 * se_delta
    upper_ci = auc_diff + z_95 * se_delta

    return {
        "auc_plain": float(auc_p),
        "auc_encrypted": float(auc_e),
        "auc_diff": auc_diff,
        "p_value": float(p_value),
        "lower_ci": float(lower_ci),
        "upper_ci": float(upper_ci),
    }

def verify_encryption_invariance(stats_results: dict, margin: float = 0.025) -> bool:
    """Check whether the AUC difference is practically invariant.

    Proposal alignment:
    - Reference specification: ``docs/proposals/proposal_updated_3.tex``,
      Section ``Experiments -> Exp. 5 (RQ5)``.

    Intended implementation:
    - Treat encryption as practically invariant only if the full 95% confidence
      interval of the AUC difference lies inside ``[-margin, +margin]``.
    - Use ``margin`` as a practical AUC equivalence threshold, not as a floating
      point tolerance.

    Inputs:
    - ``stats_results``: output dictionary from ``calculate_auc_delta_with_delong``.
    - ``margin``: maximum practically acceptable AUC difference.

    Output:
    - ``True`` if the full confidence interval lies within the accepted margin;
      otherwise ``False``.
    """
    return stats_results["lower_ci"] >= -margin and stats_results["upper_ci"] <= margin

def run_rq5_analysis(data: pd.DataFrame) -> list:
    """Run the RQ5 comparison separately for each experimental stratum.

    Proposal alignment:
    - Reference specification: ``docs/proposals/proposal_updated_3.tex``,
      Section ``Experiments -> Exp. 5 (RQ5)``.

    Intended implementation:
    - Group matched score pairs by detector, source, embedding method, and
      payload level.
    - Compare plain vs encrypted AUC within each stratum.
    - Store statistical results and the practical invariance decision.

    Inputs:
    - ``data``: matched plain/encrypted score pairs from
      ``load_and_group_results``.

    Output:
    - List of result dictionaries, one per experimental stratum.
    """
    results = []

    for (detector, source, method, payload_level), group in data.groupby(
        ['detector', 'source', 'method', 'payload_level']
    ):
        group = group.dropna(subset=['plain', 'encrypted'])

        if len(group) == 0:
            continue

        plain_scores = group['plain'].to_numpy(dtype=float)
        encrypted_scores = group['encrypted'].to_numpy(dtype=float)
        labels = group['label'].to_numpy()

        auc_delong = calculate_auc_delta_with_delong(plain_scores, encrypted_scores, labels)

        results.append({
            "detector": detector,
            "source": source,
            "method": method,
            "payload_level": payload_level,
            "stats": auc_delong,
            "passed": verify_encryption_invariance(auc_delong)
        })
    
    return results

def main_experiment_entrypoint(run_folder: str):
    """Run the complete RQ5 encryption-invariance experiment.

    Proposal alignment:
    - Reference specification: ``docs/proposals/proposal_updated_3.tex``,
      Section ``Experiments -> Exp. 5 (RQ5)``.

    Intended implementation:
    - Validate that the selected run folder exists.
    - Load and align plain/encrypted prediction scores.
    - Run the per-stratum RQ5 analysis.
    - Print a compact terminal summary.
    - Save the same results to CSV for later pipeline integration.

    Inputs:
    - ``run_folder``: path to a completed pipeline run folder.

    Output:
    - Terminal summary and ``rq5_encryption_invariance_results.csv``.
    """
    run_path = Path(run_folder)
    if not run_path.exists():
        print(f"Error: Run folder {run_folder} not found.")
        return
    
    data = load_and_group_results(run_path)
    results = run_rq5_analysis(data)

    W = 100
    print(f"\n{'='*W}")
    print("EXPERIMENT 5: ENCRYPTION INVARIANCE (RQ5)")
    print(f"{'-'*W}")
    print(f"{'DETECTOR':<20} {'SOURCE':<10} {'METHOD':<10} {'LEVEL':<10} {'AUC Δ':<10} {'95% CI':<20} {'P-VALUE' :<10} {'PASSED'}")
    print(f"{'-'*W}")

    for result in results:
        s = result['stats']
        ci_str = f"[{s['lower_ci']:.3f}, {s['upper_ci']:.3f}]"
        print(
            f"{result['detector']:<20} "
            f"{result['source']:<10} "
            f"{result['method']:<10} "
            f"{result['payload_level']:<10} "
            f"{s['auc_diff']:<8.3f}   "
            f"{ci_str:<20} "
            f"{s['p_value']:<10.4f} "
            f"{'YES' if result['passed'] else 'NO'}"
        )

    print(f"{'-'*W}")
    n_passed = sum(r['passed'] for r in results)
    print(f"Invariance passed: {n_passed}/{len(results)} strata")
    print(f"{'='*W}\n")

    save_to_csv(run_path, results)

def save_to_csv(run_folder: Path, results: list):
    """Save RQ5 experiment results to a pipeline-readable CSV file.

    Proposal alignment:
    - Reference specification: ``docs/proposals/proposal_updated_3.tex``,
      Section ``Experiments -> Exp. 5 (RQ5)``.

    Intended implementation:
    - Flatten each result dictionary into one CSV row.
    - Preserve stratum metadata, AUC statistics, confidence intervals, p-values,
      and the practical invariance decision.
    - Write the file into the selected run folder.

    Inputs:
    - ``run_folder``: path to the completed pipeline run folder.
    - ``results``: list returned by ``run_rq5_analysis``.

    Output:
    - ``rq5_encryption_invariance_results.csv`` written to ``run_folder``.
    """
    output_rows = []
    for r in results:
        output_rows.append({
            "detector": r["detector"],
            "source": r["source"],
            "method": r["method"],
            "payload_level": r["payload_level"],
            **r["stats"],
            "passed": r["passed"],
        })

    output_path = run_folder / "rq5_encryption_invariance_results.csv"
    pd.DataFrame(output_rows).to_csv(output_path, index=False)
    print(f"Saved results to: {output_path}")
