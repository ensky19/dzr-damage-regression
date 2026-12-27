"""
Supervised regression: learns to predict damage per hit from weapon and survivor
stats, using recorded hits from both commando (ranged) and CQB (melee) weapons.

    ./venv/bin/pip install numpy pandas scipy scikit-learn    # first time only
    ./venv/bin/python damage_regression.py

THE LEARNED MODEL
-----------------
    Final = Base * (1 + Buff + 0.10*Spec) * (1 + Stat/250 * Imp)

    Imp = 1                                    for regular weapons
    Imp = Improvised / (1 + Morale) / 10       for improvised weapons

  * Stat is Ranged Combat for ranged weapons and Melee Combat for melee weapons.
    Both work exactly the same way. Use the final number the game shows, after
    morale, clothing and gear.
  * Specialization is +10%, added to the gear's damage buff (not multiplied).
  * Improvised weapons multiply Stat by the improvised stat BEFORE morale. Morale
    raises both shown stats, but the game only counts it once. Dividing the shown
    improvised stat by (1 + Morale) takes the second one back out. That is the
    only reason morale is needed, and only for improvised weapons.

THE DATA (one CSV row = one weapon on one survivor)
---------------------------------------------------
commando-raw-data.csv and cqb-raw-data.csv, in the same folder as this script:

    Base Min/Max Dmg         damage shown on the weapon
    Damage Buff (+%)         total damage buff from gear (61.97 = +61.97%)
    Ranged Combat            (commando file) stat shown in the survivor menu, gear on
    Melee Combat             (cqb file)      same, for melee
    Improvised Combat        stat shown. Blank if the weapon is not improvised
    Weapon Specialization    1 if the survivor has the +10% for this weapon, else 0
    Improvised               1 if the weapon is classified as improvised, else 0
    Morale (+%)              24 = +24%. Blank if the weapon is not improvised
    Final Min/Max Dmg        damage per hit shown in game
    Notes                    anything, ignored

TRAINING AND EVALUATION
-----------------------
The main model is a parametric (nonlinear least squares) regression: its structure
is the one above, and its three parameters are learned from the data. General
models that assume no structure are trained on the same folds for comparison.

All scores are 10-fold cross-validated, so every hit is predicted by a model that
was not trained on it:
  RMSE  typical error in damage points (lower is better)
  MAE   average error in damage points (lower is better)
  R2    share of the variation in damage explained (1 = perfect)

The game cuts off decimals in every number it shows, so an error of 1-3 damage
points is expected even from a perfect model.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# dataset name -> (file next to this script, its combat stat column)
DATASETS = {
    "commando": ("commando-raw-data.csv", "Ranged Combat"),
    "cqb": ("cqb-raw-data.csv", "Melee Combat"),
}

# The game's constants
STAT_DIVISOR = 250
IMP_DIVISOR = 10
SPEC_BONUS = 0.10

N_FOLDS = 10

# True: also train versions of the model with one part changed (ablation study)
SHOW_ABLATION = False


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
# CSV column -> short name used below ("stat" is added per dataset)
ALWAYS = {"Base Min Dmg": "base_min", "Base Max Dmg": "base_max",
          "Damage Buff (+%)": "buff", "Weapon Specialization": "spec",
          "Improvised": "improvised", "Final Min Dmg": "final_min",
          "Final Max Dmg": "final_max"}
IMPROVISED_ONLY = {"Improvised Combat": "imp_stat", "Morale (+%)": "morale"}


def load(name):
    """Return one dataset with one row per min/max value."""
    filename, stat_col = DATASETS[name]
    path = Path(__file__).resolve().parent / filename
    if not path.is_file():
        sys.exit(f"Data file not found: {path}")
    columns = {**ALWAYS, stat_col: "stat", **IMPROVISED_ONLY}
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    missing = [c for c in columns if c not in df.columns]
    if missing:
        sys.exit(f"{filename} is missing column(s): {missing}")
    df = df[list(columns)].rename(columns=columns).apply(pd.to_numeric, errors="coerce")
    df["row"] = [f"{name} line {i + 2}" for i in df.index]  # line number in the CSV

    always = [c for c in columns.values() if c not in IMPROVISED_ONLY.values()]
    bad = (df[always].isna().any(axis=1) | ~df["improvised"].isin([0, 1])
           | ~df["spec"].isin([0, 1])
           | ((df["improvised"] == 1) & df[["imp_stat", "morale"]].isna().any(axis=1)))
    if bad.any():
        print(f"  Skipping rows with missing/invalid values: {', '.join(df.loc[bad, 'row'])}")
        df = df[~bad]
    fraction = (df["improvised"] == 1) & df["morale"].between(0, 1, inclusive="neither")
    if fraction.any():
        print("  WARNING: morale should be 24 for +24%, not 0.24. Check: "
              + ", ".join(df.loc[fraction, "row"]))

    df["buff"] /= 100
    df["morale"] /= 100
    # These do not apply to regular weapons, so make sure they cannot matter.
    df.loc[df["improvised"] == 0, ["imp_stat", "morale"]] = 0.0
    df["dataset"] = name
    df["group"] = name + np.where(df["improvised"] == 1, " improvised", " regular")
    both = [df.rename(columns={f"base_{k}": "base", f"final_{k}": "final"})
            .drop(columns=[f"base_{o}", f"final_{o}"])
            for k, o in (("min", "max"), ("max", "min"))]
    print(f"  {filename}: {len(df)} rows ({int(df['improvised'].sum())} improvised)")
    return pd.concat(both)


# ----------------------------------------------------------------------------
# Parametric models: name -> (function of (parameters, data) giving Final / Base,
#                    starting values, parameter names)
#
# c = 1/stat divisor, k = 1/improvised divisor, spec = specialization bonus.
# Every ablation changes ONE part of the main model and refits everything.
# ----------------------------------------------------------------------------
def imp_factor(k, d, i=None):
    """1 for regular weapons, k * improvised stat (before morale) for improvised."""
    i = d["imp_stat"] / (1 + d["morale"]) if i is None else i
    return np.where(d["improvised"] == 1, k * i, 1.0)


def main_formula(p, d):
    c, k, spec = p
    return (1 + d["buff"] + spec * d["spec"]) * (1 + c * d["stat"] * imp_factor(k, d))


START = [1 / STAT_DIVISOR, 1 / IMP_DIVISOR, SPEC_BONUS]
NAMES = ["c", "k", "spec"]
ABLATIONS = {
    "specialization multiplied instead of added": (
        lambda p, d: (1 + d["buff"]) * (1 + p[2] * d["spec"])
        * (1 + p[0] * d["stat"] * imp_factor(p[1], d)), START, NAMES),
    "ranged and melee have different constants": (
        lambda p, d: main_formula(
            [np.where(d["dataset"] == "cqb", p[3], p[0]), p[1], p[2]], d),
        START + START[:1], ["c_ranged", "k", "spec", "c_melee"]),
    "stat has a curved effect (Stat^e)": (
        lambda p, d: (1 + d["buff"] + p[2] * d["spec"])
        * (1 + (p[0] * d["stat"]) ** p[3] * imp_factor(p[1], d)), START + [1.0], NAMES + ["e"]),
    "improvised stat ignored": (
        lambda p, d: (1 + d["buff"] + p[1] * d["spec"]) * (1 + p[0] * d["stat"]),
        [START[0], START[2]], ["c", "spec"]),
    "improvised stat added to Stat": (
        lambda p, d: (1 + d["buff"] + p[2] * d["spec"])
        * (1 + p[0] * (d["stat"] + p[1] * d["imp_stat"])), [START[0], 1.0, START[2]], NAMES),
    "improvised stat is a separate multiplier": (
        lambda p, d: (1 + d["buff"] + p[2] * d["spec"])
        * (1 + p[0] * d["stat"]) * (1 + p[1] * d["imp_stat"]), [START[0], 0.01, START[2]], NAMES),
    "morale counts twice (both shown stats)": (
        lambda p, d: (1 + d["buff"] + p[2] * d["spec"])
        * (1 + p[0] * d["stat"] * imp_factor(p[1], d, d["imp_stat"])), START, NAMES),
    "morale does not count at all": (
        lambda p, d: (1 + d["buff"] + p[2] * d["spec"])
        * (1 + p[0] * d["stat"] / (1 + d["morale"]) * imp_factor(p[1], d)), START, NAMES),
}


def predict(f, p, d):
    return d["base"] * f(p, d)


def fit(f, p0, d):
    """Least squares on damage points, over both datasets at once."""
    return least_squares(lambda p: predict(f, p, d) - d["final"], p0,
                         x_scale=np.abs(p0), max_nfev=20000).x


def possible(f, p, d):
    """Can the formula give this exact hit, allowing for decimals the game hides?

    Every shown number can be up to 1 higher in reality, so the true damage is
    between the prediction from the shown numbers and the one with 1 added.
    """
    top = d.assign(base=d["base"] + 1, stat=d["stat"] + 1,
                   imp_stat=d["imp_stat"] + d["improvised"])
    return (predict(f, p, d) < d["final"] + 1) & (predict(f, p, top) > d["final"])


# ----------------------------------------------------------------------------
# Cross-validation and general ML models
# ----------------------------------------------------------------------------
FEATURES = ["stat", "buff", "spec", "improvised", "imp_stat", "morale"]


def folds(d):
    # Same stats and buffs on another weapon is not new information, so those
    # rows are held out together (and so are a row's min and max).
    return GroupKFold(N_FOLDS).split(d, groups=d.groupby(["dataset"] + FEATURES).ngroup())


def cv_formula(f, p0, d):
    """Return (held-out errors, one (n_train, n_test, train RMSE, test RMSE) per fold)."""
    miss, history = np.empty(len(d)), []
    for tr, te in folds(d):
        train, test = d.iloc[tr], d.iloc[te]
        p = fit(f, p0, train)
        miss[te] = predict(f, p, test) - test["final"]
        history.append((len(tr), len(te), rms(predict(f, p, train) - train["final"]),
                        rms(miss[te])))
    return miss, history


def ml_models():
    return {
        "Polynomial ridge regression": make_pipeline(
            StandardScaler(), PolynomialFeatures(3), Ridge(alpha=1e-3)),
        "Kernel ridge regression (RBF)": GridSearchCV(
            make_pipeline(StandardScaler(), KernelRidge(kernel="rbf")),
            {"kernelridge__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
             "kernelridge__gamma": [0.01, 0.03, 0.1, 0.3]},
            cv=5, scoring="neg_mean_squared_error"),
        "Gaussian process regression": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(
                ConstantKernel() * RBF(length_scale=[1.0] * len(FEATURES))
                + WhiteKernel(1e-5), normalize_y=True, random_state=0)),
    }


def cv_ml(model, d):
    X, y, base = d[FEATURES].values, (d["final"] / d["base"]).values, d["base"].values
    miss = np.empty(len(d))
    for tr, te in folds(d):
        miss[te] = (model.fit(X[tr], y[tr]).predict(X[te]) - y[te]) * base[te]
    return miss


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def heading(text):
    print(f"\n{'=' * 96}\n{text}\n{'=' * 96}")


def scores(miss, d):
    r2 = 1 - np.sum(miss ** 2) / np.sum((d["final"] - d["final"].mean()) ** 2)
    return f"{rms(miss):8.2f}{np.abs(miss).mean():8.2f}{r2:10.5f}"


def main():
    heading("1. DATASET")
    d = pd.concat([load(name) for name in DATASETS], ignore_index=True)
    groups = list(d["group"].unique())
    print(f"  Samples:  {len(d)} ({d['row'].nunique()} rows, min and max damage each)")
    print("  Target:   damage per hit")
    print("  Features: base damage, damage buff, combat stat (ranged or melee), specialization,")
    print("            improvised (0/1), improvised stat, morale")

    heading(f"2. TRAINING ({N_FOLDS}-fold cross-validation)")
    print("  Model:  parametric regression, 3 learned parameters")
    print("  Loss:   squared error in damage points")
    print("  Split:  rows with the same stats stay in the same fold\n")
    miss, history = cv_formula(main_formula, START, d)
    print(f"  {'fold':>4s}{'train':>8s}{'test':>7s}{'train RMSE':>13s}{'test RMSE':>12s}")
    for i, (n_tr, n_te, e_tr, e_te) in enumerate(history, 1):
        print(f"  {i:4d}{n_tr:8d}{n_te:7d}{e_tr:13.2f}{e_te:12.2f}")

    heading("3. MODEL COMPARISON (scores on held-out samples)")
    errors = {"Parametric regression": miss}
    for name, model in ml_models().items():
        errors[name] = cv_ml(model, d)
    print(f"  {'model':48s}{'RMSE':>8s}{'MAE':>8s}{'R2':>10s}")
    ranked = sorted(errors, key=lambda n: rms(errors[n]))
    for name in ranked:
        print(f"  {name:48s}{scores(errors[name], d)}" + ("   <- best" if name == ranked[0] else ""))
    if SHOW_ABLATION:
        print("\n  Ablation study (parametric regression with one part changed):")
        for name, (f, p0, _) in ABLATIONS.items():
            print(f"  {name:48s}{scores(cv_formula(f, p0, d)[0], d)}")
    if rms(miss) > rms(errors[ranked[0]]) * 1.1:
        print("\n  NOTE: a general model beats the parametric one, so it may be missing something.")

    print("\n  Parametric regression by group:")
    print(f"  {'':48s}{'RMSE':>8s}{'MAE':>8s}{'R2':>10s}")
    for g in groups:
        sel = (d["group"] == g).values
        print(f"  {g:48s}{scores(miss[sel], d[sel])}")

    heading("4. LEARNED PARAMETERS (trained on all samples)")
    c, k, spec = fit(main_formula, START, d)
    print(f"  {'parameter':26s}{'learned':>10s}{'rounded':>10s}")
    for label, value, clean in (("stat divisor", 1 / c, STAT_DIVISOR),
                                ("improvised divisor", 1 / k, IMP_DIVISOR),
                                ("specialization bonus (%)", spec * 100, SPEC_BONUS * 100)):
        print(f"  {label:26s}{value:10.2f}{clean:10g}"
              + ("" if abs(value / clean - 1) < 0.05 else "   WARNING: far from the rounded value"))
    print("\n  The final model uses the rounded values. Learned values land slightly off because")
    print("  the game hides decimals in the numbers used for training.")

    heading("5. FINAL MODEL")
    print("  Damage = Base * (1 + Buff + 0.10*Spec) * (1 + Stat/250 * Imp)")
    print("    Regular weapons:     Imp = 1")
    print("    Improvised weapons:  Imp = Improvised / (1 + Morale) / 10\n")
    exact = predict(main_formula, START, d)
    ok = possible(main_formula, START, d)
    print(f"  Hits reproduced, allowing for hidden decimals: {ok.sum()} of {len(d)} ({ok.mean():.1%})")
    if ok.all():
        print("  Outliers: none")
    else:
        print("  Outliers (check for typos, even one can distort the training above):")
        for i in d.index[~ok]:
            print(f"    {d.at[i, 'row']}: recorded {d.at[i, 'final']:g}, predicted {exact[i]:.0f}")


if __name__ == "__main__":
    main()
