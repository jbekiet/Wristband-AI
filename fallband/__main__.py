"""Run with python -m fallband from the project root."""
import csv
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import FEATURES, load
from .model import Profile, metrics, role, train
from .export import pack, replay, correction

OUT = Path("results")
MODES = ("generalized", "personalized")


def table(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(report, profiles):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, mode in zip(axes, MODES):
        m = report[mode]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(report[x]["tn"] for x in MODES) + 50)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=17,
                    color="white" if v > 170 else "#16283a")
        ax.set(xticks=[0, 1], xticklabels=["Quiet", "Alarm"], yticks=[0, 1],
               yticklabels=["ADL", "Fall"], title=mode.title(), ylabel="Actual trial")
    fig.savefig(OUT / "confusion.png", dpi=180)
    profiles.sort(key=lambda r: r["user"])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    names = ["sensitivity", "specificity", "precision", "f1", "fpr"]
    for j, mode in enumerate(MODES):
        color = ["#315789", "#b84b28"][j]
        ax.bar(np.arange(5) + (j-.5)*.36, [100*report[mode][k] for k in names],
               width=.36, label=mode.title(), color=color)
        bx.scatter(range(len(profiles)), [p[mode] for p in profiles], color=color,
                   marker=["x", "o"][j], s=32)
    ax.set(xticks=range(5), xticklabels=["Sensitivity", "Specificity", "Precision", "F1", "FPR"],
           ylabel="Trial metric (%)", ylim=(0, 110))
    ax.legend(loc="upper right")
    bx.set(xticks=range(len(profiles)), xticklabels=[p["user"] for p in profiles],
           xlabel="Participant ID", ylabel="Anomaly threshold")
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close("all")


def main():
    OUT.mkdir(exist_ok=True)
    rows, arrays, times = load()
    table("audit", rows)
    predictions, profiles, splits, folds = [], [], [], []
    for fold in range(5):
        roles = [role(row, fold) for row in rows]
        splits.extend(dict(fold=fold, key=r["key"], role=s) for r, s in zip(rows, roles))
        def ids(kind):
            return [i for i, s in enumerate(roles) if s == kind]

        model = train(np.vstack([arrays[i] for i in ids("train")]))

        def score(indices):
            batch = np.vstack([arrays[i] for i in indices])
            cuts = np.cumsum([len(arrays[i]) for i in indices])[:-1]
            return dict(zip(indices, np.split(-model.score_samples(batch), cuts)))

        calibration = np.array([v.max() for v in score(ids("calibrate")).values()])
        baseline = float(np.quantile(calibration, .90))
        center = float(calibration[calibration < baseline].mean())
        people = {rows[i]["user"]: Profile(baseline, center) for i in ids("test")}
        for i, values in score(ids("enroll")).items():
            profile = people[rows[i]["user"]]
            profile.observe(values.max(), verified_normal=True, suspected_fall=False)
        for u, p in people.items():
            profiles.append(dict(fold=fold, user=u, accepted=len(p.history),
                                 generalized=baseline, personalized=p.threshold))
        # Frozen profiles. Annotations determine credit only after scoring.
        test = score(ids("test"))
        for i, values in test.items():
            r, t = rows[i], times[i]
            peak = values[(t >= r["start"]) & (t <= r["end"])].max()
            predictions.append(dict(fold=fold, key=r["key"], user=r["user"], fall=r["fall"],
                                    min_hz=min(r["accel_hz"], r["gyro_hz"]),
                                    peak=peak, generalized=bool(peak >= baseline),
                                    personalized=bool(peak >= people[r["user"]].threshold)))
        folds.append(dict(fold=fold, baseline=baseline, center=center,
                          **{s: len(ids(s)) for s in set(roles)}))
        if fold == 0:
            blob = pack(model)
            x = np.vstack(arrays)
            err = float(np.max(np.abs(replay(blob, x) + model.score_samples(x))))
            if err > 1e-6:
                raise ValueError("Export mismatch")
            joblib.dump(model, OUT / "forest.joblib", compress=3)
            (OUT / "forest.bin").write_bytes(blob)
            metadata = dict(fold=fold, features=FEATURES, trees=len(model.estimators_),
                            samples=model.max_samples_, correction=correction(model.max_samples_),
                            baseline=baseline, center=center, model_bytes=len(blob),
                            replay_max_abs_error=err, windows_checked=len(x))
            (OUT / "forest.json").write_text(json.dumps(metadata, indent=2))
    if len({r["key"] for r in predictions}) != len(predictions):
        raise ValueError("Repeated evaluation")
    table("predictions", predictions)
    table("profiles", profiles)
    table("splits", splits)
    table("folds", folds)
    def summarize(subset):
        return {m: metrics([p["fall"] for p in subset], [p[m] for p in subset]) for m in MODES}
    report = summarize(predictions)
    report["younger"] = summarize([p for p in predictions if p["user"] < 21])
    report["older"] = summarize([p for p in predictions if p["user"] >= 21])
    for slow, name in [(True, "below_45hz"), (False, "at_least_45hz")]:
        report[name] = summarize([p for p in predictions if (p["min_hz"] < 45) == slow])
    plots(report, profiles)
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "metrics.json").write_text(result)
    print(result)


if __name__ == "__main__":
    main()
