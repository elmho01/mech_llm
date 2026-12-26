"""Old against new round feedback: the O2a rules runs made earlier, against reruns of the same plans under smoke/compare/.

    cad-env/bin/python experiments/compare_feedback.py test1 test3 test5

Only round 2 can differ because of the feedback; round 1 shows how much two runs differ by chance.
"""
import sys

import analysis_v3 as A


def measure(folder, part, plan):
    row = A.campaign_row(folder, part, plan)
    rounds = A.read(folder / "session.json")["rounds"]
    good = {d["design"]: d["score"] for d in A.valid_designs(folder, A.TRUTH[part])}
    out = {"valid": row["valid"], "best": row["best_score"], "usd": row["usd_total"], "rounds": row["rounds"]}
    for k in (1, 2):
        ids = [d["design"] for d in rounds[k - 1]["designs"]] if len(rounds) >= k else []
        scores = [good[i] for i in ids if i in good]
        out[f"r{k} designs"], out[f"r{k} valid"] = len(ids), len(scores)
        out[f"r{k} best"] = round(max(scores), 4) if scores else None
    return out


def main(parts):
    keys = ["rounds", "r1 designs", "r1 valid", "r1 best", "r2 designs", "r2 valid", "r2 best", "valid", "best", "usd"]
    print(f"{'case':8}{'feedback':9}" + "".join(f"{k:>12}" for k in keys))
    rejected = A.rejected_runs()
    totals = {"old": [0, 0], "new": [0, 0]}                  # round-2 valid designs, round-2 designs
    for part in parts:
        plan = A.OUT / "o2a_plans" / f"{part}.r1"
        arms = {"old": A.OUT / "o2a" / f"{part}.rules.r1", "new": A.OUT / "smoke" / "compare" / f"{part}.r1"}
        if not all((f / "done").exists() for f in arms.values()):
            print(f"{part:8}skipped: a run is missing or did not finish")
            continue
        if f"experiment_v3/o2a/{part}.rules.r1" in rejected or f"o2a/{part}.rules.r1" in rejected:
            print(f"{part:8}skipped: the old run is in interface_rejects.csv, so it would count no valid design")
            continue
        for arm, folder in arms.items():
            m = measure(folder, part, plan)
            totals[arm][0] += m["r2 valid"]
            totals[arm][1] += m["r2 designs"]
            print(f"{part:8}{arm:9}" + "".join(f"{str(m[k]):>12}" for k in keys))
    for arm, (valid, designs) in totals.items():
        print(f"{arm}: {valid} valid of {designs} round-2 designs")
    print("Check the new runs' mounting holes and load position by hand: they are not in interface_rejects.csv.")


if __name__ == "__main__":
    main(sys.argv[1:] or ["test1", "test3", "test5"])
