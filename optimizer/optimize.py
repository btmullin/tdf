#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict
import sys

import pandas as pd

TEAM_NAME_COL = "Team Name:"

NAME_COLS = [
    "Team captain/representative name:",
    "2nd team member name",
    "3rd team member name",
    "4th team member name",
    "5th team member name",
    "6th team member name",
    "7th team member name",
    "8th team member name",
    "9th team member name",
    "10th team member name",
    "11th team member name",
    "12th team member name",
    "13th team member name",
]
GENDER_COLS = [
    "Team captain gender",
    "2nd team member gender",
    "3rd team member gender",
    "4th team member gender",
    "5th team member gender",
    "6th team member gender",
    "7th team member gender",
    "8th team member gender",
    "9th team member gender",
    "10th team member gender",
    "11th team member gender",
    "12th team member gender",
    "13th team member gender",
]

STANDINGS_TEAM_COL = "Team Name"
STANDINGS_PLACE_COL = "Overall Place"


def fmt_obj(obj):
    """
    Format objective tuple nicely.
    Assumes objective = (sum_places, worst_place, -total_points)
    """
    parts = []
    for i, x in enumerate(obj):
        if isinstance(x, float):
            # If it's the third element (neg points), flip sign for display
            if i == 2:
                parts.append(f"pts={-x:.2f}")
            else:
                parts.append(f"{x:.2f}")
        else:
            parts.append(str(x))
    return "(" + ", ".join(parts) + ")"


def log_status(prefix: str,
               team_a: str,
               team_b: str,
               place_a: int,
               place_b: int,
               obj,
               best_obj=None):
    """
    Unified logging for optimizer runs.
    """
    base = (
        f"{prefix:<12} "
        f"{team_a:<18}={place_a:>2}  "
        f"{team_b:<18}={place_b:>2}  "
        f"obj={fmt_obj(obj)}"
    )

    if best_obj is not None:
        base += f"  best={fmt_obj(best_obj)}"

    print(base)

def norm_gender(g: str) -> str:
    g2 = g.strip().lower()
    if g2 in ("m", "male"):
        return "Male"
    if g2 in ("f", "female"):
        return "Female"
    raise ValueError(f"Bad gender value: {g!r}")


def load_athletes_csv(path: Path) -> Tuple[List[str], List[str]]:
    """
    athletes.csv format (no header): name, gender
    """
    men: List[str] = []
    women: List[str] = []
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        for row in r:
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) < 2:
                raise ValueError(f"Bad row (need name,gender): {row}")
            name = row[0].strip()
            gender = norm_gender(row[1])
            if gender == "Male":
                men.append(name)
            else:
                women.append(name)
    return men, women


STANDINGS_POINTS_COL = "Total Points"

def read_team_result(standings_csv: Path, team_name: str) -> tuple[int, float]:
    with standings_csv.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("Team Name", "").strip() == team_name:
                return (
                    int(row["Overall Place"]),
                    float(row[STANDINGS_POINTS_COL]),
                )
    raise KeyError(f"Team {team_name!r} not found")


def objective(place_a: int, place_b: int, points_a: float, points_b: float) -> tuple:
    return (
        place_a + place_b,            # primary
        max(place_a, place_b),        # secondary
        -(points_a + points_b),       # tertiary (negative = higher is better)
    )



@dataclass(frozen=True)
class Candidate:
    a_m: Tuple[str, ...]
    a_f: Tuple[str, ...]
    b_m: Tuple[str, ...]
    b_f: Tuple[str, ...]


def make_team_row(columns: List[str], team_name: str, members: List[Tuple[str, str]]) -> Dict[str, object]:
    """
    members: [(name, "Male"/"Female"), ...] length <= 10 recommended; file supports up to 13.
    """
    row: Dict[str, object] = {c: "" for c in columns}
    row[TEAM_NAME_COL] = team_name

    # clear slots
    for c in NAME_COLS:
        if c in row:
            row[c] = ""
    for c in GENDER_COLS:
        if c in row:
            row[c] = ""

    for i, (name, gender) in enumerate(members):
        if i >= len(NAME_COLS):
            break
        row[NAME_COLS[i]] = name
        row[GENDER_COLS[i]] = gender
    return row


def build_teams_csv(
    competition_csv: Path,
    out_teams_csv: Path,
    team_a_name: str,
    team_b_name: str,
    cand: Candidate,
) -> None:
    df = pd.read_csv(competition_csv)

    # Ensure we preserve exact column ordering/schema
    cols = list(df.columns)

    # Build member lists (captain slot is just first in the combined list)
    team_a_members = [(n, "Male") for n in cand.a_m] + [(n, "Female") for n in cand.a_f]
    team_b_members = [(n, "Male") for n in cand.b_m] + [(n, "Female") for n in cand.b_f]

    row_a = make_team_row(cols, team_a_name, team_a_members)
    row_b = make_team_row(cols, team_b_name, team_b_members)

    df2 = pd.concat([df, pd.DataFrame([row_a, row_b], columns=cols)], ignore_index=True)
    df2.to_csv(out_teams_csv, index=False)


def random_candidate(men: List[str], women: List[str], rng: random.Random, k: int = 5) -> Candidate:
    if len(men) < 2 * k or len(women) < 2 * k:
        raise ValueError(f"Need at least {2*k} men and {2*k} women in athletes pool.")

    m = men[:]
    w = women[:]
    rng.shuffle(m)
    rng.shuffle(w)

    a_m = tuple(m[:k])
    b_m = tuple(m[k:2 * k])
    a_f = tuple(w[:k])
    b_f = tuple(w[k:2 * k])
    return Candidate(a_m=a_m, a_f=a_f, b_m=b_m, b_f=b_f)


def neighbor(c: Candidate, men_pool: List[str], women_pool: List[str], rng: random.Random) -> Candidate:
    a_m, b_m = list(c.a_m), list(c.b_m)
    a_f, b_f = list(c.a_f), list(c.b_f)

    used_m = set(a_m) | set(b_m)
    used_f = set(a_f) | set(b_f)
    unused_m = [x for x in men_pool if x not in used_m]
    unused_f = [x for x in women_pool if x not in used_f]

    move = rng.choice(["swap_ab_m", "swap_ab_f", "swap_unused_m", "swap_unused_f"])

    if move == "swap_ab_m":
        i = rng.randrange(len(a_m))
        j = rng.randrange(len(b_m))
        a_m[i], b_m[j] = b_m[j], a_m[i]
    elif move == "swap_ab_f":
        i = rng.randrange(len(a_f))
        j = rng.randrange(len(b_f))
        a_f[i], b_f[j] = b_f[j], a_f[i]
    elif move == "swap_unused_m" and unused_m:
        # swap 1 selected man with 1 unused man
        newguy = rng.choice(unused_m)
        if rng.random() < 0.5:
            a_m[rng.randrange(len(a_m))] = newguy
        else:
            b_m[rng.randrange(len(b_m))] = newguy
    elif move == "swap_unused_f" and unused_f:
        newgal = rng.choice(unused_f)
        if rng.random() < 0.5:
            a_f[rng.randrange(len(a_f))] = newgal
        else:
            b_f[rng.randrange(len(b_f))] = newgal

    # Ensure uniqueness (rare collisions can occur when swapping with unused lists computed pre-change)
    if len(set(a_m) | set(b_m)) != len(a_m) + len(b_m):
        return c
    if len(set(a_f) | set(b_f)) != len(a_f) + len(b_f):
        return c

    return Candidate(a_m=tuple(a_m), a_f=tuple(a_f), b_m=tuple(b_m), b_f=tuple(b_f))


def run_pipeline(repo_root: Path) -> None:
    subprocess.run(
        [sys.executable, "-m", "orchestrate.s2526"],
        cwd=str(repo_root),
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-a", default="Vakava A")
    ap.add_argument("--team-b", default="Vakava B")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temp", type=float, default=0.75, help="Annealing temperature; 0 disables uphill moves.")
    ap.add_argument("--men-per-team", type=int, default=5)
    ap.add_argument("--women-per-team", type=int, default=5)
    ap.add_argument("--print-every", type=int, default=50)

    args = ap.parse_args()
    if args.men_per_team != 5 or args.women_per_team != 5:
        # script supports other values, but your rule is 5/5
        pass

    repo_root = Path(__file__).resolve().parents[1]
    optimizer_dir = repo_root / "optimizer"

    athletes_csv = optimizer_dir / "athletes.csv"
    competition_csv = optimizer_dir / "competition.csv"

    teams_csv_path = repo_root / "db" / "s2526" / "teams.csv"
    standings_csv_path = repo_root / "orchestrate" / "s2526" / "tdf_team_standings.csv"

    men, women = load_athletes_csv(athletes_csv)
    rng = random.Random(args.seed)

    # backup db/s2526/teams.csv
    backup_path = teams_csv_path.with_suffix(".csv.bak_optimizer")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if teams_csv_path.exists():
        backup_path.write_bytes(teams_csv_path.read_bytes())

    best: Candidate | None = None
    best_places: Tuple[int, int] | None = None
    best_obj: Tuple[int, int] | None = None

    try:
        cur = random_candidate(men, women, rng, k=args.men_per_team)
        # evaluate initial
        build_teams_csv(competition_csv, teams_csv_path, args.team_a, args.team_b, cur)
        run_pipeline(repo_root)
        pA, ptsA = read_team_result(standings_csv_path, args.team_a)
        pB, ptsB = read_team_result(standings_csv_path, args.team_b)
        cur_obj = objective(pA, pB, ptsA, ptsB)

        log_status(
            "Initial",
            args.team_a,
            args.team_b,
            pA,
            pB,
            cur_obj,
        )


        for i in range(1, args.iters + 1):
            nxt = neighbor(cur, men, women, rng)

            build_teams_csv(competition_csv, teams_csv_path, args.team_a, args.team_b, nxt)
            run_pipeline(repo_root)
            pA2, ptsA2 = read_team_result(standings_csv_path, args.team_a)
            pB2, ptsB2 = read_team_result(standings_csv_path, args.team_b)
            nxt_obj = objective(pA2, pB2, ptsA2, ptsB2)

            accept = False
            if nxt_obj < cur_obj:
                accept = True
            elif args.temp > 0:
                delta = (nxt_obj[0] - cur_obj[0])  # change in sum-of-places
                p = math.exp(-delta / max(1e-9, args.temp))
                if rng.random() < p:
                    accept = True

            if accept:
                cur = nxt
                cur_obj = nxt_obj

            if best_obj is None or nxt_obj < best_obj:
                best, best_places, best_obj = nxt, (pA2, pB2), nxt_obj
                log_status(
                    f"[best @{i}]",
                    args.team_a,
                    args.team_b,
                    pA2,
                    pB2,
                    nxt_obj,
                )


            if i % args.print_every == 0:
                log_status(
                    f"[iter {i}]",
                    args.team_a,
                    args.team_b,
                    pA,
                    pB,
                    cur_obj,
                    best_obj=best_obj,
                )


            if set(best_places) == {1, 2}:
                print("Found a 1st+2nd pair!")
                break

        assert best is not None and best_places is not None and best_obj is not None
        print("\nBEST FOUND")
        print(f"{args.team_a}: men={list(best.a_m)} women={list(best.a_f)} place={best_places[0]}")
        print(f"{args.team_b}: men={list(best.b_m)} women={list(best.b_f)} place={best_places[1]}")
        print(f"objective={best_obj}")

        # Write final best teams.csv into db/s2526/teams.csv and optimizer/best_team.csv
        build_teams_csv(competition_csv, teams_csv_path, args.team_a, args.team_b, best)
        build_teams_csv(competition_csv, optimizer_dir / "best_team.csv", args.team_a, args.team_b, best)

    finally:
        # restore original teams.csv unless user wants to keep best.
        # By default, KEEP the best result written at the end of the run.
        # If you prefer restore always, uncomment below.
        #
        if backup_path.exists():
            teams_csv_path.write_bytes(backup_path.read_bytes())
        # pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
