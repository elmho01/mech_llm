#!/usr/bin/env bash
# The objective tests. Each test is a loop of calls to run_campaign.py.
#
#   bash experiments/run_tests.sh                       every test that needs nothing from you
#   bash experiments/run_tests.sh t3                    one test (t1 t2 t3 t3b t4 t6)
#   bash experiments/run_tests.sh t1_active t4_active   the two that ask you questions
#
# Stop with Ctrl+C. Run the same command again to carry on: finished runs are skipped.

cd "$(dirname "$0")/.."
trap 'exit 130' INT
[ -f ~/.config/mech_llm.env ] && { set -a; . ~/.config/mech_llm.env; set +a; }   # ANTHROPIC_API_KEY

OUT=runs/experiment
SPEND='{"usd": 0.05, "cpu_hours": 1, "gpu_hours": 1}'    # cap for each run
REPEATS=3
ACTIVE_REPEATS=1                                         # repeats of the runs that ask you questions

PARTS="bracket clevis stool hook stand"
FULL="bracket.full clevis.full stool.full hook.full stand.full cantilever.demanding bridge.demanding"
REFUSALS="crank.untestable manifold.untestable cantilever.demanding bridge.demanding"

# the text of one case in test_prompts.txt
request() { awk -v head="=== $1 ===" '$0 == head {on=1; next} /^=== / {on=0} on' test_prompts.txt; }

# run FOLDER CASE FLAGS...   one call to run_campaign.py
run() {
    local dir=$OUT/$1 name=$2 input=/dev/null start=$SECONDS
    shift 2
    [ -f "$dir/done" ] && return
    [ -d "$dir" ] && mv "$dir" "$dir.unfinished_$(date +%s)"
    echo "=== ${dir#"$OUT"/}"
    if [[ " $* " == *" --active "* ]]; then          # answer the questions in this terminal
        input=/dev/tty
        echo "What you want: $(request "${name%.*}.full")"
        echo "Press Enter to keep a value. Enter also rejects any change proposed later."
    fi
    cad-env/bin/python run_campaign.py "$(request "$name")" --spending "$SPEND" --yes --workdir "$dir" "$@" < $input \
        && echo $((SECONDS - start)) > "$dir/done"
    find "$dir" \( -name mesh.msh -o -name job.inp -o -name '*.npz' \) -delete    # about 80 MB per solve
}

# T1 (objective 1): does the brief match what was meant?
t1() {
    for p in $PARTS; do for w in full partial vague; do
        run t1/$p.$w.inactive.r$r $p.$w --mode rules --intake-only
    done; done
}
t1_active() {
    for p in $PARTS; do for w in full partial vague; do
        run t1/$p.$w.active.r$r $p.$w --mode rules --intake-only --active
    done; done
}

# T2 (objective 1): are untestable requests refused, and hard ones accepted?
t2() {
    for c in $REFUSALS; do
        run t2/$c.inactive.r$r $c --mode rules --intake-only
    done
}

# T3 (objective 3A): which controller? One plan per request, and every mode starts from it.
t3() {
    for c in $FULL; do
        run t3_plans/$c.r$r $c --mode rules --plan-only
        plan=$OUT/t3_plans/$c.r$r/plan.json
        [ -f $plan ] || continue
        for m in static rules mixed llm; do
            run t3/$c.$m.r$r $c --mode $m --from-plan $plan
        done
    done
}

# T3B (objective 3B): where should the models run? Each placement makes its own plan.
t3b() {
    for c in $FULL; do
        for p in hybrid all_cloud all_local; do
            run t3b/$c.$p.r$r $c --mode rules --profile $p
        done
    done
}

# T4 (objective 1): does asking questions give better parts?
t4() {
    for p in $PARTS; do for w in partial vague; do
        run t4/$p.$w.inactive.r$r $p.$w --mode llm
    done; done
}
t4_active() {
    for p in $PARTS; do for w in partial vague; do
        run t4/$p.$w.active.r$r $p.$w --mode llm --active
    done; done
}

# T6 (objective 3C): 12 designs at once, to compare with T3's rules runs (up to 3 rounds of 4)
t6() {
    for c in $FULL; do
        run t6/$c.single.r$r $c --mode rules -n 12 --rounds 1
    done
}

# one repeat of everything before the next, so a partial set is still balanced
tests=${*:-t1 t2 t3 t3b t4 t6}
for r in $(seq $REPEATS); do
    for t in $tests; do
        [[ $t == *_active && $r -gt $ACTIVE_REPEATS ]] && continue
        $t
    done
done
