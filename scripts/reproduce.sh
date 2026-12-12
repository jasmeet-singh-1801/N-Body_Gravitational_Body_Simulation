#!/usr/bin/env bash
# Every run and analysis behind the results, in dependency order, with the arguments the saved runs were made
# with (from their logs and summary.json). Stability runs resume from their checkpoints, finished ones are
# skipped (FORCE=1 redoes them), so the script can be restarted at any time.
#
# Usage, from the repository root:
#     nohup scripts/reproduce.sh > outputs/reproduce.log 2>&1 &     # everything except bench
#     scripts/reproduce.sh stability chaos report                     # chosen stages, in this order
#     scripts/reproduce.sh bench                                      # timings: idle machine only
#
# Stages and their time on 4 cores:
#     checks     validation figures, conserved quantities of every scenario, Jacobian error      ~15 min
#     stability  four 50 Myr solar system runs (Wisdom-Holman, 4 copies each): 4 and 8 days,
#                4 and 2 days with relativity, one after another                                  ~20 h
#     chaos      MEGNO of the saved stability runs                                                  minutes
#     bench      force calculator and size scaling timings                                          ~30 min
#     report     figures and numbers.tex (times its own parts too), PDF, and the website data
#                if ../portfolio-site exists                                                       ~1 h
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
S=outputs/stability
mkdir -p "$S"
export MPLBACKEND=Agg  # figures to files, no windows

log() { echo "[$(date '+%F %T')] $*"; }

checks() {
    log checks
    $PY scripts/run_validation.py --no-show
    $PY scripts/check_scenarios.py
    $PY scripts/jacobian_error_analysis.py --no-show
}

# stable LOG DT ARGS...: one 50 Myr run of 4 copies on 4 processes, skipped when already saved
stable() {
    local name=$1 dt=$2
    shift 2
    local dir="$S/solar-system-2024-02-01_5e+07y_4copies_dt${dt}d_wisdom-holman"
    [[ " $* " == *" --gr "* ]] && dir+=_gr
    if [[ -z ${FORCE:-} && -f $dir/runs.npz ]]; then
        log "stability $name: saved, skipped"
        return
    fi
    log "stability $name"
    $PY scripts/stability_study.py --years 5e7 --copies 4 --workers 4 --dt-days "$dt" "$@" --no-show \
        >> "$S/$name.log" 2>&1
}

stability() {
    stable long_run 4
    stable long_run 8
    stable gr_dt4 4 --gr
    stable gr_dt2 2 --gr
}

chaos() {
    log chaos
    $PY scripts/chaos_indicators.py --no-show
}

bench() {
    log bench
    $PY scripts/benchmark_force_calculators.py --no-show
    $PY scripts/scaling_study.py --no-show
}

report() {
    log report
    $PY docs/report/make_figures.py
    MAKE_FIGURES_DARK=1 $PY docs/report/make_figures.py
    if [[ -f docs/report/report.tex ]]; then (cd docs/report && latexmk -pdf -interaction=nonstopmode report.tex); fi
    if [[ -d ../portfolio-site ]]; then
        $PY scripts/export_web.py --out ../portfolio-site/public/data/nbody
        $PY scripts/export_web.py --report-to ../portfolio-site --only none
    fi
}

stages=("$@")
[[ ${#stages[@]} -eq 0 ]] && stages=(checks stability chaos report)
for s in "${stages[@]}"; do
    case $s in
        checks | stability | chaos | bench | report) ;;
        *)
            echo "unknown stage: $s (checks stability chaos bench report)" >&2
            exit 2
            ;;
    esac
done
for s in "${stages[@]}"; do $s; done
log done
