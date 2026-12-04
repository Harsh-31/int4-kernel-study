#!/bin/bash
# Run a job on USC CARC from YOUR machine: push the code, submit the Slurm job,
# wait for it, pull results/ back, and make the figures locally.
#
#   CARC_USER=<netid> carc/run_on_carc.sh all         # everything: push, create the env if missing,
#                                                     # submit the full sweep, wait, pull, plot
#   CARC_USER=<netid> carc/run_on_carc.sh setup       # only create/update the conda env (CPU Slurm job, no GPU)
#   CARC_USER=<netid> carc/run_on_carc.sh full        # full sweep on an A100 (tests + benchmark + tables)
#   CARC_USER=<netid> carc/run_on_carc.sh split       # same sweep as 3 shorter A100 jobs, one per group size
#                                                     # (shorter jobs get scheduled sooner)
#   CARC_USER=<netid> carc/run_on_carc.sh early       # early sweep (quick check, ~30 min)
#   CARC_USER=<netid> carc/run_on_carc.sh tests       # GPU correctness tests only, A40 debug queue
#   CARC_USER=<netid> carc/run_on_carc.sh inspect     # Triton register/spill + tile sweep
#   CARC_USER=<netid> carc/run_on_carc.sh gpu_check   # 1-minute A40 sanity check
#   CARC_USER=<netid> carc/run_on_carc.sh pull        # just pull results/ back (+ figures)
#   CARC_USER=<netid> carc/run_on_carc.sh status      # your queued/running jobs
#
# Run it from the repo root. Options (environment variables):
#   CARC_USER        your CARC / USC NetID (required)
#   CARC_HOST        login node (default: discovery.usc.edu)
#   CARC_SCRATCH     your scratch folder (default: /scratch1/<netid>)
#   CARC_DIR         repo folder on CARC (default: $CARC_SCRATCH/int4-kernel-study)
#   INT4_ENV_PREFIX  conda env on CARC (default: $CARC_SCRATCH/int4-env); passed to the job
#   CARC_ACCOUNT     Slurm account to charge (overrides the #SBATCH --account line).
#                    Default: your first account whose name contains $CARC_ACCOUNT_MATCH
#   CARC_ACCOUNT_MATCH  (default: molisch), found with sacctmgr on the login node
#   INT4_IMPLS       subset of implementations, passed to the job
#   INT4_TESTS       subset of test files for `tests` mode, passed to the job
#   NO_WAIT=1        submit and return; run `... pull` later
#   SPLIT_TIME       time limit of each split job (default 01:15:00)
#
# CARC asks for Duo two-factor on every new SSH login. This script opens ONE
# shared connection (ssh ControlMaster) and reuses it for every step, so you
# approve Duo once per run.
#
# Nothing heavy runs on the login node: the env is built in a CPU Slurm job
# (carc/jobs/setup_env.sh) and every benchmark goes through sbatch.

set -eo pipefail

MODE="${1:-all}"
: "${CARC_USER:?set CARC_USER to your CARC NetID, e.g. CARC_USER=abc123 $0 $MODE}"
CARC_HOST="${CARC_HOST:-discovery.usc.edu}"
CARC_SCRATCH="${CARC_SCRATCH:-/scratch1/$CARC_USER}"
CARC_DIR="${CARC_DIR:-$CARC_SCRATCH/int4-kernel-study}"
INT4_ENV_PREFIX="${INT4_ENV_PREFIX:-$CARC_SCRATCH/int4-env}"
CARC_ACCOUNT_MATCH="${CARC_ACCOUNT_MATCH:-molisch}"
REMOTE="$CARC_USER@$CARC_HOST"

cd "$(dirname "$0")/.."      # repo root
REPO="$(pwd)"

mkdir -p "$HOME/.ssh"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=6h
          -o ServerAliveInterval=60)
# Every remote command runs in a LOGIN shell (bash -l): only that loads CARC's
# `module` command, which env_setup.sh needs, and sbatch copies this shell's
# environment into the job.
rssh() { ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc $(printf %q "$*")"; }
RSYNC_SSH="ssh ${SSH_OPTS[*]}"

# Remote command prefix: cd into the repo; forward the optional env vars.
remote_env() {
    local s="cd $(printf %q "$CARC_DIR") &&"
    s+=" export INT4_ENV_PREFIX=$(printf %q "$INT4_ENV_PREFIX") &&"
    [[ -n "${INT4_IMPLS:-}" ]] && s+=" export INT4_IMPLS=$(printf %q "$INT4_IMPLS") &&"
    [[ -n "${INT4_TESTS:-}" ]] && s+=" export INT4_TESTS=$(printf %q "$INT4_TESTS") &&"
    [[ -n "${INT4_GROUP_SIZES:-}" ]] && s+=" export INT4_GROUP_SIZES=$(printf %q "$INT4_GROUP_SIZES") &&"
    [[ -n "${INT4_SKIP_TESTS:-}" ]] && s+=" export INT4_SKIP_TESTS=1 &&"
    printf '%s' "$s"
}

push() {
    echo "=== push $REPO -> $REMOTE:$CARC_DIR ==="
    rssh "mkdir -p $(printf %q "$CARC_DIR")/results"
    # results/ is never pushed (CARC's copy is the source of truth for raw data),
    # and never deleted on either side.
    rsync -az -e "$RSYNC_SSH" --delete \
        --exclude .git/ --exclude results/ --exclude __pycache__/ --exclude .DS_Store \
        --exclude .pytest_cache/ --exclude '*.ncu-rep' \
        "$REPO/" "$REMOTE:$CARC_DIR/"
}

pull() {
    echo "=== pull $REMOTE:$CARC_DIR/results/ -> results/ ==="
    mkdir -p "$REPO/results"
    rsync -az -e "$RSYNC_SSH" --exclude '*.ncu-rep' "$REMOTE:$CARC_DIR/results/" "$REPO/results/"
}

figures() {
    # Figures are made here, not on CARC (matplotlib is not in the CARC env).
    local csv="$1"
    [[ -f "$csv" ]] || { echo "[run] no $csv to plot"; return 0; }
    if python3 -c "import yaml, matplotlib" 2>/dev/null; then
        python3 -m analysis.report "$csv"
    else
        echo "[run] python3 needs pyyaml + matplotlib for figures: python3 -m pip install pyyaml matplotlib"
    fi
}

env_exists() {
    # The marker is written only by a COMPLETE carc/env_setup.sh run, so a
    # half-finished install (e.g. a dropped download) is set up again.
    rssh "test -f $(printf %q "$INT4_ENV_PREFIX")/.int4_setup_ok"
}

check_env() {
    if ! env_exists; then
        echo "ERROR: no complete conda environment at $INT4_ENV_PREFIX on CARC."
        echo "Create it once (CPU Slurm job, ~20-40 min):          CARC_USER=$CARC_USER $0 setup"
        echo "or run everything at once:                          CARC_USER=$CARC_USER $0 all"
        exit 1
    fi
}

setup_env() {
    # Built in a Slurm CPU job (carc/jobs/setup_env.sh), NOT on the login node:
    # one dependency (llguidance) must be compiled from Rust source on CARC,
    # and the login node's per-user thread limit crashes that compile.
    pick_account
    echo "=== building the conda env at $INT4_ENV_PREFIX in a CPU job (~20-40 min plus queue) ==="
    local job
    job="$(rssh "$(remote_env) sbatch --parsable --account=$(printf %q "$CARC_ACCOUNT") carc/jobs/setup_env.sh" | tr -d '[:space:]')"
    job="${job%%;*}"
    echo "=== submitted carc/jobs/setup_env.sh as job $job ==="
    wait_for "$job"
    pull
    if ! env_exists; then
        echo "ERROR: environment setup did not finish. Last lines of results/setup_env_${job}.log:"
        tail -n 40 "$REPO/results/setup_env_${job}.log" 2>/dev/null || true
        exit 1
    fi
    echo "=== environment ready ==="
}

pick_account() {
    # Slurm account to charge. CARC accounts are named <pi>_<number>; list
    # yours on the login node with: sacctmgr -nP show assoc user=$USER format=account
    if [[ -z "${CARC_ACCOUNT:-}" ]]; then
        local all
        all="$(rssh "sacctmgr -nP show assoc user=$CARC_USER format=account" | sort -u | tr '\n' ' ')"
        CARC_ACCOUNT="$(tr ' ' '\n' <<< "$all" | grep -i -m1 "$CARC_ACCOUNT_MATCH" || true)"
        if [[ -z "$CARC_ACCOUNT" ]]; then
            echo "ERROR: none of your Slurm accounts contains '$CARC_ACCOUNT_MATCH'. Yours: $all"
            echo "Rerun with CARC_ACCOUNT=<one of them>."
            exit 1
        fi
    fi
    echo "=== Slurm account: $CARC_ACCOUNT ==="
}

wait_for() {
    local job="$1" state last=""
    echo "=== waiting for job $job (Ctrl-C stops waiting, not the job; resume with: $0 pull) ==="
    while :; do
        state="$(rssh "squeue -h -j $job -o '%T %M %R'" 2>/dev/null || true)"
        [[ -z "$state" ]] && break
        if [[ "$state" != "$last" ]]; then
            echo "[$(date '+%H:%M:%S')] $state"
            last="$state"
        fi
        sleep 60
    done
    echo "=== job $job finished: $(rssh "sacct -j $job -X -n -o State,Elapsed" | xargs) ==="
}

submit() {
    local script="$1" job
    [[ -n "${PUSHED:-}" ]] || push
    check_env
    pick_account
    job="$(rssh "$(remote_env) sbatch --parsable --account=$(printf %q "$CARC_ACCOUNT") $script" | tr -d '[:space:]')"
    job="${job%%;*}"
    echo "=== submitted $script as job $job ==="
    echo "$job" > "$REPO/results/.last_job"
    [[ -n "${NO_WAIT:-}" ]] && { echo "NO_WAIT set; later: CARC_USER=$CARC_USER $0 pull"; exit 0; }
    wait_for "$job"
    pull
    local log
    log="$(ls -t "$REPO"/results/*_"$job".log 2>/dev/null | head -1 || true)"
    if [[ -n "$log" ]]; then
        echo "=== last lines of $log ==="
        tail -n 25 "$log"
    fi
    JOB="$job"
}

split_jobs() {
    # The full sweep as one A100 job per group size (group sizes read from the
    # config). Each job also runs the cuBLAS baselines, so every speedup is
    # measured on the same GPU. Tests are skipped (run `tests` mode first);
    # the benchmark still checks every case for correctness.
    local gs job jobs=()
    gs="$(python3 -c "import yaml; print(*yaml.safe_load(open('config/workloads.yaml'))['group_sizes']['full'])")"
    push
    check_env
    pick_account
    for G in $gs; do
        job="$(rssh "$(INT4_GROUP_SIZES=$G INT4_SKIP_TESTS=1 remote_env) sbatch --parsable --account=$(printf %q "$CARC_ACCOUNT") --time=${SPLIT_TIME:-01:15:00} --job-name=int4-G$G carc/jobs/full_bench.sh" | tr -d '[:space:]')"
        job="${job%%;*}"
        echo "=== group size $G: job $job ==="
        jobs+=("$job")
    done
    printf '%s\n' "${jobs[@]}" > "$REPO/results/.split_jobs"
    [[ -n "${NO_WAIT:-}" ]] && { echo "NO_WAIT set; later: CARC_USER=$CARC_USER $0 pull"; exit 0; }
    for job in "${jobs[@]}"; do wait_for "$job"; done
    pull
    split_figures
}

split_figures() {
    # One report from all split CSVs together (results/report_split_<first job>/).
    local csvs=() job
    [[ -f "$REPO/results/.split_jobs" ]] || return 0
    while read -r job; do
        [[ -f "results/full_${job}.csv" ]] && csvs+=("results/full_${job}.csv")
    done < "$REPO/results/.split_jobs"
    [[ ${#csvs[@]} -gt 0 ]] || { echo "[run] no split CSVs yet"; return 0; }
    if python3 -c "import yaml, matplotlib" 2>/dev/null; then
        python3 -m analysis.report "${csvs[@]}" --out "results/report_split_$(head -1 "$REPO/results/.split_jobs")"
    else
        echo "[run] python3 needs pyyaml + matplotlib for figures: python3 -m pip install pyyaml matplotlib"
    fi
}

case "$MODE" in
    all)
        push; PUSHED=1
        env_exists || setup_env
        submit carc/jobs/full_bench.sh
        figures "results/full_${JOB}.csv"
        ;;
    setup)     push; setup_env ;;
    full)      submit carc/jobs/full_bench.sh;     figures "results/full_${JOB}.csv" ;;
    split)     split_jobs ;;
    early)     submit carc/jobs/early_bench.sh;    figures "results/early_${JOB}.csv" ;;
    tests)     submit carc/jobs/gpu_tests.sh ;;
    inspect)   submit carc/jobs/triton_inspect.sh ;;
    gpu_check) submit carc/jobs/gpu_check.sh ;;
    pull)
        pull
        job="$(cat "$REPO/results/.last_job" 2>/dev/null || true)"
        for csv in "results/full_${job}.csv" "results/early_${job}.csv"; do
            [[ -n "$job" && -f "$csv" ]] && figures "$csv"
        done
        split_figures
        ;;
    status)    rssh "squeue -u $CARC_USER" ;;
    *)         echo "unknown mode '$MODE' (all|setup|full|split|early|tests|inspect|gpu_check|pull|status)"; exit 2 ;;
esac
