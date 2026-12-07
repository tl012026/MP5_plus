#!/bin/bash
# Several MP5 episodes against one MineLLM server, run from inside an sbatch job:
#   check OPENAI_API_KEY and TASK_LIST -> start MineLLM (real or fake) once, wait for the
#   port and for host memory to settle -> for each "task seed" line, run run_agent.py in a
#   fresh MineDojo container with its own timeout -> stop MineLLM -> summary + CSV.
# Called by slurm/integration_batch.sbatch (MINELLM_MODE=real) and
# slurm/integration_batch_rehearsal_cpu.sbatch (MINELLM_MODE=fake).
# The single-episode scripts (integration_episode.sh and its wrappers) are separate.
#
# The API key comes only from the job environment (sbatch --export=ALL, the default).
# This script never prints it, never runs env/printenv, and does not use set -x.
#
# TASK_LIST: text file, one episode per line:
#     <task json path> <seed> [method=active|caption] [biome=<MineDojo biome>]
# Blank lines and lines starting with # are ignored, and text after # on a line is dropped.
# Task paths must contain a "process" or "creative" directory (run_agent.py's task kind).
# Each episode gets its own config (tools/episode_config.py): BASE_CONFIG + MAX_STEPS + the
# task's context settings from CONTEXT_PROFILES (creative tasks); biome= is required for
# tasks whose profile rotates biomes and refused otherwise. method defaults to ANSWER_METHOD.
# tools/make_context_list.py writes such lists for the Table 3 tasks.
#
# Variables (export before sbatch to override):
#   MINELLM_MODE      real | fake                       (set by the wrapper)
#   TASK_LIST         required
#   MAX_STEPS         eval.max_steps for every episode   (set by the wrapper)
#   EPISODE_TIMEOUT   seconds per episode for every method (overrides the two below)
#   EPISODE_TIMEOUT_ACTIVE / EPISODE_TIMEOUT_CAPTION   per-method defaults, 3000 / 4500 s:
#                     12000 steps at the pilot speeds (A 4.9, G 3.0 steps/s) plus margin
#   END_RESERVE       seconds kept free before the job time limit for summary and
#                     shutdown, default 600
#   MIN_EPISODE_TIME  do not start an episode with less time than this left, default 300
#   ANSWER_METHOD     default perception method for lines without method=, default active
#   CONTEXT_PROFILES  per-task context settings, default configs/context_tasks.json
#   CHECK_DELTA       1 (default) = with real MineLLM, refuse to start unless the delta matches
#                     the methods in TASK_LIST (models.lock.json): active-only lists need the
#                     QA checkpoint (minellm_delta), caption-only lists the caption checkpoint
#                     (minellm_caption_delta, set MINELLM_DELTA); mixed lists are refused.
#                     0 = skip, for deliberate cross-checks such as caption with the QA delta.
#   GRADLE_SRC        shared Gradle home copied once per job to a private one, default
#                     /scratch/wz2999/.gradle (jobs sharing one home time out on its file locks)
#   JOB_GRADLE_HOME   where the private copy goes, default node-local /tmp/mp5_gradle_<job>
#                     ($RUN_DIR/gradle_home if /tmp has less than 2 GB free)
#   CAPTION_PREFLIGHT 1 = run tools/caption_preflight.py once MineLLM is ready (default 0)
#   PREFLIGHT_IMAGES  images for it, default /scratch/wz2999/minellm_test/images
#   MP5_ROOT, SIF, ENV_FILE, BASE_CONFIG, RESULTS_ROOT     as in integration_episode.sh
#   MINELLM_ENV / MINELLM_LOG_DIR / MINELLM_READY_TIMEOUT   see slurm/minellm_server.sh
set -uo pipefail

MINELLM_MODE=${MINELLM_MODE:-real}
MP5_ROOT=${MP5_ROOT:-$HOME/MP5_plus}
SIF=${SIF:-/scratch/wz2999/archive/minedojo.sif}
ENV_FILE=${ENV_FILE:-/scratch/wz2999/mp5_env.sh}
BASE_CONFIG=${BASE_CONFIG:-$MP5_ROOT/configs/openrouter.yaml}
TASK_LIST=${TASK_LIST:-}
MAX_STEPS=${MAX_STEPS:-12000}
EPISODE_TIMEOUT=${EPISODE_TIMEOUT:-}
EPISODE_TIMEOUT_ACTIVE=${EPISODE_TIMEOUT_ACTIVE:-3000}
EPISODE_TIMEOUT_CAPTION=${EPISODE_TIMEOUT_CAPTION:-4500}
CHECK_DELTA=${CHECK_DELTA:-1}
GRADLE_SRC=${GRADLE_SRC:-/scratch/wz2999/.gradle}
JOB_GRADLE_HOME=${JOB_GRADLE_HOME:-}
ANSWER_METHOD=${ANSWER_METHOD:-active}
CONTEXT_PROFILES=${CONTEXT_PROFILES:-$MP5_ROOT/configs/context_tasks.json}
CAPTION_PREFLIGHT=${CAPTION_PREFLIGHT:-0}
PREFLIGHT_IMAGES=${PREFLIGHT_IMAGES:-/scratch/wz2999/minellm_test/images}
END_RESERVE=${END_RESERVE:-600}
MIN_EPISODE_TIME=${MIN_EPISODE_TIME:-300}
RESULTS_ROOT=${RESULTS_ROOT:-/scratch/wz2999/integration_test}

JOB=${SLURM_JOB_ID:-local_$(date +%Y%m%d_%H%M%S)}
RUN_DIR=$RESULTS_ROOT/$JOB
SUMMARY=$RESULTS_ROOT/summary_${JOB}.md
MANIFEST=$RUN_DIR/episodes.tsv
CONFIG_DIR=$RUN_DIR/configs
export MINELLM_LOG_DIR=${MINELLM_LOG_DIR:-$RUN_DIR}

STATUS="FAILED"
STOP_REQUESTED=0
EP_PID=""
NEXT=0          # index of the first planned episode without a manifest row
TASKS=()
mkdir -p "$RUN_DIR" || { echo "cannot create $RUN_DIR" >&2; exit 1; }
printf 'task_name\ttask_path\ttask_source\tseed\tstatus\tagent_rc\twall_s\tevents_path\tstdout_path\tmethod\tbiome\tconfig\tenv\n' > "$MANIFEST"
mkdir -p "$CONFIG_DIR"

say() { printf '%s\n' "$*" >> "$SUMMARY"; }
# row <index> <status> <agent_rc> <wall_s> <events_path> <stdout_path>
row() {
    local i=$1
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${NAMES[$i]}" "${TASKS[$i]}" "${SOURCES[$i]}" \
        "${SEEDS[$i]}" "$2" "$3" "$4" "$5" "$6" "${METHODS[$i]}" "${BIOMES[$i]}" "${CONFIGS[$i]}" "${ENVSETS[$i]}" >> "$MANIFEST"
}
log() { echo "[$(date '+%F %T')] $*"; }
redact() { sed -E 's/(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]{8,}/\1<redacted>/g; s/(Bearer )[A-Za-z0-9._-]+/\1<redacted>/g'; }
node_name() { echo "${SLURMD_NODENAME:-$(cat /proc/sys/kernel/hostname 2>/dev/null)}"; }
mem_avail_gb() { awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo; }

# Minecraft / Malmo / Gradle / Xvfb processes of this user (MineLLM is python and is not matched).
game_pids() { pgrep -u "$(id -u)" -f 'java|Xvfb|launchClient' 2>/dev/null | sort; }

# After an episode, wait up to 60 s for the game processes it started to exit, then
# SIGTERM / SIGKILL what is left, so the next episode starts on a clean node.
# $1 = file with the game_pids snapshot taken before the episode. Prints a short note.
reap_episode() {
    local before=$1 new i t0 what left
    t0=$(date +%s)
    for i in $(seq 1 12); do
        new=$(comm -13 "$before" <(game_pids))
        [ -z "$new" ] && { echo "clean after $(( $(date +%s) - t0 )) s"; return; }
        sleep 5
    done
    what=$(for p in $new; do ps -o args= -p "$p" 2>/dev/null | grep -o 'GradleDaemon\|Xvfb\|launchClient\|java' | head -1; done | sort | uniq -c | awk '{printf "%s%s x%s", s, $2, $1; s=", "}')
    kill -TERM $new 2>/dev/null; sleep 5
    left=$(comm -13 "$before" <(game_pids))
    [ -n "$left" ] && kill -KILL $left 2>/dev/null
    echo "$(echo $new | wc -w) still running after 60 s ($what): sent TERM$([ -n "$left" ] && echo ", then KILL to $(echo $left | wc -w)")"
}

# Epoch second at which Slurm ends this job. Outside Slurm: now + LOCAL_TIME_LIMIT (default 1 h).
job_deadline() {
    local e
    if [ -n "${SLURM_JOB_END_TIME:-}" ]; then echo "$SLURM_JOB_END_TIME"; return; fi
    if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null; then
        e=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
        if [ -n "$e" ] && date -d "$e" +%s >/dev/null 2>&1; then date -d "$e" +%s; return; fi
    fi
    echo $(( $(date +%s) + ${LOCAL_TIME_LIMIT:-3600} ))
}

fail() {
    say ""; say "**ERROR: $***"
    log "ERROR: $*"
    exit 1
}

finish() {
    local rc=$? j interrupted=0
    if [ -n "$EP_PID" ] && kill -0 "$EP_PID" 2>/dev/null; then
        kill -TERM "$EP_PID" 2>/dev/null; wait "$EP_PID" 2>/dev/null; interrupted=1
        [ -f "$RUN_DIR/.game_pids_before" ] && say "- Interrupted episode game processes: $(reap_episode "$RUN_DIR/.game_pids_before")"
    fi
    # Episodes that never got a manifest row: the one running now (if any) and the rest.
    for (( j = NEXT; j < ${#TASKS[@]}; j++ )); do
        local st=not_run ep=$RUN_DIR/episodes/${NAMES[$j]}/${SEEDS[$j]}.events.jsonl
        [ "$j" -eq "$NEXT" ] && [ "$interrupted" = 1 ] && st=interrupted
        [ "$st" = interrupted ] || ep=""
        row "$j" "$st" "" "" "$ep" ""
    done
    say ""; say "## Shutdown"; say ""
    if declare -F minellm_stop >/dev/null && [ -n "${MINELLM_PID:-}" ]; then
        if minellm_stop 2>>"$RUN_DIR/minellm_stop.log"; then say "- MineLLM ($MINELLM_MODE) stopped at $(date '+%F %T')."
        else say "- **WARNING: MineLLM process may still be running (pid ${MINELLM_PID:-?}).**"; fi
    else
        say "- MineLLM was not running."
    fi
    if [ "${GRADLE_COPY_OWNED:-0}" = 1 ] && [ -d "${JOB_GRADLE_HOME:-}" ]; then
        rm -rf "$JOB_GRADLE_HOME" && say "- Removed the private Gradle home \`$JOB_GRADLE_HOME\`."
    fi
    say ""
    python3 -I "$MP5_ROOT/tools/integration_batch_summary.py" "$RUN_DIR" --profiles "$CONTEXT_PROFILES" >> "$SUMMARY" 2>&1 \
        || say "**WARNING: tools/integration_batch_summary.py failed; see results above and $MANIFEST.**"
    say ""; say "## Files"; say ""
    say "- Run directory: \`$RUN_DIR\` (episodes/<task>/<seed>/, <seed>.events.jsonl, <seed>.agent_stdout.log)"
    say "- Episode manifest: \`$MANIFEST\`; CSV: \`$RUN_DIR/results.csv\`; per-subgoal traces: \`$RUN_DIR/subgoals/\`"
    say "- MineLLM log: \`${MINELLM_LOG:-not started}\`"
    [ "$MINELLM_MODE" = fake ] && say "- Fake MineLLM saved frames: \`$RUN_DIR/fake_minellm_frames/\`"
    say "- Per-episode configs: \`$CONFIG_DIR/\`; task list copy: \`$RUN_DIR/task_list.txt\`"
    if python3 -I "$MP5_ROOT/tools/context_judge_page.py" "$RUN_DIR" --profiles "$CONTEXT_PROFILES" >> "$RUN_DIR/judge_page.log" 2>&1; then
        say "- Human judging page: \`$RUN_DIR/judge.html\` (creative episodes; open it in a browser)"
    fi
    say ""; say "Final status: **$STATUS** (script exit code $rc)"
    log "summary: $SUMMARY"
}
trap finish EXIT
on_signal() {
    STOP_REQUESTED=1
    say ""; say "**Received termination signal at $(date '+%F %T'); stopping the current episode and writing the summary.**"
    exit 143
}
trap on_signal TERM INT

# ------------------------------------------------------------------ header
DEADLINE=$(job_deadline)
cat > "$SUMMARY" <<EOF
# Integration batch, job ${JOB}

- MineLLM mode: **${MINELLM_MODE}**
- Started: $(date '+%F %T %Z'), node $(node_name), partition ${SLURM_JOB_PARTITION:-n/a}
- Job time limit ends: $(date -d "@$DEADLINE" '+%F %T %Z'); reserve ${END_RESERVE}s for summary/shutdown
- Repo: \`$MP5_ROOT\` at $(git -C "$MP5_ROOT" rev-parse --short HEAD 2>/dev/null) on $(git -C "$MP5_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)$( [ -n "$(git -C "$MP5_ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ] && echo " (tracked files modified)")
- max_steps ${MAX_STEPS}, per-episode timeout $( [ -n "$EPISODE_TIMEOUT" ] && echo "${EPISODE_TIMEOUT}s" || echo "active ${EPISODE_TIMEOUT_ACTIVE}s / caption ${EPISODE_TIMEOUT_CAPTION}s"), default answer_method ${ANSWER_METHOD}
- Context profiles: \`${CONTEXT_PROFILES}\`$( [ -r "$CONTEXT_PROFILES" ] && echo " (sha256 $(sha256sum "$CONTEXT_PROFILES" | cut -c1-12))")
EOF

# ------------------------------------------------------------------ checks (before MineLLM)
case "$MINELLM_MODE" in real|fake) ;; *) fail "MINELLM_MODE must be real or fake, got '$MINELLM_MODE'" ;; esac
[ -n "${OPENAI_API_KEY:-}" ] || fail "OPENAI_API_KEY is not set in the job environment (value not shown). Submit from a shell where it is exported."
say "- OPENAI_API_KEY: present (value not shown)"
[ -n "$TASK_LIST" ] || fail "TASK_LIST is not set. Export TASK_LIST=<file with 'task.json seed' lines> before sbatch."
[ -r "$TASK_LIST" ] || fail "TASK_LIST not readable: $TASK_LIST"
cp "$TASK_LIST" "$RUN_DIR/task_list.txt"
for f in "$SIF" "$ENV_FILE" "$BASE_CONFIG" "$MP5_ROOT/slurm/minellm_server.sh" "$MP5_ROOT/tools/episode_config.py" \
         "$MP5_ROOT/tools/integration_batch_summary.py" "$MP5_ROOT/tools/subgoal_report.py"; do
    [ -r "$f" ] || fail "missing or unreadable: $f"
done
command -v singularity >/dev/null || fail "singularity not found on $(node_name)"

# Parse the list. Every line is checked before any GPU time is spent.
TASKS=(); SEEDS=(); NAMES=(); SOURCES=(); METHODS=(); BIOMES=(); CONFIGS=(); ENVSETS=()
declare -A NAME_PATH=() SEEN=()
lineno=0; bad=0
while IFS= read -r raw || [ -n "$raw" ]; do
    lineno=$((lineno + 1))
    line=${raw%%#*}
    read -r path seed opts <<< "$line"
    [ -z "${path:-}" ] && continue
    if [ -z "${seed:-}" ] || ! [[ "$seed" =~ ^[0-9]+$ ]]; then
        say "- **List line $lineno is invalid** (expected '<task json> <integer seed> [method=..] [biome=..]'): \`$raw\`"; bad=1; continue
    fi
    method=$ANSWER_METHOD; biome=""; optbad=0
    for o in $opts; do
        case "$o" in
            method=active|method=caption) method=${o#method=} ;;
            biome=?*) biome=${o#biome=} ;;
            *) optbad=1 ;;
        esac
    done
    if [ "$optbad" = 1 ]; then say "- **List line $lineno: unknown option** (allowed: method=active|caption, biome=<name>): \`$raw\`"; bad=1; continue; fi
    if [ ! -r "$path" ]; then say "- **List line $lineno: task file not readable:** \`$path\`"; bad=1; continue; fi
    if ! python3 -I -c 'import json,sys; t=json.load(open(sys.argv[1])); assert isinstance(t,list) and t' "$path" 2>/dev/null; then
        say "- **List line $lineno: not a non-empty JSON task list:** \`$path\`"; bad=1; continue
    fi
    case "/$path/" in */process/*|*/creative/*) ;; *) say "- **List line $lineno: path has no 'process' or 'creative' directory; run_agent.py would not know the task kind:** \`$path\`"; bad=1; continue ;; esac
    name=$(basename "$path" .json)
    [ "$method" != active ] || [ -n "$opts" ] && name="${name}_${method}"
    [ -n "$biome" ] && name="${name}_${biome}"
    # Two different files with the same basename get distinct output directories.
    if [ -n "${NAME_PATH[$name]:-}" ] && [ "${NAME_PATH[$name]}" != "$path" ]; then
        name="${name}_$(sha256sum "$path" | cut -c1-8)"
    fi
    NAME_PATH[$name]=$path
    if [ -n "${SEEN[$name/$seed]:-}" ]; then say "- **List line $lineno repeats an episode** ($name seed $seed): \`$raw\`"; bad=1; continue; fi
    SEEN[$name/$seed]=1
    cfg=$CONFIG_DIR/${name}_${seed}.json
    if ! envset=$(python3 -I "$MP5_ROOT/tools/episode_config.py" "$BASE_CONFIG" "$MAX_STEPS" "$path" "$cfg" \
                  --profiles "$CONTEXT_PROFILES" ${biome:+--biome "$biome"} 2>&1); then
        say "- **List line $lineno: config error:** $envset"; bad=1; continue
    fi
    pdir=$(dirname "$(dirname "$path")")
    if [ -f "$pdir/validation.json" ]; then src="parser:$(basename "$pdir")"
    elif [[ "$path" == "$MP5_ROOT"/* ]]; then src="repo:${path#"$MP5_ROOT"/}"
    else src="file"; fi
    TASKS+=("$path"); SEEDS+=("$seed"); NAMES+=("$name"); SOURCES+=("$src")
    METHODS+=("$method"); BIOMES+=("$biome"); CONFIGS+=("$cfg"); ENVSETS+=("$envset")
done < "$TASK_LIST"
if [ "$bad" -ne 0 ]; then TASKS=(); fail "TASK_LIST has invalid lines (see above); nothing was run."; fi
[ "${#TASKS[@]}" -gt 0 ] || fail "TASK_LIST has no episodes."

# Which MineLLM delta goes with which method (A = QA checkpoint, G = caption checkpoint).
if [ "$MINELLM_MODE" = real ]; then
    deltacheck=$(python3 -I - "$MP5_ROOT/models.lock.json" "${MINELLM_DELTA:-}" "${METHODS[@]}" <<'PY' 2>&1
import hashlib, json, sys
lock, delta, methods = sys.argv[1], sys.argv[2], set(sys.argv[3:])
w = json.load(open(lock))["weights"]
want = {"active": "minellm_delta", "caption": "minellm_caption_delta"}
path = delta or w["minellm_delta"]["real_path"] + "pytorch_model.pt"
h = hashlib.sha256()
with open(path, "rb") as f:
    for b in iter(lambda: f.read(1 << 22), b""):
        h.update(b)
got = h.hexdigest()
name = next((k for k in want.values() if w[k]["files"]["pytorch_model.pt"]["sha256"] == got), "unknown")
msg = "delta %s = %s (sha256 %s); methods %s" % (path, name, got[:12], ",".join(sorted(methods)))
if len(methods) > 1:
    print("FAIL mixed methods in one job; submit active and caption lists as separate jobs. " + msg)
elif name != want[methods.pop()]:
    print("FAIL wrong delta for this method (active needs minellm_delta, caption needs minellm_caption_delta via MINELLM_DELTA). " + msg)
else:
    print("OK " + msg)
PY
)
    say "- MineLLM delta check: $deltacheck"
    case "$deltacheck" in
        OK*) ;;
        *) if [ "$CHECK_DELTA" = 1 ]; then TASKS=(); fail "delta check failed (CHECK_DELTA=0 skips it): $deltacheck"; fi
           say "  - CHECK_DELTA=0: continuing anyway." ;;
    esac
fi

say ""; say "## Episodes planned (${#TASKS[@]}) from \`$TASK_LIST\`"; say ""
say "| # | task | source | seed | method | context settings | sha256 (first 12) |"; say "|---|---|---|---|---|---|---|"
for i in "${!TASKS[@]}"; do
    say "| $((i + 1)) | ${NAMES[$i]} | ${SOURCES[$i]} | ${SEEDS[$i]} | ${METHODS[$i]} | \`${ENVSETS[$i]}\` | \`$(sha256sum "${TASKS[$i]}" | cut -c1-12)\` |"
done

code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 https://openrouter.ai/api/v1/models || true)
say ""; say "- OpenRouter reachability (\`GET /api/v1/models\`, no key): HTTP $code"
# Same key check as integration_episode.sh (31d1f14), done before MineLLM's ~5 min load.
# GET /api/v1/key is free. The key is read from the environment inside Python, so it never
# appears on a command line. OpenRouter answers a value that does not start with "sk-"
# (stray quotes, leading space, "OPENAI_API_KEY=...", a placeholder) with the misleading
# 401 "Missing Authentication header".
keycheck=$(python3 -I - <<'PY' 2>&1
import json, os, urllib.error, urllib.request
k = os.environ.get("OPENAI_API_KEY", "")
if k != k.strip() or k.strip()[:1] in "'\"":
    print("FAIL key has surrounding whitespace or quotes; export the bare sk-or-... value")
    raise SystemExit
if not k.startswith("sk-or-"):
    print("FAIL key does not start with sk-or- (prefix %r); OpenRouter needs an OpenRouter key" % k[:3])
    raise SystemExit
req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + k})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print("OK HTTP %d" % r.status)
except urllib.error.HTTPError as e:
    print("FAIL HTTP %d %s" % (e.code, e.read()[:200].decode("utf-8", "replace")))
except Exception as e:
    print("WARN could not reach OpenRouter: %r" % e)
PY
)
say "- OpenRouter key check (\`GET /api/v1/key\`): $keycheck"
case "$keycheck" in FAIL*) fail "OpenRouter rejected OPENAI_API_KEY: $keycheck" ;; esac
[ "$code" = "200" ] || fail "cannot reach openrouter.ai from $(node_name) (HTTP $code)"

say "- Config: \`$BASE_CONFIG\` + eval.max_steps=$MAX_STEPS + context settings, one file per episode in \`$CONFIG_DIR/\`"

# ------------------------------------------------------------------ MineLLM (once)
# shellcheck source=slurm/minellm_server.sh
source "$MP5_ROOT/slurm/minellm_server.sh"
say ""; say "## MineLLM ($MINELLM_MODE)"; say ""
MEM_BEFORE=$(mem_avail_gb)
if [ "$MINELLM_MODE" = "real" ]; then
    command -v nvidia-smi >/dev/null && say "- GPU: \`$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1)\`"
    minellm_start      || fail "minellm_start failed (see job stderr)"
    minellm_wait_ready || { say '```'; tail -n 40 "$MINELLM_LOG" | redact >> "$SUMMARY"; say '```'; fail "MineLLM did not become ready"; }
    say "- Ready after **${MINELLM_READY_SECONDS} s**; GPU memory: \`$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>&1)\`"
    grep -q "Loading delta checkpoint" "$MINELLM_LOG" && say "- Log confirms the MineLLM delta checkpoint was loaded."
    delta_used=${MINELLM_DELTA:-$MINELLM_SRC/../ckpt/Mine_52k_Vicuna_13b_v1.5_epoch_3_mlp2x_gelu/pytorch_model.pt}
    say "- MineLLM delta: \`$delta_used\` ($( [ -n "${MINELLM_DELTA:-}" ] && echo "MINELLM_DELTA" || echo "server default"), sha256 $(sha256sum "$delta_used" 2>/dev/null | cut -c1-12))"
    grep -q "while .* not found" "$MINELLM_LOG" && say "- **WARNING: delta checkpoint not found; server is plain Vicuna.**"
elif [ "$MINELLM_MODE" = "fake" ]; then
    MINELLM_LOG="$MINELLM_LOG_DIR/fake_minellm_${JOB}.log"
    _MINELLM_T0=$(date +%s)
    PYTHONUNBUFFERED=1 setsid nohup python3 "$MP5_ROOT/tools/fake_minellm_server.py" \
        --save-dir "$RUN_DIR/fake_minellm_frames" > "$MINELLM_LOG" 2> "$RUN_DIR/fake_minellm_stderr.log" < /dev/null &
    MINELLM_PID=$!
    minellm_wait_ready || { say '```'; tail -n 40 "$RUN_DIR/fake_minellm_stderr.log" >> "$SUMMARY"; say '```'; fail "fake MineLLM did not start"; }
    say "- Fake server (\`tools/fake_minellm_server.py\`) ready after ${MINELLM_READY_SECONDS} s; fixed answer to every question."
else
    fail "MINELLM_MODE must be real or fake, got '$MINELLM_MODE'"
fi
say "- URL: $MINELLM_URL"

if [ "$CAPTION_PREFLIGHT" = 1 ]; then
    log "caption pre-check on $PREFLIGHT_IMAGES"
    say ""
    if python3 -I "$MP5_ROOT/tools/caption_preflight.py" "$PREFLIGHT_IMAGES" --url "$MINELLM_URL" \
           > "$RUN_DIR/caption_preflight.md" 2>&1; then
        cat "$RUN_DIR/caption_preflight.md" >> "$SUMMARY"
    else
        cat "$RUN_DIR/caption_preflight.md" >> "$SUMMARY"
        say "- **WARNING: caption pre-check had failed requests; episodes still run.**"
    fi
    say ""
fi

prev=$(mem_avail_gb); settled=0
for _ in $(seq 1 15); do
    sleep 20; cur=$(mem_avail_gb)
    if awk -v a="$prev" -v b="$cur" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d<0.5)}'; then settled=1; break; fi
    prev=$cur
done
say "- Host MemAvailable: ${MEM_BEFORE} GB before MineLLM, $(mem_avail_gb) GB before the first episode (settled: $([ $settled = 1 ] && echo yes || echo 'no, 5 min limit'))"

# ------------------------------------------------------------------ private Gradle home
# Every episode runs ./gradlew runClient; jobs sharing one GRADLE_USER_HOME time out on its
# file-hash lock (60690). Copy the shared home once (tar stream, ~30 s; the daemon registry
# is left out) and point every episode of this job at the copy.
if [ -z "$JOB_GRADLE_HOME" ]; then
    tmp_free=$(df -Pk /tmp 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
    if [ "${tmp_free:-0}" -ge 2 ]; then JOB_GRADLE_HOME=/tmp/mp5_gradle_$JOB; else JOB_GRADLE_HOME=$RUN_DIR/gradle_home; fi
    GRADLE_COPY_OWNED=1
fi
t0=$(date +%s)
# org.gradle.daemon=false: without it every episode leaves a Gradle daemon behind (MineDojo
# runs ./gradlew runClient), and reap_episode waits 60 s for it and then kills it.
if mkdir -p "$JOB_GRADLE_HOME" && tar -C "$GRADLE_SRC" -cf - --exclude=./daemon . | tar -C "$JOB_GRADLE_HOME" -xf - \
   && printf 'org.gradle.daemon=false\n' >> "$JOB_GRADLE_HOME/gradle.properties"; then
    say "- Gradle home: private copy of \`$GRADLE_SRC\` in \`$JOB_GRADLE_HOME\` ($(du -sh "$JOB_GRADLE_HOME" | cut -f1), $(( $(date +%s) - t0 )) s)"
else
    fail "could not copy the Gradle home $GRADLE_SRC to $JOB_GRADLE_HOME"
fi

# ------------------------------------------------------------------ episodes
say ""; say "## Episode log"; say ""
for i in "${!TASKS[@]}"; do
    task=${TASKS[$i]} seed=${SEEDS[$i]} name=${NAMES[$i]} src=${SOURCES[$i]} method=${METHODS[$i]} cfg=${CONFIGS[$i]}
    ep_root=$RUN_DIR/episodes/$name
    out_dir=$ep_root/$seed
    events=$ep_root/${seed}.events.jsonl
    stdout_log=$ep_root/${seed}.agent_stdout.log
    mkdir -p "$ep_root"
    remaining=$(( DEADLINE - $(date +%s) - END_RESERVE ))
    if [ "$STOP_REQUESTED" = 1 ]; then
        row "$i" not_run "" "" "" ""
        say "- $((i + 1)). $name seed $seed: **not run** (MineLLM stopped earlier)"
        NEXT=$((i + 1)); continue
    fi
    if [ "$remaining" -lt "$MIN_EPISODE_TIME" ]; then
        row "$i" skipped_no_time "" "" "" ""
        say "- $((i + 1)). $name seed $seed: **skipped** (${remaining}s left before the ${END_RESERVE}s reserve)"
        NEXT=$((i + 1)); continue
    fi
    if [ -n "$EPISODE_TIMEOUT" ]; then ep_timeout=$EPISODE_TIMEOUT
    elif [ "$method" = caption ]; then ep_timeout=$EPISODE_TIMEOUT_CAPTION
    else ep_timeout=$EPISODE_TIMEOUT_ACTIVE; fi
    [ "$remaining" -lt "$ep_timeout" ] && ep_timeout=$remaining
    log "episode $((i + 1))/${#TASKS[@]}: $name seed $seed (timeout ${ep_timeout}s)"
    game_pids > "$RUN_DIR/.game_pids_before"
    t0=$(date +%s)
    # Fresh MineDojo per episode (run_agent.py builds and closes its own env). Background +
    # wait so a TERM to this script is handled while the episode runs. No --cleanenv: the key
    # reaches the container through the inherited environment, never on a command line.
    timeout --signal=TERM --kill-after=60 "$ep_timeout" \
      singularity exec --bind /scratch "$SIF" bash -c '
        source "$1" || exit 90
        export MP5="$2" PYTHONPATH="$2" ANONYMIZED_TELEMETRY=False
        [ -n "$9" ] && export GRADLE_USER_HOME="$9"
        cd "$2/MP5_agent/agent" || exit 91
        exec xvfb-run -a python run_agent.py --config "$3" --task "$4" --seed "$5" --out_dir "$6" \
          --mllm_url "$7" --answer_model mllm --answer_method "$8"
      ' _ "$ENV_FILE" "$MP5_ROOT" "$cfg" "$task" "$seed" "$out_dir" "$MINELLM_URL" "$method" "$JOB_GRADLE_HOME" \
      > "$stdout_log" 2>&1 < /dev/null &
    EP_PID=$!
    wait "$EP_PID"; rc=$?
    EP_PID=""
    wall=$(( $(date +%s) - t0 ))
    status=done; [ "$rc" = 124 ] && status=agent_timeout
    row "$i" "$status" "$rc" "$wall" "$events" "$stdout_log"
    NEXT=$((i + 1))
    outcome=$(python3 -I -c '
import json,sys
o="no episode_end"
try:
    for l in open(sys.argv[1]):
        r=json.loads(l)
        if r.get("event")=="episode_end": o="outcome=%s success=%s steps=%s" % (r.get("outcome"), r.get("success"), r.get("steps"))
except OSError: pass
print(o)' "$events" 2>/dev/null)
    reaped=$(reap_episode "$RUN_DIR/.game_pids_before")
    say "- $((i + 1)). $name seed $seed: agent rc $rc, ${wall}s, $outcome$([ "$status" = agent_timeout ] && echo ' (**killed by episode timeout**)'); game processes: $reaped"
    if [ "$MINELLM_MODE" = real ] && ! kill -0 "$MINELLM_PID" 2>/dev/null; then
        say "  - **MineLLM server is no longer running; remaining episodes are not started.**"
        STOP_REQUESTED=1
    fi
done
[ "$MINELLM_MODE" = real ] && say "- GPU memory after episodes: \`$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>&1)\`"

STATUS="COMPLETED (see the results table)"
exit 0
