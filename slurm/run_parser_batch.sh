#!/bin/bash
# Run B's Parser (tools/parse_task.py) once per goal and write a report. No game, no GPU.
# Each goal makes 1-2 paid OpenRouter chat requests (generation + at most one repair).
# The default goal list is every output item in the knowledge file, one recipe batch each
# (output_count: planks, stick, bowl x4, iron door x3, the rest x1). 26 goals as of 6cee72d,
# so at most 52 requests.
#
#   bash ~/MP5_plus/slurm/run_parser_batch.sh               # all knowledge items, one batch each
#   bash ~/MP5_plus/slurm/run_parser_batch.sh goals.txt     # "<quantity> <item name>" per line
#
# Goals are item names as in the knowledge "output_item" (e.g. "log", not "wood"). In a
# goals file, # starts a comment and blank lines are ignored. Each goal is run as "Starting
# with an empty inventory, obtain <quantity> <item>." with an empty initial inventory.
#
# Run on a host shell (not the OOD container) where OPENAI_API_KEY is exported. The key is
# only read from the environment and never printed. Takes a few minutes. It can also run as
# a CPU job, which keeps the key out of an idle interactive session:
#   env -u SBATCH_ACCOUNT -u SBATCH_PARTITION sbatch -A <account> -p n2c48m24 --mem=8G \
#     --time=01:00:00 -o /scratch/wz2999/logs/parser_batch_%j.out --wrap "bash ~/MP5_plus/slurm/run_parser_batch.sh"
#
# Output: $BATCH_DIR (default /scratch/wz2999/integration_test/parser_batch_<date_time>/):
#   <slug>/            tools/parse_task.py output for one goal (generated_task.json if runnable)
#   <slug>.log         its console output (keys masked)
#   goals.tsv, meta.json
#   report.md, report.csv     from tools/parser_batch_report.py
#   runnable_tasks.txt        "<task.json> 10001" lines, a starting TASK_LIST
#
# Variables: CONFIG (default configs/openrouter.yaml; models.parser is used if present, else
# models.planner), MP5_ROOT, SIF, ENV_FILE (its MP5 is ignored), KNOWLEDGE, OUT_ROOT, BATCH_DIR,
# GOAL_TIMEOUT (seconds per goal, default 300).
set -uo pipefail

MP5_ROOT=${MP5_ROOT:-$HOME/MP5_plus}
SIF=${SIF:-/scratch/wz2999/archive/minedojo.sif}
ENV_FILE=${ENV_FILE:-/scratch/wz2999/mp5_env.sh}
KNOWLEDGE=${KNOWLEDGE:-$MP5_ROOT/MP5_agent/agent/knowledge/process.json}
CONFIG=${CONFIG:-$MP5_ROOT/configs/openrouter.yaml}
OUT_ROOT=${OUT_ROOT:-/scratch/wz2999/integration_test}
BATCH_DIR=${BATCH_DIR:-$OUT_ROOT/parser_batch_$(date +%Y%m%d_%H%M%S)}
GOAL_TIMEOUT=${GOAL_TIMEOUT:-300}
GOALS_FILE=${1:-}

die() { echo "ERROR: $*" >&2; exit 2; }
redact() { sed -E 's/(sk-[A-Za-z0-9_-]{4})[A-Za-z0-9_-]{8,}/\1<redacted>/g; s/(Bearer )[A-Za-z0-9._-]+/\1<redacted>/g'; }

# ------------------------------------------------------------------ checks
[ -n "${OPENAI_API_KEY:-}" ] || die "OPENAI_API_KEY is not set in this shell (value not shown)."
for f in "$SIF" "$ENV_FILE" "$KNOWLEDGE" "$CONFIG" "$MP5_ROOT/tools/parse_task.py" "$MP5_ROOT/tools/parser_batch_report.py"; do
    [ -r "$f" ] || die "missing or unreadable: $f"
done
[ -z "$GOALS_FILE" ] || [ -r "$GOALS_FILE" ] || die "goals file not readable: $GOALS_FILE"
command -v singularity >/dev/null || die "singularity not found; run this on a host shell, not inside the OOD container."
[ -e "$BATCH_DIR" ] && die "$BATCH_DIR already exists."

# Same key check as slurm/integration_episode.sh: the key is read inside Python, never on a
# command line. GET /api/v1/key is free.
keycheck=$(python3 -I - <<'PY' 2>&1
import os, urllib.error, urllib.request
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
echo "OpenRouter key check: $keycheck"
case "$keycheck" in FAIL*) die "OpenRouter rejected OPENAI_API_KEY" ;; esac

# ------------------------------------------------------------------ goal list
mkdir -p "$BATCH_DIR" || die "cannot create $BATCH_DIR"
GOALS_TSV=$BATCH_DIR/goals.tsv
python3 -I - "$KNOWLEDGE" "$GOALS_FILE" > "$BATCH_DIR/goals.raw" <<'PY' || die "could not build the goal list (see above)"
import json, re, sys
records = json.load(open(sys.argv[1]))["records"]
items = [r["output_item"] for r in records.values()]
goals = []
if sys.argv[2]:
    for n, raw in enumerate(open(sys.argv[2]), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"(\d+)\s+(.+)", line)
        if not m or int(m.group(1)) < 1:
            sys.exit(f"goals file line {n}: expected '<quantity> <item name>', got {raw.strip()!r}")
        item = " ".join(m.group(2).split())
        if item not in items:
            print(f"note: line {n}: {item!r} is not an output_item in the knowledge file; the Parser will report needs_knowledge", file=sys.stderr)
        goals.append((int(m.group(1)), item))
else:
    # One recipe batch: a smaller goal (e.g. 1 planks) can never match the final subgoal (x4).
    goals = [(r.get("output_count", 1), r["output_item"]) for r in records.values()]
for q, i in goals:
    print(f"{q}\t{i}")
PY
role=planner; grep -q '^  parser:' "$CONFIG" && role=parser
model=$(sed -n "/^  $role:/,/model_name/p" "$CONFIG" | sed -n 's/.*model_name:[[:space:]]*//p' | head -1)
python3 -I - "$BATCH_DIR/meta.json" "$KNOWLEDGE" "$(sha256sum "$KNOWLEDGE" | cut -d' ' -f1)" \
    "$(git -C "$MP5_ROOT" rev-parse --short HEAD 2>/dev/null) on $(git -C "$MP5_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)" \
    "${model:-unknown} ($role in $CONFIG)" <<'PY'
import json, sys
json.dump({"knowledge": sys.argv[2], "knowledge_sha256": sys.argv[3], "repo_commit": sys.argv[4], "model": sys.argv[5]},
          open(sys.argv[1], "w"), indent=2)
PY
[ -n "$GOALS_FILE" ] && cp "$GOALS_FILE" "$BATCH_DIR/goals_input.txt"
n_goals=$(wc -l < "$BATCH_DIR/goals.raw")
[ "$n_goals" -gt 0 ] || die "no goals"
echo "Parser batch: $n_goals goals -> $BATCH_DIR"
echo "Knowledge: $KNOWLEDGE; repo $(git -C "$MP5_ROOT" rev-parse --short HEAD 2>/dev/null); model ${model:-?} ($role in $CONFIG)"

# ------------------------------------------------------------------ run
printf 'slug\titem\tquantity\trc\n' > "$GOALS_TSV"
i=0
while IFS=$'\t' read -r qty item; do
    i=$((i + 1))
    slug=$(echo "$item" | tr ' ' '_' | tr -cd 'A-Za-z0-9_-')
    [ "$qty" != 1 ] && slug="${slug}_x${qty}"
    out=$BATCH_DIR/$slug
    goals_json=$(python3 -I -c 'import json,sys; print(json.dumps({sys.argv[2]: int(sys.argv[1])}))' "$qty" "$item")
    request="Starting with an empty inventory, obtain $qty $item."
    t0=$(date +%s)
    # No --cleanenv: OPENAI_API_KEY reaches the container through the inherited environment.
    timeout --signal=TERM --kill-after=30 "$GOAL_TIMEOUT" \
      singularity exec --bind /scratch "$SIF" bash -c '
        source "$1" || exit 90
        export MP5="$2" PYTHONPATH="$2" ANONYMIZED_TELEMETRY=False
        cd "$2" || exit 91
        exec python tools/parse_task.py --out "$3" --request "$4" --goals "$5" --knowledge "$6" --config "$7"
      ' _ "$ENV_FILE" "$MP5_ROOT" "$out" "$request" "$goals_json" "$KNOWLEDGE" "$CONFIG" < /dev/null 2>&1 \
      | redact > "$out.log"
    rc=${PIPESTATUS[0]}
    printf '%s\t%s\t%s\t%s\n' "$slug" "$item" "$qty" "$rc" >> "$GOALS_TSV"
    if [ -s "$out/process/generated_task.json" ]; then st=runnable
    elif [ -f "$out/validation.json" ]; then st=$(python3 -I -c 'import json,sys; v=json.load(open(sys.argv[1])); print(v.get("status") or ("passed" if v.get("passed") else "failed"))' "$out/validation.json" 2>/dev/null)
    else st="error rc=$rc"; fi
    printf '[%2d/%d] %-18s x%-3s %-22s %3ss\n' "$i" "$n_goals" "$item" "$qty" "$st" "$(( $(date +%s) - t0 ))"
done < "$BATCH_DIR/goals.raw"

python3 -I "$MP5_ROOT/tools/parser_batch_report.py" "$BATCH_DIR" > "$BATCH_DIR/report.md" 2>&1 \
    || echo "WARNING: tools/parser_batch_report.py failed; see $BATCH_DIR/report.md"
echo
sed -n '1,8p' "$BATCH_DIR/report.md"
echo
echo "Report: $BATCH_DIR/report.md"
echo "Runnable task list: $BATCH_DIR/runnable_tasks.txt"
