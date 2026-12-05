#!/usr/bin/env python3
"""Build RUN_DIR/judge.html: one card per Table 3 (creative) episode for human judging.

    python3 tools/context_judge_page.py RUN_DIR [--profiles configs/context_tasks.json] [--link]

Each card shows the task description and context settings, the frame perception accepted
(the last "find_success" event), the automatic pre-check (tools/context_checks.py), the last
perception questions and answers, and pass / fail / unclear buttons with a note field.
Choices are kept in the browser's localStorage; "Download CSV" saves
run_id, task, method, biome, seed, auto, human, note. Frames are embedded as base64 so the
file can be copied anywhere; with --link they are referenced by relative path instead
(open the page from RUN_DIR). Standard library only; the page has no external resources.
"""
import base64
import csv
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from context_checks import check_episode, load_profiles, read_events  # noqa: E402


def esc(x):
    return html.escape("" if x is None else str(x))


def main():
    args = sys.argv[1:]
    prof = None
    if "--profiles" in args:
        i = args.index("--profiles")
        prof = args[i + 1]
        del args[i:i + 2]
    link = "--link" in args
    args = [a for a in args if a != "--link"]
    if len(args) != 1:
        sys.exit("usage: python3 tools/context_judge_page.py RUN_DIR [--profiles FILE] [--link]")
    run = Path(args[0])
    profiles = load_profiles(prof)
    rows = list(csv.DictReader((run / "episodes.tsv").open(newline=""), delimiter="\t"))
    cards = []
    for m in rows:
        task_path = m.get("task_path", "")
        if "creative" not in Path(task_path).parts:
            continue
        tid = Path(task_path).stem
        try:
            desc = json.loads(Path(task_path).read_text())[0].get("description", "")
        except (OSError, ValueError, IndexError):
            desc = ""
        ev = read_events(m.get("events_path") or "")
        c = check_episode(ev, tid, profiles)
        key = f"{m.get('task_name')}|{m.get('seed')}"
        img = ""
        frame = c.get("frame")
        if frame and Path(frame).is_file():
            if link:
                try:
                    src = Path(frame).relative_to(run).as_posix()
                except ValueError:
                    src = Path(frame).as_posix()
            else:
                src = "data:image/jpeg;base64," + base64.b64encode(Path(frame).read_bytes()).decode()
            img = f'<img src="{esc(src)}" alt="frame accepted by perception">'
        else:
            img = '<div class="noimg">No accepted frame (the agent never finished find).</div>'
        percs = [e for e in ev if e.get("event") == "perception_call"][-4:]
        qa = "".join(f"<li><b>Q</b> {esc(e.get('question'))}<br><b>A</b> {esc(e.get('answer'))}</li>" for e in percs)
        checks = "".join(
            f"<span class='chk {'' if v is None else ('ok' if v else 'no')}'>{esc(k)}: {'?' if v is None else ('yes' if v else 'no')}</span>"
            for k, v in c["checks"].items())
        obs = c.get("observed") or {}
        cards.append(f"""
<section class="card" data-key="{esc(key)}" data-task="{esc(tid)}" data-method="{esc(m.get('method'))}"
 data-biome="{esc(m.get('biome'))}" data-seed="{esc(m.get('seed'))}" data-auto="{esc(c['auto'])}">
 <header><h2>{esc(tid)} <small>{esc(m.get('method'))} · {esc(m.get('biome') or 'fixed biome')} · seed {esc(m.get('seed'))}</small></h2>
  <span class="auto {esc(c['auto'])}">auto: {esc(c['auto'])}</span></header>
 <p class="desc">{esc(desc)}</p>
 <div class="grid"><div class="frame">{img}</div>
 <div class="info">
  <p>Outcome <b>{esc(c.get('outcome'))}</b>, {esc(c.get('steps'))} steps, found at step {esc(c.get('step_at_find'))}, {esc(c.get('perception_calls'))} perception calls.</p>
  <p class="checks">{checks or '<i>no automatic checks</i>'}</p>
  <p class="obs">Observed: biome {esc(obs.get('biome'))}, sun_brightness {esc(obs.get('sun_brightness'))}, raining {esc(obs.get('is_raining'))};
   entities {esc(obs.get('lidar_entities'))}</p>
  <p class="settings">Settings: <code>{esc(m.get('env'))}</code></p>
  <details><summary>Last perception Q&amp;A</summary><ul>{qa or '<li>none</li>'}</ul></details>
  <div class="judge" role="radiogroup" aria-label="Human verdict">
   <button data-v="pass">Pass</button><button data-v="fail">Fail</button><button data-v="unclear">Unclear</button>
  </div>
  <textarea placeholder="Note (what is wrong or uncertain)"></textarea>
 </div></div>
</section>""")
    run_id = run.name
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Context task judging</title>
<style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--ok:#1f7a3f;--no:#b3261e;--sel:#24508f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ecebe6;--mut:#a3a29c;--card:#201f1d;--line:#34332f;--ok:#5cc187;--no:#f08a80;--sel:#8db4ef}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:16px}}
.bar{{position:sticky;top:0;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);display:flex;gap:12px;flex-wrap:wrap;align-items:center;z-index:1}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0}}
.card header{{display:flex;justify-content:space-between;gap:8px;align-items:baseline;flex-wrap:wrap}}
h1{{font-size:20px;margin:8px 0}} h2{{font-size:17px;margin:0}} small{{color:var(--mut);font-weight:400}}
.desc{{margin:6px 0 10px;font-weight:600}}
.grid{{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px}}
@media (max-width:760px){{.grid{{grid-template-columns:1fr}}}}
.frame img{{width:100%;border-radius:6px;display:block}} .noimg{{padding:40px 10px;text-align:center;color:var(--mut);border:1px dashed var(--line);border-radius:6px}}
.chk{{display:inline-block;margin:0 6px 4px 0;padding:1px 8px;border-radius:99px;border:1px solid var(--line);font-size:13px}}
.chk.ok{{color:var(--ok);border-color:var(--ok)}} .chk.no{{color:var(--no);border-color:var(--no)}}
.auto{{font-size:13px;color:var(--mut)}} .auto.pass{{color:var(--ok)}} .auto.fail{{color:var(--no)}}
.obs,.settings{{color:var(--mut);font-size:13px;word-break:break-word}}
.judge{{display:flex;gap:8px;margin:10px 0 6px}}
button{{font:inherit;padding:6px 14px;border-radius:6px;border:1px solid var(--line);background:transparent;color:var(--fg);cursor:pointer}}
button.on{{border-color:var(--sel);color:var(--sel);font-weight:600}}
textarea{{width:100%;box-sizing:border-box;min-height:48px;font:inherit;background:transparent;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px}}
ul{{padding-left:18px}} code{{font-size:12px}}
</style></head><body><main>
<h1>Context task judging — {esc(run_id)}</h1>
<p>Judge each episode from the frame perception accepted: the target must be visible and every condition in the task description must hold. Automatic checks use the game state at that moment and are a hint only.</p>
<div class="bar"><span id="count"></span><button id="csv">Download CSV</button>
<label><input type="checkbox" id="todo"> Only unjudged</label></div>
{''.join(cards) or '<p>No creative episodes in this run.</p>'}
</main><script>
const RUN={json.dumps(run_id)}, KEY="judge:"+RUN;
let st={{}}; try{{st=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{st={{}}}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(st))}}catch(e){{}}; count()}}
function count(){{const cs=[...document.querySelectorAll(".card")];const d=cs.filter(c=>st[c.dataset.key]&&st[c.dataset.key].v).length;
 document.getElementById("count").textContent=d+" of "+cs.length+" judged";
 const only=document.getElementById("todo").checked; cs.forEach(c=>c.hidden=only&&!!(st[c.dataset.key]&&st[c.dataset.key].v))}}
document.querySelectorAll(".card").forEach(c=>{{const k=c.dataset.key,s=st[k]||{{}};
 c.querySelectorAll(".judge button").forEach(b=>{{if(s.v===b.dataset.v)b.classList.add("on");
  b.onclick=()=>{{st[k]=Object.assign(st[k]||{{}},{{v:b.dataset.v}});c.querySelectorAll(".judge button").forEach(x=>x.classList.toggle("on",x===b));save()}}}});
 const t=c.querySelector("textarea");t.value=s.note||"";t.oninput=()=>{{st[k]=Object.assign(st[k]||{{}},{{note:t.value}});save()}}}});
document.getElementById("todo").onchange=count;
document.getElementById("csv").onclick=()=>{{const q=x=>'"'+String(x??"").replace(/"/g,'""')+'"';
 const lines=[["run","task","method","biome","seed","auto","human","note"].join(",")];
 document.querySelectorAll(".card").forEach(c=>{{const s=st[c.dataset.key]||{{}};
  lines.push([RUN,c.dataset.task,c.dataset.method,c.dataset.biome,c.dataset.seed,c.dataset.auto,s.v||"",s.note||""].map(q).join(","))}});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\\n")],{{type:"text/csv"}}));
 a.download="judgements_"+RUN+".csv";a.click()}};
count();
</script></body></html>"""
    (run / "judge.html").write_text(page)
    print(f"wrote {run / 'judge.html'} ({len(cards)} creative episodes)")


if __name__ == "__main__":
    main()
