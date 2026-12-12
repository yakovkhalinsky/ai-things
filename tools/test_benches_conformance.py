#!/usr/bin/env python3
"""Conformance tests for model-bench and decision-bench (tools/BENCHES.md).

Stdlib only, no real models and no network beyond a mock Ollama on
127.0.0.1:  python3 tools/test_benches_conformance.py
Exits 0 only if both tools keep the shared contract.
"""
import csv, importlib.util, json, re, os, shutil, socket, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO=Path(__file__).resolve().parent.parent; PW="mockpw123"  # dummy, asserted absent from outputs
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
DT=load("dtasks",REPO/"tools/decision-bench/tasks.py")
MT=load("mtasks",REPO/"tools/model-bench/tasks.py")
COUNTS={}; VERSION_MODE=["ok"]; PROMPTS=[]

def decision_answers(task, questions):
 out={}
 for n,q in questions.items():
  full=task["questions"][n] if task else q; ans=full.get("answer")
  if q["type"]=="choice":
   labels=list(q["criteria"]); ans=ans if ans in labels else labels[0]
   out[n]={"type":"choice","choice":ans,"probabilities":{x:1.0 if x==ans else 0.0 for x in labels}}
  elif q["type"]=="noul": out[n]={"type":"noul","noul":1.0 if ans else 0.0}
  else:
   levels=q["criteria"]; ans=ans if ans in levels else levels[0]; i=levels.index(ans)
   out[n]={"type":"score","score":float(i),"legend":{str(j):x for j,x in enumerate(levels)},
           "probabilities":{str(j):1.0 if j==i else 0.0 for j in range(len(levels))}}
 return out

class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def sendb(self,code,body,ctype="application/json"):
  b=body if isinstance(body,bytes) else body.encode(); self.send_response(code)
  self.send_header("Content-Type",ctype); self.send_header("Content-Length",str(len(b))); self.end_headers(); self.wfile.write(b)
 def js(self,code,obj): self.sendb(code,json.dumps(obj))
 def do_GET(self):
  if self.path=="/api/version":
   if VERSION_MODE[0]=="401": return self.js(401,{"error":"no"})
   if VERSION_MODE[0]=="404": return self.js(404,{"error":"no version"})
   return self.js(200,{"version":"mock-1"})
  if self.path=="/api/tags":
   names=["good","error-model","fast-error","llm-good"]
   return self.js(200,{"models":[{"name":n,"digest":f"digest-{n}","size":1000000000,"details":{"parameter_size":"1B"}} for n in names]})
  if self.path=="/api/ps": return self.js(200,{"models":[{"name":"good","size":1000,"size_vram":1000}]})
  return self.js(404,{})
 def do_POST(self):
  data=json.loads(self.rfile.read(int(self.headers.get("Content-Length",0))) or b"{}")
  model=data.get("model")
  if self.path=="/api/show":
   if model=="good": return self.js(500,{"error":"show unavailable"})
   return self.js(200,{"details":{"family":"mock","parameter_size":"1B","quantization_level":"Q4","format":"gguf"},"model_info":{"general.architecture":"mock","mock.context_length":4096},"capabilities":[],"license":"MIT"})
  if self.path=="/v1/systemone":
   COUNTS[model]=COUNTS.get(model,0)+1
   if model=="fast-error" and COUNTS[model]>2:
    return self.sendb(500,f"quality | exploded\n{PW}")
   if model=="error-model": return self.sendb(500,f"bad | pipe\n{PW}")
   if model=="good": time.sleep(.02)
   qs=data["questions"]; task=next((t for t in DT.TASKS if data["state"]==t["state"] or (isinstance(data["state"],str) and isinstance(t["state"],str) and data["state"].startswith(t["state"].rstrip()))),None)
   return self.js(200,{"answers":decision_answers(task,qs),"usage":{"input_tokens":10,"output_tokens":0}})
  if self.path=="/v1/chat/completions":
   prompt=data["messages"][0]["content"]; PROMPTS.append(prompt); content="{}"
   for t in DT.TASKS:
    state=t["state"] if isinstance(t["state"],str) else json.dumps(t["state"],indent=2)
    if state in prompt: content=json.dumps({n:q["answer"] for n,q in t["questions"].items()}); break
   return self.js(200,{"choices":[{"message":{"content":content},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5}})
  if self.path=="/api/generate":
   if data.get("keep_alive")==0 and "prompt" not in data: return self.js(200,{})
   if model=="error-model": return self.sendb(500,f"bad | pipe\n{PW}")
   prompt=data.get("prompt","")
   counters={"load_duration":100000000,"total_duration":1200000000,"prompt_eval_count":100,
    "prompt_eval_duration":100000000,"eval_count":50,"eval_duration":1000000000,"done_reason":"stop"}
   if data.get("stream"):
    lines=[{"response":"hello ","done":False},{"response":"world","done":True,**counters}]
    return self.sendb(200,"\n".join(json.dumps(x) for x in lines)+"\n","application/x-ndjson")
   text="hi there"
   for t in MT.TASKS:
    if prompt==t["prompt"]: text="garbage" if t["id"]=="json_basic" else t["reference"]; break
   return self.js(200,{"response":text,**counters})
  return self.js(404,{})

srv=ThreadingHTTPServer(("127.0.0.1",0),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
PORT=srv.server_address[1]; HOST=f"http://user:{PW}@127.0.0.1:{PORT}"
OUT=Path(tempfile.mkdtemp(prefix="bench-conformance-"))
checks=[]
def check(name,ok,detail=""):
 checks.append(ok); print(("ok  " if ok else "FAIL"),name,detail if not ok else "")
def run(tool,args,env=None):
 e={**os.environ,**(env or {})}; e.pop("OLLAMA_API_KEY",None)
 for k in list(e):
  if k.lower() in ("http_proxy","https_proxy","all_proxy"): e.pop(k)
 r=subprocess.run([sys.executable,str(REPO/f"tools/{tool}/bench.py"),*args],text=True,capture_output=True,env=e)
 return r
def latest(name):
 ds=sorted((OUT/name).glob("*")); assert ds,name; return ds[-1]
def results(name): return json.loads((latest(name)/"results.json").read_text())
def csv_rows(name):
 with (latest(name)/"report.csv").open(newline="") as fh: return list(csv.DictReader(fh))
def no_pw(name,r):
 files=[p for p in latest(name).rglob("*") if p.is_file()]
 return PW not in r.stdout+r.stderr and all(PW not in p.read_text(errors="replace") for p in files)

# invalid flags, both
bad=[["--speed-only","--quality-only"],["--repeats","0"],["--repeats","-1"],["--timeout","0"],
 ["--timeout","nan"],["--speed-cases","short,nope"],["--speed-cases",""],["--w-quality","-1"],
 ["--w-quality","0","--w-speed","0"],["--w-speed","inf"]]
for tool,extra in [("model-bench",["-m","good"]),("decision-bench",["-m","good","--host",HOST])]:
 codes=[run(tool,extra+b).returncode for b in bad]
 check(f"{tool} invalid common flags exit 2",codes==[2]*len(bad),str(codes))
codes=[run("model-bench",["-m","good",f,v]).returncode for f,v in
 [("--num-ctx","0"),("--num-predict","0"),("--temperature","-1"),("--temperature","nan")]]
check("model extra numeric flags exit 2",codes==[2]*4,str(codes))
check("decision llm max tokens exit 2",run("decision-bench",["-m","good","--llm-max-tokens","0"]).returncode==2)

# unreachable (closed port: bind then close)
sk=socket.socket(); sk.bind(("127.0.0.1",0)); closed=sk.getsockname()[1]; sk.close()
r=run("model-bench",["-m","good","--out",str(OUT/"m-down")],{"OLLAMA_HOST":f"http://user:{PW}@127.0.0.1:{closed}"})
check("model unreachable exit2 no report",r.returncode==2 and not (OUT/"m-down").exists() and PW not in r.stdout+r.stderr,r.stderr)
r=run("decision-bench",["-m","good","--host",f"http://user:{PW}@127.0.0.1:{closed}","--out",str(OUT/"d-down")])
check("decision unreachable exit2 no report",r.returncode==2 and not (OUT/"d-down").exists() and PW not in r.stdout+r.stderr,r.stderr)

# decision 401 / 404 preflight
VERSION_MODE[0]="401"
r=run("decision-bench",["-m","good","--host",HOST,"--out",str(OUT/"d-401")])
check("decision 401 exit2 no report",r.returncode==2 and not (OUT/"d-401").exists() and "authentication failed" in r.stderr,r.stderr)
VERSION_MODE[0]="404"
r=run("decision-bench",["-m","good","--host",HOST,"--quality-only","--no-consistency","--task",DT.TASKS[0]["id"],"--out",str(OUT/"d-404")])
check("decision 404 version proceeds exit0",r.returncode==0,r.stderr[-500:])
VERSION_MODE[0]="ok"

# model normal + error, quality-only
env={"OLLAMA_HOST":HOST}
r=run("model-bench",["-m","good","-m","error-model","--repeats","1","--speed-cases","short","--out",str(OUT/"m-normal")],env)
d=results("m-normal"); good=[x for x in d["results"] if x["model"]=="good"][0]
check("model reachable error row exit0",r.returncode==0 and any(x.get("error") for x in d["results"]),r.stderr[-500:])
check("model digest kept when show fails",good["meta"].get("digest")=="digest-good",str(good["meta"]))
check("model pipe escaped",(latest("m-normal")/"report.md").read_text().count("bad \\| pipe")>=1)
check("model password nowhere",no_pw("m-normal",r))
check("model redacted endpoint kept",d["run"]["endpoint"]==f"http://127.0.0.1:{PORT}" and d["run"]["ollama_env"]["OLLAMA_HOST"]==f"http://127.0.0.1:{PORT}")
r=run("model-bench",["-m","good","-m","llm-good","--quality-only","--out",str(OUT/"m-quality")],env)
g=results("m-quality")["results"][0]
check("model quality-only composite=quality (<1), two models",r.returncode==0 and g["composite"]==g["quality"]["score"]<1,str((g["composite"],g["quality"]["score"])))
r=run("model-bench",["-m","good","-m","llm-good","--repeats","1","--speed-cases","short","--task","json_basic","--out",str(OUT/"m-two")],env)
d=results("m-two")
check("model two-model composite present, ties pareto",r.returncode==0 and all(abs(x["composite"]-0.4)<1e-9 and x["pareto"] for x in d["results"]),str([(x["composite"],x["pareto"]) for x in d["results"]]))
rows=csv_rows("m-normal"); err=[x for x in rows if x["model"]=="error-model"][0]; one=[x for x in rows if x["model"]=="good"][0]
check("model single eligible n/a, CSV blanks+error+note",one["composite"]=="" and one["pareto"]=="" and "two eligible" in one["composite_note"] and "bad | pipe" in err["error"] and err["quality"]=="" and all(v!="-" for x in rows for v in x.values()),str(rows))

# decision fast error + normal full regression
COUNTS.clear()
r=run("decision-bench",["-m","good","-m","fast-error","--host",HOST,"--repeats","1","--speed-cases","short","--no-consistency","--task",DT.TASKS[0]["id"],"--out",str(OUT/"d-error")])
d=results("d-error"); good=[x for x in d["results"] if x["model"]=="good"][0]; err=[x for x in d["results"] if x["model"]=="fast-error"][0]
check("decision fast error row exit0, single eligible n/a",r.returncode==0 and err.get("error") and err["speed"]["latency_ms"]<good["speed"]["latency_ms"] and good["composite"] is None and good["pareto"] is None and "two eligible" in good["composite_note"] and "score n/a" in r.stdout,str((err.get("speed"),good.get("speed"),good.get("composite"))))
rows=csv_rows("d-error"); one=[x for x in rows if x["model"]=="good"][0]
check("decision CSV blanks+error+note",one["composite"]=="" and one["pareto"]=="" and "two eligible" in one["composite_note"] and any("quality | exploded" in x["error"] for x in rows) and all(v!="-" for x in rows for v in x.values()),str(rows))
check("decision pipe escaped","quality \\| exploded" in (latest("d-error")/"report.md").read_text())
check("decision password nowhere",no_pw("d-error",r))
check("decision reproduce redacted host kept",f"--host http://127.0.0.1:{PORT}" in (latest("d-error")/"report.md").read_text())

r=run("decision-bench",["-m","good","--llm","llm-good","--host",HOST,"--suite","full","--repeats","1","--out",str(OUT/"d-full")])
d=results("d-full")
for x in d["results"]:
 m=x["quality"]["metrics"]
 exp=(1.0,46,114,460,0) if x["type"]=="decision" else (1.0,46,114,920,230)
 got=(m["accuracy"],m["cases_correct"],m["questions"],m["input_tokens"],m["output_tokens"])
 check(f"decision full regression {x['type']}",r.returncode==0 and got==exp,str(got))
check("decision two-model composite present",all(x["composite"] is not None and x["pareto"] is not None for x in d["results"]),str([(x["composite"],x["pareto"]) for x in d["results"]]))
prob=d["results"][0]["quality"]["metrics"]["probability"]
check("decision full probability hand values",prob["brier"]==0 and prob["log_loss"]==0 and prob["ece"]==0 and prob["coverage_n"]==114,str(prob))
check("decision full password nowhere",no_pw("d-full",r))
check("LLM prompt exact keys, types separate, label only",bool(PROMPTS) and all('Question key: "' in x and "exactly these keys, no others:" in x and "the label only, never its description" in x and not re.search(r"(?m)^- \w+ \((choice|noul|score)\):",x) for x in PROMPTS if "Question key:" in x) and any('Label: "' in x for x in PROMPTS))

r=run("decision-bench",["-m","good","--llm","llm-good","--host",HOST,"--quality-only","--no-consistency","--out",str(OUT/"d-quality")])
g=results("d-quality")["results"][0]
# accuracy 1 here; <1 case is covered exactly in self-test
check("decision quality-only composite=accuracy",r.returncode==0 and g["composite"]==g["quality"]["metrics"]["accuracy"])

for tool in ("model-bench","decision-bench"):
 r=run(tool,["--self-test"])
 check(f"{tool} self-test incl. errored-composite/escaping/redaction",
       r.returncode==0 and "ok    composite excludes errored models" in r.stdout
       and "ok    md_table escapes pipes and newlines" in r.stdout)
 r=run(tool,["--list-tasks"])
 check(f"{tool} list-tasks",r.returncode==0 and "category" in r.stdout)

r=run("model-bench",["-m","good","--suite","full","--repeats","1","--out",str(OUT/"m-full")],env)
g=results("m-full")["results"][0]
check("model full mock metrics, single model n/a",r.returncode==0 and g["quality"]["score"]==30/31
      and g["speed"]["decode_tps"]==50.0 and g["composite"] is None and g["pareto"] is None,
      str((g["quality"]["score"],g["speed"]["decode_tps"],g["composite"])))
check("model full password nowhere",no_pw("m-full",r))
COMMON={"utc","host","python","platform","server_version","endpoint","ollama_env","argv","suite","suite_version","categories","tasks","task_ids","speed_cases","repeats","timeout","weights","warnings"}
for name in ("m-full","d-full"):
 d=results(name)
 check(f"{name} common results.json fields",COMMON <= set(d["run"]) and isinstance(d["results"],list)
       and not ({"ollama","url","labels","cases"} & set(d["run"])) and d["run"]["task_ids"]
       and all({"model","error","composite","pareto","composite_eligible","composite_note"} <= set(x) for x in d["results"]),
       str(sorted(d["run"])))
check("suite versions in results, report and CSV",
      results("d-full")["run"]["suite_version"]==DT.SUITE_VERSION==2
      and results("m-full")["run"]["suite_version"]==MT.SUITE_VERSION==2
      and "suite version 2" in (latest("d-full")/"report.md").read_text()
      and "suite version 2" in (latest("m-full")/"report.md").read_text()
      and all(r["suite_version"]=="2" for r in csv_rows("d-full"))
      and all(r["suite_version"]=="2" for r in csv_rows("m-full")))
if all(checks): shutil.rmtree(OUT,ignore_errors=True)
print(f"\n{sum(checks)}/{len(checks)} conformance checks passed")
sys.exit(0 if all(checks) else 1)
