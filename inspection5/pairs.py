"""Read sealed assembly/inspection ledgers and emit only a paired EN/KO CSV.

Both runs must already have passed their own independent audit. This second
check joins all attempts, including failures, without loading a model or scene
renderer. Different first RGB bytes are reported separately from scene equality.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from dynamic5.audit import check_values, need, sha
from inspection5 import spec
from inspection5.audit import compare_views

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ("easy", "hard")
MODELS = tuple(spec.MODELS)
TASKS = tuple(spec.TASKS)
TRAIN = tuple(spec.cases())
EVAL = tuple(spec.cases(True))
SEEDS = {t: tuple(s for task,s in EVAL if task==t) for t in TASKS}
KEYS = tuple((v,m,t,s) for v in WORLDS for m in MODELS for t,s in EVAL)
TRIAL_FIELDS = ("seed","level","success","reason","first_success_step","completion_s","ps",
                "table_offset_mm","sensor_error","obstacle_contact","trace_sha256","video_sha256")


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":"), allow_nan=False)


def _read(path, expected=None):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    need(expected is None or digest==expected, f"Changed after verification: {path}")
    return json.loads(data),digest


def _bank():
    texts = {t:[spec.PROMPTS[t], *(prefix+sentence for prefix in spec.PREFIXES
                                    for sentence in spec.PARAPHRASES[t])] for t in TASKS}
    return texts


@lru_cache(maxsize=2)
def _texts(language):
    """Read the other spec in a fresh interpreter without switching shared globals."""
    need(language in ("en","ko"),"Unknown language")
    if language==spec.LANGUAGE:
        texts = _bank()
    else:
        cmd = "from inspection5.pairs import _bank,_canonical; print(_canonical(_bank()))"
        proc = subprocess.run([sys.executable,"-B","-c",cmd], cwd=ROOT, check=True,
                              stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, timeout=30,
                              env=dict(os.environ,TELEPIX_LANG=language,CUDA_VISIBLE_DEVICES=""))
        texts = json.loads(proc.stdout)
    unique = {s for items in texts.values() for s in items}
    need(set(texts)==set(TASKS) and all(len(x)==21 for x in texts.values()) and len(unique)==105 and
         all(s.strip() and any("가"<=c<="힣" for c in s)==(language=="ko") for s in unique),
         "Incorrect language or missing instructions")
    return texts


def _plan():
    plan = {}
    for v,schedule in (("clean",TRAIN),("easy",EVAL),("hard",EVAL)):
        for task,seed in schedule:
            settings = spec.scene(task,seed,v=="hard")
            del settings["instruction"]
            plan[v,task,seed] = settings
    need(len(plan)==1275 and len(set(KEYS))==len(KEYS)==4000 and all(len(s)==100 for s in SEEDS.values()),
         "Invalid evaluation plan")
    need(not {s for t,s in TRAIN}.intersection(s for t,s in EVAL),"Evaluation seed in demonstrations")
    for task in TASKS:
        prompt_ids = Counter(plan["hard",task,s]["instruction_id"] for s in SEEDS[task])
        need(prompt_ids=={i:5 for i in range(1,21)}, f"Unbalanced hard prompts {task}")
    return plan


def _scene(row, layout, texts):
    task, seed = layout["task"],layout["seed"]
    need(all(row[k]==value for k,value in layout.items()),f"Scene mismatch {task}/{seed}")
    need(row["instruction"]==texts[task][layout["instruction_id"]],f"Wrong instruction {task}/{seed}")


def _stats(rows):
    wins = sum(r["success"] for r in rows)
    n = len(rows)
    first = sum(r["first_success_step"] is not None for r in rows)
    times = [r["completion_s"] for r in rows if r["success"]]
    return dict(n=n,successes=wins,failures=n-wins,sr=100*wins/n,
                reasons=dict(Counter(r["reason"] for r in rows)),first_successes=first,
                first_then_lost=first-wins,completion_s=math.fsum(times)/wins if wins else None,
                median_s=median(times) if times else None,
                ps=math.fsum(r["ps"] for r in rows)/n,
                contacts=sum(r["obstacle_contact"] for r in rows),timed=wins)


def _outcome(row, key):
    won, first, duration = row["success"],row["first_success_step"],row["completion_s"]
    need(type(won) is bool and type(row["obstacle_contact"]) is bool and
         (first is None or type(first) is int and 1<=first<=144) and
         math.isfinite(row["ps"]) and 0<=row["ps"]<=100, f"Malformed result {key}")
    need(won==(row["reason"]=="success")==(row["ps"]==100), f"Score disagrees with outcome {key}")
    need((won and first is not None and duration==first/20) or
         (not won and duration is None), f"Invalid completion time {key}")


def _run(base, language, plan, texts):
    protocol = f"telepix-inspection5-clean50-hard-{language}-v1"
    evidence, audit_hash = _read(base/"audit.json")
    check_values(evidence,dict(status="pass",language=language,protocol=protocol,matched_evaluation_pairs=500),base)
    check_values(evidence["split"],dict(training=250,validation=25,eval=500,overlap=0),"Split")
    need(evidence["stats"]==evidence["totals"] and set(evidence["variants"])==set(WORLDS),
         f"Audit totals or conditions {base}")
    if (base/"report_summary.json").exists():
        report,_ = _read(base/"report_summary.json")
        check_values(report,dict(audit_sha256=audit_hash,protocol=protocol,language=language,
                                  trial_count=4000,scene_count=1275),"Report receipts")
    source = evidence["source_sha256"]
    need(sha(base/"source/SHA256.json")==source, f"Collection source {base}")
    manifest = evidence["manifest_sha256"]
    demos,_ = _read(base/"clean/data/manifest.json",manifest)
    check_values(demos,dict(protocol=protocol,variant="clean",source_sha256=source,
                            hz=20,frames=144,per_task=55,training_per_task=50,validation_per_task=5,
                            counts={t:55 for t in TASKS},layout_randomization=["object_xy","target_xy"]),
                 "Demonstrations")
    rows = demos["episodes"]
    need(tuple((r["task"],r["seed"]) for r in rows)==TRAIN and not demos["rejected"],
         "Incomplete, duplicated or replaced demonstrations")
    need(Counter((r["task"],r["split"]) for r in rows)==
         {(t,k):n for t in TASKS for k,n in (("train",50),("val",5))},"Task split")
    for row in rows:
        task,seed = row["task"],row["seed"]
        _scene(row,plan["clean",task,seed],texts)
        check_values(row,dict(slot=seed,split=spec.split(seed),variant="clean",success=True),seed)
    entries, images, checkpoints, ledgers, training_sources = {}, {}, {}, {}, {}
    for v in WORLDS:
        checked = evidence["variants"][v]
        check_values(checked,dict(training_variant="clean",evaluation_variant=v,source_sha256=source,
                                  manifest_sha256=manifest),v)
        need(set(checked["models"])==set(checked["results"])==set(MODELS),f"Incomplete model set {v}")
        need(set(checked["ledger_sha256"])=={f"eval/{m}/{t}.json" for m in MODELS for t in TASKS},
             f"Incomplete ledger index {v}")
        panel = checked["panel_sha256"]
        need(sha(base/v/"eval/inputs.npz")==panel,f"Changed input panel {v}")
        resets,_ = _read(base/v/"eval/inputs.resets.json",checked["resets_sha256"])
        need(set(resets)=={str(s) for t,s in EVAL},f"Wrong reset panel {v}")
        combined = []
        for model in MODELS:
            model_info = checked["models"][model]
            checkpoint = model_info["checkpoint_sha256"]
            check_values(model_info,dict(model=model,abi=f"isaac5-inspection-{language}-v1",
                                         manifest_sha256=manifest,panel_sha256=panel),model)
            need(checkpoint==checkpoints.setdefault(model,checkpoint), f"Model changed across conditions {model}")
            training = model_info["source_sha256"]
            need(training==training_sources.setdefault(model,training), f"Training source changed {model}")
            need(set(checked["results"][model])==set(TASKS), f"Unexpected task set {model}")
            for task in TASKS:
                path = f"eval/{model}/{task}.json"
                ledger,stamp = _read(base/v/path,checked["ledger_sha256"][path])
                ledgers[v,model,task] = stamp
                check_values(ledger,dict(variant=v,model=model,task=task,source_sha256=source,
                                         training_variant="clean",evaluation_variant=v),path)
                check_values(ledger["policy"],dict(checkpoint_sha256=checkpoint,input_sha256=panel,source_sha256=training,
                             manifest_sha256=manifest,output_sha256=model_info["predictions_sha256"]),path)
                records = ledger["rows"]
                result = checked["results"][model][task]
                need(tuple(r["seed"] for r in records)==SEEDS[task] and len(result["rows"])==100,
                     f"Missing, duplicate or reordered rows {v}/{path}")
                for row, proof in zip(records,result["rows"],strict=True):
                    seed = row["seed"]
                    key = (v,model,task,seed)
                    _scene(row,plan[v,task,seed],texts)
                    check_values(row,dict(model=model,variant=v,evaluation_variant=v,training_variant="clean",
                                 input_sha256=panel,checkpoint_sha256=checkpoint,reset_sha256=resets[str(seed)],
                                 steps=144),key)
                    check_values(row,{field:proof[field] for field in TRIAL_FIELDS},key)
                    _outcome(row,key)
                    need(images.setdefault((v,task,seed),row["image_sha256"])==row["image_sha256"],
                         f"Initial image differs among models {key}")
                    if task in spec.CAMERA_TASKS:
                        compare_views(row["metrics"]["views"],proof["views"],key)
                        need(proof["captured_views"]==len(proof["views"]),f"Wrong inspection evidence {key}")
                    need(key not in entries,f"Repeated trial {key}")
                    entries[key] = row
                stats = _stats(records)
                check_values(result,stats,path)
                check_values(ledger,{k:stats[k] for k in ("n","successes","sr","ps")},path)
                combined.extend(records)
        check_values(checked["stats"],dict(**_stats(combined),scenes=500,evaluations=2000),v)
    need(tuple(entries)==KEYS,"Unexpected trial coverage")
    counts = _stats(list(entries.values()))
    check_values(evidence["stats"],dict(evaluations=4000,successes=counts["successes"],failures=counts["failures"],
                 timed=counts["timed"],demonstrations=275,training=250,validation=25,scenes=1000),base)
    need(sha(base/"audit.json")==audit_hash, f"Audit changed during comparison {base}")
    return dict(rows=entries, demos=rows, renderer=demos["renderer"], source=source, training=training_sources,
                audit=audit_hash, ledgers=ledgers)


def _join(en,ko):
    need(en["source"]==ko["source"] and en["renderer"]==ko["renderer"],"Physics/rendering pipeline differs")
    need(en["training"]==ko["training"],"Training source differs")
    for left,right in zip(en["demos"],ko["demos"],strict=True):
        need(all(left[k]==right[k] for k in ("task","seed","slot","split","reset_sha256","actions_sha256")),
             f"Demonstration reset or supervision differs {left['seed']}")
    pairs = []
    for k in KEYS:
        left,right = en["rows"][k],ko["rows"][k]
        need(left["instruction"]!=right["instruction"] and left["reset_sha256"]==right["reset_sha256"],
             f"Initial physics or language mismatch {k}")
        if k[2] in spec.CAMERA_TASKS:
            need(left["metrics"]["camera_xyz_m"]==right["metrics"]["camera_xyz_m"], f"Camera mismatch {k}")
        pairs.append((left,right))
    return pairs


def _csvrow(key,pair,en,ko,layout):
    a,b = pair
    v,m,t,s = key
    outcome = {(False,False):"both_failed",(False,True):"gain",(True,False):"loss",(True,True):"both_success"}
    both = a["success"] and b["success"]
    settings = _canonical(layout).encode()
    rig = a["lighting"]
    row = dict(variant=v,model=m,task=t,seed=s,level=a["level"],instruction_id=a["instruction_id"],
               en_instruction=a["instruction"],ko_instruction=b["instruction"],
               en_success=int(a["success"]),ko_success=int(b["success"]),en_ps=a["ps"],ko_ps=b["ps"],
               en_reason=a["reason"],ko_reason=b["reason"],en_completion_s=a["completion_s"],
               ko_completion_s=b["completion_s"],outcome=outcome[a["success"],b["success"]],
               delta_sr_pp=100*(int(b["success"])-int(a["success"])),
               delta_ps_pp=b["ps"]-a["ps"],
               delta_completion_s=round(b["completion_s"]-a["completion_s"],8) if both else None,
               same_image=int(a["image_sha256"]==b["image_sha256"]),
               same_actions=int(a["actions_sha256"]==b["actions_sha256"]),
               pick_x_mm=1000*a["pick_xy"][0],pick_y_mm=1000*a["pick_xy"][1],
               goal_x_mm=1000*a["goal_xy"][0],goal_y_mm=1000*a["goal_xy"][1],
               table_offset_mm=a["table_offset_mm"],texture_id=a["texture"]["id"],
               wb_kelvin=rig["wb_kelvin"],brightness_scale=rig["brightness_scale"],
               key_incidence_deg=rig["key_incidence_deg"],fill_incidence_deg=rig["fill_incidence_deg"],
               scene_sha256=hashlib.sha256(settings).hexdigest(),reset_sha256=a["reset_sha256"])
    for lang,raw,run in (("en",a,en),("ko",b,ko)):
        row[lang+"_obstacle_contact"] = int(raw["obstacle_contact"])
        for k in ("image_sha256","checkpoint_sha256","actions_sha256","video_sha256","trace_sha256"):
            row[lang+"_"+k] = raw[k]
        row[lang+"_ledger_sha256"] = run["ledgers"][v,m,t]
        row[lang+"_audit_sha256"] = run["audit"]
    return row


def _publish(output, records):
    """Leave the previous CSV untouched if the write or its read-back fails."""
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",encoding="utf-8-sig",newline="",dir=output.parent,
                                     prefix=".inspection-pairs-",delete=False) as temp:
        path = Path(temp.name)
        try:
            writer = csv.DictWriter(temp,fieldnames=tuple(records[0]))
            writer.writeheader()
            writer.writerows(records)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            with path.open(encoding="utf-8-sig",newline="") as stream:
                reader = csv.DictReader(stream)
                for expected,actual in zip(records,reader,strict=True):
                    need(actual=={k:"" if v is None else str(v) for k,v in expected.items()},
                         "CSV read-back mismatch")
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)


def compare(en_base, ko_base, output_csv):
    """Return raw (English, Korean) pairs in condition/model/task/seed order."""
    roots = [Path(p).resolve(strict=True) for p in (en_base,ko_base)]
    output = Path(output_csv)
    need(roots[0]!=roots[1] and not output.is_symlink() and output.suffix.lower()==".csv" and
         output.name.lower() not in ("trials.csv","scenes.csv","diagnostics.csv"), "Use a separate paired CSV")
    plan = _plan()
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(_run,p,l,plan,_texts(l)) for l,p in zip(("en","ko"),roots,strict=True)]
        english,korean = (job.result() for job in jobs)
    pairs = _join(english,korean)
    records = [_csvrow(k,pair,english,korean,plan[k[0],k[2],k[3]])
               for k,pair in zip(KEYS,pairs,strict=True)]
    _publish(output,records)
    return pairs
