"""Secondary CPU-only sensitivity analysis for the two inspection tasks.

Each trace is scored twice by inspection5.audit.inspection_score. Only the
post-reset angular velocity vector in the second call is replaced. A 20 Hz
pose difference cannot observe sub-tick motion, so neither this estimate nor
its hypothetical scores supersede the recorded signal or published ledger.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from inspection5 import audit, pairs
from inspection5.audit import H, FACES, check_values, digest, inspection_score, need, sha

ROOT = pairs.ROOT
STEM = "inspection5_stillness"
LANGS = ("en", "ko")
TRIALS = tuple((lang,*key) for lang in LANGS for key in pairs.KEYS if key[2] in FACES)
HZ, HOLD, STRIDE, EXPOSURE, LIMIT = 20, 8, 4, 3, .35
LAST_CAPTURE = ((H-HOLD+1)//STRIDE)*STRIDE  # 136, includes the exposure tick in the hold
LAST_ENTRY = LAST_CAPTURE-EXPOSURE+1        # 134, even before other optical requirements
FIELDS = ("table_z", "part", "contacts", "post_n", "other_contact", "inspection",
          "rgb_steps", "actions", "success_history", "pick_xy", "goal_xy")
GROUP = ("language", "variant", "model", "task")
SOURCE = {lang:ROOT/"runs"/f"isaac_20261219_inspection5_{lang}" for lang in LANGS}


def angular_velocity(orientations):
    """Global rotation vector per second from wxyz[t] * inverse(wxyz[t-1]).

    Sign-align the relative quaternion to take the shortest arc. atan2 avoids
    loss of significance near an identity rotation. No forward-time samples,
    smoothing or window averaging are used.
    """
    q = np.asarray(orientations, dtype=np.float64)
    need(q.ndim==2 and q.shape[1]==4 and len(q)>=2, "Expected at least two wxyz poses")
    norms = np.linalg.norm(q, axis=1)
    need(np.max(np.abs(norms-1))<=.001, "Invalid orientation norm")
    q = q/norms[:,None]
    a,b = q[:-1],q[1:]
    dot = np.sum(a*b, axis=1)
    vec = b[:,1:]*a[:,:1] - a[:,1:]*b[:,:1] + np.cross(a[:,1:],b[:,1:])
    vec[dot<0] *= -1
    sine = np.linalg.norm(vec,axis=1)
    angle = 2*np.arctan2(sine,np.abs(dot))
    factor = np.divide(angle*HZ,sine,out=np.zeros_like(angle),where=sine>0)
    return vec*factor[:,None]


def _result(score):
    events = score["events"]
    views = score["metrics"]["views"]
    last = events.get(score["stages"][-2])
    first = score["first_success_step"]
    return dict(success=score["success"], reason=score["reason"], ps=score["ps"],
                first_success_step=first, completion_s=first/HZ if score["success"] else None,
                faces="|".join(v["face"] for v in views), captured=len(views),
                left_step=events.get("left"), front_step=events.get("front"), right_step=events.get("right"),
                stable_ticks=score["metrics"]["stable_ticks"],
                capture_margin_steps=LAST_CAPTURE-last if last is not None else None,
                hold_margin_steps=score["metrics"]["stable_ticks"]-HOLD if last is not None else None)


def _rotation(task,raw):
    """Necessary yaw-only deadline. Do not label never reaching the face as lateness."""
    out = dict(rotation_timing="not_required",rotation_late=False,right_command_step=None,
               right_pose_step=None,right_margin_steps=None,right_margin_s=None,command_to_right_steps=None)
    if task!="rotate":
        return out
    p = raw["part"][:,3:7]
    w,x,y,z = (p/np.linalg.norm(p,axis=1)[:,None]).T
    yaw = np.rad2deg(np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z)))
    commands = np.flatnonzero(np.abs(np.rad2deg(raw["actions"][:,4])-90)<=10)+1
    entry = np.flatnonzero(np.abs(yaw[1:]-90)<=10)+1
    command = int(commands[0]) if commands.size else None
    out.update(right_command_step=command,rotation_timing="right_unreached")
    if entry.size:
        step = int(entry[0])
        margin = LAST_ENTRY-step
        out.update(right_pose_step=step, right_margin_steps=margin,right_margin_s=margin/HZ,
                   command_to_right_steps=step-command if command is not None else None,
                   rotation_late=margin<0,rotation_timing="late" if margin<0 else "in_time")
    return out


def _witness(before,after,omega,velocity):
    """First differing accepted view or eight-tick hold and its exact gate window."""
    gate,step,width = "",None,None
    for face in before["stages"][3:-1]:
        ticks = [r["events"].get(face) for r in (before,after)]
        if ticks[0]!=ticks[1]:
            gate,step,width = face,min(t for t in ticks if t is not None),EXPOSURE
            break
    else:
        changed = np.flatnonzero(before["success_history"]!=after["success_history"])
        if changed.size:
            gate,step,width = "stable",int(changed[0])+1,HOLD
    out = dict(gate=gate,gate_step=step,gate_width=width,original_window_max_rad_s=None,
               diff_window_max_rad_s=None,window_linear_max_m_s=None)
    if step is not None:
        span = slice(step-width+1,step+1)
        old,new = (float(signal[span].max()) for signal in omega)
        linear = float(velocity[span].max())
        need((old<LIMIT)!=(new<LIMIT) and linear<.015,"First divergent gate lacks angular-speed evidence")
        out.update(original_window_max_rad_s=old,diff_window_max_rad_s=new,window_linear_max_m_s=linear)
    return out


def analyze(row,raw,language):
    """Analyze a single trial from a ledger and its synchronized trace, without mutating either."""
    need(language in LANGS and row.get("language",language)==language and row["task"] in FACES,
         "Wrong task or language")
    before = inspection_score(row,raw)
    check_values(row,{k:v for k,v in before.items() if k not in ("metrics","success_history")},row["seed"])
    audit.compare_views(row["metrics"]["views"],before["metrics"]["views"],row["seed"])
    check_values(row["metrics"],{k:v for k,v in before["metrics"].items() if k!="views"},row["seed"])
    audit.success_clock(row,before)
    need(np.array_equal(raw["success_history"],before["success_history"]),"Original success history changed")
    need(all(np.array_equal(raw[k],row[k]) for k in ("pick_xy","goal_xy")),"Placement mismatch")
    need(raw["actions"].shape==(H,5) and digest(raw["actions"])==row["actions_sha256"],"Actions changed")

    part = np.asarray(raw["part"],dtype=np.float64)
    changed = part.copy()
    changed[1:,10:13] = angular_velocity(part[:,3:7])
    after = inspection_score(row,dict(raw,part=changed))
    omega = [np.linalg.norm(p[:,10:13],axis=1) for p in (part,changed)]
    speed = np.linalg.norm(part[:,7:10],axis=1)
    timing = _rotation(row["task"],raw)
    witness = _witness(before,after,omega,speed)
    diff = int(after["success"])-int(before["success"])
    change = "gain" if diff>0 else "loss" if diff<0 else "both_success" if before["success"] else "both_failed"
    gate = witness["gate"]
    cause = ("angular_hold" if gate=="stable" else "angular_capture" if gate
             else "unchanged_"+before["reason"])
    need(not diff or gate, "Decision changed without an angular gate")
    need(not timing["rotation_late"] or not (after["success"] or before["success"]), "Late rotation cannot pass")
    result = dict(language=language, **{k:row[k] for k in ("variant","model","task","seed","level")},
                  change=change,cause=cause,delta_ps_pp=after["ps"]-before["ps"],**timing,**witness,
                  recorded_only_over_ticks=int(((omega[0][1:]>=LIMIT)&(omega[1][1:]<LIMIT)).sum()),
                  diff_only_over_ticks=int(((omega[1][1:]>=LIMIT)&(omega[0][1:]<LIMIT)).sum()))
    for prefix,score,signal in zip(("original","diff"),(before,after),omega,strict=True):
        values = _result(score)
        values.update(last16_mean_rad_s=float(signal[-16:].mean()),last16_max_rad_s=float(signal[-16:].max()),
                      last16_over_ticks=int((signal[-16:]>=LIMIT).sum()))
        result.update({prefix+"_"+k:v for k,v in values.items()})
    return result


def _trial(job):
    language,run,row,ledger_hash = job
    trace = f"eval/{row['model']}/traces/{row['seed']}.npz"
    file = (run/trace).resolve(strict=True)
    need(row["trace"]==trace and file.is_relative_to(run),"Unexpected trace path")
    content = file.read_bytes()
    need(hashlib.sha256(content).hexdigest()==row["trace_sha256"],f"Changed trace {file}")
    with np.load(io.BytesIO(content),allow_pickle=False) as archive:
        raw = {k:archive[k] for k in FIELDS}
    return dict(**analyze(row,raw,language),trace_sha256=row["trace_sha256"],
                actions_sha256=row["actions_sha256"],ledger_sha256=ledger_hash)


def manual(path):
    """Check a manual ledger separately. No output files or main-study aggregation."""
    path = Path(path).resolve(strict=True)
    ledger,stamp = pairs._read(path)
    return [_trial((row["language"],path.parents[2],row,stamp)) for row in ledger["rows"]]


def _stats(rows):
    n = len(rows)
    count = Counter(r["change"] for r in rows)
    answer = dict(n=n,gained=count["gain"],lost=count["loss"],both_success=count["both_success"],
                  both_failed=count["both_failed"],causes=dict(Counter(r["cause"] for r in rows)),
                  rotation_late=sum(r["rotation_late"] for r in rows),
                  rotation_timing=dict(Counter(r["rotation_timing"] for r in rows)),
                  changed_ps=sum(r["delta_ps_pp"]!=0 for r in rows),
                  changed_gate=sum(bool(r["gate"]) for r in rows),
                  first_different_gate=dict(Counter(r["gate"] for r in rows if r["gate"])),
                  changed_time=sum(r["change"]=="both_success" and
                                   r["original_completion_s"]!=r["diff_completion_s"] for r in rows))
    for prefix in ("original_", "diff_"):
        won = sum(r[prefix+"success"] for r in rows)
        times = [r[prefix+"completion_s"] for r in rows if r[prefix+"success"]]
        answer[prefix+"successes"] = won
        answer[prefix+"sr"] = 100*won/n
        answer[prefix+"ps"] = math.fsum(r[prefix+"ps"] for r in rows)/n
        answer[prefix+"reasons"] = dict(Counter(r[prefix+"reason"] for r in rows))
        answer[prefix+"mean_completion_s"] = math.fsum(times)/won if times else None
        answer[prefix+"mean_last16_rad_s"] = math.fsum(r[prefix+"last16_mean_rad_s"] for r in rows)/n
    answer.update(delta_sr_pp=100*(count["gain"]-count["loss"])/n,
                  delta_ps_pp=answer["diff_ps"]-answer["original_ps"])
    return answer


def _aggregate(rows):
    need(len(rows)==3200 and tuple(tuple(r[k] for k in (*GROUP,"seed")) for r in rows)==TRIALS,
         "Missing, extra, reordered or duplicate inspection trials")
    for r in rows:
        won = []
        for prefix in ("original_", "diff_"):
            success = r[prefix+"success"]
            won.append(success)
            need(success==(r[prefix+"reason"]=="success")==(r[prefix+"ps"]==100) and
                 r[prefix+"completion_s"]==(r[prefix+"first_success_step"]/HZ if success else None),
                 "Inconsistent SR, PS or timing")
        change = ("both_failed","gain","loss","both_success")[2*won[0]+won[1]]
        need(r["change"]==change and r["diff_ps"]-r["original_ps"]==r["delta_ps_pp"],
             "Inconsistent score difference")
    groups = {}
    for start in range(0,len(rows),100):
        part = rows[start:start+100]
        lang,v,m,t = (part[0][field] for field in GROUP)
        need(all((r["language"],r["variant"],r["model"],r["task"])==(lang,v,m,t) for r in part),
             "Each group must contain 100 assessment attempts")
        groups.setdefault(lang,{}).setdefault(v,{}).setdefault(m,{})[t] = _stats(part)
    return dict(overall=_stats(rows),groups=groups,
                by_task={t:_stats([r for r in rows if r["task"]==t]) for t in FACES},
                by_language={l:_stats([r for r in rows if r["language"]==l]) for l in LANGS})


def _jobs(bases):
    plan = pairs._plan()
    jobs,hashes = [],{}
    for lang,base in bases.items():
        evidence = pairs._run(base,lang,plan,pairs._texts(lang))
        hashes[lang] = evidence["audit"]
        for (v,m,t,s),row in evidence["rows"].items():
            if t in FACES:
                jobs.append((lang,base/v,row,evidence["ledgers"][v,m,t]))
    need(tuple((lang,r["variant"],r["model"],r["task"],r["seed"]) for lang,_,r,_ in jobs)==TRIALS,
         "Unexpected inspection denominator")
    return jobs,hashes


def _decode(k,v):
    if k in GROUP or k in ("gate","rotation_timing","change","cause") or k.endswith(("_reason","_faces","_sha256")):
        return v
    if not v:
        return None
    if v in ("True","False"):
        return v=="True"
    return float(v) if "." in v or "e" in v else int(v)


def verify(output_dir=ROOT/"reports"):
    """Verify a published pair by byte hash, trial population and repeated aggregation."""
    directory = Path(output_dir)
    result,_ = pairs._read(directory/(STEM+".json"))
    file = directory/(STEM+".csv")
    need(result["csv_sha256"]==sha(file) and result["status"]=="pass","Changed sensitivity CSV")
    with file.open(encoding="utf-8-sig",newline="") as fh:
        rows = [{k:_decode(k,v) for k,v in r.items()} for r in csv.DictReader(fh)]
    check_values(result,_aggregate(rows),"Sensitivity aggregation")
    return result


def _publish(directory,rows,hashes):
    summary = _aggregate(rows)
    data = dict(status="pass",scope="counterfactual_only",audit_sha256=hashes,
                script_sha256=sha(Path(__file__)),score_sha256=sha(Path(audit.__file__)),
                protocol="inspection5-angular-sensitivity-v1",hz=HZ,threshold_rad_s=LIMIT,
                measurement="Shortest wxyz quaternion increment from t-1 to t at 20 Hz, t=1..144",
                limitations="Net pose change over 50 ms cannot resolve within-step motion. Official scores unchanged.",
                rotation_timing="First yaw within 10 deg of +90. Late only if reached after tick 134. Not a sufficiency test.",
                last_possible_capture_step=LAST_CAPTURE,latest_right_entry_step=LAST_ENTRY,
                cause_definition="First divergent 3-tick capture or 8-tick hold. A gate change need not change final SR.",
                **summary)
    directory.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=directory,prefix=".stillness-") as tmp:
        stage = Path(tmp)
        file = stage/(STEM+".csv")
        pairs._publish(file,rows)
        data["csv_sha256"] = sha(file)
        metadata = stage/(STEM+".json")
        metadata.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
        need(verify(stage)==data,"Sensitivity write verification failed")
        file.replace(directory/file.name)
        metadata.replace(directory/metadata.name)
    return data


def publish(en_base=SOURCE["en"],ko_base=SOURCE["ko"],output_dir=ROOT/"reports",*,workers=None):
    """Score all 3,200 inspection attempts once both languages have passed independent review."""
    directory = Path(output_dir).resolve()
    bases = {k:Path(p).resolve(strict=True) for k,p in zip(LANGS,(en_base,ko_base),strict=True)}
    need(bases["en"]!=bases["ko"] and not any(directory.is_relative_to(p) for p in bases.values()),
         "Use a separate output directory outside the experiment folders")
    jobs,hashes = _jobs(bases)
    if workers is None:
        workers = min(8,len(os.sched_getaffinity(0)))
    if workers==1:
        rows = list(map(_trial,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_trial,jobs,chunksize=8))
    for lang,base in bases.items():
        need(sha(base/"audit.json")==hashes[lang],f"Audit changed during analysis {lang}")
    for lang,root,row,stamp in jobs[::100]:
        need(sha(root/"eval"/row["model"]/(row["task"]+".json"))==stamp,
             f"Ledger changed during analysis {lang}")
    return _publish(directory,rows,hashes)


if __name__=="__main__":
    print(json.dumps(publish()["overall"],ensure_ascii=False))
