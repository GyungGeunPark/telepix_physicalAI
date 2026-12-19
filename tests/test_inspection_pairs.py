"""CPU-only synthetic end-to-end comparison. Never access the live run directories."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hard5.audit import summary
from inspection5 import pairs, spec


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw = json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def fixture(base,lang,plan):
    bank = pairs._texts(lang)
    protocol = f"telepix-inspection5-clean50-hard-{lang}-v1"
    source = save(base/"source/SHA256.json",{"physical":"same"})
    def scene(v,t,s):
        row = plan[v,t,s]
        return dict(row,instruction=bank[t][row["instruction_id"]])
    demos = [dict(scene("clean",t,s),slot=s,split=spec.split(s),variant="clean",success=True,
                  reset_sha256=f"reset-{s}",actions_sha256=f"expert-{s}") for t,s in pairs.TRAIN]
    manifest = save(base/"clean/data/manifest.json",dict(protocol=protocol,variant="clean",
        counts={t:55 for t in pairs.TASKS},episodes=demos,source_sha256=source,renderer={"physics":"PhysX"},
        hz=20,frames=144,per_task=55,training_per_task=50,validation_per_task=5,
        layout_randomization=["object_xy","target_xy"],rejected=[]))
    variants = {}
    for v in pairs.WORLDS:
        panel = save(base/v/"eval/inputs.npz",{"mock":v,"lang":lang})
        resets = {str(s):f"reset-{v}-{s}" for t,s in pairs.EVAL}
        reset_hash = save(base/v/"eval/inputs.resets.json",resets)
        verified = dict(training_variant="clean",evaluation_variant=v,source_sha256=source,
                        manifest_sha256=manifest,panel_sha256=panel,resets_sha256=reset_hash,
                        models={},results={},ledger_sha256={})
        combined = []
        for m in pairs.MODELS:
            checkpoint = f"weights-{lang}-{m}"
            policy = dict(checkpoint_sha256=checkpoint,input_sha256=panel,manifest_sha256=manifest,
                          source_sha256=f"src-{m}",
                          output_sha256=f"predictions-{v}-{m}")
            verified["models"][m] = dict(model=m,abi=f"isaac5-inspection-{lang}-v1",
                                         manifest_sha256=manifest,panel_sha256=panel,source_sha256=f"src-{m}",
                                         checkpoint_sha256=checkpoint,predictions_sha256=policy["output_sha256"])
            verified["results"][m] = {}
            for t in pairs.TASKS:
                rows,proofs = [],[]
                for i,s in enumerate(pairs.SEEDS[t]):
                    won = i%4 in ((1,3) if lang=="en" else (2,3))
                    first = 100 if lang=="en" else 110
                    row = dict(scene(v,t,s),model=m,variant=v,evaluation_variant=v,training_variant="clean",
                               steps=144,ps=100. if won else 50.,success=won,
                               first_success_step=first if won or i==0 else None,
                               reason="success" if won else "missing_lift",completion_s=first/20 if won else None,
                               input_sha256=panel,checkpoint_sha256=checkpoint,sensor_error="",
                               image_sha256=f"render-{lang}-{s}",actions_sha256=f"actions-{lang}-{i}",
                               reset_sha256=resets[str(s)],obstacle_contact=bool(i%3 and v=="hard"),
                               video_sha256=f"video-{s}",trace_sha256=f"trace-{s}")
                    proof = {k:row[k] for k in pairs.TRIAL_FIELDS}
                    if t in spec.CAMERA_TASKS:
                        row["metrics"] = dict(views=[],camera_xyz_m=[.9,0.,.3])
                        proof.update(views=[],captured_views=0)
                    rows.append(row)
                    proofs.append(proof)
                stats=summary(rows)
                verified["results"][m][t]=dict(stats,rows=proofs)
                path=f"eval/{m}/{t}.json"
                verified["ledger_sha256"][path] = save(base/v/path,dict(
                    task=t,model=m,source_sha256=source,variant=v,training_variant="clean",evaluation_variant=v,
                    policy=policy,rows=rows,**stats))
                combined.extend(rows)
        verified["stats"]=dict(summary(combined),evaluations=2000,scenes=500)
        variants[v]=verified
    totals=dict(evaluations=4000,successes=2000,failures=2000,timed=2000,
                demonstrations=275,training=250,validation=25,scenes=1000)
    stamp = save(base/"audit.json",dict(status="pass",language=lang,protocol=protocol,source_sha256=source,
        manifest_sha256=manifest,matched_evaluation_pairs=500,stats=totals,totals=totals,
        split=dict(training=250,validation=25,eval=500,overlap=0),variants=variants))
    save(base/"report_summary.json",dict(audit_sha256=stamp,language=lang,protocol=protocol,
                                           trial_count=4000,scene_count=1275))


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tempfile.TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        cls.root = Path(root.name)
        cls.plan = pairs._plan()
        cls.en,cls.ko = cls.root/"en",cls.root/"ko"
        fixture(cls.en,"en",cls.plan)
        fixture(cls.ko,"ko",cls.plan)

    def test_csv_includes_all_four_outcomes_and_timings(self):
        output = self.root/"summary/pairs.csv"
        before = {p:pairs.sha(p) for base in (self.en,self.ko) for p in base.rglob("*.json")}
        joined = pairs.compare(self.en,self.ko,output)
        self.assertEqual(len(joined),4000)
        self.assertEqual(output.read_bytes()[:3],b"\xef\xbb\xbf")
        with output.open(encoding="utf-8-sig", newline="") as src:
            rows=list(csv.DictReader(src))
        self.assertEqual(len(rows),4000)
        self.assertEqual(len({(r["variant"],r["model"],r["task"],r["seed"]) for r in rows}),4000)
        self.assertEqual([r["outcome"] for r in rows[:4]],["both_failed","loss","gain","both_success"])
        self.assertEqual([r["delta_completion_s"] for r in rows[:4]],["","","","0.5"])
        self.assertEqual([r["en_completion_s"] for r in rows[:4]],["","5.0","","5.0"])
        self.assertEqual([r["ko_completion_s"] for r in rows[:4]],["","","5.5","5.5"])
        self.assertTrue(all(r["same_image"]=="0" and r["same_actions"]=="0" for r in rows))
        self.assertEqual(sum(int(r["en_success"]) for r in rows),2000)
        self.assertEqual(sum(int(r["ko_success"]) for r in rows),2000)
        self.assertIsNone(joined[0][0]["completion_s"])
        self.assertEqual(joined[0][0]["first_success_step"],100)
        self.assertNotEqual(joined[0][0]["instruction"],joined[0][1]["instruction"])
        self.assertTrue(all(pairs.sha(p)==h for p,h in before.items()))

    def test_mismatched_ledger_does_not_replace_prior_csv(self):
        output = self.root/"unchanged.csv"
        output.write_text("previous")
        ledger = self.en/"easy/eval/act/fit.json"
        original = ledger.read_bytes()
        try:
            ledger.write_bytes(original+b" ")
            with self.assertRaisesRegex(ValueError,"Changed after verification"):
                pairs.compare(self.en,self.ko,output)
            self.assertEqual(output.read_text(),"previous")
        finally:
            ledger.write_bytes(original)

    def test_no_overwrite_source(self):
        for path in (self.ko/"trials.csv", self.en/"audit.json", self.en/"scenes.csv"):
            with self.assertRaises(ValueError):
                pairs.compare(self.en,self.ko,path)
        with self.assertRaises(ValueError):
            pairs.compare(self.en,self.en,self.root/"should_not_exist.csv")

    def test_reject_split_omissions_and_inconsistent_audits(self):
        for path,change in (("clean/data/manifest.json",lambda d:d["episodes"][0].update(split="val")),
                            ("audit.json",lambda d:d["stats"].update(successes=3999)),
                            ("easy/eval/act/fit.json",lambda d:d["rows"].pop()),
                            ("easy/eval/act/fit.json",lambda d:d["rows"][0].update(completion_s=5.)),
                            ("easy/eval/act/fit.json",lambda d:d["rows"][0].update(instruction="wrong"))):
            original = pairs._read
            def fake(f, expected=None):
                data,s = original(f,expected)
                if f==self.en/path:
                    change(data)
                return data,s
            with self.subTest(path=path),patch.object(pairs,"_read",side_effect=fake),self.assertRaises(ValueError):
                pairs._run(self.en,"en",self.plan,pairs._texts("en"))

    def test_language_pair_requires_same_teacher_reset_and_inspection_camera(self):
        key = next(k for k in pairs.KEYS if k[2]=="inspect")
        sample = dict(seed=key[-1],task="inspect",slot=key[-1],split="train",
                      reset_sha256="demo",actions_sha256="fixed")
        trial = dict(reset_sha256="physics",instruction="inspect",metrics={"camera_xyz_m":[.9,0.,.3]})
        en = dict(demos=[sample],rows={key:trial},renderer="same",training={"act":"fixed"},source="same")
        ko = copy.deepcopy(en)
        ko["rows"][key]["instruction"]="검사"
        with patch.object(pairs,"KEYS",(key,)):
            self.assertEqual(len(pairs._join(en,ko)),1)
            for field,changed in ((ko["demos"][0],dict(actions_sha256="other")),
                                  (ko["training"],dict(act="other")),
                                  (ko["rows"][key],dict(reset_sha256="different")),
                                  (ko["rows"][key]["metrics"],dict(camera_xyz_m=[.7,0.,.3]))):
                with self.subTest(changed=changed),patch.dict(field,changed),self.assertRaises(ValueError):
                    pairs._join(en,ko)

    def test_scene_match_includes_brightness_clutter_and_instruction_id(self):
        layout = self.plan["hard","rotate",pairs.SEEDS["rotate"][0]]
        texts = pairs._texts("ko")
        row = dict(layout,instruction=texts["rotate"][layout["instruction_id"]])
        pairs._scene(row,layout,texts)
        for key,field in (("lighting","brightness_scale"),("texture","uv_rotation_deg"),("obstacle","count")):
            bad=copy.deepcopy(row)
            bad[key][field] += 1
            with self.assertRaises(ValueError):
                pairs._scene(bad,layout,texts)
        with self.assertRaises(ValueError):
            pairs._scene(dict(row,instruction_id=0),layout,texts)
        with self.assertRaises(ValueError):
            pairs._scene(row,layout,pairs._texts("en"))

    def test_failures_remain_eligible_even_after_transient_success(self):
        row = dict(success=False,ps=80.,reason="missing_stable",first_success_step=12,
                   completion_s=None,obstacle_contact=True)
        pairs._outcome(row,"failure")
        for key, value in (("completion_s",.6),("success",True),("ps",100.),("first_success_step",145)):
            with self.assertRaises(ValueError):
                pairs._outcome(dict(row,**{key:value}),"failure")


if __name__=="__main__":
    unittest.main()
