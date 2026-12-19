"""Synthetic CPU contracts, no actors, training, simulation or real motion review."""
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from inspection5 import audit
from inspection5.score import score
from inspection5.spec import scene


def synthetic(task="rotate", *, hard=True, sample=0):
    _,seed = [p for p in audit.PANEL if p[0]==task][sample]
    spec = scene(task,seed,hard)
    n = audit.H+1
    tick = np.arange(n)
    part = np.zeros((n,13))
    part[:,:2] = spec["goal_xy"]
    part[:,2] = spec["table_z"]+.141
    part[0,:2] = spec["pick_xy"]
    part[0,2] = spec["table_z"]+.038
    angle = np.zeros(n)
    if task=="rotate":
        angle[1:16] = -np.pi/2
        angle[32:] = np.pi/2
    part[:,3] = np.cos(angle/2)
    part[:,6] = np.sin(angle/2)
    contacts = np.zeros((n,3), bool)
    contacts[1:,:2] = True
    camera = np.zeros((36,256,256,3),np.uint8)
    for i,step in enumerate(tick[:-1:4]):
        tag = (230,185,12) if not angle[step] else (4,220,5) if angle[step]<0 else (210,8,190)
        camera[i,111:145,111:145] = tag
        camera[i,119:137,125:131] = 0
    commands = np.tile([.407,-.015,.395,0.,0.],(audit.H,1)).astype("f")
    executed = audit.physical.servo(commands)
    states = np.zeros((n,18))
    states[:,12] = (.085-executed[:,3])/(.085-.0255)
    states[:,13:16] = executed[:,:3]
    states[:,16] = executed[:,4]
    states[:,-1] = tick/audit.H
    pads = np.zeros((n,2,7))
    pads[:,:,3] = 1.
    force = np.zeros((n,spec["level"]))
    if spec["level"]:
        force[5,-1] = .5
    raw = dict(pick_xy=np.array(spec["pick_xy"]), goal_xy=np.array(spec["goal_xy"]),part=part,
               tcp=executed[:,:3],yaw=executed[:,4],gap=executed[:,3],contacts=contacts,
               other_contact=np.zeros(n,bool), post_n=force.max(axis=1,initial=0.),post_forces_n=force,
               table_z=np.array(spec["table_z"]), inspection=camera, rgb_steps=tick[:-1:4],
               actions=commands,states=states,pads=pads,joints=np.zeros((n,14)),
               rgb=np.zeros((36,192,192,3),np.uint8),lighting=np.array(json.dumps(spec["lighting"])))
    return spec,raw


class InspectionAudit(unittest.TestCase):
    def compare(self, spec, raw):
        expected = score(spec, raw)
        current = audit.inspection_score(spec,raw)
        self.assertTrue(np.array_equal(expected["success_history"],current.pop("success_history")))
        metrics = current.pop("metrics")
        audit.compare_views(expected["metrics"]["views"],metrics.pop("views"),spec["task"])
        audit.check_values(expected["metrics"],metrics)
        audit.check_values(expected,current)
        audit.success_clock(expected,current)
        return expected

    def test_full_schedules(self):
        demos = [scene(t,s) for t,s in audit.TRAIN_CASES]
        self.assertEqual(len(demos),275)
        clean = {r["seed"] for r in demos}
        easy,hard = [[scene(t,s,v) for t,s in audit.PANEL] for v in (False,True)]
        for row in demos+easy+hard:
            audit.check_layout(row, row["level"]>0)
        audit.check_pairs(easy,hard)
        self.assertEqual(len(audit.check_assets(demos+hard)),12)
        self.assertTrue(clean.isdisjoint(r["seed"] for r in easy))
        for key in ("seed","pick_xy","goal_xy","targets"):
            self.assertEqual(len({str(r[key]) for r in demos+easy}),775)
        for t in audit.TASKS:
            self.assertEqual(sum(r["task"]==t and audit.split(r["seed"])=="train" for r in demos),50)
        bad = dict(hard[0],instruction=audit.PROMPTS["fit"])
        with self.assertRaises(ValueError):
            audit.check_layout(bad,True)
        with self.assertRaises(ValueError):
            audit.check_pairs(easy,hard[1:])

    def test_camera_all_heights_and_tasks(self):
        for t in ("inspect","rotate"):
            for hard, sample in ((False,0),(True,0),(True,50),(True,99)):
                with self.subTest(t=t,hard=hard,sample=sample):
                    spec,raw = synthetic(t,hard=hard,sample=sample)
                    outcome = self.compare(spec,raw)
                    self.assertTrue(outcome["success"])
                    self.assertEqual(outcome["first_success_step"],11 if t=="inspect" else 43)
                    self.assertEqual(outcome["obstacle_contact"],hard)
                    views = outcome["metrics"]["views"]
                    self.assertEqual([v["step"] for v in views],[4] if t=="inspect" else [4,20,36])
                    self.assertEqual([v["face"] for v in views],list(audit.FACES[t]))
                    self.assertTrue(all(v["marker_pixels"]>=320 for v in views))

    def test_final_hold_and_failure_denominator(self):
        spec,raw = synthetic()
        good = self.compare(spec,raw)
        raw["contacts"][-1,0] = False
        lost = self.compare(spec,raw)
        self.assertEqual(lost["reason"],"missing_stable")
        self.assertIsNone(lost["completion_s"])
        self.assertEqual(lost["first_success_step"],43)
        audit.check_values(audit.summary([good,lost]),dict(n=2,successes=1,failures=1,sr=50.,
                           first_then_lost=1,timed=1,completion_s=2.15))
        with self.assertRaises(ValueError):
            audit.success_clock(dict(lost,completion_s=2.15),lost)

    def test_missing_exposure_and_face_order(self):
        spec,raw = synthetic()
        raw["inspection"][4:8] = 0
        missing = self.compare(spec,raw)
        self.assertEqual(missing["reason"],"missing_front")
        self.assertEqual(len(missing["metrics"]["views"]),1)
        self.assertAlmostEqual(missing["ps"],400/7)
        raw["inspection"][1:4] = [210,8,190]
        self.assertEqual(self.compare(spec,raw)["reason"],"missing_left")
        spec,raw = synthetic("inspect")
        raw["inspection"][:,119:137,125:131] = [230,185,12]
        self.assertEqual(self.compare(spec,raw)["reason"],"missing_front")

    def test_synchronized_and_complete_frames(self):
        spec,raw = synthetic("inspect")
        raw["part"][2,7] = .02
        self.assertEqual(self.compare(spec,raw)["events"]["front"],8)
        with self.assertRaises(ValueError):
            audit.inspection_score(spec,dict(raw,inspection=raw["inspection"][:-1]))
        with self.assertRaises(ValueError):
            audit.inspection_score(spec,dict(raw,rgb_steps=raw["rgb_steps"]+1))
        with self.assertRaises(ValueError):
            audit.inspection_score(spec,dict(raw,table_z=np.asarray(.5)))
        del raw["inspection"]
        with self.assertRaises(ValueError):
            audit.inspection_score(spec,raw)

    def test_metrics_and_commands(self):
        spec,raw = synthetic()
        row = score(spec,raw)
        raw["success_history"] = np.asarray(row.pop("success_history"))
        row["reset_sha256"] = audit.digest(raw["pick_xy"],raw["goal_xy"],raw["states"][0],
                                           raw["part"][0],raw["contacts"][0])
        def check(data):
            return audit.check_trajectory(spec,data,raw,raw["actions"],"test")
        self.assertTrue(check(row)["success"])
        for k,v in (("marker_pixels",10),("stripe_pixels",0),("pixel_xy",[10.,30.]),("face","front")):
            bad = copy.deepcopy(row)
            bad["metrics"]["views"][0][k]=v
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check(dict(row,ps=0.))
        bad = raw["actions"].copy()
        bad[5,4] = -.03
        with self.assertRaises(ValueError):
            audit.check_trajectory(spec,row,raw,bad,"test")
        raw["inspection"][:] = 0
        with self.assertRaises(ValueError):
            check(row)

    def test_full_trial_and_trace_integrity(self):
        spec,raw = synthetic()
        row = {**spec,**score(spec,raw)}
        raw["success_history"] = np.asarray(row.pop("success_history"))
        reset = audit.digest(raw["pick_xy"],raw["goal_xy"],raw["states"][0],raw["part"][0],raw["contacts"][0])
        img = raw["rgb"][0]
        seed = row["seed"]
        i = audit.PANEL.index((spec["task"],seed))
        test = dict(specs={i:spec},sha="panel",rgb={i:img},states={i:raw["states"][0]},
                    sensor_errors={i:""},reset={str(seed):reset})
        row.update(reset_sha256=reset, sensor_error="", variant="hard", model="act", training_variant="clean",
                   evaluation_variant="hard", checkpoint_sha256="weights", input_sha256="panel",
                   actions_sha256=audit.digest(raw["actions"]), image_sha256=audit.digest(img), video_sha256="video",
                   rerender_sha256=audit.digest(img),reset_rgb_mae=0.,rgb_luma_mean=0.,
                   trace=f"eval/act/traces/{seed}.npz")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)/"hard"
            path = run/row["trace"]
            path.parent.mkdir(parents=True)
            np.savez_compressed(path,**raw)
            row["trace_sha256"] = audit.sha(path)
            def check(data):
                return audit.trial(run,"act",test,dict(checkpoint_sha256="weights"),i,data,raw["actions"])
            self.assertEqual(check(row)["captured_views"],3)
            for k,v in (("trace_sha256","bad"),("actions_sha256","bad"),("completion_s",1.),
                        ("input_sha256","bad"),("instruction","bad"),("success",False)):
                with self.assertRaises(ValueError):
                    check(dict(row,**{k:v}))

    def test_all_failed_schedule(self):
        failed = [dict(task=t,seed=s,success=False) for t,s in audit.PANEL[-100:]]
        audit.scheduled_rows(failed,"rotate",4)
        for rows in (failed[:-1],list(reversed(failed)),failed[:-1]+failed[:1]):
            with self.assertRaises(ValueError):
                audit.scheduled_rows(rows,"rotate",4)

    def test_frozen_task_registry_and_lora(self):
        import hashlib
        import torch
        from safetensors.numpy import save_file
        levels = dict(z_levels=np.array([.254,.361],np.float32),grip_levels=np.array([0.,1.],np.float32),
                      yaw_levels=np.array([-np.pi/2,0.,np.pi/2],np.float32))
        stats = dict(visual_mean=np.zeros(10,np.float32),visual_scale=np.ones(10,np.float32))
        with tempfile.TemporaryDirectory() as directory:
            for model in audit.MODELS:
                vla = model in audit.VLA
                identity = dict(abi=audit.ABI,model=model,manifest_sha256="data")
                rank = 16 if vla else 8
                down = np.eye(rank,dtype=np.float32)
                up = down*2
                expected = dict(**identity,rank=rank,alpha=2*rank,channels=audit.CHANNELS,
                                obstacle_size_fit=dict(train_mean=0.,train_scale=1.),
                                lora_delta_norms={"query":4*np.sqrt(rank)})
                file = Path(directory)/(model+(".safetensors" if vla else ".pt"))
                if vla:
                    state = {"lora.query.A":down,"lora.query.B":up,"head.weight":down.copy()}
                    state.update({"stat."+k:v for k,v in {**levels,**stats}.items()})
                    save_file(state,file,metadata=identity)
                else:
                    base = down.copy()
                    state = {"query.down.weight":torch.tensor(down),"query.up.weight":torch.tensor(up),
                             "query.base.weight":torch.tensor(base)}
                    expected["base_sha256"]=hashlib.sha256(b"query.weight"+base.tobytes()).hexdigest()
                    cp = dict(**identity,tasks=audit.TASKS,rank=rank,alpha=2*rank,weights=state,
                              channels=audit.CHANNELS,base_sha256=expected["base_sha256"],
                              stats={k:torch.tensor(v) for k,v in {**levels,**stats}.items()})
                    torch.save(cp,file)
                audit.check_adapter(file,expected,levels,stats)
                with self.assertRaises(ValueError):
                    audit.check_adapter(file,dict(expected,alpha=1),levels,stats)
                with self.assertRaises(ValueError):
                    audit.check_adapter(file,expected,dict(levels,yaw_levels=levels["yaw_levels"][1:]),stats)
                if not vla:
                    torch.save(dict(cp,tasks=("fit","stack","panel","color","size")),file)
                    with self.assertRaises(ValueError):
                        audit.check_adapter(file,expected,levels,stats)

    def test_actual_part_and_pose_must_be_visible(self):
        spec,raw=synthetic("inspect")
        # The gripper can face the camera while the part faces the wrong direction.
        raw["part"][1:,3] = np.cos(np.pi/6)
        raw["part"][1:,6] = np.sin(np.pi/6)
        self.assertEqual(self.compare(spec,raw)["reason"],"missing_front")
        raw["part"][1:,3:7]=[1.,0.,0.,0.]
        raw["part"][1:,0]+=.013
        self.assertEqual(self.compare(spec,raw)["reason"],"missing_alignment")
        raw["part"][1:,0]-=.013
        raw["part"][1:,2]+=.013
        self.assertEqual(self.compare(spec,raw)["reason"],"missing_alignment")
        raw["part"][1:,2]-=.013
        raw["part"][1:,8]=.02
        self.assertEqual(self.compare(spec,raw)["reason"],"missing_front")

    def test_camera_replay(self):
        import cv2
        row = dict(task="inspect",seed=101,inspection_video="video/inspection/act/inspect/101.mp4")
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            root = Path(tmp)
            path = root/row["inspection_video"]
            path.parent.mkdir(parents=True)
            movie = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),5.,(256,256))
            try:
                for _ in range(36):
                    movie.write(np.zeros((256,256,3),np.uint8))
            finally:
                movie.release()
            row["inspection_video_sha256"] = audit.sha(path)
            self.assertEqual(len(audit.inspection_videos(root,[("act",row)],pool)),1)
            row["inspection_video_sha256"] = "bad"
            with self.assertRaises(ValueError):
                audit.inspection_videos(root,[("act",row)],pool)


if __name__ == "__main__":
    unittest.main()
