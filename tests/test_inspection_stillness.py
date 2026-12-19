"""Read-only CPU checks for the conditional angular-speed sensitivity analysis."""
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from inspection5 import stillness as st
from inspection5.score import score
from tests.test_inspection_audit import synthetic


def record(spec,raw):
    result = score(spec,raw)
    raw["success_history"] = result.pop("success_history")
    return dict(spec,**{"variant":"hard","model":"act","actions_sha256":st.digest(raw["actions"])}) | result


def motion(raw,start=1):
    yaw = np.arange(st.H+1-start)%2*.02 - .01
    raw["part"][start:,3] = np.cos(yaw/2)
    raw["part"][start:,6] = np.sin(yaw/2)


class StillnessTests(unittest.TestCase):
    def test_quaternion_arc_sign_and_time_units(self):
        theta = np.array([0.,1e-11,.25,.25,-.6,math.pi-.6])
        q = np.column_stack((np.cos(theta/2),np.zeros((len(theta),2)),np.sin(theta/2)))
        q[1::2] *= -1
        q[2] *= 1.0003
        velocity = st.angular_velocity(q)
        np.testing.assert_allclose(np.linalg.norm(velocity,axis=1),np.abs(np.diff(theta))*20,atol=1e-13)
        self.assertAlmostEqual(velocity[3,2],-.85*20)
        # Rotation about global Y after the body was turned 90 degrees about X.
        a = math.sqrt(.5)
        np.testing.assert_allclose(st.angular_velocity([[a,a,0,0],[.5,.5,.5,-.5]]),[[0,10*math.pi,0]],atol=1e-12)
        with self.assertRaises(ValueError):
            st.angular_velocity(np.zeros((3,4)))

    def test_high_recorded_speed_only_removes_view(self):
        spec,raw = synthetic()
        raw["part"][2:,10] = .38
        row = record(spec,raw)
        saved = raw["part"].copy()
        trial = st.analyze(row,raw,"ko")
        np.testing.assert_array_equal(raw["part"],saved)
        self.assertEqual(row["reason"],"missing_left")
        self.assertEqual(trial["original_reason"],"missing_left")
        self.assertEqual(trial["change"],"gain")
        self.assertEqual(trial["diff_faces"],"left|front|right")
        self.assertEqual((trial["gate"],trial["gate_step"],trial["gate_width"]),("left",4,3))
        self.assertAlmostEqual(trial["original_window_max_rad_s"],.38)
        self.assertAlmostEqual(trial["diff_window_max_rad_s"],0)
        self.assertIsNone(trial["original_completion_s"])
        self.assertAlmostEqual(trial["diff_completion_s"],2.15)

    def test_only_hold_changes_and_transient_success_untimed(self):
        spec,raw = synthetic("inspect")
        raw["part"][-1,10] = .35
        result = st.analyze(record(spec,raw),raw,"en")
        self.assertEqual(result["cause"],"angular_hold")
        self.assertEqual((result["gate_step"],result["gate_width"]),(144,8))
        self.assertEqual(result["original_first_success_step"],11)
        self.assertIsNone(result["original_completion_s"])
        self.assertEqual(result["diff_completion_s"],.55)

    def test_differencing_can_reduce_success_or_shift_capture(self):
        spec,raw = synthetic("inspect")
        motion(raw)
        result = st.analyze(record(spec,raw),raw,"en")
        self.assertEqual((result["change"],result["diff_reason"]),("loss","missing_front"))
        self.assertGreater(result["diff_window_max_rad_s"],.35)
        spec,raw = synthetic("inspect")
        raw["part"][4,12] = .4
        result = st.analyze(record(spec,raw),raw,"en")
        self.assertEqual(result["change"],"both_success")
        self.assertEqual((result["original_front_step"],result["diff_front_step"]),(8,4))

    def test_yaw_deadline_and_unreached(self):
        for first in (134,135,145):
            spec,raw = synthetic()
            raw["part"][32:first,3:7] = [1.,0.,0.,0.]
            raw["actions"][121:,4] = math.pi/2
            result = st.analyze(record(spec,raw),raw,"ko")
            self.assertEqual(result["rotation_late"],first==135)
            self.assertEqual(result["right_margin_steps"],134-first if first<=144 else None)
            self.assertEqual(result["right_command_step"],122)
            self.assertEqual(result["original_success"],first==134)
            if first==135:
                self.assertEqual(result["original_capture_margin_steps"],-4)
                self.assertEqual(result["original_hold_margin_steps"],-3)
            if first==145:
                self.assertEqual(result["rotation_timing"],"right_unreached")

    def test_sensors_and_ledger_cannot_be_overridden(self):
        spec,raw = synthetic("inspect")
        raw["part"][-1,7] = .016
        row = record(spec,raw)
        before = st.analyze(row,raw,"en")
        self.assertEqual(before["change"],"both_failed")
        self.assertEqual(before["cause"],"unchanged_missing_stable")
        with self.assertRaises(ValueError):
            st.analyze(dict(row,ps=100.),raw,"en")
        raw["actions"][1,1] += .01
        with self.assertRaises(ValueError):
            st.analyze(row,raw,"en")

    def test_group_denominators_and_atomic_publication(self):
        models = {}
        for task in st.FACES:
            spec,raw = synthetic(task)
            if task=="rotate":
                raw["part"][2:,10] = .38
            models[task] = st.analyze(record(spec,raw),raw,"ko")
        rows = [dict(models[t],language=l,variant=v,model=m,seed=s) for l,v,m,t,s in st.TRIALS]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            release = st._publish(path,rows,{"en":"a","ko":"b"})
            self.assertEqual(release,st.verify(path))
            self.assertEqual(release["overall"]["gained"],1600)
            self.assertEqual(release["overall"]["n"],3200)
            self.assertEqual(release["groups"]["ko"]["hard"]["pi05"]["rotate"]["n"],100)
            self.assertEqual(release["by_task"]["inspect"]["original_sr"],100)
            with self.assertRaises(ValueError):
                st._publish(path,rows[:-1]+[rows[0]],{})
            self.assertEqual(st.verify(path),release)
            with (path/(st.STEM+".csv")).open("ab") as output:
                output.write(b" ")
            with self.assertRaises(ValueError):
                st.verify(path)

    @unittest.skipUnless(os.getenv("INSPECTION_STILLNESS_MANUAL")=="1","Requires saved manual inspection traces")
    def test_saved_manual_cases_separate_from_main(self):
        for lang,job,task,seed in (("ko","job_20261219_233040_60951486","rotate",1091000),
                                   ("en","job_20261219_233107_0fc72953","inspect",1081000)):
            folder = Path(str(st.SOURCE[lang])+"_manual_eval")/job
            for variant in ("easy","hard"):
                source = folder/variant/"eval"/"act"/(task+".json")
                stamp = st.sha(source)
                result, = st.manual(source)
                self.assertEqual(stamp,st.sha(source))
                self.assertEqual(result["seed"],seed)
                self.assertEqual(result["change"],"gain" if lang=="ko" else "both_success")
                self.assertEqual(result["diff_first_success_step"],139 if lang=="ko" else 91)
                if task=="rotate":
                    self.assertGreater(result["original_last16_mean_rad_s"],.37)
                    self.assertLess(result["diff_last16_max_rad_s"],.001)


if __name__=="__main__":
    unittest.main()
