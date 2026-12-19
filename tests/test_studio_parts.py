"""Physical registration tests for the workpiece and dock visual geometry."""
import unittest
import numpy as np

from studio.studio_parts import parts, CAP, BLUE, TAGS, STRIPE, RUBBER


def mesh_for(task, body, color):
    return next(m for name, m, c, _, _ in parts(task) if name == body and c == color)


class TestStudioParts(unittest.TestCase):
    def test_physical_frames_and_renderable_materials(self):
        for task, radius, h in [('peg', 30, 32), ('fit', 36, 32),
                                ('inspect', 28, 1), ('rotate', 28, 1)]:
            with self.subTest(task=task):
                objects = parts(task)
                self.assertIs(parts(task), objects)
                self.assertLess(len(objects), 24)
                self.assertLess(sum(len(m.faces) for _, m, *_ in objects), 25000)
                for body, mesh, rgb, metal, roughness in objects:
                    self.assertIn(body, ('peg', 'socket'))
                    self.assertTrue(mesh.is_volume and np.isfinite(mesh.vertices).all())
                    self.assertTrue(all(0 <= v <= 1 for v in (*rgb, metal, roughness)))
                cap = mesh_for(task, 'peg', CAP[0]).bounds * 1000
                np.testing.assert_allclose(cap[1], [12.85, 12.85, 38])
                grip = mesh_for(task, 'peg', RUBBER[0]).bounds * 1000
                np.testing.assert_allclose(grip[:, :2], [[-13,-13],[13,13]])
                dock = mesh_for(task, 'socket', BLUE[0]).bounds * 1000
                np.testing.assert_allclose(dock[1], [radius, radius, h], atol=.03)
                np.testing.assert_allclose(dock[0,:2], [-radius,-radius], atol=.03)
        with self.assertRaises(ValueError):
            parts('invalid')

    def test_assembly_bore_and_key_clearance(self):
        for task, radius in [('peg',20), ('fit',18)]:
            for body, mesh, *_ in parts(task):
                if body != 'socket':
                    continue
                points = mesh.triangles_center * 1000
                x, y, z = points.T
                in_channel = (np.abs(x) < radius-1e-5) & (np.abs(y) < radius-1e-5)
                if task == 'fit':
                    in_channel |= (np.abs(x) < 9.99) & (y > 17.99) & (y < 29.99)
                self.assertFalse((in_channel & (z > 3.01)).any())

    def test_inspection_mark_registration(self):
        for task in ('rotate', 'inspect'):
            labels = mesh_for(task, 'peg', STRIPE[0])
            self.assertEqual(len(labels.split(only_watertight=True)), 3)
            for i, axis in [(0, [1,0,0]), (1, [0,1,0]), (3, [0,-1,0])]:
                face = mesh_for(task, 'peg', TAGS[i]).bounds * 1000
                np.testing.assert_allclose(face.mean(0), 13.2*np.array(axis)+[0,0,-18], atol=1e-6)
                np.testing.assert_allclose(np.sort(face[1]-face[0]), [.4,18,18])


if __name__ == '__main__':
    unittest.main()
