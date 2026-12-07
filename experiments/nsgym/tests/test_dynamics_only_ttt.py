"""Bounded real HalfCheetah physics + synthetic model integration checks."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/nsgym/scripts'))
import run_dynamics_only_ttt as t


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):t.dependencies()


    def test_frozen_and_leakage_guards(self):
        a=SimpleNamespace(config=str(t.DEFAULT),command='smoke')
        c=t.configuration(a);t.seeded(17);agent=t.tiny_agent()
        adapter=t.make_adapter(agent,c,'decision',c['adaptation_seeds'][0])
        x=t.torch.zeros(17);u=t.torch.zeros(6)
        with self.assertRaises(RuntimeError):adapter.observe(x,u,x,1)
        with adapter.held_out():
            with self.assertRaises(RuntimeError):adapter.observe(x,u,x,1)
            with self.assertRaises(RuntimeError):adapter.update()
        with t.torch.no_grad():agent.model._reward.weight.add_(1)
        with self.assertRaises(AssertionError):adapter.assert_fixed()

    def test_resume_preserves_pass_and_archives_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'runs'/'fixed-frozen'
            root.mkdir(parents=True)
            a=SimpleNamespace(config=str(t.DEFAULT),command='smoke',synthetic=True,
                checkpoint='',output=str(root),method='frozen',schedule='fixed',resume=True)
            c=t.configuration(a);seed=c['adaptation_seeds'][0]
            names=[]
            for cond in c['conditions']:
                name=f"{cond['parameter']}-k{cond['severity']:g}-frozen-seed{seed}"
                names.append(name)
                t.run_one(a,c,root/name,cond,'frozen','fixed',seed)
            preserved=(root/names[0]/'completion.json').read_bytes()
            (root/names[1]/'completion.json').unlink()  # interrupted after writing data
            t.run_experiment(a,c)
            result=t.read(root/'completion.json')
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['skipped_completed'],[names[0]])
            self.assertEqual(len(result['restarted_partial']),1)
            self.assertEqual((root/names[0]/'completion.json').read_bytes(),preserved)
            self.assertTrue(Path(result['restarted_partial'][0]['archived']).is_dir())
            self.assertEqual(t.read(root/names[1]/'completion.json')['status'],'PASS')

if __name__=='__main__':unittest.main()
