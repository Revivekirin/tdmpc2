"""Small deterministic provenance and statistical fixtures; no model execution."""
import runpy
import tempfile
import unittest
from pathlib import Path

M=runpy.run_path(str(Path(__file__).resolve().parents[1]/
                   'tdmpc2/research/dynamics_shift/reporting/historical_online_audit.py'))


class HistoricalOnlineAuditTests(unittest.TestCase):
    def rows(self):
        out=[]
        for evaluation_seed in range(5):
            out.append(dict(task='halfcheetah',family='torso_mass',severity=2.,method='frozen',
                            adaptation_seed='',evaluation_seed=evaluation_seed,episode_return=10.))
            for adaptation_seed in (1,2,3):
                for method,offset in (('dynamics_only',1.),('dynamics_q',2.),('A',2.),('joint',-1.)):
                    out.append(dict(task='halfcheetah',family='torso_mass',severity=2.,method=method,
                                    adaptation_seed=adaptation_seed,evaluation_seed=evaluation_seed,
                                    episode_return=10.+offset+adaptation_seed))
        return out

    def test_duplicate_evaluation_key_rejected(self):
        rows=self.rows()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            M['validate_keys'](rows+[dict(rows[0])])

    def test_frozen_baseline_is_not_three_training_replicas(self):
        data=self.rows();g=M['compare'](data,M['eligibility']())
        streams,conditions=M['summary'](g)
        q=next(x for x in conditions if x['method']=='dynamics_q')
        self.assertEqual(q['adaptation_streams'],3)
        self.assertEqual(q['evaluation_seeds_per_stream'],5)
        self.assertEqual(q['mean_gain'],4.)
        self.assertEqual(q['eligibility_tier'],'TIER_2')
        self.assertEqual(next(x for x in conditions if x['method']=='A')['eligibility_tier'],'TIER_1')
        self.assertEqual(len([x for x in data if x['method']=='frozen']),5)

    def test_historical_q_a_observed_parity_is_zero_contrast(self):
        relevant=[e for e in M['eligibility']() if (e['task'],e['left'],e['right'])==
                  ('halfcheetah','A','dynamics_q')]
        # Restrict the fixture protocol to its one recorded physical condition.
        globals_=M['method_contrasts'].__globals__
        original=(globals_['FAMILIES']['halfcheetah'],globals_['SEVERITIES'],
                  globals_['ADAPT_SEEDS']['halfcheetah'],globals_['EVAL_SEEDS']['halfcheetah'])
        globals_['FAMILIES']['halfcheetah']=('torso_mass',)
        globals_['SEVERITIES']=(2.,)
        globals_['ADAPT_SEEDS']['halfcheetah']=(1,2,3)
        globals_['EVAL_SEEDS']['halfcheetah']=tuple(range(5))
        try:rows=M['method_contrasts'](self.rows(),relevant)
        finally:
            (globals_['FAMILIES']['halfcheetah'],globals_['SEVERITIES'],
             globals_['ADAPT_SEEDS']['halfcheetah'],globals_['EVAL_SEEDS']['halfcheetah'])=original
        matches=[x for x in rows if (x['left'],x['right'])==('A','dynamics_q')]
        self.assertEqual(len(matches),3)
        self.assertEqual({x['mean_return_difference'] for x in matches},{0.})

    def test_missing_paired_reference_rejected(self):
        data=[r for r in self.rows() if not (r['method']=='frozen' and r['evaluation_seed']==0)]
        with self.assertRaises(KeyError):
            M['compare'](data,M['eligibility']())

    def test_eligibility_is_conservative(self):
        tiers={(r['task'],r['left'],r['right']):r['eligibility_tier'] for r in M['eligibility']()}
        self.assertEqual(tiers['halfcheetah','A','frozen'],'TIER_1')
        self.assertEqual(tiers['halfcheetah','dynamics_q','frozen'],'TIER_2')
        self.assertEqual(tiers['reacher','A','frozen'],'TIER_2')
        self.assertEqual(tiers['halfcheetah','A','dynamics_q'],'TIER_2')

    def test_hash_changes_when_bytes_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.csv';path.write_text('x\n1\n')
            before=M['sha'](path);path.write_text('x\n2\n')
            self.assertNotEqual(before,M['sha'](path))

    def test_prediction_comparison_is_not_fabricated(self):
        rows=M['prediction_comparability']()
        self.assertTrue(rows)
        self.assertTrue(all(x['status']=='NOT_COMPARABLE' for x in rows))

    def test_prediction_control_bridge_rejects_mismatched_frozen_bank(self):
        base=dict(task='halfcheetah',shift_family='torso_mass',severity='2',
                  evaluation_seed='43000001',prediction_horizon='3',
                  objective_cell='A',bank_sha256='bank-one',frozen_mse='0.5',mse='0.4')
        different=dict(base,objective_cell='B',bank_sha256='bank-two')
        with self.assertRaisesRegex(ValueError,'Frozen H3 bank/reference differs'):
            M['prediction_control_bridge']([base,different],[])


if __name__=='__main__':unittest.main()
