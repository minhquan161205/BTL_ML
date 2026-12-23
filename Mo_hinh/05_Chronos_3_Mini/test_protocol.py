"""Protocol checks, not a substitute for a successful Chronos inference run."""
import unittest
import numpy as np
from benchmark_chronos3 import windows, metrics


class ProtocolTests(unittest.TestCase):
    def test_current_and_future_labels_cannot_enter_context(self):
        values=np.arange(800*10,dtype=np.float32).reshape(800,10)
        for grouping in ['independent','joint_zones']:
            before=windows(values,[700],336,grouping)
            changed=values.copy();changed[700:]=1e9
            after=windows(changed,[700],336,grouping)
            for a,b in zip(before,after):np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(before[0],values[364:700].T if grouping=='joint_zones' else values[364:700,0])

    def test_forecast_origins_remain_separate(self):
        values=np.arange(800*10,dtype=np.float32).reshape(800,10)
        grouped=windows(values,[700,701],168,'joint_zones')
        separate=windows(values,[700,701],168,'independent')
        self.assertEqual([x.shape for x in grouped],[(10,168),(10,168)])
        self.assertEqual(len(separate),20)
        np.testing.assert_array_equal(grouped[1][:,-1],values[700])
        np.testing.assert_array_equal(grouped[0][:,-1],values[699])
        # Mutating a returned context must never mutate the label matrix.
        original=values.copy();grouped[0][:]=0
        np.testing.assert_array_equal(values,original)

    def test_insufficient_history_and_invalid_mode_rejected(self):
        values=np.zeros((800,10))
        for origin in [10,800]:
            with self.assertRaises(ValueError):windows(values,[origin],168,'joint_zones')
        with self.assertRaises(ValueError):windows(values,[700],168,'mixed_origins')

    def test_common_metric_clipping_and_no_rounding(self):
        s=metrics([0,2],[-1,1.5])
        self.assertEqual(s['MAE'],.25)
        self.assertAlmostEqual(s['RMSE'],np.sqrt(.125))
        with self.assertRaises(ValueError):metrics([1],[np.nan])
        with self.assertRaises(ValueError):metrics([1,2],[1])


if __name__=='__main__':unittest.main()
