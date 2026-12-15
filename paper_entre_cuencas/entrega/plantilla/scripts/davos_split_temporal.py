"""Davos temporal split used in the article (dataset_davos_1m_v1_sub.csv).

Training 2017-2021 (all tile positions), validation 2022-2023 and test
2024-2026 on one in three tile positions (fixed lattice), as in Section 3.4.
The season of each tile is in dataset_davos_1m_v1.csv
(data_prep/davos/16_teselas_1m.py).

    python scripts/davos_split_temporal.py
"""
import os
import pandas as pd

ROOT = 'dataset_davos_1m_v1'
d1 = pd.read_csv(os.path.join(ROOT, 'dataset_davos_1m_v1.csv'), dtype={'date': str})
ret = (d1['row'] // 256 + 2 * (d1['col'] // 256)) % 3 == 0
sub = d1[(d1['exp_temporal_split'] == 'train') | ret]
sub.to_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_sub.csv'), index=False)
print(len(sub), sub['exp_temporal_split'].value_counts().to_dict())
