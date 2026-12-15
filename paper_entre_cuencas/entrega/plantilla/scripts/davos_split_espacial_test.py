"""Davos spatial split with a separate test strip (Section 3.4 of the paper).

Training and validation tiles are those of dataset_davos_1m_v1_espacial.csv
(scripts/davos_split_espacial.py); the test set is the test strip of
dataset_davos_1m_v1_espacial_completo.csv in 2024-2026, so validation and
test are new in both space and time.

    python scripts/davos_split_espacial_test.py
"""
import os
import pandas as pd

ROOT = 'dataset_davos_1m_v1'
TEST_Y = [2024, 2025, 2026]

esp = pd.read_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_espacial.csv'))
comp = pd.read_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_espacial_completo.csv'))
trva = esp[esp.exp_temporal_split != 'test']
te = comp[(comp.franja == 'test') & comp.year.isin(TEST_Y)].assign(exp_temporal_split='test')
out = pd.concat([trva, te], ignore_index=True)
assert not set(zip(te.row, te.col)) & set(zip(trva.row, trva.col))
out.to_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_espacial_test.csv'), index=False)
print(out.exp_temporal_split.value_counts().to_dict())
