# sbmlRoundtrip.py ---
#
# Filename: sbmlRoundtrip.py
# Description: Download a curated SBML model, load it, write it back out to
#              SBML, and confirm the round trip preserves the kinetics.
# Author: Subhasis Ray
#

import os
import sys
import urllib.request

import numpy as np
from matplotlib import pyplot as plt

import moose
from moose.io.sbml import SBMLHandler


# Download the model from the biomodels database
model_id = 'BIOMD0000000001'
url = f'https://www.ebi.ac.uk/biomodels/model/download/{model_id}?filename={model_id}_url.xml'

with urllib.request.urlopen(url) as response:
    data = response.read()

filepath = f'{model_id}.xml'

with open(filepath, 'wb') as f:
    f.write(data)

loadpath = '/model'

model = moose.loadModel(filepath, loadpath, solverclass='gsl')

pools = [moose.element(p)
         for p in moose.wildcardFind(loadpath + '/##[0][ISA=PoolBase]')]
data_root = moose.Neutral(loadpath + '/data')
tables = {}
for pool in pools:
    tab = moose.Table2('%s/%s' % (data_root.path, pool.name))
    moose.connect(tab, 'requestOut', pool, 'getConc')
    tables[pool.name] = tab



written_path = f'{model_id}_roundtrip.xml'
writer = SBMLHandler()
writer.write('/model', written_path)
print(writer.report.summary())

roundtrip = moose.loadModel(written_path, '/roundtrip')
data_root = moose.Neutral('/roundtrip/data')
rt_tables = {}
for pool in pools:
    tab = moose.Table2('%s/%s' % (data_root.path, pool.name))
    moose.connect(tab, 'requestOut', pool, 'getConc')
    rt_tables[pool.name] = tab


runtime = 100
moose.reinit()
moose.start(runtime)


for name, tab in tables.items():
    v = np.array(tab.vector)
    t = np.arange(len(v)) * tab.dt
    plt.plot(t, v, label=name)

for name, tab in rt_tables.items():
    v = np.array(tab.vector)
    t = np.arange(len(v)) * tab.dt
    plt.plot(t, v, '--')

plt.legend()
plt.show()

#
# sbmlRoundtrip.py ends here
