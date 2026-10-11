import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('t2_geometry',HERE/'01_geometry.py')
geometry=importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)


def test_pointwise_trace_does_not_pool_time_or_smooth():
    assert geometry.pointwise_median([[1,100],[4,20],[9,30],[16,5],[25,10]])==[9,20]


def test_aligned_zero_median_is_plotted_at_zero():
    data=json.loads((HERE/'data/geometry.json').read_text())
    c=next(c for c in data['conditions'] if c['family']=='P2' and c['kappa']==.5)
    trace=np.array(c['trace']['rho_percent'])
    assert len(trace)==712 and (trace==0).sum()>len(trace)/2
    assert c['summary']['rho_opp']['median']==0
    assert c['summary']['rho_opp']['p25']==0<c['summary']['rho_opp']['p75']
    figure=geometry.make_figure(data)
    left=figure.axes[0]
    assert left.get_yscale()=='symlog'
    diamond=next(line for line in left.lines if line.get_marker()=='D')
    assert diamond.get_ydata()[-1]==0 and left.get_ylim()[0]<0
    geometry.plt.close(figure)
