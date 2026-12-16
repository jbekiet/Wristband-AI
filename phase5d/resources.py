"""Compute packed estimates and observed RF branch workload from outer traces."""
import pandas as pd
from .features import OUT
from external4.frozen import require


def main():
    c = pd.read_csv(OUT/'config.csv')
    rows = []
    for name,g in list(c.groupby('cell'))+[('selected',c[c.selected])]:
        # Direct 50 Hz device input. Float32 ring, input, delays, two norm vectors,
        # feature vector, 60 scratch values, control/score allowance, stack.
        ram = (600+150+60+200+g.features.max()+60)*4+128+1024
        require(ram<=8192 and g.storage.max()<=65536,'estimated resource limit')
        rows.append(dict(cell=name,ram=ram,max_storage=g.storage.max(),
            min_storage=g.storage.min(),nodes_min=g.nodes.min(),nodes_max=g.nodes.max(),
            hops=g.hops.sum(),checks=g.total_checks.sum(),mean_checks=g.total_checks.sum()/g.hops.sum(),
            max_checks=g.max_checks.max()))
    pd.DataFrame(rows).to_csv(OUT/'resources.csv',index=False)


if __name__=='__main__':
    main()

