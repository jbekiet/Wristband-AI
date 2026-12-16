"""Joined resource audit and derived tables. No fitting or threshold changes."""
from .search import *
from .data import history


def main():
    q = pd.read_csv(S/'finalists.csv')
    k = ['tag','cell','choice']
    precision = pd.read_csv(S/'arithmetic.csv').rename(columns={'record_agreement':'arithmetic_agreement'})
    packed = pd.read_csv(S/'precision.csv').rename(columns={'record_agreement':'rounded_agreement'})
    out = q.merge(precision,on=k,validate='one_to_one').merge(packed[k+['rounded_agreement']],on=k)
    store(S/'embedded.csv',out)
    for path in [S/'pooled',S/'Wout',S/'Fout',E]:
        t = pd.read_csv(path/'metrics.csv')
        store(path/'confusion.csv',t[['name','source','tn','fp','fn','tp','episodes']])
        store(path/'operating_points.csv',t[['name','source','sens','spec','tpr01','tpr025','tpr05','tpr075','tpr10','spec80','spec85','spec90','spec95']])
    t = pd.read_csv(S/'screen.csv')
    rf = t[(t.family=='RF')&t.tag.str.startswith('pool')].copy()
    rf['feasible'] = (rf.storage<65536)&(rf.ram<8192)
    rf['under5'] = rf.feasible & (rf.fpr<=.05)
    store(S/'tree_counts.csv',rf.groupby('trees').agg(screened=('id','size'),
        feasible=('feasible','sum'),under5=('under5','sum'),median_auc=('auc','median'),
        mean_sens=('sens','mean'),median_storage=('storage','median')).reset_index())
    controls = rf[rf.model.isin([f'RF{i:02}' for i in range(6,18)])]
    store(S/'ablation.csv',controls.groupby(['rep','rule']).agg(mean_sens=('sens','mean'),
        mean_fpr=('fpr','mean'),mean_auc=('auc','mean'),mean_pauc=('pauc','mean')).reset_index())
    store(E/'registry.csv',pd.DataFrame([json.loads(p.read_text()) for p in (E/'registry').glob('*.json')]))
    store(S/'registry.csv',pd.DataFrame([json.loads(p.read_text()) for p in (S/'registry').glob('*.json')]))


if __name__=='__main__':
    main()

