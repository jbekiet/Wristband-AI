"""Coverage and overlap risk only. No enrollment assignment, scoring or fitting."""
import pandas as pd
from audit import PLAN
from ingest import OUT

def load(name):
    return pd.read_csv(OUT/(name+".csv"))


def groups(keys,pairs):
    parent = {k:k for k in keys}
    def root(key):
        while parent[key]!=key:
            key = parent[key]
        return key
    for a,b in pairs:
        x,y=root(a),root(b)
        parent[max(x,y)] = min(x,y)
    return {k:root(k) for k in keys}


if __name__=="__main__":
    r = load("recordings").query("device=='D2'").copy()
    s = load("shared_segments")
    plan = r[r.activity.isin(PLAN)].sort_values("trial").drop_duplicates(["subject","activity"])
    # Only a dry count of conflicts under the reviewed first-available-trial rule.
    possible = set(plan.key)
    for limit in (1,24,238):
        shared = s[s.rows>=limit]
        a,b = shared["first"],shared["second"]
        edges = list(zip(a,b))
        membership = groups(r.key,edges)
        r["component_"+str(limit)] = r.key.map(membership)
        neighbors = set(a)|set(b)
        crossing = a.isin(possible)^b.isin(possible)
        conflict = set(a[crossing])|set(b[crossing])
        affected = {membership[k] for k in possible}
        linked = {k for k,v in membership.items() if v in affected} - possible
        print(limit, "pairs",len(shared),"unique",len(neighbors),"min",shared.rows.min(),
              "max",shared.rows.max(),"components",len(set(membership.values())),
              "ADL",sum(a.str[8]=="0"),"cross subject",sum(a.str[:3]!=b.str[:3]),
              "cross class",sum(a.str[8]!=b.str[8]),"crossing edges",crossing.sum(),
              "plan conflicts",len(possible&conflict),"other conflicts",len(conflict-possible),
              "other linked",len(linked),"max component",r.groupby("component_"+str(limit)).size().max())
        assert all(((x==0 and y+n==4760) or (y==0 and x+n==4760))
                   for x,y,n in shared[["start_first","start_second","rows"]].values)
    r.to_csv(OUT/"wrist_components.csv",index=False)
    print("first available",len(possible),"not T01",sum(plan.trial!=1))
    print("Wrist coverage",r.groupby("label").agg({"key":"size","subject":"nunique","activity":"nunique"}))
    print("Wrist groups",r.groupby("subject").agg({"component_1":"nunique","key":"size"}))

