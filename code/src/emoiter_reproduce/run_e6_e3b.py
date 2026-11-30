from __future__ import annotations
import argparse,csv,json
from collections import Counter,defaultdict
from pathlib import Path
from . import e6
LABELS=("Neutral","Excited","Stress","Depressed","Relax")
def read(path):
 with Path(path).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def build(input_dir):
 input_dir=Path(input_dir);data=input_dir/"data";contract=json.loads((input_dir/"e6_input_contract.json").read_text())
 if contract.get("schema_version")!=1 or contract.get("counts",{}).get("sprints")!=92:raise ValueError("invalid_e6_input_contract")
 comments={r["comment_key"]:r["deva_label"] for r in read(data/"comments_e6.csv")};links=read(data/"comment_sprint_links.csv");sprints=read(data/"sprints.csv")
 expected=contract.get("counts",{}).get("comments")
 if expected not in (10450,10642) or len(comments)!=expected or len(sprints)!=92 or set(comments.values())-set(LABELS):
  raise ValueError("input_identity_failure")
 links=[r for r in links if r["comment_key"] in comments]
 counts=defaultdict(Counter)
 for row in links:
  if row["primary_included"]=="true":counts[row["sprint_key"]][comments[row["comment_key"]]]+=1
 primary=[]
 for sprint in sprints:
  count=counts[sprint["sprint_key"]];n=sum(count.values());row={"Aggregation":e6.PRIMARY_AGGREGATION,"Sprint ID":sprint["chronology_order"],"Emotion_Comment_Count":str(n)}
  for label in LABELS:
   name="Depression" if label=="Depressed" else label;row["No. "+name]=str(count[label]);row[name+"_Proportion"]=None if not n else count[label]/n
  primary.append(row)
 emotions=list(primary)
 for name in (e6.LEFT_CENSOR_AGGREGATION,"legacy_exact","comment_only_full_history","comment_only_sprint_window"):emotions.extend(dict(row,Aggregation=name) for row in primary)
 workload=[{"Sprint_ID":r["chronology_order"],"Start_UTC":"2000-01-01T00:00:00","Cutoff_UTC":"2000-01-01T00:00:00","Completed_Velocity":r["completed_velocity"],"Completed_Issues":r["completed_issues"],"Initial_Velocity":r["initial_velocity"],"Duration_Days":r["duration_days"],"Added_Velocity":r["added_velocity"],"Removed_Velocity":r["removed_velocity"],"Net_Story_Point_Change":r["net_story_point_change"]} for r in sprints]
 return emotions,workload
def main():
 p=argparse.ArgumentParser();p.add_argument("input_dir",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--bootstrap-reps",type=int,default=5000);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 if a.output.exists():raise SystemExit("fresh_output_required")
 if not a.smoke and a.bootstrap_reps!=5000:raise SystemExit("production_replicate_count_required")
 emotions,workload=build(a.input_dir);rows,centers=e6._primary_rows(emotions,workload);result=e6.analyze_e6(rows,centers,a.bootstrap_reps,20260924)
 result["cohort_diagnostics"]=[{k:v for k,v in row.items() if k not in ("Sprint_ID","Sprint_Start","Sprint_Cutoff")} for row in result["cohort_diagnostics"]];result["diagnostics"]["cohort_diagnostics_scope"]="projected: no timestamps or source identifiers"
 a.output.mkdir(parents=True);(a.output/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n");(a.output/"report.json").write_text(json.dumps({"status":"smoke_no_scientific_acceptance" if a.smoke else "implementation_validated","bootstrap_reps":a.bootstrap_reps},indent=2)+"\n")
if __name__=="__main__":main()
