from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from . import e3
ISSUE_TYPES=("Bug","Epic","Improvement","New Feature","Sub-task","Task")
def read(path):
 with Path(path).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def rows(input_dir):
 input_dir=Path(input_dir);contract=json.loads((input_dir/"e3_input_contract.json").read_text());data=read(input_dir/"data/e3_measurement_sample.csv")
 if contract.get("schema_version")!=1 or len(data)!=450:raise ValueError("invalid_e3_input_contract")
 result=[]
 for r in data:
  row={"Issue_ID":r["cluster_order"],"DEVA_Label":r["deva_label"],"E3B_Label":r["e3b_label"],"E3B_Abstention_Reason":r["e3b_abstention_reason"],"Expert_Label":r["adjudicated_label"],"B_Original_Label":r["b_original_label"],"A_Original_Label":r["a_original_label"],"Weight":int(r["cell_population_n"])/int(r["cell_sample_n"]),"Raw_Length":r["raw_length_stratum"],"Token_Bin":r["token_bin"],"Thread_Bin":r["thread_bin"],"Issue_Type":r["issue_type"]}
  for who in ("A","B"):
   for flag in e3.paired.FLAG_COLUMNS:row[who+"_"+flag]=r[who.lower()+"_"+flag]
  result.append(row)
 return result
def domains(rows):return [("Overall","all"),*[("Raw_Length",x) for x in ("short_le_100","medium_101_300","long_gt_300")],*[("Token_Bin",x) for x in ("0-2","3-10","11-30","31+")],*[("Thread_Bin",x) for x in ("1-4","5-10","11-25","26+")],*[("Issue_Type",x) for x in ISSUE_TYPES]]
def main():
 p=argparse.ArgumentParser();p.add_argument("input_dir",type=Path);p.add_argument("--output",type=Path,required=True);p.add_argument("--draws",type=int,default=10000);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 if a.output.exists():raise SystemExit("fresh_output_required")
 if not a.smoke and a.draws!=10000:raise SystemExit("production_draw_count_required")
 r=rows(a.input_dir);d=domains(r);aout=e3.evaluate(r,d,a.draws);bout=e3.evaluate_b(r,d,a.draws);result={"e3a":aout,"e3b":bout,"e3a_original":e3.evaluate_a_original(r,a.draws),"diagnostics":{"sample_n":len(r),"sampled_issues":len({x["Issue_ID"] for x in r}),"weight_sum":sum(x["Weight"] for x in r),"draws":a.draws,"seed":e3.SEED}}
 a.output.mkdir(parents=True);(a.output/"result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
