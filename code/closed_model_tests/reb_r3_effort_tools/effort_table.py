#!/usr/bin/env python3
"""W480 effort table: 8 cells (3 high existing + 5 new). -> reb_r3_effort.json/.csv"""
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CELLS=[("claude-haiku-5-5","high","analysis/reb_r3"),("claude-haiku-5-5","medium","analysis/reb_r3_haiku_medium"),("claude-haiku-5-5","xhigh","analysis/reb_r3_haiku_xhigh"),("claude-sonnet-5-5","high","analysis/reb_r3_sonnet"),("claude-sonnet-5-5","xhigh","analysis/reb_r3_sonnet_xhigh"),("claude-opus-5-5","high","analysis/reb_r3_opus"),("claude-opus-5-5","medium","analysis/reb_r3_opus_medium"),("claude-opus-5-5","xhigh","analysis/reb_r3_opus_xhigh")]
ARMS=("AG","V0","D","P","PA","ET","A0"); PAIRS=("V0/AG","A0/AG","PA/A0","P/D","ET/V0")
def main():
    tab=[]
    for model,effort,d in CELLS:
        r=json.load(open(ROOT/d/"r3.json"))
        row={"model":model,"effort":effort}
        for a in ARMS:
            p=r["per_arm"][a]; row["mean_out_%s"%a]=round(p["mean_output"],1)
            if a=="AG": row["usd_per_1k_list_AG"]=round(r["per_arm"]["AG"]["usd_per_1k_list"],3)
        for p in PAIRS:
            o=r["ratios_output"][p]; q=r["ratios_reasoning"][p]
            row["out_%s"%p]=round(o["ratio"],2); row["out_%s_lo"%p]=round(o["lo"],2); row["out_%s_hi"%p]=round(o["hi"],2)
            row["rea_%s"%p]=round(q["ratio"],2); row["rea_%s_lo"%p]=round(q["lo"],2); row["rea_%s_hi"%p]=round(q["hi"],2)
        e=r["et_conflict"]; row["et_conflict"]=round(e["share"],3); row["et_conflict_lo"]=round(e["lo"],3); row["et_conflict_hi"]=round(e["hi"],3)
        for a in ("D","A0","PA"): row["F_%s"%a]=round(r["compliance"][a]["F"],3)
        row["usd_per_1k_batch_AG"]=round(r["per_arm"]["AG"]["usd_per_1k_batch"],3)
        row["usd_batch_spend"]=round(r["spend"]["usd_batch"],2); row["usd_list_spend"]=round(r["spend"]["usd_list"],2)
        row["refusals"]=sum(r["per_arm"][x]["refusals"] for x in ARMS); row["max_tokens"]=sum(r["per_arm"][x]["max_tokens"] for x in ARMS)
        tab.append(row)
    json.dump(tab,open(ROOT/"analysis/reb_r3_effort.json","w"),indent=1)
    with open(ROOT/"analysis/reb_r3_effort.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(tab[0].keys())); w.writeheader(); w.writerows(tab)
    print("cells=%d cols=%d"%(len(tab),len(tab[0]))); print(json.dumps([{k:r[k] for k in ("model","effort","mean_out_AG","mean_out_V0","out_V0/AG","out_PA/A0")} for r in tab],indent=1))
if __name__=="__main__": main()
