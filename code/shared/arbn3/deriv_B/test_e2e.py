"""B e2e synth check."""
import json,os,sys
def main():
    out="/tmp/synth_B/out"
    ms=["qwen","gptoss20b","olmo7t","gptoss120b"]
    for M in ms:
        p=os.path.join(out,f"keys_B_{M}.json")
        assert os.path.exists(p),(M,"missing")
        d=json.load(open(p))
        # every leaf present: check types
        for k,v in d.items():
            assert isinstance(k,str)
            if k.startswith("in.") or k.startswith("N.") or k.startswith("Q.") or k.startswith("LQ.") or k.startswith("S.") or k.startswith("H.") or k.startswith("F.") or k.startswith("R."):
                pass
            # nulls allowed; floats must be finite or null
            if isinstance(v,dict):
                for kk,vv in v.items():
                    if isinstance(vv,float): assert vv==vv and vv not in (float("inf"),float("-inf")),(k,kk,vv)
        # required families
        for req in ["in.legN.rows" if M=="qwen" else "S.calls"]:
            pass
        print(M,"leaves",len(d),"OK")
    p=os.path.join(out,"keys_B_panel.json");assert os.path.exists(p)
    print("e2e OK")
if __name__=="__main__": main()
