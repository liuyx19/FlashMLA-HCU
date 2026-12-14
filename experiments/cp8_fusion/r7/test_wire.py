"""Cross-check mixed SWA geometry with the unfused mapping."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("s4b-attention-8rank/python").resolve()))
import cp8_wire
import cp8_r7
import cp8_fusion


if __name__=="__main__":
    cp8_r7.begin("r7")
    cp8_r7.options["CP8_R7_WIRE"]="1"
    cp8_fusion.audit=True
    for extent,history,page in ((8,0,64),(64,17,64),(4096,0,128),(32768,127,256),(30624,127,128)):
        for rank in (0,3,7):
            for i in range(2):
                pos=torch.arange(extent,device="cuda")+17*i
                ids=torch.arange(history+extent,device="cuda",dtype=torch.int32)
                ids[i::31]=-1
                assert cp8_wire.prepare(pos,ids,rank,(rank+1)%8,extent,history,page) is not None
    assert len(cp8_r7.hits)==30
    print("WIRE_OK",len(cp8_r7.hits))
