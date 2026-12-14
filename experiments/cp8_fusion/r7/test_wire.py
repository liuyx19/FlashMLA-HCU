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
    cp8_r7.options["CP8_R7_REUSE"]="1"
    device=torch.device("cuda",torch.cuda.current_device())
    def scratch(n):
        return cp8_r7.empty("test",(n,512),device,torch.bfloat16)
    cp8_r7.begin("r7")
    first=scratch(4)
    first.fill_(17)
    assert scratch(4).data_ptr()!=first.data_ptr()
    cp8_r7.begin("r6final")
    assert scratch(4).data_ptr()!=first.data_ptr() and not cp8_r7.hits
    cp8_r7.begin("r7")
    second=scratch(4)
    assert first.data_ptr()==second.data_ptr() and cp8_r7.hits==["reuse_test"]
    second.fill_(3)
    assert torch.all(first==3)
    cp8_r7.begin("r7")
    assert scratch(7).data_ptr()!=first.data_ptr()
    cp8_r7.workspace.clear()
    print("WORKSPACE_OK")
