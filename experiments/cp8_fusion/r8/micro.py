"""Convert single-device benchmark logs to a compact table without averaging trials."""
from pathlib import Path
import argparse
import csv


def convert(job, tag, mode):
    columns = {
        "HANDOFF": "T width ties code count rc previous_ms ms",
        "LTGRAPH": "T variant repeats comparisons bytes ms host_us",
        "FOLD": "width pool slot_bytes kind status ms",
        "SPLITS": "T width early late order rank min max repair ms",
        "PART": "T width kind variant rank min max repair rejected ms",
        "PUBLISH": "T width slot_bytes stride raw waves ms",
        "RESTORE": "width T kernel invalid status first_half second_half ms",
        "SUBSET": "width ties count repeat_set_diff unequal old_ms new_ms",
        "CHUNK": "T width kind cut rank min max repair rejected ms",
        "REPAIR": "width ties count repeat_order_diff trial_order_diff repeat_set_diff unequal old_ms new_ms",
        "UNION": "width page shuffled fnuz selected unequal sparse_ms dense_ms",
        "C2META": "width page valid bytes meta_ms",
        "GATHER": "width page shuffled slot_bytes dual parent_ms trial_ms",
        "LAYOUT": "T width layout unequal parent_ms core_ms total_ms",
        "LTQ": "T api unequal non_rotary parent_ms linear_ms total_ms",
        "LTPLAN": "T compute algorithm workspace unequal parent_ms linear_ms total_ms",
        "EPI": "T bm bn bk waves group partial vgpr spills unequal parent_ms total_ms",
        "SAMPLE": "T width kind prefix rank cap min max short repaired rejected ms",
        "ORDER": "T kv_rows ragged kernel order_changes quant_changes scale_changes max_changes lse_changes ms",
        "BACK": "T unequal joint_ms indirect_ms graph_ms",
        "SPARSE_GRAPH": "T blocks kv_bytes eager_ms graph_ms refresh_except_kv_ms refresh_all_ms",
        "SPREAD": "T width kind rank cap min max repair rejected ms",
        "M19TIE": "width rows boundary_ties kept self_diff set_diff score_diff full_ms masked_ms",
        "GRID": "T width order rank cap min max repair rejected ms",
        "PANEL": "T width splits layout unequal parent_ms pack_ms core_ms total_ms",
        "PROBE": "T width splits layout core_ms total_ms",
        "QSLICE": "T tail bm bn bk waves swap unequal regular_vgpr rotary_vgpr old_ms sliced_ms",
        "TAIL": "T K N rotate cfg unequal old_hip_ms trial_ms",
        "STRESS": "library T K N cfg unequal trial_ms",
        "DUAL": "T schedule ms",
        "FINISH": "T cap used slot_bytes raw stride old_ms fusion_ms",
        "SELECT": "T cap used kernel ties ms",
        "FRONT": "T index scratch_bytes separate_ms staged_ms graph_ms",
        "CEIL": "kind CU max_threads ops_or_bytes median_ms fastest_ms median_tera fastest_tera",
        "OCC": "library symbol threads blocks max_threads residency",
        "SWEEP": "T width prefix divisor splits order status ms",
        "BOUNDS": "name input unequal different_counts status max_candidates",
        "SCREEN": "T width kernel total_ms prefix_ms filter_ms select_ms status_ms",
        "GRAPH": "T refresh eager_ms graph_ms",
        "PIPE": "T stripe split_mode ms",
        "STAGE": "T stripe qa_rms_ms qb_rot_ms attn_pack_ms oa_requant_ms ob_ms",
        "SHARD": "T width query_bytes candidate_bytes query_ms candidate_ms merge_ms total_ms",
        "EXACT": "T width stride kernel residual_tiles dense_ms pack_ms integer_ms total_ms",
    }[tag].split()
    records = []
    for line in Path(f"build/cp8-{job}.log").read_text().splitlines():
        row = line.split()
        if row and row[0] == tag:
            assert len(row) == len(columns)+1, line
            records.append(row[1:])
    if tag=="FOLD":
        assert all(int(r[4])==(8 if r[3]=="valid" else 1032) for r in records)
    assert len(records) in {"FOLD":(72,),"SUBSET":(36,),"REPAIR":(36,),"UNION":(60,),"CHUNK":(32,),"C2META":(48,),"GATHER":(80,),"GRID":(60,),"M19TIE":(60,),"SPREAD":(23,),"SPARSE_GRAPH":(8,),"BACK":(4,),"ORDER":(12,16),"SAMPLE":(39,21),"LTQ":range(5,11),"LTPLAN":range(1,385),"EPI":range(36,217),
                            "HANDOFF":(84,),"LTGRAPH":(12,),"RESTORE":(144,),"PUBLISH":(192,),"PART":range(16,129,8),"SPLITS":(100,),"CEIL":(3,),"OCC":range(5,150),"QSLICE":range(1,193),"PANEL":range(4,48),
                            "PROBE":(8,16),"SELECT":range(10,101,5),
                            "FRONT":(8,),"FINISH":(15,),"DUAL":(24,),"SWEEP":range(120,210),"BOUNDS":(21,),
                            "STRESS":(42,84),"TAIL":(80,160),"LAYOUT":(4,12),"SCREEN":range(3,256),"GRAPH":(8,),
                            "PIPE":(21,),"STAGE":(9,),"SHARD":(4,),"EXACT":range(6,96)}[tag]
    print(job, len(records), "disagree", sum(int(row[columns.index("unequal")])!=0
                                             for row in records if "unequal" in columns))
    with Path(f"docs/results/cp8-r8-{mode}.csv").open("w") as fp:
        writer=csv.writer(fp,lineterminator="\n")
        writer.writerow(["job",*columns])
        writer.writerows([job,*r] for r in records)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("tag",choices=["CHUNK","C2META","GATHER","GRID","M19TIE","SPREAD","SPARSE_GRAPH","BACK","ORDER","SAMPLE","EPI","LTPLAN","LTQ","LAYOUT","TAIL","STRESS","SCREEN","GRAPH","PIPE","STAGE","SHARD",
                                 "EXACT","DUAL","SWEEP","BOUNDS","FINISH","FRONT","CEIL","OCC","QSLICE","PANEL","PROBE","SELECT","UNION","REPAIR","SUBSET","FOLD","SPLITS","PART","PUBLISH","RESTORE","LTGRAPH","HANDOFF"])
    p.add_argument("mode")
    args=p.parse_args()
    convert(args.job,args.tag,args.mode)
