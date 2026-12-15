"""Bind the same exact C2 scorer on the installed one-band native branch."""


def transform(source):
    head, old, tail = source.partition('    def _low_ratio_index_topk_dense(\n')
    body, end, rest = tail.partition('\n    def ')
    assert old and end
    marker = '            logits = _hcu_dense_fp4_mqa_logits(\n'
    assert body.count(marker)==1
    body = body.replace(marker,'''            from r14_attention_live_entry import SCORE_J1, create_score_scope, compute_score

            requested_width = ceil_align(max(lc_per_req), 4)
            score_arena = create_score_scope(q, requested_width, num_tokens, q_lens_cpu, candidate_blocks) if SCORE_J1.get() else None
            logits = compute_score(
                _hcu_dense_fp4_mqa_logits, score_arena,
''',1)
    edge = '                ceil_align(max(lc_per_req), 4),\n                candidate_blocks=candidate_blocks,\n'
    assert body.count(edge)==1
    body = body.replace(edge,'                requested_width,\n                candidate_blocks=candidate_blocks,\n',1)
    import os
    if os.getenv("CP8_R8_MEDIUM"):
        anchor='            score_arena = create_score_scope('
        assert body.count(anchor)==1
        body=body.replace(anchor,'''            if (requested_width in (32768,65536) and candidate_blocks is None
                    and indexer.index_topk==512 and not indexer.uses_candidates
                    and not indexer.is_candidate_source and len(q_lens_cpu)==1):
                import cp8_r7
                from lightop.attention import dsv41_ragged_topk_postprocess
                if (cp8_r7.enabled and getattr(cp8_r7,"batch_publish",None) is not None
                        and cp8_r7.batch_publish(q,(k_fp4,k_sf),weights,ks,ke,compress_lens,
                            requested_width,k_slots,page_indices[:num_tokens,:512],
                            raw_indices[:num_tokens,:512] if raw_indices is not None else None,
                            topk_transform_ragged_v2,dsv41_ragged_topk_postprocess,
                            num_tokens,num_tokens,q_lens_cpu,unbanded=True)):
                    return
'''+anchor,1)
    return head+old+body+end+rest
