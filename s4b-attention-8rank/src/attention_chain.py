"""Optimization entry: preserve both returned WoB output and KV/Indexer side effects."""
def run(state):
 return state['layer'](x=state['x'],positions=state['positions'],forward_batch=state['batch'],x_quant=state['x_quant'],defer_all_reduce=state['defer_all_reduce'])
