"""Offline VLA token checks for both inspection languages."""
import numpy as np
from hard5 import model_data as md
def groot_collator():
    # Mirror bench_gr.native.foundation and Gr00tN1d7.__init__ without loading
    # network weights. A standalone Qwen processor has a different padding side.
    from bench_gr.native import BASE, COSMOS
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7DataCollator
    config=Gr00tN1d7Config.from_pretrained(BASE,model_name=str(COSMOS),local_files_only=True)
    md.require(config.model_name==str(COSMOS),'Unexpected GR00T processor location')
    collator=Gr00tN1d7DataCollator(model_name=config.model_name,model_type=config.backbone_model_type,
                                  transformers_loading_kwargs={'local_files_only':True})
    md.require(collator.processor.tokenizer.padding_side=='left','Unexpected GR00T padding side')
    return collator


def check_padding(ids,mask,side,pad_id):
    md.check_tokens((ids,mask),len(ids))
    md.require(side in ('left','right') and pad_id is not None,'Incomplete padding metadata')
    positions=np.arange(md.TOKEN_LENGTH)
    lengths=mask.sum(axis=1,keepdims=True)
    expected=positions>=md.TOKEN_LENGTH-lengths if side=='left' else positions<lengths
    np.testing.assert_array_equal(mask,expected,err_msg=f'Broken {side} padding mask')
    np.testing.assert_array_equal(ids[~mask],pad_id,err_msg='Unexpected token in masked positions')

