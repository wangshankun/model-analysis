import textwrap
import unittest

from model_analysis.definition_counts import _Instance
from model_analysis.network_forward import TensorSpec, trace_resolved_root
from model_analysis.network_structure import NetworkStructure, torch_source_loader


def run(source, config=None, methods=('forward',), extra=None, inputs=None, max_calls=5000, root_options=None):
    module='fixture.model'
    sources={module:textwrap.dedent(source), **(extra or {})}
    def loader(name):
        if name in sources:
            return {'module':name,'text':textwrap.dedent(sources[name]),'path':name.replace('.','/')+'.py',
                    'url':'https://example.invalid/'+name,'revision':'test-source'}
        return torch_source_loader(name)
    structure=NetworkStructure(loader)
    instance=_Instance(module+'.Model',[config or {}],{})
    structure.expand(instance,member_path='model')
    root={'instance':instance,'structure':structure,'component':'model','config_file':'config.json',
          'module':module,'class_name':'Model','path':'model','entry_methods':methods,'analysis_role':'component'}
    if root_options:
        root.update(root_options(root) if callable(root_options) else root_options)
    return trace_resolved_root(root,loader,model_id='test/model',inputs=inputs,max_calls=max_calls)


def counts(result):
    output={}
    for row in result['counts']:output[row['operator']]=output.get(row['operator'],0)+row['count']
    return output


class NetworkForwardTests(unittest.TestCase):
    def test_actual_forward_layers_shared_calls_and_unused_modules(self):
        result=run('''
            from torch import nn
            import torch.nn.functional as F
            class Block(nn.Module):
                def __init__(self, config): self.proj=nn.Linear(4,4)
                def forward(self,x): return F.gelu(self.proj(x))
            class Model(nn.Module):
                def __init__(self, config):
                    self.layers=nn.ModuleList([Block(config) for _ in range(config.depth)])
                    self.shared=nn.Linear(4,4)
                    self.unused=nn.Conv2d(3,8,3)
                def forward(self,x):
                    for layer in self.layers: x=layer(x)
                    return self.shared(self.shared(x))
        ''',{'depth':3})
        self.assertEqual(counts(result),{'Linear':5,'GELU':3})
        self.assertTrue(any(r['raw_op']=='torch.nn.functional.linear' for r in result['counts']))
        self.assertFalse(result['coverage']['torch_export_used'])

    def test_selected_branch_and_unknown_branch_not_unioned(self):
        result=run('''
            import torch
            import torch.nn.functional as F
            class Model:
                def __init__(self,config):self.config=config
                def forward(self,x):
                    if self.config.relu:
                        x=F.relu(x)
                    else:
                        x=F.gelu(x)
                    if x.sum()>0:
                        x=F.silu(x)
                    else:
                        x=F.sigmoid(x)
                    return F.softmax(x,dim=-1)
        ''',{'relu':True})
        self.assertEqual(counts(result),{'ReLU':1,'Softmax':1})
        self.assertTrue(any(i['reason']=='data_or_unresolved_branch' for i in result['issues']))

    def test_helper_relative_import_and_tensor_matmul_cast(self):
        result=run('''
            import torch
            from .helper import project
            class Model:
                def __init__(self, config):pass
                def forward(self,x):
                    dtype=x.dtype
                    x=project(x,x)
                    return x.to(dtype).to(device='cpu')
        ''',extra={'fixture.helper':'''def project(q,k):\n    return q @ k\n'''})
        self.assertEqual(counts(result),{'MatMul':1,'Convert':1})

    def test_modulelist_slice_and_sequential(self):
        result=run('''
            from torch import nn
            class Model:
                def __init__(self,config):
                    self.layers=nn.ModuleList([nn.Linear(4,4) for _ in range(config.depth)])
                    self.tail=nn.Sequential(nn.Linear(4,4),nn.ReLU())
                def forward(self,x):
                    for layer in self.layers[:2]:x=layer(x)
                    return self.tail(x)
        ''',{'depth':5})
        self.assertEqual(counts(result),{'Linear':3,'ReLU':1})

    def test_forward_encode_decode_separate_scopes(self):
        result=run('''
            import torch.nn.functional as F
            class Model:
                def __init__(self,config):pass
                def encode(self,x):return F.relu(x)
                def decode(self,x):return F.gelu(x)
        ''',methods=('encode','decode'))
        self.assertEqual({r['entry_method'] for r in result['counts']},{'encode','decode'})
        self.assertEqual(len(result['method_results']),2)

    def test_source_is_never_executed_and_unrelated_helpers_excluded(self):
        result=run('''
            raise RuntimeError('must not execute')
            import torch.nn.functional as F
            def unused(x):return F.conv3d(x,x)
            class Model:
                def __init__(self,config):pass
                def forward(self,x):return F.relu(x)
        ''')
        self.assertEqual(counts(result),{'ReLU':1})
        self.assertFalse(result['coverage']['source_executed'])

    def test_optional_modality_presence_unknown_unless_explicit(self):
        source='''
            import torch.nn.functional as F
            class Model:
                def __init__(self,config):pass
                def forward(self,x,pixel_values=None):
                    if pixel_values is not None:
                        x=F.gelu(pixel_values)
                    return F.relu(x)
        '''
        unknown=run(source)
        self.assertEqual(counts(unknown),{'ReLU':1})
        explicit=run(source,inputs={'pixel_values':TensorSpec()})
        self.assertEqual(counts(explicit),{'GELU':1,'ReLU':1})

    def test_recursion_budget_is_visible(self):
        result=run('''
            class Model:
                def __init__(self,config):pass
                def forward(self,x):return self.forward(x)
        ''',max_calls=2)
        self.assertTrue(any(i['reason']=='recursive_forward_not_unrolled' for i in result['issues']))

    def test_verified_registry_is_one_attention_only_when_invoked(self):
        source='''
            import torch
            import torch.nn.functional as F
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            def eager_attention_forward(module,query,key,value):
                scores=torch.matmul(query,key.transpose(-1,-2))
                weights=F.softmax(scores,dim=-1)
                return torch.matmul(weights,value),weights
            class Model:
                def __init__(self,config):self.config=config
                def forward(self,x):
                    attention_interface=ALL_ATTENTION_FUNCTIONS.get_interface(self.config.backend,eager_attention_forward)
                    return attention_interface(self,x,x,x)
        '''
        result=run(source,{'backend':None})
        self.assertEqual(counts(result),{'Attention':1})
        unused=run(source.replace('return attention_interface(self,x,x,x)','return x'),{'backend':None})
        self.assertEqual(counts(unused),{})

    def test_unverified_registry_is_not_attention_by_name(self):
        result=run('''
            from another_library import ALL_ATTENTION_FUNCTIONS
            def eager_attention_forward(module,query,key,value):return query
            class Model:
                def __init__(self,config):pass
                def forward(self,x):
                    fn=ALL_ATTENTION_FUNCTIONS.get_interface(None,eager_attention_forward)
                    return fn(self,x,x,x)
        ''')
        self.assertEqual(counts(result),{})

    def test_missing_member_does_not_select_non_none_branch(self):
        result=run('''
            import torch.nn.functional as F
            class Model:
                def __init__(self,config):pass
                def forward(self,x):
                    if self.optional_head is not None:
                        x=F.gelu(x)
                    return F.relu(x)
        ''')
        self.assertEqual(counts(result),{'ReLU':1})
        self.assertTrue(any(i['reason']=='module_attribute_unresolved' for i in result['issues']))

    def test_property_getter_not_mistaken_for_non_none_value(self):
        result=run('''
            import torch.nn.functional as F
            class Model:
                def __init__(self,config):pass
                @property
                def optional_head(self):return None
                def forward(self,x):
                    if self.optional_head is not None:x=F.gelu(x)
                    return F.relu(x)
        ''')
        self.assertEqual(counts(result),{'ReLU':1})

    def test_inline_constructor_is_not_counted_until_instance_call(self):
        source='''
            from torch import nn
            class Model:
                def __init__(self,config):pass
                def forward(self,x):
                    unused=nn.Linear(4,4)
                    used=nn.Linear(4,4)
                    return used(x)
        '''
        self.assertEqual(counts(run(source)),{'Linear':1})
        self.assertEqual(counts(run(source.replace('return used(x)','return x'))),{})

    def test_excluded_connector_is_separate_boundary_not_unknown(self):
        source='''
            from torch import nn
            class Connector:
                def __init__(self,config):self.proj=nn.Linear(4,4)
                def forward(self,x):return self.proj(x)
            class Model:
                def __init__(self,config):
                    self.vision=nn.Linear(4,4)
                    self.connector=Connector(config)
                    self.tail=nn.Linear(4,4)
                def forward(self,x):return self.tail(self.connector(self.vision(x)))
        '''
        def boundary(root):
            child=root['structure'].context(root['instance'])['env']['self']['connector']
            return {'exclude_instance_ids':[id(child)],'component_role':'vision_encoder',
                    'scope':'vision_without_connector','instance_path':'model'}
        result=run(source,root_options=boundary)
        self.assertEqual(counts(result),{'Linear':2})
        self.assertEqual(len(result['excluded_boundaries']),1)
        self.assertEqual(result['excluded_boundaries'][0]['definition_calls'],1)
        self.assertFalse(any(i['reason']=='excluded_component_boundary' for i in result['issues']))
        self.assertTrue(all(row['component_role']=='vision_encoder' and row['scope']=='vision_without_connector' for row in result['counts']))

    def test_boundary_record_output_preserves_downstream_tensor(self):
        source='''
            import torch.nn.functional as F
            class Vision:
                def __init__(self,config):pass
                def forward(self,x):return F.gelu(x)
            class Model:
                def __init__(self,config):self.vision=Vision(config)
                def forward(self,x):return self.vision(x).last_hidden_state.softmax(dim=-1)
        '''
        result=run(source,root_options={'exclude_instance_paths':['model.vision'],
                                       'excluded_output_specs':{'model.vision':{'kind':'record','fields':['last_hidden_state']}}})
        self.assertEqual(counts(result),{'Softmax':1})

    def test_sequential_connector_root_and_parent_boundary(self):
        source='''
            from torch import nn
            class Model:
                def __init__(self,config):self.connector=nn.Sequential(nn.Linear(4,4),nn.GELU(),nn.Linear(4,4))
                def forward(self,x):return self.connector(x)
        '''
        def child(root):
            container=root['structure'].context(root['instance'])['env']['self']['connector']
            return {'instance':container,'component':'connector','component_role':'connector','instance_path':'model.connector',
                    'module':'torch.nn.modules.container','class_name':'Sequential','input_bindings':{'hidden_states':{'kind':'tensor','shape':[1,5,4]}}}
        result=run(source,root_options=child)
        self.assertEqual(counts(result),{'Linear':2,'GELU':1})
        def excluded(root):
            container=root['structure'].context(root['instance'])['env']['self']['connector']
            return {'exclude_instance_ids':[id(container)]}
        parent=run(source,root_options=excluded)
        self.assertEqual(counts(parent),{})
        self.assertEqual(len(parent['excluded_boundaries']),1)

    def test_child_hidden_states_binding_resolves_shape_and_exact_loops(self):
        result=run('''
            from torch import nn
            class Model:
                def __init__(self,config):self.layers=nn.ModuleList([nn.Linear(4,4) for _ in range(config.depth)])
                def forward(self,hidden_states=None):
                    if hidden_states is None:return None
                    if hidden_states.ndim==3:
                        for layer in self.layers:hidden_states=layer(hidden_states)
                    return hidden_states
        ''',{'depth':3},root_options={'component':'vision','component_role':'vision_encoder','instance_path':'model.visual',
                                   'input_bindings':{'hidden_states':{'kind':'tensor','shape':[1,7,4],'presence':True}}})
        self.assertEqual(counts(result),{'Linear':3})


if __name__=='__main__':unittest.main()
