"""Inference on complete public GenD safetensors. No remote Python or auxiliary pretrained weights."""
import time
from pathlib import Path
from protocol import require, sha
MODELS={
    'clip': ('GenD_CLIP_L_14','891ce014a0308386c4d7d25b3dcf436a22db5504',
             1215928160,'d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833'),
    'dino': ('GenD_DINOv3_L','7c6ce541b303c0a10d9a509fffc0eb772bfad9cb',
             1212579400,'76d45aa5528a9f82520b8c251578248ea4569e32ea2bf5b4e7cd850bbe51f1aa')}
def fetch(name,where):
    import requests
    repo,revision,size,expected=MODELS[name]
    path=Path(where)/'model.safetensors'
    url=f'https://huggingface.co/yermandy/{repo}/resolve/{revision}/model.safetensors'
    for i in range(4):
        try:
            print('Downloading',repo,'attempt',i+1,flush=True)
            with requests.get(url+('?download=true' if i%2==0 else ''),stream=True,timeout=(30,120)) as resp:
                require(resp.status_code==200,f'Checkpoint HTTP status {resp.status_code}')
                with path.open('wb') as f:
                    for j,b in enumerate(resp.iter_content(2**20)):
                        f.write(b)
                        if j%100==0: print(f'{repo} {f.tell()/2**20:.0f}/{size/2**20:.0f} MiB',flush=True)
            require(path.stat().st_size==size and sha(path)==expected,'Wrong checkpoint bytes or digest')
            print('Verified',repo,expected,flush=True)
            return
        except Exception as e:
            print('Checkpoint transfer failed',type(e).__name__,flush=True)
            if i==3: raise RuntimeError('Checkpoint unavailable or incomplete. No model substitution.') from None
            time.sleep(4*(i+1))

def load(name,path):
    import torch
    import transformers
    from safetensors.torch import load_file
    from types import SimpleNamespace
    require(transformers.__version__=='4.56.2','Unexpected Transformers')
    require(sha(path)==MODELS[name][-1],'Weight mismatch')
    src=load_file(str(path),device='cpu')
    head=torch.nn.Linear(1024,2)
    head.load_state_dict({k:src.pop('model.linear.'+k) for k in ('weight','bias')},strict=True)
    if name=='clip':
        from transformers import CLIPVisionModel, CLIPVisionConfig
        cfg=CLIPVisionConfig(hidden_size=1024,intermediate_size=4096,num_hidden_layers=24,
            num_attention_heads=16,image_size=224,patch_size=14,hidden_act='quick_gelu',
            layer_norm_eps=1e-5,projection_dim=768)
        model=CLIPVisionModel(cfg)
        require(tuple(src.pop('feature_extractor.visual_projection.weight').shape)==(768,1024),'Projection')
        prefix='feature_extractor.'
    else:
        from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel
        from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
        cfg=DINOv3ViTConfig(image_size=224,patch_size=16,hidden_size=1024,intermediate_size=4096,
            num_hidden_layers=24,num_attention_heads=16,num_register_tokens=4,
            query_bias=True,key_bias=False,value_bias=True,proj_bias=True,mlp_bias=True)
        model=DINOv3ViTModel(cfg)
        prefix='feature_extractor.backbone.'
    require(all(k.startswith(prefix) for k in src),'Unexpected keys')
    model.load_state_dict({k[len(prefix):]:v for k,v in src.items()},strict=True)
    del src
    model.eval().requires_grad_(False).cuda()
    head.eval().requires_grad_(False).cuda()
    def tensor(t):return torch.tensor(t,device='cuda').view(1,3,1,1)
    mu=tensor([.485,.456,.406]); sd=tensor([.229,.224,.225])
    cm=tensor([.48145466,.4578275,.40821073]); cs=tensor([.26862954,.26130258,.27577711])
    class FrameMean:
        outputs=('deployed',)
        @torch.no_grad()
        def __call__(self,x):
            b,t=x.shape[:2]
            f=x.reshape(-1,3,224,224)
            if name=='clip':f=(f*sd+mu-cm)/cs
            seq=[]
            for images in f.split(8):
                result=model(pixel_values=images,return_dict=True)
                features=result.pooler_output if name=='clip' else result.last_hidden_state[:,0]
                seq.append(head(torch.nn.functional.normalize(features,dim=-1)).softmax(-1)[:,1])
            return {'deployed':torch.cat(seq).reshape(b,t).mean(1)}
    return SimpleNamespace(scorer=FrameMean()),MODELS[name][-1]
