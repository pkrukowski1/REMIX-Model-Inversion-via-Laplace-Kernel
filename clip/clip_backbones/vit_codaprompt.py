import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import torchvision.models as models
from torch.autograd import Variable
# from .vit import VisionTransformer
import numpy as np
import copy
import math
import os
from functools import partial
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from clip_backbones.myclip import create_model_and_transforms, ResidualAttentionBlock_IVLP

# the backbone of the official code: timm 0.4.12's vit_base_patch16_224, i.e. the AugReg ViT-B/16 pre-trained on
# ImageNet-21k and fine-tuned on ImageNet-1k (in timm >= 0.9 plain vit_base_patch16_224 is another fine-tune, augreg2)
OFFICIAL_VIT = 'vit_base_patch16_224.augreg_in21k_ft_in1k'
# the backbone of the official VPT code (KMnP/vpt, MODEL_ZOO 'sup_vitb16_imagenet21k'): Google's original ImageNet-21k
# ViT-B/16, https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz renamed as in its README
VPT_VIT = 'imagenet21k_ViT-B_16.npz'
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# note - ortho init has not been found to help l2p/dual prompt
def tensor_prompt(a, b, c=None, ortho=False):
    if c is None:
        p = torch.nn.Parameter(torch.empty(a,b), requires_grad=True)
    else:
        p = torch.nn.Parameter(torch.empty(a,b,c), requires_grad=True)
    if ortho:
        nn.init.orthogonal_(p)
    else:
        nn.init.uniform_(p)
        # nn.init.normal_(p, std=0.02)
    return p    


class PromptLearner(nn.Module):
    # def __init__(self, emb_d=768, key_dim=512, prompt_param=[10,20,6]):
    def __init__(self, args, emb_d=768, key_dim=768, prompt_param=[100,5,0]):
# class DualPrompt(nn.Module):
#     def __init__(self, emb_d, n_tasks, prompt_param, key_dim=768):
        super().__init__()
        self.args = args
        self.task_count = 0
        self.emb_d = emb_d
        self.key_d = key_dim
        self.n_tasks = int(args.get('nb_tasks') or 10)
        self._init_smart(emb_d, prompt_param)

        # e prompt init
        for e in self.e_layers:
            # for model saving/loading simplicity, we init the full paramaters here
            # however, please note that we reinit the new components at each task
            # in the "spirit of continual learning", as we don't know how many tasks
            # we will encounter at the start of the task sequence
            #
            # in the original paper, we used ortho init at the start - this modification is more 
            # fair in the spirit of continual learning and has little affect on performance
            e_l = self.e_p_length
            p = tensor_prompt(self.e_pool_size, e_l, emb_d)
            k = tensor_prompt(self.e_pool_size, self.key_d)
            a = tensor_prompt(self.e_pool_size, self.key_d)
            p = self.gram_schmidt(p)
            k = self.gram_schmidt(k)
            a = self.gram_schmidt(a)
            setattr(self, f'e_p_{e}',p)
            setattr(self, f'e_k_{e}',k)
            setattr(self, f'e_a_{e}',a)

    def _init_smart(self, emb_d, prompt_param):
        # prompt_param = [100,8,0]
        # prompt basic param
        # self.e_pool_size = int(prompt_param[0]) #100
        # self.e_p_length = int(prompt_param[1])
        # self.e_layers = [0,1,2,3,4]
        
        self.e_pool_size = self.args['pool_size']
        self.e_p_length = self.args['n_ctx_vision']
        self.e_layers = range(self.args['prompt_depth_vision'])

        # strenth of ortho penalty
        self.ortho_mu = float(self.args.get('ortho_mu', 0.0))

        # prompt_mode 'prefix': the official CODA-Prompt, prompts as key/value prefixes of the attention (split in
        # halves); 'token': prompts appended to the tokens (layer 0) and replaced (later prompted layers). Default:
        # prefix with coda_recipe official, token otherwise
        mode = self.args.get('prompt_mode') or ('prefix' if self.args.get('coda_recipe') == 'official' else 'token')
        self.prefix = mode == 'prefix'
        
    def process_task_count(self):
        self.task_count += 1
        if self.task_count == self.n_tasks:
            return

        # in the spirit of continual learning, we will reinit the new components
        # for the new task with Gram Schmidt
        #
        # in the original paper, we used ortho init at the start - this modification is more 
        # fair in the spirit of continual learning and has little affect on performance
        # 
        # code for this function is modified from:
        # https://github.com/legendongary/pytorch-gram-schmidt/blob/master/gram_schmidt.py
        for e in self.e_layers:
            K = getattr(self,f'e_k_{e}')
            A = getattr(self,f'e_a_{e}')
            P = getattr(self,f'e_p_{e}')
            k = self.gram_schmidt(K)
            a = self.gram_schmidt(A)
            p = self.gram_schmidt(P)
            setattr(self, f'e_p_{e}',p)
            setattr(self, f'e_k_{e}',k)
            setattr(self, f'e_a_{e}',a)

    # code for this function is modified from:
    # https://github.com/legendongary/pytorch-gram-schmidt/blob/master/gram_schmidt.py
    def gram_schmidt(self, vv):

        def projection(u, v):
            denominator = (u * u).sum()

            if denominator < 1e-8:
                return None
            else:
                return (v * u).sum() / denominator * u

        # check if the tensor is 3D and flatten the last two dimensions if necessary
        is_3d = len(vv.shape) == 3
        if is_3d:
            shape_2d = copy.deepcopy(vv.shape)
            vv = vv.view(vv.shape[0],-1)

        # swap rows and columns
        vv = vv.T

        # process matrix size
        nk = vv.size(1)
        uu = torch.zeros_like(vv, device=vv.device)

        # get starting point
        pt = int(self.e_pool_size / (self.n_tasks))
        s = int(self.task_count * pt)
        f = int((self.task_count + 1) * pt)
        if s > 0:
            uu[:, 0:s] = vv[:, 0:s].clone()
        for k in range(s, f):
            redo = True
            while redo:
                redo = False
                vk = torch.randn_like(vv[:,k]).to(vv.device)
                uk = 0
                for j in range(0, k):
                    if not redo:
                        uj = uu[:, j].clone()
                        proj = projection(uj, vk)
                        if proj is None:
                            redo = True
                            print('restarting!!!')
                        else:
                            uk = uk + proj
                if not redo: uu[:, k] = vk - uk
        for k in range(s, f):
            uk = uu[:, k].clone()
            uu[:, k] = uk / (uk.norm())

        # undo swapping of rows and columns
        uu = uu.T 

        # return from 2D
        if is_3d:
            uu = uu.view(shape_2d)
        
        return torch.nn.Parameter(uu) 

    def forward(self, x_querry, l, x_block, train=False, task_id=None, if_print=False):

        # e prompts
        e_valid = False
        if l in self.e_layers:
            e_valid = True
            B, C = x_querry.shape

            K = getattr(self, f'e_k_{l}')
            A = getattr(self, f'e_a_{l}')
            p = getattr(self, f'e_p_{l}')
            pt = int(self.e_pool_size / (self.n_tasks))
            s = int(self.task_count * pt)
            f = int((self.task_count + 1) * pt)
            
            # freeze/control past tasks
            if train:
                if self.task_count > 0:
                    K = torch.cat((K[:s].detach().clone(),K[s:f]), dim=0)
                    A = torch.cat((A[:s].detach().clone(),A[s:f]), dim=0)
                    p = torch.cat((p[:s].detach().clone(),p[s:f]), dim=0)
                else:
                    K = K[s:f]
                    A = A[s:f]
                    p = p[s:f]
            else:
                K = K[0:f]
                A = A[0:f]
                p = p[0:f]

            # with attention and cosine sim
            # (b x 1 x d) * soft([1 x k x d]) = (b x k x d) -> attention = k x d
            a_querry = torch.einsum('bd,kd->bkd', x_querry, A)
            # # (b x k x d) - [1 x k x d] = (b x k) -> key = k x d
            n_K = nn.functional.normalize(K, dim=1)
            q = nn.functional.normalize(a_querry, dim=2)
            aq_k = torch.einsum('bkd,kd->bk', q, n_K)
            if if_print:
                # print(aq_k.shape)
                print(aq_k[0], torch.sum(aq_k[0]))
            # (b x 1 x k x 1) * [1 x plen x k x d] = (b x plen x d) -> prompt = plen x k x d
            P_ = torch.einsum('bk,kld->bld', aq_k, p)

            # select prompts
            # i = int(self.e_p_length/2)
            # Ek = P_[:,:i,:]
            # Ev = P_[:,i:,:]
            # E_ = P_

            # ortho penalty
            if train and self.ortho_mu > 0:
                loss = ortho_penalty(K) * self.ortho_mu
                loss += ortho_penalty(A) * self.ortho_mu
                loss += ortho_penalty(p.view(p.shape[0], -1)) * self.ortho_mu
            else:
                loss = 0
        else:
            loss = 0

        # combine prompts for prefix tuning
        if e_valid and self.prefix:
            i = int(self.e_p_length / 2)
            p_return = [P_[:, :i, :], P_[:, i:, :]]
        elif e_valid:
            p_return = P_
        else:
            p_return = None

        # return
        return p_return, loss, x_block


def ortho_penalty(t):
    return ((t @ t.T - torch.eye(t.shape[0], device=t.device))**2).mean()


class CustomViT(nn.Module):
    # output_tokens: torch.jit.Final[bool]

    def __init__(self, cfg, n_classes, clip_model):
        super().__init__()
        self.clip_model = clip_model
        vit = self.clip_model.visual
        self.input_patchnorm = vit.input_patchnorm
        self.grid_size = vit.grid_size
        self.patch_size = vit.patch_size
        self.patchnorm_pre_ln = vit.patchnorm_pre_ln
        self.conv1 = vit.conv1
        self.class_embedding = vit.class_embedding
        self.positional_embedding = vit.positional_embedding
        self.patch_dropout = vit.patch_dropout
        self.ln_pre = vit.ln_pre
        # self.transformer = vit.transformer
        self.transformer_blocks = vit.transformer.resblocks
        self.attn_pool = vit.attn_pool
        self.ln_post = vit.ln_post
        self._global_pool = vit._global_pool
        self.output_tokens = vit.output_tokens
        self.proj = vit.proj
        self.embed_dim = 768
        self.feature_dim = 768
        # TODO: consider removing bias
        self.head = nn.Linear(self.feature_dim, n_classes) if n_classes > 0 else nn.Identity()

        if cfg.get('prompt_type') == 'vpt':
            self.prompt = VPTPrompt(cfg)
            for blk in self.transformer_blocks:
                blk.__class__ = VPTBlock
            # the official VPT head (models/mlp.py, no hidden layer): Kaiming-normal weights (fan out), bias of prior 0.01
            nn.init.kaiming_normal_(self.head.weight, a=0, mode='fan_out')
            nn.init.constant_(self.head.bias, -math.log((1 - 0.01) / 0.01))
        else:
            self.prompt = PromptLearner(cfg)
            if self.prompt.prefix:
                for blk in self.transformer_blocks:
                    blk.__class__ = PrefixBlock
                    blk.attn.__class__ = PrefixMultiheadAttention

    # def _global_pool(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    #     if self.global_average_pool:
    #         return x.mean(dim=1), x
    #     else:
    #         return x[:, 0], x[:, 1:]

    def forward_feature(self, x: torch.Tensor, prompt=None, q=None, train=False, task_id=None, if_print=False,
                        skip_conv=False):
        if not skip_conv:
            # to patches - whether to use dual patchnorm - https://arxiv.org/abs/2302.01327v1
            if self.input_patchnorm:
                # einops - rearrange(x, 'b c (h p1) (w p2) -> b (h w) (c p1 p2)')
                x = x.reshape(
                    x.shape[0], x.shape[1], self.grid_size[0], self.patch_size[0],
                    self.grid_size[1], self.patch_size[1]
                )
                x = x.permute(0, 2, 4, 1, 3, 5)
                x = x.reshape(x.shape[0], self.grid_size[0] * self.grid_size[1], -1)
                x = self.patchnorm_pre_ln(x)
                x = self.conv1(x)
            else:
                x = self.conv1(x)  # shape = [*, width, grid, grid]
                x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
                x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        else:
            x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
            x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        # class embeddings and positional embeddings
        x = torch.cat(
            [self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        
        # After positional embeddings, we will attach prompts with the model, remember only those
        # are trainable parameters here in whole image encoder.
        # if self.VPT_shallow:
        #     visual_ctx = self.VPT.expand(x.shape[0], -1, -1).half()
        #     x = torch.cat([x, visual_ctx], dim=1)
        # else:
        #     assert self.prompt_till_layer_visual == 0
            
        # Normal code as before

        # a patch_dropout of 0. would mean it is disabled and this function would do nothing but return what was passed in
        x = self.patch_dropout(x)
        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  # NLD -> LND
        # x = self.transformer(x)
        prompt_loss = torch.zeros((1,), device=x.device)
        for i, blk in enumerate(self.transformer_blocks):

            if prompt is not None:
                if train:
                    p_list, loss, x = prompt.forward(q, i, x, train=True, task_id=task_id, if_print=if_print)
                    prompt_loss += loss
                else:
                    p_list, _, x = prompt.forward(q, i, x, train=False, task_id=task_id)
                # if p_list is not None and i == 1:
                #     print(x[0,0,0:10])
                #     print(p_list[0][0,0,0:10])
                #     print(apple)
                # if p_list is not None:
                #     x = torch.concat((x[:,0,:].unsqueeze(1),p_list[0],p_list[1],x[:,1:,:]), dim=1)
                #     p_list = None
            else:
                p_list = None

            x = blk(x, layer=i, prompt=p_list)
        x = x.permute(1, 0, 2)  # LND -> NLD
        
        return x, prompt_loss

        # if self.attn_pool is not None:
        #     x = self.attn_pool(x)
        #     x = self.ln_post(x)
        #     pooled, tokens = self._global_pool(x)
        # else:
        #     pooled, tokens = self._global_pool(x)
        #     pooled = self.ln_post(pooled)

        # if self.proj is not None:
        #     pooled = pooled @ self.proj

        # if self.output_tokens:
        #     return pooled, tokens
        
        # return pooled, prompt_loss

    def query(self, x, skip_conv=False):
        with torch.no_grad():
            q, _ = self.forward_feature(x, skip_conv=skip_conv)
            return self.ln_post(q[:, 0, :])

    def forward(self, x, pen=False, train=False, task_id=None, if_print=False, skip_conv=False, norm_feat=False,
                q=None):

        if self.prompt is not None:
            if q is None and getattr(self.prompt, 'uses_query', True):
                q = self.query(x, skip_conv=skip_conv)
            out, prompt_loss = self.forward_feature(
                x, prompt=self.prompt, q=q, train=train, task_id=task_id, if_print=if_print, skip_conv=skip_conv)
            out = self.ln_post(out[:, 0, :])
            if norm_feat:
                out = F.normalize(out, dim=-1)
            # out = out[:, :25, :].mean(dim=1)
        else:
            assert 0
        #     out, _ = self.forward_feature(x)
        #     out = out[:,0,:]
        # out = out.view(out.size(0), -1)
        
        if not pen:
            out = self.head(out)
        if self.prompt is not None and train:
            return out, prompt_loss
        else:
            return out
    

class PrefixMultiheadAttention(nn.MultiheadAttention):
    """nn.MultiheadAttention with CODA-Prompt's prefixes: prompt keys and values (n, p, d) prepended to the keys and
    values after their projections, as the Attention of the official code (models/vit.py). Without a prefix it is
    nn.MultiheadAttention; called as a module either way, so its hooks see the same inputs."""

    def forward(self, query, key, value, *args, prefix=None, **kwargs):
        if prefix is None:
            return super().forward(query, key, value, *args, **kwargs)
        pk, pv = prefix
        length, n, d = query.shape
        heads, head_dim = self.num_heads, d // self.num_heads
        q, k, v = F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        k = torch.cat([pk.transpose(0, 1).to(k.dtype), k], dim=0)
        v = torch.cat([pv.transpose(0, 1).to(v.dtype), v], dim=0)
        q, k, v = (t.reshape(t.shape[0], n * heads, head_dim).transpose(0, 1) for t in (q, k, v))
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * head_dim ** -0.5, dim=-1)
        return self.out_proj(torch.bmm(attn, v).transpose(0, 1).reshape(length, n, d)), None


class PrefixBlock(ResidualAttentionBlock_IVLP):
    """The vision block with prefix prompts ([Ek, Ev] from PromptLearner with prompt_mode 'prefix'); other prompts as
    ResidualAttentionBlock_IVLP."""

    def forward(self, q_x, k_x=None, v_x=None, attn_mask=None, layer=None, prompt=None):
        if not isinstance(prompt, (list, tuple)):
            return super().forward(q_x, k_x=k_x, v_x=v_x, attn_mask=attn_mask, layer=layer, prompt=prompt)
        h = self.ln_1(q_x)
        x = q_x + self.ls_1(self.attn(h, h, h, need_weights=False, prefix=prompt)[0])
        return x + self.ls_2(self.mlp(self.ln_2(x)))


class VPTPrompt(nn.Module):
    """VPT-Deep (Jia et al., ECCV 2022; KMnP/vpt src/models/vit_prompt/vit.py): vpt_tokens prompt tokens for each of the
    first vpt_depth layers, shared by all tasks, initialised uniformly in +-sqrt(6 / (3 * 16 * 16 + d)), with dropout
    (vpt_dropout) on the prompts of every image. VPTBlock inserts them; no query."""
    uses_query = False

    def __init__(self, args, emb_d=768, patch_size=16):
        super().__init__()
        self.args = args
        self.task_count = 0
        self.prefix = False
        self.num_tokens = int(args.get('vpt_tokens', 10))
        self.e_layers = range(int(args.get('vpt_depth', 12)))
        val = math.sqrt(6. / float(3 * patch_size * patch_size + emb_d))
        self.prompt_embeddings = nn.Parameter(torch.zeros(len(self.e_layers), self.num_tokens, emb_d))
        nn.init.uniform_(self.prompt_embeddings.data, -val, val)
        self.prompt_dropout = nn.Dropout(float(args.get('vpt_dropout', 0.1)))

    def process_task_count(self):
        self.task_count += 1

    def forward(self, x_querry, l, x_block, train=False, task_id=None, if_print=False):
        if l not in self.e_layers:
            return None, 0, x_block
        n = x_querry.shape[0] if x_querry is not None else x_block.shape[1]
        return self.prompt_dropout(self.prompt_embeddings[l].expand(n, -1, -1)), 0, x_block


class VPTBlock(ResidualAttentionBlock_IVLP):
    """The vision block with VPT-Deep prompts (n, t, d): inserted after the class token at the first layer, replacing
    the previous layer's prompt outputs at the later ones (KMnP/vpt PromptedTransformer), in full precision."""

    def forward(self, q_x, k_x=None, v_x=None, attn_mask=None, layer=None, prompt=None):
        if prompt is not None:
            p = prompt.permute(1, 0, 2).to(q_x.dtype)
            q_x = torch.cat([q_x[:1], p, q_x[1 + (p.shape[0] if layer else 0):]], dim=0)
        return super().forward(q_x, k_x=k_x, v_x=v_x, attn_mask=attn_mask, layer=layer, prompt=None)


def vpt_vit_state_dict():
    """The official VPT backbone (weights/<VPT_VIT>, Google's .npz) as a timm state dict, read by timm's npz loader."""
    import timm
    from timm.models.vision_transformer import _load_weights
    path = os.path.join('weights', VPT_VIT)
    if not os.path.exists(path):
        raise SystemExit('Download https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz to ' + path)
    print('Loading {}'.format(path))
    model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=0)
    _load_weights(model, path)
    return model.state_dict()


def official_vit_state_dict():
    """The official backbone's weights: weights/<OFFICIAL_VIT>.pth when present (run from the CLIP code directory),
    otherwise downloaded by timm."""
    path = os.path.join('weights', OFFICIAL_VIT + '.pth')
    if os.path.exists(path):
        print('Loading {}'.format(path))
        return torch.load(path, map_location='cpu')
    import timm
    print('Downloading {} with timm'.format(OFFICIAL_VIT))
    return timm.create_model(OFFICIAL_VIT, pretrained=True).state_dict()


@torch.no_grad()
def load_official_vit(visual, sd):
    """Loads a timm ViT-B/16 (state dict sd) into the CLIP vision transformer, which then computes the official code's
    ViT (models/vit.py): no pre-norm (ln_pre -> Identity), exact GELU, LayerNorm eps 1e-6, and the bias of the patch
    embedding (CLIP's conv1 has none) added to the positional embeddings of the patches. The inversion splits the
    model as before, so PMI runs unchanged on it."""
    visual.conv1.weight.copy_(sd['patch_embed.proj.weight'])
    visual.class_embedding.copy_(sd['cls_token'][0, 0])
    pos = sd['pos_embed'][0].clone()
    pos[1:] += sd['patch_embed.proj.bias']
    visual.positional_embedding.copy_(pos)
    visual.ln_pre = nn.Identity()
    pairs = [('ln_1', 'norm1'), ('attn.out_proj', 'attn.proj'), ('ln_2', 'norm2'), ('mlp.c_fc', 'mlp.fc1'),
             ('mlp.c_proj', 'mlp.fc2')]
    for i, blk in enumerate(visual.transformer.resblocks):
        name = 'blocks.{}.'.format(i)
        blk.attn.in_proj_weight.copy_(sd[name + 'attn.qkv.weight'])
        blk.attn.in_proj_bias.copy_(sd[name + 'attn.qkv.bias'])
        for ours, theirs in pairs:
            m = blk.get_submodule(ours)
            m.weight.copy_(sd[name + theirs + '.weight'])
            m.bias.copy_(sd[name + theirs + '.bias'])
        blk.ln_1.eps = blk.ln_2.eps = 1e-6
        blk.mlp.gelu = nn.GELU()
    visual.ln_post.weight.copy_(sd['norm.weight'])
    visual.ln_post.bias.copy_(sd['norm.bias'])
    visual.ln_post.eps = 1e-6


def to_rgb(image):
    return image.convert('RGB')


def coda_transforms(cfg, mean, std):
    """The official code's transforms (dataloaders/utils.py): random resized crops (scale 0.08-1) and horizontal flips
    for training; for testing, resizing to 224 (CIFAR) or to 256 and a central 224 crop (the other datasets). Also the
    transform of the inversion's statistics: CLIP's light training augmentation (crops of scale 0.9-1), as before."""
    tail = [to_rgb, transforms.ToTensor(), transforms.Normalize(mean, std)]
    train = transforms.Compose([tail[0], transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()] + tail[1:])
    size = [transforms.Resize(224)] if cfg['dataset'].startswith('cifar') else [transforms.Resize(256),
                                                                               transforms.CenterCrop(224)]
    test = transforms.Compose(tail[:1] + size + tail[1:])
    stat = transforms.Compose([tail[0], transforms.RandomResizedCrop(224, scale=(0.9, 1.0),
                                                                     interpolation=InterpolationMode.BICUBIC)] + tail[1:])
    return train, test, stat


def get_vl_codaprompt(cfg, n_classes):
    print(f"Loading CLIP (backbone: {cfg['backbone_type']}.{cfg['pretrained_weight']})")
    # clip_model = load_clip_to_cpu(cfg)
    design_details = {"trainer": 'IVLP',
                          "vision_depth": 0,
                          "language_depth": 0,
                          "vision_ctx": 0,
                          "language_ctx": 0}

    clip_model, train_trfm, test_trfm, _ = create_model_and_transforms(cfg['backbone_type'], pretrained=cfg['pretrained_weight'], design_details=design_details)
    # clip_model = load_clip_to_cpu(cfg).float()

    # coda_recipe official: the official code's transforms (and, in models/codaprompt.py, its schedule and drop_last);
    # coda_backbone in21k: the official backbone of the method in place of CLIP's vision transformer, normalised as
    # there: CODA-Prompt's (images in [0, 1]) or VPT's (prompt_type vpt; ImageNet statistics)
    official = cfg.get('coda_recipe') == 'official'
    stat_trfm = train_trfm
    if cfg.get('coda_backbone') == 'in21k':
        if not official:
            raise SystemExit('--coda_backbone in21k needs --coda_recipe official')
        if cfg.get('prompt_type') == 'vpt':
            load_official_vit(clip_model.visual, vpt_vit_state_dict())
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        else:
            load_official_vit(clip_model.visual, official_vit_state_dict())
            mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    else:
        mean, std = clip_model.visual.image_mean, clip_model.visual.image_std
    if official:
        train_trfm, test_trfm, stat_trfm = coda_transforms(cfg, mean, std)
    print('Transforms: train {}, test {}'.format(train_trfm, test_trfm))

    print("Building custom CLIP")
    model = CustomViT(cfg, n_classes, clip_model.eval())

    print("Turning off gradients in both the image and the text encoder")
    for name, param in model.named_parameters():
        if not ("prompt" in name or "head" in name) :
            param.requires_grad_(False)
        # else:
        #     if "token_embedding" in name:
        #         param.requires_grad_(False)


    # Double check
    enabled = set()
    for name, param in model.named_parameters():
        if param.requires_grad:
            enabled.add(name)
    print(f"Parameters to be updated: {enabled}")
    print(f"Parameters count: {len(enabled)}")
    print(f"Total number of tunable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    model = model.to('cuda' if torch.cuda.is_available() else 'cpu')

    device_count = torch.cuda.device_count()
    if device_count > 1:
        print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
        model = nn.DataParallel(model)

    return model, train_trfm, test_trfm, stat_trfm
