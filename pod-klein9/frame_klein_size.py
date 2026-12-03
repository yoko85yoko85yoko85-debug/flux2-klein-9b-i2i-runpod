"""Sizing and letterbox preprocessing matching FRAME Klein9 Image Studio."""
import math
import numpy as np
import torch
from PIL import Image, ImageOps

def dimensions(width,height,aspect,megapixels):
    ratio=width/height if aspect=='auto' else {'16:9':16/9,'9:16':9/16,'1:1':1,'4:3':4/3,'3:4':3/4}[aspect]
    total=float(megapixels)*1024*1024
    # JavaScript Math.round for nonnegative dimensions, including half ties.
    w=math.floor(math.sqrt(total*ratio)/32+0.5)*32
    h=math.floor(math.sqrt(total/ratio)/32+0.5)*32
    if not (256<=w<=2048 and 256<=h<=2048 and w*h<=4194304):
        raise ValueError(f'{w}×{h}: アプリの上限外です。MPを下げるか比率を変えてください（各辺256〜2048、最大4MP）。')
    return w,h

class FrameKleinSize:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'image':('IMAGE',),'aspect':(['auto','16:9','9:16','1:1','4:3','3:4'],),
          'megapixels':('FLOAT',{'default':1.0,'min':0.4,'max':4.0,'step':0.05})}}
    RETURN_TYPES=('IMAGE','INT','INT')
    RETURN_NAMES=('IMAGE','width','height')
    FUNCTION='resize'
    CATEGORY='FRAME/Klein9'
    def resize(self,image,aspect,megapixels):
        w,h=dimensions(image.shape[2],image.shape[1],aspect,megapixels)
        out=[]
        for frame in image:
            im=Image.fromarray((frame.detach().cpu().numpy()*255).clip(0,255).astype(np.uint8)).convert('RGB')
            im=ImageOps.pad(im,(w,h),method=Image.Resampling.LANCZOS,color='black')
            out.append(torch.from_numpy(np.asarray(im).copy()).float()/255)
        return torch.stack(out),w,h
NODE_CLASS_MAPPINGS={'FrameKleinSize':FrameKleinSize}
NODE_DISPLAY_NAME_MAPPINGS={'FrameKleinSize':'FRAME Klein9 サイズ・アスペクト比'}
