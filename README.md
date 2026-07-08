# Location Matters: Frequency-Spatial Dual Space Adaptation for Cross-Domain
## Framework
![Framework](framework.png)
## Requirements

Download training and testing datasets for evaluation.

### Target domains: 
* **Deepglobe**:
  
    Home: http://deepglobe.org/

    Direct: https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset   

    Data Preprocessing Code: Please refer [preprocess_deepglobe.py](https://github.com/niejiahao1998/IFA/tree/master/data/preprocess_deepglobe.py) or [PATNet repo](https://github.com/slei109/PATNet).

* **ISIC2018**:
  
    Home: http://challenge2018.isic-archive.com

    Direct (must login): https://challenge.isic-archive.com/data#2018

    Class Information: data/isic/class_id.csv

    Data Preprocessing Code: Please refer [preprocess_isic.py](https://github.com/niejiahao1998/IFA/tree/master/data/preprocess_isic.py) or [PATNet repo](https://github.com/slei109/PATNet).

* **Chest X-ray**:
  
    Home: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4256233/

    Direct: https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels

* **FSS-1000**:
  
    Home: https://github.com/HKUSTCV/FSS-1000

    Direct: https://drive.google.com/file/d/16TgqOeI_0P41Eh3jWQlxlRXG9KIqtMgI/view
### Pre-trained Weight

 Download pre-trained ResNet models  and SAM weights.

[SAM base version weight](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)

[Pre-trained ResNet model weight](https://drive.google.com/drive/folders/1oeDfNks2ToOlsDlMArozLx2z2l1QDP51)

### Trained Models
For the purpose of anonymity, we provide weight downloads via Baidu Netdisk and Quark Netdisk. Upon acceptance, a Google Drive link will be provided.

Download pre-trained ResNet models: [Quark Netdisk](https://pan.quark.cn/s/9468e5b085ce), [Baidu Netdisk](https://pan.baidu.com/s/1IEKx6SnjEZQWxOaYgiPeag?pwd=e6wn)
## Evaluate our models
Please run the script file run.sh to evaluate our models.  Here is an example:

```
CUDA_VISIBLE_DEVICES=0 python -W ignore test.py
```

## Related Repositories

This repository is built upon the foundations of [GPRN](https://github.com/CVL-hub/GPRN), [Segment Anything](https://github.com/facebookresearch/segment-anything), [MGCL](https://github.com/LiShuo1001/MGCL), [IFA](https://github.com/niejiahao1998/IFA), [VRP-SAM](https://github.com/syp2ysy/VRP-SAM), [MaskSLIC](https://github.com/benjaminirving/maskSLIC). We are very grateful for their contribution!
