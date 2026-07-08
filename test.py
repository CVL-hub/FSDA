import copy
import numpy as np
from matplotlib import pyplot as plt
from einops import repeat
from model.FDSA import FDSA
from util.utils import count_params, set_seed, mIOU
import torch
from tqdm import tqdm
from SAM_refine import SAM_pred
from data.dataset import FSSDataset
torch.autograd.set_detect_anomaly(True)
import argparse
import yaml


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,default='config/all_datasets.yaml',help='Path to YAML config file')
    args, _ = parser.parse_known_args()

    with open(args.config, 'r') as f:
        all_cfg = yaml.safe_load(f)

    # 添加 common 参数
    for key, value in all_cfg.get('common', {}).items():
        arg_type = type(value)
        if isinstance(value, bool):
            parser.add_argument(f'--{key}', default=value, action='store_true' if value else 'store_false')
        else:
            parser.add_argument(f'--{key}', type=arg_type, default=value)

    # 添加每个数据集参数，前缀 datasetname_
    for ds_name, ds_cfg in all_cfg.items():
        if ds_name == 'common':
            continue
        for key, value in ds_cfg.items():
            arg_type = type(value)
            full_key = f"{ds_name}_{key}"
            if isinstance(value, bool):
                parser.add_argument(f'--{full_key}', default=value, action='store_true' if value else 'store_false')
            else:
                parser.add_argument(f'--{full_key}', type=arg_type, default=value)

    return parser.parse_args()

def override_args_by_dataset(args, dataset_name):
    args = copy.deepcopy(args)
    arg_dict = vars(args)
    prefix = f"{dataset_name}_"
    for k in list(arg_dict.keys()):
        if k.startswith(prefix):
            new_key = k[len(prefix):]
            setattr(args, new_key, arg_dict[k])
    return args


def evaluate(model, SAM, dataloader, dataset_name, args):
    tbar = tqdm(dataloader)

    if dataset_name == 'fss':
        num_classes = 1000
    elif dataset_name == 'deepglobe':
        num_classes = 6
    elif dataset_name == 'isic':
        num_classes = 3
    elif dataset_name == 'lung':
        num_classes = 1


    print(f"\n--> [Dataset: {dataset_name}] alpha={args.alpha}, sigma = {args.sigma}, weight = {args.weight}")

    metric = mIOU(num_classes)
    inference_times = []  # 存储每次推理时间
    for i, (img_s_list, mask_s_list, img_q, mask_q, cls, _, id_q) in enumerate(tbar):
        img_s_list = img_s_list.permute(1, 0, 2, 3, 4)
        mask_s_list = mask_s_list.permute(1, 0, 2, 3)

        img_s_list = img_s_list.numpy().tolist()
        mask_s_list = mask_s_list.numpy().tolist()

        img_q, mask_q = img_q.cuda(), mask_q.cuda()
        for k in range(len(img_s_list)):
            img_s_list[k] = torch.Tensor(img_s_list[k]).cuda()
            mask_s_list[k] = torch.Tensor(mask_s_list[k]).cuda()


        cls = cls + 1
        cls = repeat(cls, 'b -> b h w', h=mask_q.shape[1], w=mask_q.shape[2]).cuda()  # cls: (b, h, w)
        with torch.no_grad():
            out_ls = model(img_s_list, mask_s_list, img_q, mask_q, dataset_name)
            pred = torch.argmax(out_ls[0], dim=1)
            if args.post_refine:
                pred, _ = SAM(query_img=img_q, prediction=out_ls[0], origin_pred=out_ls[2])
                pred = torch.argmax(pred, dim=1)

        pred[pred == 1] = cls[pred == 1]  # pred: (b, h, w)
        mask_q[mask_q == 1] = cls[mask_q == 1].to(dtype=mask_q.dtype)
        metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())
        tbar.set_description("Testing mIOU: %.2f" % (metric.evaluate() * 100.0))
    return metric.evaluate() * 100.0


def test(checkpoint_path, model,testloader,args, dataset_name):
    print('Evaluating model:', checkpoint_path)

    checkpoint = torch.load(checkpoint_path,weights_only=True)
    model.load_state_dict(checkpoint, strict=False)
    SAM = SAM_pred(args)
    print('\nParams: %.1fM' % count_params(model))
    best_model = model.cuda()
    SAM = SAM.cuda()
    SAM = SAM.eval()
    print('\nParams: %.1fM' % count_params(model))

    print('\nEvaluating on 5 seeds.....')
    total_miou = 0.0
    model.eval()
    for seed in range(5):
        print('\nRun %i:' % (seed + 1))
        set_seed(args.seed + seed)

        miou = evaluate(best_model, SAM, testloader, dataset_name, args)
        total_miou += miou

    print('\n' + '*' * 32)
    print('Averaged mIOU on 5 seeds: %.2f' % (total_miou / 5))
    print('*' * 32 + '\n')

def main():
    args = parse_args()
    print('\n' + str(args))
    dataset_names = ['deepglobe', 'isic', 'fss', 'lung']
    FSSDataset.initialize(img_size=400, datapath=args.data_root)
    _, testloader_1 = FSSDataset.build_dataloader(dataset_names[0], args.batch_size, 4, '0', 'val', args.shot)
    _, testloader_2 = FSSDataset.build_dataloader(dataset_names[1], args.batch_size, 4, '0', 'val', args.shot)
    _, testloader_3 = FSSDataset.build_dataloader(dataset_names[2], args.batch_size, 4, '0', 'val', args.shot)
    _, testloader_4 = FSSDataset.build_dataloader(dataset_names[3], args.batch_size, 4, '0', 'val', args.shot)
    testloaders = [testloader_1, testloader_2, testloader_3, testloader_4]


    checkpoint_path = [
        '/outputs/deepglobe.pth',
        '/outputs/isic.pth',
        '/outputs/fss.pth',
        '/outputs/lung.pth',
    ]

    for i in range(3,4):
        args = override_args_by_dataset(args, dataset_names[i])
        model = FDSA(args.backbone, args.refine, args.shot, args)
        test(checkpoint_path[i], model, testloaders[i], args, dataset_names[i])

if __name__ == '__main__':
    main()



