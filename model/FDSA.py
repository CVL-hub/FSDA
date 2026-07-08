import model.resnet as resnet
from SAM2pred import *
from .frequency import FreqGuidedFusion
from .resnet_adpter import ImageEncoder
import matplotlib.pyplot as plt
import cv2
from sklearn.cluster import KMeans

def get_batch_sift_centers(img_s_list, img_q, mask_s_list,K):
    B = img_s_list.shape[0]
    centers = []

    for b in range(B):
        # 提取单个样本
        img_s_tensor = img_s_list[b]        # (3, H, W)
        img_q_tensor = img_q[b]             # (3, H, W)
        mask_s_tensor = mask_s_list[b]      # (1, H, W) or (H, W)

        # 转为 OpenCV 格式
        img_s_cv = tensor_to_cv_image(img_s_tensor)
        img_q_cv = tensor_to_cv_image(img_q_tensor)
        mask_s_cv = tensor_to_cv_image(mask_s_tensor)

        # 计算单样本前景中心
        centers_b = get_foreground_centers_from_sift(img_s_cv,img_q_cv,mask_s_cv, K=K)
        centers.append(centers_b)  # 每个样本对应K个中心点

    return centers

def generate_gaussian_mask(height, width, center, sigma=40):
    y, x = np.ogrid[:height, :width]
    cx, cy = center
    mask = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
    return mask

def get_foreground_centers_from_sift(support_img, query_img, support_mask, K=3):
    orb = cv2.ORB_create(nfeatures=300)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)  # ORB需用NORM_HAMMING

    kp1, des1 = orb.detectAndCompute(support_img, None)
    kp2, des2 = orb.detectAndCompute(query_img, None)

    h, w = query_img.shape[:2]
    default_center = (w // 2, h // 2)

    if des1 is None or des2 is None:
        return [default_center] * K

    # 选取 support 中 mask > 0 的关键点
    foreground_kp1, foreground_des1 = [], []
    for k, d in zip(kp1, des1):
        x, y = int(k.pt[0]), int(k.pt[1])
        if 0 <= y < support_mask.shape[0] and 0 <= x < support_mask.shape[1] and support_mask[y, x] > 0:
            foreground_kp1.append(k)
            foreground_des1.append(d)

    if len(foreground_des1) == 0:
        ys, xs = np.where(support_mask > 0)
        if len(xs) > 0:
            center = (int(xs.mean()), int(ys.mean()))
        else:
            center = default_center
        return [center] * K

    foreground_des1 = np.array(foreground_des1)
    matches = bf.match(foreground_des1, des2)

    if len(matches) == 0:
        return [default_center] * K

    matches = sorted(matches, key=lambda x: x.distance)

    num_good = int(len(matches) * 0.5)
    matches = matches[:num_good]
    query_pts = np.array([kp2[m.trainIdx].pt for m in matches])

    if len(query_pts) >= 5:
        from scipy.stats import zscore
        z = np.abs(zscore(query_pts, axis=0))
        query_pts = query_pts[(z < 2).all(axis=1)]

    if len(query_pts) == 0:
        return [default_center] * K

    if len(query_pts) < K:
        center = tuple(map(int, np.mean(query_pts, axis=0)))
        return [center] * K

    kmeans = KMeans(n_clusters=K, random_state=42, n_init='auto').fit(query_pts)
    centers = [tuple(map(int, c)) for c in kmeans.cluster_centers_]

    # 可视化：

    # # 1. 可视化支持集原图
    # plt.subplot(2, 3, 1)
    # plt.imshow(support_img)
    # plt.title("Support Image")
    # plt.axis('off')
    #
    # # 2. 可视化查询集原图
    # plt.subplot(2, 3, 2)
    # plt.imshow(query_img)
    # plt.title("Query Image")
    # plt.axis('off')
    #
    # # 3. 可视化支持集掩码
    # plt.subplot(2, 3, 3)
    # plt.imshow(support_mask, cmap='gray')
    # plt.title("Support Mask")
    # plt.axis('off')
    #
    # # 4. 可视化支持集检测到的关键点
    # plt.subplot(2, 3, 4)
    # support_img_with_kp = cv2.drawKeypoints(support_img, foreground_kp1, None, color=(0, 255, 0))
    # plt.imshow(support_img_with_kp)
    # plt.title("Support Keypoints")
    # plt.axis('off')
    #
    # # 5. 可视化查询集关键点
    # plt.subplot(2, 3, 5)
    # query_img_with_kp = cv2.drawKeypoints(query_img, kp2, None, color=(0, 255, 0))
    # plt.imshow(query_img_with_kp)
    # plt.title("Query Keypoints")
    # plt.axis('off')
    #
    # # 6. 可视化查询集关键点中心
    # plt.subplot(2, 3, 6)
    # query_img_with_centers = query_img.copy()
    # for center in centers:
    #     cv2.circle(query_img_with_centers, center, 10, (255, 0, 0), -1)
    # plt.imshow(query_img_with_centers)
    # plt.title("Query Keypoints Centers")
    # plt.axis('off')
    # plt.tight_layout()
    # plt.show()

    return centers

def tensor_to_cv_image(tensor):
    array = tensor.detach().cpu().numpy()

    if array.ndim == 3 and array.shape[0] == 3:
        img = array.transpose(1, 2, 0)  # [C, H, W] → [H, W, C]
    else:
        img = array

    # 线性归一化到 [0, 255] 范围
    img_min, img_max = img.min(), img.max()
    img = (img - img_min) / (img_max - img_min)  # 归一化到 [0, 1]
    img = (img * 255).clip(0, 255).astype(np.uint8)  # 映射到 [0, 255]

    return img


def visualize_centers_with_plt(img_q, centers, prefix="query"):

    for b in range(1):
        img = tensor_to_cv_image(img_q[b])  # [H, W, 3] uint8
        centers_b = centers[b]  # [(x1,y1), (x2,y2), ...]

        plt.figure(figsize=(5, 5))
        plt.imshow(img)

        # 多个中心点
        for i, (x, y) in enumerate(centers_b):
            plt.scatter([x], [y], c='lime', s=50, marker='o')
            plt.text(x + 3, y + 3, f'{i}', color='white', fontsize=10)

        plt.title(f"{prefix}_{b} Centers (K={len(centers_b)})")
        plt.axis('off')
        plt.show()


class FDSA(nn.Module):
    def __init__(self, backbone, refine=True, shot=1, args=None):
        super(FDSA, self).__init__()
        self.backbone = resnet.__dict__[backbone](pretrained=True)
        self.encoder = ImageEncoder(self.backbone)
        self.refine = refine
        self.shot = shot
        self.args = args
        self.frequency= FreqGuidedFusion(400,400)

    def forward(self, img_s_list, mask_s_list, img_q, mask_q,dataset_name=None):
        if dataset_name == 'fss':K=1
        elif dataset_name == 'lung':K=1
        elif dataset_name == 'isic':K=1
        elif dataset_name == 'deepglobe':K=1
        elif dataset_name == 'pascal':K = 1

        b, c, h, w = img_q.shape

        weight = self.args.weight
        sigma = self.args.sigma
        center_q = get_batch_sift_centers(img_s_list[0], img_q, mask_s_list[0],K=K)
        feature_s_list = []

        for k in range(len(img_s_list)):
            s_0 = self.encoder(img_s_list[k], img_s_list[k], mask_s_list[k],None,sigma)
            if self.args.frequency:
                img_s_phase = self.frequency(img_s_list[k],img_s_list[k],mask_s_list[k])
                s_phase = self.encoder(img_s_phase, img_s_list[k], mask_s_list[k],None,sigma)
                s_0 = s_0 + weight * s_phase
                # img_s_list[k] = img_s_list[k] + weight*img_s_phase
                # s_0 = self.encoder(img_s_list[k], img_s_list[k], mask_s_list[k], None, sigma)
            feature_s_list.append(s_0)
            del s_0
        feature_s_ls = torch.cat(feature_s_list, dim=0)

        q_0 = self.encoder(img_q, img_s_list[0], mask_s_list[0],center_q,sigma)

        if self.args.frequency:
            img_q_phase = self.frequency(img_s_list[0], img_q, mask_s_list[0])
            q_phase = self.encoder(img_q_phase, img_s_list[0], mask_s_list[0], center_q, sigma)
            q_view = q_0
            q_0 = q_0 + weight * q_phase
            # img_q = img_q + weight*img_q_phase
            # center_q = get_batch_sift_centers(img_s_list[0], img_q, mask_s_list[0], K=K)
            # q_0 = self.encoder(img_q, img_s_list[0], mask_s_list[0], center_q, sigma)


        feature_q = q_0
        self.visualize_tensor(img_q)
        show_masks(mask_q)
        visualize_feature_tensor(feature_q, idx=0, method='mean', percentile_clip=(5, 99), title='Adapter')


        feature_fg_list = []
        feature_bg_list = []
        supp_out_ls = []
        for k in range(len(img_s_list)):
            feature_fg = self.masked_average_pooling(feature_s_list[k],
                                                     (mask_s_list[k] == 1).float())[None, :]
            feature_bg = self.masked_average_pooling(feature_s_list[k],
                                                     (mask_s_list[k] == 0).float())[None, :]
            feature_fg_list.append(feature_fg)
            feature_bg_list.append(feature_bg)
            if self.training:
                supp_similarity_fg = F.cosine_similarity(feature_s_list[k], feature_fg.squeeze(0)[..., None, None],dim=1)
                supp_similarity_bg = F.cosine_similarity(feature_s_list[k], feature_bg.squeeze(0)[..., None, None], dim=1)
                supp_out = torch.cat((supp_similarity_bg[:, None, ...], supp_similarity_fg[:, None, ...]), dim=1) * 10.0
                supp_out = F.interpolate(supp_out, size=(h, w), mode="bilinear", align_corners=True)
                supp_out_ls.append(supp_out)

        # average K foreground prototypes and K background prototypes
        FP = torch.mean(torch.cat(feature_fg_list, dim=0), dim=0).unsqueeze(-1).unsqueeze(-1)
        BP = torch.mean(torch.cat(feature_bg_list, dim=0), dim=0).unsqueeze(-1).unsqueeze(-1)

        if self.training:
            out_refine, out_1, supp_out_1, new_FP, new_BP, FP_1, FP_2, out_0 = self.iter_BFP(FP, BP, feature_s_ls,feature_q, self.refine)
        else:
            out_refine, out_1, FP_1, FP_2, out_0, BP_1 = self.iter_BFP(FP, BP, feature_s_ls, feature_q, self.refine)

        out_1 = F.interpolate(out_1, size=(h, w), mode="bilinear", align_corners=True)
        out_refine_origin = out_refine.clone()
        out_refine = F.interpolate(out_refine, size=(h, w), mode="bilinear", align_corners=True)
        out_0 = F.interpolate(out_0, size=(h, w), mode="bilinear", align_corners=True)
        out_ls = [out_refine, out_1]

        if self.training:
            fg_q = self.masked_average_pooling(feature_q, (mask_q == 1).float())[None, :].squeeze(0)
            bg_q = self.masked_average_pooling(feature_q, (mask_q == 0).float())[None, :].squeeze(0)

            self_similarity_fg = F.cosine_similarity(feature_q, fg_q[..., None, None], dim=1)
            self_similarity_bg = F.cosine_similarity(feature_q, bg_q[..., None, None], dim=1)
            self_out = torch.cat((self_similarity_bg[:, None, ...], self_similarity_fg[:, None, ...]), dim=1) * 10.0

            self_out = F.interpolate(self_out, size=(h, w), mode="bilinear", align_corners=True)
            supp_out = torch.cat(supp_out_ls, 0)

            out_ls.append(self_out)
            out_ls.append(supp_out)

        out_ls.append(out_refine_origin)
        out_ls.append(out_0)

        return out_ls

    def SSP_func(self, feature_q, out, flag=True):
        device = feature_q.device
        bs, c = feature_q.shape[:2]
        pred_1 = out.softmax(1)
        pred_2 = pred_1.view(bs, 2, -1)
        pred_fg = pred_2[:, 1]
        pred_bg = pred_2[:, 0]
        fg_ls = []
        bg_ls = []
        fg_local_ls = []
        bg_local_ls = []
        for epi in range(bs):
            f_h, f_w = feature_q[epi].shape[-2:]
            fg_mask = torch.zeros(f_h, f_w).to(torch.int64).to(device)
            bg_mask = torch.zeros(f_h, f_w).to(torch.int64).to(device=device)

            fg_thres = 0.7
            bg_thres = 0.6
            cur_feat = feature_q[epi].view(c, -1)

            if (pred_fg[epi] > fg_thres).sum() > 0:
                fg_feat = cur_feat[:, (pred_fg[epi] > fg_thres)]  # .mean(-1)
                fg_mask = pred_1[epi, 1, :, :] > fg_thres
            else:
                topk_fg = torch.topk(pred_fg[epi], 12).indices
                fg_feat = cur_feat[:, topk_fg]  # .mean(-1)
                topk_coords = torch.stack((topk_fg // f_w, topk_fg % f_w), dim=1)
                fg_mask[topk_coords[:, 0], topk_coords[:, 1]] = 1
            if (pred_bg[epi] > bg_thres).sum() > 0:
                bg_feat = cur_feat[:, (pred_bg[epi] > bg_thres)]  # .mean(-1)
                bg_mask = pred_1[epi, 0, :, :] > bg_thres
            else:
                topk_bg = torch.topk(pred_bg[epi], 12).indices
                bg_feat = cur_feat[:, topk_bg]  # .mean(-1)
                topk_coords_b = torch.stack((topk_bg // f_w, topk_bg % f_w), dim=1)
                bg_mask[topk_coords_b[:, 0], topk_coords_b[:, 1]] = 1

            # global proto
            fg_proto = fg_feat.mean(-1)
            bg_proto = bg_feat.mean(-1)
            fg_ls.append(fg_proto.unsqueeze(0))
            bg_ls.append(bg_proto.unsqueeze(0))

            # local proto
            fg_feat_norm = fg_feat / torch.norm(fg_feat, 2, 0, True)  # 1024, N1
            bg_feat_norm = bg_feat / torch.norm(bg_feat, 2, 0, True)  # 1024, N2
            cur_feat_norm = cur_feat / torch.norm(cur_feat, 2, 0, True)  # 1024, N3

            cur_feat_norm_t = cur_feat_norm.t()  # N3, 1024
            fg_sim = torch.matmul(cur_feat_norm_t, fg_feat_norm) * 2.0  # N3, N1
            bg_sim = torch.matmul(cur_feat_norm_t, bg_feat_norm) * 2.0  # N3, N2

            fg_sim = fg_sim.softmax(-1)
            bg_sim = bg_sim.softmax(-1)

            fg_proto_local = torch.matmul(fg_sim, fg_feat.t())  # N3, 1024
            bg_proto_local = torch.matmul(bg_sim, bg_feat.t())  # N3, 1024

            fg_proto_local = fg_proto_local.t().view(c, f_h, f_w).unsqueeze(0)  # 1024, N3
            bg_proto_local = bg_proto_local.t().view(c, f_h, f_w).unsqueeze(0)  # 1024, N3

            fg_local_ls.append(fg_proto_local)
            bg_local_ls.append(bg_proto_local)

        # global proto
        new_fg = torch.cat(fg_ls, 0).unsqueeze(-1).unsqueeze(-1)
        new_bg = torch.cat(bg_ls, 0).unsqueeze(-1).unsqueeze(-1)

        # local proto
        new_fg_local = torch.cat(fg_local_ls, 0).unsqueeze(-1).unsqueeze(-1)
        new_bg_local = torch.cat(bg_local_ls, 0)

        return new_fg, new_bg, new_fg_local, new_bg_local

    def similarity_func(self, feature_q, fg_proto, bg_proto):
        similarity_fg = F.cosine_similarity(feature_q, fg_proto, dim=1)
        similarity_bg = F.cosine_similarity(feature_q, bg_proto, dim=1)

        out = torch.cat((similarity_bg[:, None, ...], similarity_fg[:, None, ...]), dim=1) * 10.0
        return out

    def masked_average_pooling(self, feature, mask):
        mask = F.interpolate(mask.unsqueeze(1), size=feature.shape[-2:], mode='bilinear', align_corners=True)
        masked_feature = torch.sum(feature * mask, dim=(2, 3)) \
                         / (mask.sum(dim=(2, 3)) + 1e-5)
        return masked_feature


    def iter_BFP(self, FP, BP, feature_s_ls, feature_q, refine=True):
        out_0 = self.similarity_func(feature_q, FP, BP)
        SSFP_1, SSBP_1, ASFP_1, ASBP_1 = self.SSP_func(feature_q, out_0, True)
        FP_1 = FP * 0.5 + SSFP_1 * 0.5
        FP_use = FP_1.clone()
        BP_1 = SSBP_1 * 0.3 + ASBP_1 * 0.7
        BP_use = SSBP_1.clone()
        out_1 = self.similarity_func(feature_q, FP_1, BP_1)
        if refine:
            SSFP_2, SSBP_2, ASFP_2, ASBP_2 = self.SSP_func(feature_q, out_1, True)
            FP_2 = FP * 0.5 + SSFP_2 * 0.5
            BP_2 = SSBP_2 * 0.3 + ASBP_2 * 0.7
            FP_2 = FP * 0.5 + FP_1 * 0.2 + FP_2 * 0.3
            BP_2 = BP * 0.5 + BP_1 * 0.2 + BP_2 * 0.3
            out_refine = self.similarity_func(feature_q, FP_2, BP_2)
            out_refine = out_refine * 0.7 + out_1 * 0.3

        ###### SSP on support side
        if self.training:
            ### duplicate query prototype for support SSP if shot > 1
            if self.shot > 1:
                FP_nshot = FP.repeat_interleave(self.shot, dim=0)
                FP_1 = FP_1.repeat_interleave(self.shot, dim=0)
                BP_1 = BP_1.repeat_interleave(self.shot, dim=0)
            ### find the most similar part in support feature list
            supp_out_0 = self.similarity_func(feature_s_ls, FP_1, BP_1)
            ### SSP in support feature list
            SSFP_supp, SSBP_supp, ASFP_supp, ASBP_supp = self.SSP_func(feature_s_ls, supp_out_0, False)
            ### update prototype for support prediction
            if self.shot > 1:
                FP_supp = FP_nshot * 0.5 + SSFP_supp * 0.5
            else:
                FP_supp = FP * 0.5 + SSFP_supp * 0.5
            BP_supp = SSBP_supp * 0.3 + ASBP_supp * 0.7
            ### use updated prototype to search target in support feature list
            supp_out_1 = self.similarity_func(feature_s_ls, FP_supp, BP_supp)
            ### process prototype if shot > 1
            if self.shot > 1:
                for i in range(FP_supp.shape[0] // self.shot):
                    for j in range(self.shot):
                        if j == 0:
                            FP_supp_avg = FP_supp[i * self.shot + j]
                            pass
                            BP_supp_avg = BP_supp[i * self.shot + j]
                        else:
                            FP_supp_avg = FP_supp_avg + FP_supp[i * self.shot + j]
                            BP_supp_avg = BP_supp_avg + BP_supp[i * self.shot + j]

                    FP_supp_avg = FP_supp_avg / self.shot
                    BP_supp_avg = BP_supp_avg / self.shot
                    FP_supp_avg = FP_supp_avg.reshape(1, FP_supp.shape[1], FP_supp.shape[2], FP_supp.shape[3])
                    BP_supp_avg = BP_supp_avg.reshape(1, BP_supp.shape[1], BP_supp.shape[2], BP_supp.shape[3])
                    if i == 0:
                        new_FP_supp = FP_supp_avg
                        new_BP_supp = BP_supp_avg
                    else:
                        new_FP_supp = torch.cat((new_FP_supp, FP_supp_avg), dim=0)
                        new_BP_supp = torch.cat((new_BP_supp, BP_supp_avg), dim=0)

                FP_supp = new_FP_supp
                BP_supp = new_BP_supp

        if refine:
            if self.training:
                return out_refine, out_1, supp_out_1, FP_supp, BP_supp, FP_use, FP_2, out_0
            else:
                return out_refine, out_1, FP_use, FP_2, out_0, BP_use
        else:
            if self.training:
                return out_1, supp_out_1, FP_supp, BP_supp
            else:
                return out_1



    def visualize_tensor(self, tensor, idx=0, title_prefix='Image'):
        assert tensor.ndim == 4 and tensor.shape[1] == 3, "输入必须是 (bz,3,h,w) 的张量！"

        img = tensor[idx].cpu().permute(1, 2, 0).numpy()  # (3, H, W) -> (H, W, 3)

        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        img = img * std.numpy() + mean.numpy()
        img = img.clip(0, 1)

        plt.figure(figsize=(5, 5))
        plt.imshow(img)
        plt.title(f'{title_prefix} - RGB')
        plt.axis('off')
        plt.tight_layout()
        plt.show()

def show_masks(masks):
    masks = masks.detach().cpu()  # 转到 CPU
    plt.imshow(masks[0], cmap='gray')
    plt.axis('off')
    plt.show()

def visualize_feature_tensor(x, idx=0, method='max', title='Feature', save_path=None, percentile_clip=(97, 99), target_size=(400, 400)):
    assert method in ['mean', 'max']
    low_p, high_p = percentile_clip

    feat = x[idx].detach().cpu()  # [C, H, W]
    feat_map = feat.mean(0) if method == 'mean' else feat.max(0)[0]  # [H, W]

    # 插值回目标尺寸（例如400x400）
    feat_map = feat_map.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    feat_map = F.interpolate(feat_map, size=target_size, mode='bilinear', align_corners=False)
    feat_map = feat_map.squeeze().numpy()  # [H, W]

    # 百分位范围归一化，只保留高响应
    lower = np.percentile(feat_map, low_p)
    upper = np.percentile(feat_map, high_p)
    feat_map = np.clip((feat_map - lower) / (upper - lower + 1e-5), 0, 1)

    # 可视化
    plt.figure(figsize=(4, 4))
    plt.imshow(feat_map, cmap='jet', vmin=0, vmax=1)
    plt.axis('off')
    plt.title(title)

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    else:
        plt.show()