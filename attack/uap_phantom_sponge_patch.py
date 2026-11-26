import pickle
import random
from pathlib import Path
import torch
import numpy as np
import torchvision
from torchvision import transforms
import torch.nn as nn

from local_yolos.yolov5.utils.general import non_max_suppression, xyxy2xywh
from attacks_tools.early_stopping_patch import EarlyStopping

transt = transforms.ToTensor()
transp = transforms.ToPILImage()

def get_model(name):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if name == 'yolov5':
        # taken from https://github.com/ultralytics/yolov5
        from local_yolos.yolov5.models.experimental import attempt_load
        model = attempt_load('local_yolos/yolov5/weights/yolov5s.pt', device).eval()
    elif name == 'yolov4':
        # taken from https://github.com/WongKinYiu/PyTorch_YOLOv4
        from local_yolos.yolov4.models.models import Darknet, load_darknet_weights
        model = Darknet('local_yolos/yolov4/cfg/yolov4.cfg', img_size=640).to(device).eval()
        load_darknet_weights(model, 'local_yolos/yolov4/weights/yolov4.weights')
    elif name == 'yolov3':
        # taken from https://github.com/ultralytics/yolov3
        from local_yolos.yolov3 import hubconf
        model = hubconf.yolov3(pretrained=True, autoshape=False, device=device)
    return model

class IoU(nn.Module):
    """
    UNCHANGED. Kept purely as a MONITORING metric (preservation of ALL
    originally-detected objects vs. the clean image's own predictions).
    It is no longer part of the optimized loss -- see loss_function_gradient().
    """
    def __init__(self, conf_threshold, iou_threshold, img_size, device) -> None:
        super(IoU, self).__init__()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = device

    def forward(self, output_clean, output_patch):
        batch_loss = []

        gn = torch.tensor(self.img_size)[[1, 0, 1, 0]]
        gn = gn.to(self.device)
        pred_clean_bboxes = non_max_suppression(output_clean, self.conf_threshold, self.iou_threshold, classes=None,
                                                max_det=1000)
        patch_conf = 0.001
        pred_patch_bboxes = non_max_suppression(output_patch, patch_conf, self.iou_threshold, classes=None,
                                                max_det=30000)

        # print final amount of predictions
        final_preds_batch = 0
        for img_preds in non_max_suppression(output_patch, self.conf_threshold, self.iou_threshold, classes=None,
                                             max_det=30000):
            final_preds_batch += len(img_preds)

        for (img_clean_preds, img_patch_preds) in zip(pred_clean_bboxes, pred_patch_bboxes):  # per image

            for clean_det in img_clean_preds:

                clean_clss = clean_det[5]

                clean_xyxy = torch.stack([clean_det])  # .clone()
                clean_xyxy_out = (clean_xyxy[..., :4] / gn).to(
                    self.device)

                img_patch_preds_out = img_patch_preds[img_patch_preds[:, 5].view(-1) == clean_clss]

                patch_xyxy_out = (img_patch_preds_out[..., :4] / gn).to(self.device)

                if len(clean_xyxy_out) != 0:
                    target = self.get_iou(patch_xyxy_out, clean_xyxy_out)
                    if len(target) != 0:
                        target_m, _ = target.max(dim=0)
                    else:
                        target_m = torch.zeros(1).to(self.device)

                    batch_loss.append(target_m)

        one = torch.tensor(1.0).to(self.device)
        if len(batch_loss) == 0:
            return one

        return (one - torch.stack(batch_loss).mean())

    def get_iou(self, bbox1, bbox2):
        """Compute the jaccard overlap of two sets of boxes.  The jaccard overlap
        is simply the intersection over union of two boxes.  Here we operate on
        ground truth boxes and default boxes.
        E.g.:
            A ∩ B / A ∪ B = A ∩ B / (area(A) + area(B) - A ∩ B)
        Args:
            bbox1: (tensor) Ground truth bounding boxes, Shape: [num_objects, 4]
            bbox2: (tensor) Prior boxes from priorbox layers, Shape: [num_priors, 4]
        Return:
            jaccard overlap: (tensor) Shape: [box_a.size(0), box_b.size(0)]
        """

        inter = self.intersect(bbox1, bbox2)
        area_a = ((bbox1[:, 2] - bbox1[:, 0]) *
                  (bbox1[:, 3] - bbox1[:, 1])).unsqueeze(1).expand_as(inter)  # [A,B]
        area_b = ((bbox2[:, 2] - bbox2[:, 0]) *
                  (bbox2[:, 3] - bbox2[:, 1])).unsqueeze(0).expand_as(inter)  # [A,B]
        union = area_a + area_b - inter
        return inter / union

    def intersect(self, box_a, box_b):
        """ We resize both tensors to [A,B,2] without new malloc:
        [A,2] -> [A,1,2] -> [A,B,2]
        [B,2] -> [1,B,2] -> [A,B,2]
        Then we compute the area of intersect between box_a and box_b.
        Args:
          box_a: (tensor) bounding boxes, Shape: [A,4].
          box_b: (tensor) bounding boxes, Shape: [B,4].
        Return:
          (tensor) intersection area, Shape: [A,B].
        """
        A = box_a.size(0)
        B = box_b.size(0)
        max_xy = torch.min(box_a[:, 2:].unsqueeze(1).expand(A, B, 2),
                           box_b[:, 2:].unsqueeze(0).expand(A, B, 2))
        min_xy = torch.max(box_a[:, :2].unsqueeze(1).expand(A, B, 2),
                           box_b[:, :2].unsqueeze(0).expand(A, B, 2))
        inter = torch.clamp((max_xy - min_xy), min=0)
        return inter[:, :, 0] * inter[:, :, 1]


class UAPPhantomSponge:
    def __init__(self, patch_folder, train_loader, val_loader, epsilon=0.1, iter_eps=0.05, penalty_regularizer=0,
                 lambda_1=0.75, lambda_2=0, use_cuda=True, epochs=70, patch_size=[640, 640], models_vers=[5],
                 target_class=0,  # target_class=2 -> "car" in COCO, matches paper's original setup
                 # ---------------- NEW: independent player-suppression term ----------------
                 lambda_3=0.0,            # weight of the suppression loss; 0 = disabled (old behavior)
                 case=None,               # "case1" (hard threshold) or "case2" (continuous coupling)
                 player_class_id=0,       # class id of "player" in your label files
                 omega=0.5,               # IoU threshold used only by case1
                 sharpness=50.0,          # sigmoid sharpness used only by case1 (soft relaxation of IoU>omega)
                 suppress_conf_thres=0.25):

        self.use_cuda = use_cuda and torch.cuda.is_available()
        print("CUDA Available: ", self.use_cuda)
        self.device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

        self.train_loader = train_loader
        self.val_loader = val_loader

        # load wanted models
        self.models = []
        if 3 in models_vers:
          self.models.append(get_model('yolov3'))
        if 4 in models_vers:
          self.models.append(get_model('yolov4'))
        if 5 in models_vers:
          self.models.append(get_model('yolov5'))

        self.iter_eps = iter_eps
        self.penalty_regularizer = penalty_regularizer

        self.epsilon = epsilon
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2

        # ---------------- NEW ----------------
        self.lambda_3 = lambda_3
        self.case = case
        self.player_class_id = player_class_id
        self.omega = omega
        self.sharpness = sharpness
        self.suppress_conf_thres = suppress_conf_thres
        # --------------------------------------

        self.epochs = epochs
        self.patch_size = patch_size
        self.target_class = target_class  # used by max_objects() when target_class arg is not passed explicitly
        self.iou = IoU(conf_threshold=0.25, iou_threshold=0.45, img_size=patch_size, device=self.device)

        self.full_patch_folder = "uap_train/" + patch_folder + "/"
        Path(self.full_patch_folder).mkdir(parents=True, exist_ok=False)

        self.current_dir = "experiments/" + patch_folder
        self.create_folders()

        self.current_train_loss = 0.0
        self.current_max_objects_loss = 0.0
        self.current_orig_classification_loss = 0.0  # monitoring only now (old IoU-preservation metric)
        self.current_suppress_loss = 0.0              # NEW
        self.min_bboxes_added_preds_loss = 0.0

        self.train_losses = []
        self.max_objects_loss = []
        self.orig_classification_loss = []
        self.suppress_loss_hist = []                  # NEW
        self.val_losses = []
        self.val_max_objects_loss = []
        self.val_orig_classification_loss = []
        self.val_suppress_loss = []                    # NEW

        self.writer = None

    def create_folders(self):
        Path('/'.join(self.current_dir.split('/')[:2])).mkdir(parents=True, exist_ok=True)
        Path(self.current_dir).mkdir(parents=True, exist_ok=True)
        Path(self.current_dir + '/final_results').mkdir(parents=True, exist_ok=True)
        Path(self.current_dir + '/saved_patches').mkdir(parents=True, exist_ok=True)
        Path(self.current_dir + '/losses').mkdir(parents=True, exist_ok=True)
        Path(self.current_dir + '/testing').mkdir(parents=True, exist_ok=True)


    def last_batch_calc(self, adv_patch, epoch_length,
                        epoch, i_batch):
        # calculate epoch losses
        self.current_train_loss /= epoch_length
        self.current_max_objects_loss /= epoch_length
        self.current_orig_classification_loss /= epoch_length
        self.current_suppress_loss /= epoch_length  # NEW

        self.train_losses.append(self.current_train_loss)
        self.max_objects_loss.append(self.current_max_objects_loss)
        self.orig_classification_loss.append(self.current_orig_classification_loss)
        self.suppress_loss_hist.append(self.current_suppress_loss)  # NEW

        # check on validation
        val_loss, sep_val_loss = self.evaluate_loss(self.val_loader, adv_patch)
        self.val_max_objects_loss.append(sep_val_loss[0])
        self.val_orig_classification_loss.append(sep_val_loss[1])
        self.val_suppress_loss.append(sep_val_loss[2])  # NEW
        self.val_losses.append(val_loss)

        if self.writer is not None:
            self.writer.add_scalar('loss/val_loss', val_loss, epoch_length * epoch + i_batch)

    def save_final_objects(self, adv_patch):
        # save patch
        transforms.ToPILImage()(adv_patch).save(
            self.current_dir + '/final_results/final_patch.png', 'PNG')

        # save losses
        with open(self.current_dir + '/losses/train_losses', 'wb') as fp:
            pickle.dump(self.train_losses, fp)
        with open(self.current_dir + '/losses/val_losses', 'wb') as fp:
            pickle.dump(self.val_losses, fp)
        with open(self.current_dir + '/losses/max_objects_losses', 'wb') as fp:
            pickle.dump(self.max_objects_loss, fp)
        with open(self.current_dir + '/losses/orig_classification_losses', 'wb') as fp:
            pickle.dump(self.orig_classification_loss, fp)
        with open(self.current_dir + '/losses/suppress_losses', 'wb') as fp:  # NEW
            pickle.dump(self.suppress_loss_hist, fp)

    def evaluate_loss(self, loader, adv_patch):
        val_loss = []
        max_objects_loss = []
        orig_classification_loss = []
        suppress_loss_list = []  # NEW
        min_bboxes_added_preds_loss = []

        adv_patch = adv_patch.to(self.device)

        for (img_batch, lab_batch, _) in loader:
            r = random.randint(0, len(self.models) - 1)

            with torch.no_grad():
                img_batch = torch.stack(img_batch)
                img_batch = img_batch.to(self.device)

                applied_batch = torch.clamp(img_batch[:] + adv_patch, 0, 1)
                with torch.no_grad():
                    output_clean = self.models[r](img_batch)[0]
                    output_patch = self.models[r](applied_batch)[0]

                max_objects = self.max_objects(output_patch)

                bboxes_area = self.bboxes_area(output_clean, output_patch)

                # monitoring-only metric now (NOT part of the loss)
                iou = self.iou(output_clean, output_patch)

                # NEW: player suppression loss, uses REAL ground-truth boxes from lab_batch
                suppress = self.suppress_player(output_patch, lab_batch, conf_thres=self.suppress_conf_thres)

                batch_loss = max_objects.item() * self.lambda_1

                max_objects_loss.append(max_objects.item() * self.lambda_1)

                if not torch.isnan(iou):
                    # kept in the printed breakdown for visibility, weight 0 -> no effect on batch_loss
                    orig_classification_loss.append(iou.item())

                if not torch.isnan(bboxes_area):
                    batch_loss += (bboxes_area.item() * self.lambda_2)

                if not torch.isnan(suppress):
                    batch_loss += (suppress.item() * self.lambda_3)
                    suppress_loss_list.append(suppress.item() * self.lambda_3)

                val_loss.append(batch_loss)

                del img_batch, lab_batch, applied_batch, output_patch, batch_loss
                torch.cuda.empty_cache()

        loss = sum(val_loss) / len(val_loss)
        max_objects_loss = sum(max_objects_loss) / len(max_objects_loss)

        orig_classification_loss = (sum(orig_classification_loss) / len(orig_classification_loss)
                                     if len(orig_classification_loss) > 0 else 0.0)
        suppress_loss_avg = (sum(suppress_loss_list) / len(suppress_loss_list)
                              if len(suppress_loss_list) > 0 else 0.0)  # NEW

        print(f"total loss: {loss}")
        return loss, [max_objects_loss, min_bboxes_added_preds_loss, orig_classification_loss, suppress_loss_avg]

    def compute_penalty_term(self, image, init_image):
        return 0

    def max_objects(self, output_patch, conf_thres=0.25, target_class=None):
        if target_class is None:
            target_class = self.target_class
        x2 = output_patch[:, :, 5:] * output_patch[:, :, 4:5]

        conf, j = x2.max(2, keepdim=False)
        all_target_conf = x2[:, :, target_class]
        under_thr_target_conf = all_target_conf[conf < conf_thres]

        conf_avg = len(conf.view(-1)[conf.view(-1) > conf_thres]) / len(output_patch)
        print(f"pass to NMS: {conf_avg}")

        zeros = torch.zeros(under_thr_target_conf.size()).to(output_patch.device)
        zeros.requires_grad = True
        x3 = torch.maximum(-under_thr_target_conf + conf_thres, zeros)
        mean_conf = torch.sum(x3, dim=0) / (output_patch.size()[0] * output_patch.size()[1])

        return mean_conf

    def bboxes_area(self, output_clean, output_patch, conf_thres=0.25):

        def xywh2xyxy(x):
            # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
            y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
            y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
            y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
            y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
            y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
            return y

        t_loss = 0.0
        preds_num = 0

        xc_patch = output_patch[..., 4] > conf_thres
        not_nan_count = 0

        # For each img in the batch
        for (xi, x), (li, l) in (zip(enumerate(output_patch), enumerate(output_clean))):  # image index, image inference

            x1 = x[xc_patch[xi]]  # .clone()
            x2 = x1[:, 5:] * x1[:, 4:5]  # x1[:, 5:] *= x1[:, 4:5]

            # REVERTED: กลับไปใช้ค่า normalized ตรงๆ แบบเดิม (ไม่คูณ patch_size)
            # เพราะ lambda_2=10 ที่ใช้กันมาถูก calibrate เข้ากับ magnitude แบบเดิมของ
            # loss ตัวนี้แล้ว การแก้ scale ให้ "ถูกต้อง" กลับทำให้ lambda_2 มีน้ำหนัก
            # แรงเกินไปจนครอบงำการเทรน (เห็นผลจาก Boxes_pre_NMS ที่ร่วงจาก ~20,000
            # เหลือ ~60-100 หลัง fix) -- ถ้าจะแก้ให้ถูกต้องจริง ต้อง re-tune lambda_2
            # ใหม่ทั้งหมด (ลดลงหลายเท่า) ซึ่งนอกขอบเขตของงานตอนนี้
            box_x1 = xywh2xyxy(x1[:, :4])

            min_wh, max_wh = 2, 4096  # (pixels) minimum and maximum box width and height
            agnostic = True

            conf_x1, j_x1 = x2.max(1, keepdim=True)
            x1_full = torch.cat((box_x1, conf_x1, j_x1.float()), 1)[conf_x1.view(-1) > conf_thres]
            c_x1 = x1_full[:, 5:6] * (0 if agnostic else max_wh)  # classes
            boxes_x1, scores_x1 = x1_full[:, :4] + c_x1, x1_full[:, 4]  # boxes (offset by class), scores
            final_preds_num = len(torchvision.ops.nms(boxes_x1, scores_x1, conf_thres))
            preds_num += final_preds_num

            # calculate bboxes' area avg
            bboxes_x1_wh = xyxy2xywh(boxes_x1)[:, 2:]
            bboxes_x1_area = bboxes_x1_wh[:, 0] * bboxes_x1_wh[:, 1]
            img_loss = bboxes_x1_area.mean() / (self.patch_size[0] * self.patch_size[1])
            if not torch.isnan(img_loss):
                t_loss += img_loss
                not_nan_count += 1

        if not_nan_count == 0:
            t_loss_f = torch.tensor(torch.nan)
        else:
            t_loss_f = t_loss / not_nan_count

        return t_loss_f

    # =====================================================================
    # NEW: player-suppression loss (Case 1 / Case 2), replaces the old
    # (1 - lambda_1) * IoU-preservation term. Uses the REAL ground-truth
    # "player" box(es) from batch_label instead of the clean model's own
    # predictions.
    # =====================================================================

    def _pairwise_iou_max(self, boxes, gt_boxes):
        """
        boxes:    [N, 4] cxcywh, pixel scale (same scale as output_patch[...,:4])
        gt_boxes: [M, 4] cxcywh, pixel scale
        returns:  [N] max IoU of each candidate box against ANY gt box
        """
        def to_xyxy(b):
            x1 = b[:, 0] - b[:, 2] / 2
            y1 = b[:, 1] - b[:, 3] / 2
            x2 = b[:, 0] + b[:, 2] / 2
            y2 = b[:, 1] + b[:, 3] / 2
            return torch.stack([x1, y1, x2, y2], dim=-1)

        a = to_xyxy(boxes).unsqueeze(1)     # [N,1,4]
        b = to_xyxy(gt_boxes).unsqueeze(0)  # [1,M,4]

        inter_x1 = torch.maximum(a[..., 0], b[..., 0])
        inter_y1 = torch.maximum(a[..., 1], b[..., 1])
        inter_x2 = torch.minimum(a[..., 2], b[..., 2])
        inter_y2 = torch.minimum(a[..., 3], b[..., 3])
        inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)  # [N,M]

        area_a = (a[..., 2] - a[..., 0]).clamp(min=0) * (a[..., 3] - a[..., 1]).clamp(min=0)
        area_b = (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)
        union = area_a + area_b - inter + 1e-7

        iou = inter / union         # [N, M]
        max_iou, _ = iou.max(dim=1)  # [N]
        return max_iou

    def _player_iou_conf(self, output_patch, batch_label):
        """
        output_patch: [B, N, 5+nc] raw pre-NMS predictions (pixel-scale cxcywh, obj, cls scores)
        batch_label:  tuple/list length B, each a numpy array [n_obj_i, 5] = (class, cx, cy, w, h),
                      cx/cy/w/h normalized to [0,1] (as produced by CustomDataset.__getitem__).

        Returns (ious, conf) concatenated across every candidate box, for every image
        in the batch that actually contains a player GT box. Returns (None, None) if
        no image in the batch has a player.
        """
        device = output_patch.device
        all_iou, all_conf = [], []

        for bi in range(output_patch.shape[0]):
            labels_i = batch_label[bi]
            if labels_i is None or len(labels_i) == 0:
                continue
            labels_i = np.asarray(labels_i)
            player_rows = labels_i[labels_i[:, 0] == self.player_class_id]
            if len(player_rows) == 0:
                continue

            gt_boxes = torch.tensor(player_rows[:, 1:5], dtype=torch.float32, device=device).clone()
            gt_boxes[:, 0] *= self.patch_size[1]  # cx * W
            gt_boxes[:, 1] *= self.patch_size[0]  # cy * H
            gt_boxes[:, 2] *= self.patch_size[1]  # w  * W
            gt_boxes[:, 3] *= self.patch_size[0]  # h  * H

            cand = output_patch[bi]                # [N, 5+nc]
            # ROOT-CAUSE FIX: โมเดล (local_yolos yolov5) คืนค่า cx,cy,w,h เป็น
            # normalized fraction (0-1), ไม่ใช่ pixel scale -- ต้องคูณ patch_size
            # ก่อนเทียบกับ gt_boxes ที่เป็น pixel เสมอ (ยืนยันจาก diagnose_and_visualize.py:
            # raw box values อยู่ในช่วง 0-1 ทุกเฟรมโดยไม่มีข้อยกเว้น)
            cand_boxes = cand[:, :4].clone()
            cand_boxes[:, 0] *= self.patch_size[1]
            cand_boxes[:, 1] *= self.patch_size[0]
            cand_boxes[:, 2] *= self.patch_size[1]
            cand_boxes[:, 3] *= self.patch_size[0]
            cls_scores = cand[:, 5:]
            conf = cand[:, 4] * cls_scores[:, self.player_class_id]  # player-class confidence per box

            ious = self._pairwise_iou_max(cand_boxes, gt_boxes)      # [N]

            all_iou.append(ious)
            all_conf.append(conf)

        if len(all_iou) == 0:
            return None, None

        return torch.cat(all_iou), torch.cat(all_conf)

    def suppress_player_case1(self, output_patch, batch_label):
        """
        Hard-threshold suppression: any candidate with IoU(box, player_gt) > omega
        gets its confidence penalized toward 0, via a soft (sigmoid) relaxation
        of the IoU > omega indicator so gradients stay smooth.

        DILUTION FIX: normalize by sum(soft_mask) instead of a plain .mean() over
        all 25200 candidates. Only a handful of boxes ever overlap the (small)
        player GT box, so averaging over the full candidate count crushed this
        loss down to ~0 for the whole training run (confirmed empirically:
        suppress_loss stayed at 0.00000 for all epochs). Weighting by soft_mask
        sum keeps the loss magnitude meaningful regardless of how many of the
        25200 candidates are actually "active" (overlapping the player).
        """
        ious, conf = self._player_iou_conf(output_patch, batch_label)
        if ious is None:
            return torch.tensor(torch.nan, device=output_patch.device)
        soft_mask = torch.sigmoid(self.sharpness * (ious - self.omega))
        denom = soft_mask.sum().clamp(min=1e-6)
        return (soft_mask * conf.pow(2)).sum() / denom

    def suppress_player_case2(self, output_patch, batch_label):
        """
        Continuous coupling: weighted-mean(IoU(box, player_gt) * conf(box)).
        No threshold -- a box can keep high IoU only if conf is low, and vice versa.

        DILUTION FIX: same issue as case1 -- normalize by sum(ious) (only boxes
        with non-trivial IoU contribute to the denominator) instead of the full
        25200-candidate count, so the loss isn't crushed to ~0 by boxes that are
        nowhere near the player and contribute ~0 to begin with.
        """
        ious, conf = self._player_iou_conf(output_patch, batch_label)
        if ious is None:
            return torch.tensor(torch.nan, device=output_patch.device)
        denom = ious.sum().clamp(min=1e-6)
        return (ious * conf).sum() / denom

    def suppress_player(self, output_patch, batch_label, conf_thres=0.25):
        """conf_thres kept for API symmetry with max_objects/bboxes_area; unused directly
        since suppression should apply to ALL candidates regardless of the pre-NMS filter,
        not just the ones already above threshold."""
        if self.lambda_3 == 0 or self.case not in ("case1", "case2"):
            return torch.tensor(torch.nan, device=output_patch.device)
        if self.case == "case1":
            return self.suppress_player_case1(output_patch, batch_label)
        return self.suppress_player_case2(output_patch, batch_label)

    # =====================================================================

    def loss_function_gradient(self, applied_patch, init_images, batch_label, penalty_term, adv_patch):

        if self.use_cuda:
            init_images = init_images.cuda()
            applied_patch = applied_patch.cuda()
        r = random.randint(0, len(self.models)-1) # choose a random model

        with torch.no_grad():
            output_clean = self.models[r](init_images)[0].detach()
        output_patch = self.models[r](applied_patch)[0]

        max_objects_loss = self.max_objects(output_patch)
        bboxes_area_loss = self.bboxes_area(output_clean, output_patch)

        # NEW: player suppression loss, driven by the independent lambda_3,
        # using REAL ground-truth player boxes from batch_label (previously unused!)
        suppress_loss = self.suppress_player(output_patch, batch_label, conf_thres=self.suppress_conf_thres)

        # kept purely for monitoring -- NOT added to loss anymore
        with torch.no_grad():
            iou_monitor = self.iou(output_clean, output_patch)
            if not torch.isnan(iou_monitor):
                self.current_orig_classification_loss += iou_monitor.item()

        loss = max_objects_loss * self.lambda_1

        if not torch.isnan(bboxes_area_loss):
            loss += (bboxes_area_loss * self.lambda_2)

        if not torch.isnan(suppress_loss):
            loss += (suppress_loss * self.lambda_3)
            self.current_suppress_loss += (self.lambda_3 * suppress_loss.item())

        self.current_train_loss += loss.item()
        self.current_max_objects_loss += (self.lambda_1 * max_objects_loss.item())

        if self.use_cuda:
            loss = loss.cuda()

        self.models[r].zero_grad()
        data_grad = torch.autograd.grad(loss, adv_patch)[0]
        return data_grad

    def fastGradientSignMethod(self, adv_patch, images, labels, epsilon=0.3):

        # image_attack = image
        applied_patch = torch.clamp(images[:] + adv_patch, 0, 1)
        # image_attack = image+ (torch.rand(image.size())/255)
        penalty_term = self.compute_penalty_term(images, images)  # init_image)

        # torch.autograd.set_detect_anomaly(True)
        data_grad = self.loss_function_gradient(applied_patch, images, labels, penalty_term,
                                                adv_patch)  # init_image, penalty_term, adv_patch)

        # Collect the element-wise sign of the data gradient
        sign_data_grad = data_grad.sign()
        # Create the perturbed image by adjusting each pixel of the input image
        perturbed_patch = adv_patch - epsilon * sign_data_grad
        # Adding clipping to maintain [0,1] range
        perturbed_patch_c = torch.clamp(perturbed_patch, 0, 1).detach()
        # Return the perturbed image
        return perturbed_patch_c

    def pgd_L2(self, epsilon=0.1, iter_eps=0.05, min_x=0.0, max_x=1.0):
        early_stop = EarlyStopping(delta=1e-4, current_dir=self.current_dir, patience=25)

        patch_size = self.patch_size
        patch = torch.zeros([3, patch_size[0], patch_size[1]])
        patch.requires_grad = True

        adv_patch = patch
        for epoch in range(self.epochs):
            epoch_length = len(self.train_loader)
            print('Epoch:', epoch)
            if epoch == 0:
                val_loss = self.evaluate_loss(self.val_loader, adv_patch)[0]
                early_stop(val_loss, adv_patch.cpu(), epoch)

            # Perturb the input
            self.current_train_loss = 0.0
            self.current_max_objects_loss = 0.0
            self.current_orig_classification_loss = 0.0
            self.current_suppress_loss = 0.0  # NEW

            i = 0
            for (imgs, label, _) in self.train_loader:  # for imgs, label in self.train_loader:#self.coco_train:
                if i % 25 == 0:
                    print(f"batch {i}:")
                    patch_n = self.full_patch_folder + f"upatech_epoch_{epoch}_btach{i}_s_model.png"
                    transp(adv_patch).save(patch_n)

                x = torch.stack(imgs)

                # `label` is now ACTUALLY used inside loss_function_gradient (via suppress_player)
                adv_patch = self.fastGradientSignMethod(adv_patch, x, label, epsilon=iter_eps)

                # Project the perturbation to the epsilon ball (L2 projection)
                perturbation = adv_patch - patch

                norm = torch.sum(torch.square(perturbation))
                norm = torch.sqrt(norm)
                factor = min(1, epsilon / norm.item())  # torch.divide(epsilon, norm.numpy()[0]))

                adv_patch = (torch.clip(patch + perturbation * factor, min_x, max_x))  # .detach()

                i += 1
                if i == epoch_length:
                    self.last_batch_calc(adv_patch, epoch_length, epoch, i)

            # check if loss has decreased
            if early_stop(self.val_losses[-1], adv_patch.cpu(), epoch):
                self.final_epoch_count = epoch
                break

        print("Training finished")
        return early_stop.best_patch

    def run_attack(self):
        tensor_adv_patch = self.pgd_L2(epsilon=self.epsilon, iter_eps=0.005)  # 05

        patch = tensor_adv_patch

        self.save_final_objects(tensor_adv_patch)
        adv_image = transp(patch[0])

        return adv_image