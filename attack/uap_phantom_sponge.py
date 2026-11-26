# attack/uap_phantom_sponge.py
# Based on AvishagS422/PhantomSponges (attack/uap_phantom_sponge.py)
# Changes from the original:
#   - get_model() supports yolov5n / yolov5s / yolov5m (+ legacy ints 3/4/5)
#   - configurable target_class (0 = person/player)
#   - own RNG (random.Random(seed)) for model selection -> reproducible
#   - iter_eps read from constructor (default 0.0005, the original value)
#   - final_epoch_count always set, patch also saved as .pt (no 8-bit quantization)
#   - model weights frozen (requires_grad=False): saves memory, does not change the gradient w.r.t. the patch
#   - patch + images kept on self.device (GPU-friendly); saved patches are moved to CPU
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

from local_yolos.yolov5.utils.general import non_max_suppression, xyxy2xywh
from attacks_tools.early_stopping_patch import EarlyStopping

transt = transforms.ToTensor()
transp = transforms.ToPILImage()

# ── YOLOv5 weights (download from the SAME ultralytics release as your current yolov5s.pt) ──
YOLOV5_WEIGHTS = {
    'yolov5n': 'local_yolos/yolov5/weights/yolov5n.pt',
    'yolov5s': 'local_yolos/yolov5/weights/yolov5s.pt',
    'yolov5m': 'local_yolos/yolov5/weights/yolov5m.pt',
}

# backward compatibility with the original models_vers=[3, 4, 5]
LEGACY_NAMES = {3: 'yolov3', 4: 'yolov4', 5: 'yolov5s'}


def get_model(name, device=None):
    if device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    if name in YOLOV5_WEIGHTS:
        # taken from https://github.com/ultralytics/yolov5
        from local_yolos.yolov5.models.experimental import attempt_load
        weights = YOLOV5_WEIGHTS[name]
        if not Path(weights).is_file():
            raise FileNotFoundError(f"ไม่พบ weights ของ {name}: {weights}")
        model = attempt_load(weights, device).eval()
    elif name == 'yolov4':
        # taken from https://github.com/WongKinYiu/PyTorch_YOLOv4
        from local_yolos.yolov4.models.models import Darknet, load_darknet_weights
        model = Darknet('local_yolos/yolov4/cfg/yolov4.cfg', img_size=640).to(device).eval()
        load_darknet_weights(model, 'local_yolos/yolov4/weights/yolov4.weights')
    elif name == 'yolov3':
        # taken from https://github.com/ultralytics/yolov3
        from local_yolos.yolov3 import hubconf
        model = hubconf.yolov3(pretrained=True, autoshape=False, device=device)
    else:
        raise ValueError(f"Unknown model name: {name}")

    for p in model.parameters():
        p.requires_grad_(False)
    return model


class IoU(nn.Module):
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

        for (img_clean_preds, img_patch_preds) in zip(pred_clean_bboxes, pred_patch_bboxes):  # per image
            for clean_det in img_clean_preds:
                clean_clss = clean_det[5]

                clean_xyxy = torch.stack([clean_det])
                clean_xyxy_out = (clean_xyxy[..., :4] / gn).to(self.device)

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

        return one - torch.stack(batch_loss).mean()

    def get_iou(self, bbox1, bbox2):
        inter = self.intersect(bbox1, bbox2)
        area_a = ((bbox1[:, 2] - bbox1[:, 0]) *
                  (bbox1[:, 3] - bbox1[:, 1])).unsqueeze(1).expand_as(inter)  # [A,B]
        area_b = ((bbox2[:, 2] - bbox2[:, 0]) *
                  (bbox2[:, 3] - bbox2[:, 1])).unsqueeze(0).expand_as(inter)  # [A,B]
        union = area_a + area_b - inter
        return inter / union

    def intersect(self, box_a, box_b):
        A = box_a.size(0)
        B = box_b.size(0)
        max_xy = torch.min(box_a[:, 2:].unsqueeze(1).expand(A, B, 2),
                           box_b[:, 2:].unsqueeze(0).expand(A, B, 2))
        min_xy = torch.max(box_a[:, :2].unsqueeze(1).expand(A, B, 2),
                           box_b[:, :2].unsqueeze(0).expand(A, B, 2))
        inter = torch.clamp((max_xy - min_xy), min=0)
        return inter[:, :, 0] * inter[:, :, 1]


class UAPPhantomSponge:
    def __init__(self, patch_folder, train_loader, val_loader, epsilon=0.1, iter_eps=0.0005, penalty_regularizer=0,
                 lambda_1=0.75, lambda_2=0, use_cuda=True, epochs=70, patch_size=[640, 640],
                 models_vers=('yolov5s',), target_class=0, seed=42, early_stop_patience=25):
        # target_class: COCO id. 0 = person (game player), 2 = car (original BDD setup)

        self.use_cuda = use_cuda and torch.cuda.is_available()
        print("CUDA Available: ", self.use_cuda)
        self.device = torch.device("cuda" if self.use_cuda else "cpu")

        self.train_loader = train_loader
        self.val_loader = val_loader

        # own RNG -> model choice per batch is reproducible and independent of other code
        self.rng = random.Random(seed)

        # load wanted models (names or legacy ints)
        self.model_names = [LEGACY_NAMES.get(v, v) for v in models_vers]
        self.models = []
        for name in self.model_names:
            print(f"Loading {name} ...")
            self.models.append(get_model(name, self.device))

        self.iter_eps = iter_eps
        self.penalty_regularizer = penalty_regularizer

        self.epsilon = epsilon
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2

        self.epochs = epochs
        self.early_stop_patience = early_stop_patience
        self.patch_size = list(patch_size)
        self.target_class = target_class
        self.iou = IoU(conf_threshold=0.25, iou_threshold=0.45, img_size=self.patch_size, device=self.device)

        self.full_patch_folder = "uap_train/" + patch_folder + "/"
        Path(self.full_patch_folder).mkdir(parents=True, exist_ok=False)

        self.current_dir = "experiments/" + patch_folder
        self.create_folders()

        self.current_train_loss = 0.0
        self.current_max_objects_loss = 0.0
        self.current_orig_classification_loss = 0.0
        self.min_bboxes_added_preds_loss = 0.0

        self.train_losses = []
        self.max_objects_loss = []
        self.orig_classification_loss = []
        self.val_losses = []
        self.val_max_objects_loss = []
        self.val_orig_classification_loss = []

        self.final_epoch_count = None
        self.writer = None

    def create_folders(self):
        Path(self.current_dir).mkdir(parents=True, exist_ok=True)
        for sub in ('final_results', 'saved_patches', 'losses', 'testing'):
            Path(self.current_dir, sub).mkdir(parents=True, exist_ok=True)

    def _pick_model(self):
        return self.models[self.rng.randrange(len(self.models))]

    def last_batch_calc(self, adv_patch, epoch_length, epoch, i_batch):
        # calculate epoch losses
        self.current_train_loss /= epoch_length
        self.current_max_objects_loss /= epoch_length
        self.current_orig_classification_loss /= epoch_length

        self.train_losses.append(self.current_train_loss)
        self.max_objects_loss.append(self.current_max_objects_loss)
        self.orig_classification_loss.append(self.current_orig_classification_loss)

        # check on validation
        val_loss, sep_val_loss = self.evaluate_loss(self.val_loader, adv_patch)
        self.val_max_objects_loss.append(sep_val_loss[0])
        self.val_orig_classification_loss.append(sep_val_loss[2])
        self.val_losses.append(val_loss)

        if self.writer is not None:
            self.writer.add_scalar('loss/val_loss', val_loss, epoch_length * epoch + i_batch)

    def save_final_objects(self, adv_patch):
        adv_patch = adv_patch.detach().cpu()
        # PNG (8-bit, for viewing) + .pt (exact float values, use this for evaluation)
        transp(adv_patch).save(self.current_dir + '/final_results/final_patch.png', 'PNG')
        torch.save(adv_patch, self.current_dir + '/final_results/final_patch.pt')

        losses = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'max_objects_losses': self.max_objects_loss,
            'orig_classification_losses': self.orig_classification_loss,
        }
        for fname, values in losses.items():
            with open(self.current_dir + '/losses/' + fname, 'wb') as fp:
                pickle.dump(values, fp)

    def evaluate_loss(self, loader, adv_patch):
        val_loss = []
        max_objects_loss = []
        orig_classification_loss = []
        min_bboxes_added_preds_loss = []

        adv_patch = adv_patch.detach().to(self.device)

        for (img_batch, lab_batch, _) in loader:
            model = self._pick_model()

            with torch.no_grad():
                img_batch = torch.stack(img_batch).to(self.device)
                applied_batch = torch.clamp(img_batch + adv_patch, 0, 1)

                output_clean = model(img_batch)[0]
                output_patch = model(applied_batch)[0]

                max_objects = self.max_objects(output_patch)
                bboxes_area = self.bboxes_area(output_clean, output_patch)
                iou = self.iou(output_clean, output_patch)

                batch_loss = max_objects.item() * self.lambda_1
                max_objects_loss.append(max_objects.item() * self.lambda_1)

                if not torch.isnan(iou):
                    batch_loss += iou.item() * (1 - self.lambda_1)
                    orig_classification_loss.append(iou.item() * (1 - self.lambda_1))

                if not torch.isnan(bboxes_area):
                    batch_loss += float(bboxes_area) * self.lambda_2

                val_loss.append(batch_loss)

            del img_batch, lab_batch, applied_batch, output_patch, output_clean
            if self.use_cuda:
                torch.cuda.empty_cache()

        loss = sum(val_loss) / len(val_loss)
        max_objects_loss = sum(max_objects_loss) / len(max_objects_loss)
        orig_classification_loss = (sum(orig_classification_loss) / len(orig_classification_loss)
                                    if orig_classification_loss else float('nan'))

        print(f"total loss: {loss}")
        return loss, [max_objects_loss, min_bboxes_added_preds_loss, orig_classification_loss]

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
            y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
            y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
            y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
            y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
            y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
            return y

        t_loss = 0.0
        xc_patch = output_patch[..., 4] > conf_thres
        not_nan_count = 0

        for xi, x in enumerate(output_patch):  # per image
            x1 = x[xc_patch[xi]]
            x2 = x1[:, 5:] * x1[:, 4:5]

            box_x1 = xywh2xyxy(x1[:, :4])

            conf_x1, j_x1 = x2.max(1, keepdim=True)
            x1_full = torch.cat((box_x1, conf_x1, j_x1.float()), 1)[conf_x1.view(-1) > conf_thres]
            boxes_x1 = x1_full[:, :4]  # agnostic (class offset = 0, as in the original)

            bboxes_x1_wh = xyxy2xywh(boxes_x1)[:, 2:]
            bboxes_x1_area = bboxes_x1_wh[:, 0] * bboxes_x1_wh[:, 1]
            img_loss = bboxes_x1_area.mean() / (self.patch_size[0] * self.patch_size[1])
            if not torch.isnan(img_loss):
                t_loss += img_loss
                not_nan_count += 1

        if not_nan_count == 0:
            return torch.tensor(float('nan'))
        return t_loss / not_nan_count

    def loss_function_gradient(self, applied_patch, init_images, batch_label, penalty_term, adv_patch):
        init_images = init_images.to(self.device)
        applied_patch = applied_patch.to(self.device)
        model = self._pick_model()  # choose a random model (ensemble)

        with torch.no_grad():
            output_clean = model(init_images)[0].detach()
        output_patch = model(applied_patch)[0]

        max_objects_loss = self.max_objects(output_patch)
        bboxes_area_loss = self.bboxes_area(output_clean, output_patch)
        iou_loss = self.iou(output_clean, output_patch)

        loss = max_objects_loss * self.lambda_1

        if not torch.isnan(iou_loss):
            loss = loss + iou_loss * (1 - self.lambda_1)
            self.current_orig_classification_loss += (1 - self.lambda_1) * iou_loss.item()

        if not torch.isnan(bboxes_area_loss):
            loss = loss + bboxes_area_loss * self.lambda_2

        self.current_train_loss += loss.item()
        self.current_max_objects_loss += self.lambda_1 * max_objects_loss.item()

        data_grad = torch.autograd.grad(loss, adv_patch)[0]
        return data_grad

    def fastGradientSignMethod(self, adv_patch, images, labels, epsilon=0.3):
        images = images.to(self.device, non_blocking=True)
        applied_patch = torch.clamp(images + adv_patch, 0, 1)
        penalty_term = self.compute_penalty_term(images, images)

        data_grad = self.loss_function_gradient(applied_patch, images, labels, penalty_term, adv_patch)

        sign_data_grad = data_grad.sign()
        perturbed_patch = adv_patch - epsilon * sign_data_grad
        return torch.clamp(perturbed_patch, 0, 1).detach()

    def pgd_L2(self, epsilon=0.1, iter_eps=0.0005, min_x=0.0, max_x=1.0):
        early_stop = EarlyStopping(delta=1e-4, current_dir=self.current_dir, patience=self.early_stop_patience)

        # patch lives on the training device (GPU if available) -> no CPU<->GPU copy every batch
        patch = torch.zeros([3, self.patch_size[0], self.patch_size[1]], device=self.device)
        patch.requires_grad = True

        adv_patch = patch
        self.final_epoch_count = self.epochs - 1  # overwritten if early stopping triggers

        for epoch in range(self.epochs):
            epoch_length = len(self.train_loader)
            print('Epoch:', epoch)
            if epoch == 0:
                val_loss = self.evaluate_loss(self.val_loader, adv_patch)[0]
                early_stop(val_loss, adv_patch.detach().cpu(), epoch)

            self.current_train_loss = 0.0
            self.current_max_objects_loss = 0.0
            self.current_orig_classification_loss = 0.0

            i = 0
            for (imgs, label, _) in self.train_loader:
                if i % 25 == 0:
                    print(f"batch {i}:")
                    patch_n = self.full_patch_folder + f"upatech_epoch_{epoch}_btach{i}_s_model.png"
                    transp(adv_patch.detach().cpu()).save(patch_n)

                x = torch.stack(imgs)

                adv_patch = self.fastGradientSignMethod(adv_patch, x, label, epsilon=iter_eps)

                # Project the perturbation to the epsilon ball (L2 projection)
                perturbation = adv_patch - patch.detach()
                norm = torch.sqrt(torch.sum(torch.square(perturbation)))
                factor = min(1.0, epsilon / max(norm.item(), 1e-12))

                adv_patch = torch.clip(patch + perturbation * factor, min_x, max_x)

                i += 1
                if i == epoch_length:
                    self.last_batch_calc(adv_patch, epoch_length, epoch, i)

            if early_stop(self.val_losses[-1], adv_patch.detach().cpu(), epoch):
                self.final_epoch_count = epoch
                break

        print("Training finished")
        return early_stop.best_patch

    def run_attack(self):
        tensor_adv_patch = self.pgd_L2(epsilon=self.epsilon, iter_eps=self.iter_eps)
        self.save_final_objects(tensor_adv_patch)
        return transp(tensor_adv_patch.detach().cpu())