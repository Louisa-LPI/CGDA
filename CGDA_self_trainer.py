import networkx as nx
import torch
import torch.optim as optim
from torch_geometric.transforms.gdc import GDC
from torch.distributions.relaxed_bernoulli import RelaxedBernoulli
from torch_geometric.utils.subgraph import k_hop_subgraph
from tqdm import tqdm
from time import time, sleep
from CGDA_model import *
from utils import *

class CGDA_self_trainer(nn.Module):
    def __init__(self, args):
        super(CGDA_self_trainer, self).__init__()
        perm = torch.randperm(args.nnode_t)
        self.val_idx = perm[:int(args.nnode_t * 0.2)]
        self.test_idx = perm[int(args.nnode_t * 0.2):]
        self.best_acc_val = 0
        self.stage = 0
        self.swd = SlicedWasserstein(num_projections=50)

    def stage_initialization(self, args):
        if self.stage == 0:
            self.M = CGDA_model(args)
            params = [{'params': [], 'lr': args.lr}, {'params': [], 'lr': args.lr + 1e-2}]
            for name, param in self.M.named_parameters():
                if name in ['cls_t.weight', 'cls_t.bias']:
                    params[1]['params'].append(param)
                else:
                    params[0]['params'].append(param)
            self.optimizer = optim.Adam(params, weight_decay=args.l2_reg)
            self.M.to(args.device)

        # for subsequent stages, keep part of parameters instead of starting a complete new training (more efficient)
        else:
            with torch.no_grad():
                for name, param in self.M.named_parameters():
                    flat_param = param.view(-1)
                    n_params = flat_param.size(0)
                    indices = torch.randperm(n_params)
                    reset_indices = indices[:n_params // 2]

                    if param.dim() >= 2:  # weights
                        flat_param[reset_indices] = flat_param.mean()
                    else:  # biases
                        flat_param[reset_indices] = 0
                    # Reshape back if needed
                    param.data = flat_param.view(param.shape)
            params = [{'params': [], 'lr': args.lr}, {'params': [], 'lr': args.lr + 1e-2}]
            for name, param in self.M.named_parameters():
                if name in ['cls_t.weight', 'cls_t.bias']:
                    params[1]['params'].append(param)
                else:
                    params[0]['params'].append(param)
            self.optimizer = optim.Adam(params, weight_decay=args.l2_reg)
            self.M.to(args.device)

    def stage_train(self, args, data_s, data_t, epochs, y_pl_t=None, running_lb_mask=None, u_mask_prob=None, l_scale=5):
        if args.val_last:
            self.best_acc_val = 0
                
        if self.stage == 0:
            self.edge_normalization(args, data_t)

        self.cls_shared_memory = torch.zeros((args.nnode_t, args.nclass), device=args.device)
        self.cls_self_memory = torch.zeros((args.nnode_t, args.nclass), device=args.device)
        
        for epoch in range(epochs):
            self.M.train()
            self.optimizer.zero_grad()

            if u_mask_prob is not None:
                edge_mask = torch.bernoulli(u_mask_prob).bool()
                edge_idx_t_pruned = data_t.edge_index[:, ~edge_mask]
            else:
                edge_idx_t_pruned = None

            if y_pl_t is not None:
                for i in range(args.epoch_self):
                    self.optimizer.zero_grad()
                    _, _, _, _, _, loss_cls_t_self = self.M(data_s, data_t, epoch, y_pl_t, running_lb_mask, edge_idx_t_pruned=edge_idx_t_pruned)
                    loss_cls_t_self.backward()
                    self.optimizer.step()
            self.optimizer.zero_grad()
            loss_recon, loss_indep, loss_causal_align, loss_cls_s, loss_cls_t_shared, loss_cls_t_self = self.M(data_s, data_t, epoch, y_pl_t, running_lb_mask, edge_idx_t_pruned=edge_idx_t_pruned)

            loss_recon = args.w_recon * loss_recon
            loss_indep = args.w_indep * loss_indep
            loss_causal_align = args.w_align * loss_causal_align
            loss_cls_s = args.w_cls * loss_cls_s
            loss_cls_t = args.w_cls * (loss_cls_t_shared + loss_cls_t_self)

            loss = l_scale * (loss_recon + loss_indep + loss_causal_align + loss_cls_s + loss_cls_t)
            loss.backward()
            self.optimizer.step()

            ##### validation #####
            with torch.no_grad():
                self.M.eval()
                _, _, Ci_s = self.M.D(data_s.x, data_s.edge_index)
                Cv_t, _, Ci_t = self.M.D(data_t.x, data_t.edge_index)
                cls_pred_t_shared = self.M.shared_cls(Ci_t)
                cls_pred_t_self = self.M.cls_t(Cv_t)

                self.cls_shared_memory += F.one_hot(cls_pred_t_shared.argmax(1), num_classes=args.nclass)
                self.cls_self_memory += F.one_hot(cls_pred_t_self.argmax(1), num_classes=args.nclass)

                if self.stage < args.self_t_start_stage:
                    cls_pred_t = cls_pred_t_shared
                else:
                    cls_pred_t = torch.log(torch.maximum(F.softmax(cls_pred_t_shared, 1), F.softmax(cls_pred_t_self, 1)))
                acc_val = accuracy(cls_pred_t[self.val_idx, :], data_t.y.argmax(1)[self.val_idx])

                if acc_val > self.best_acc_val:
                    self.best_acc_val = acc_val
                    self.best_model = copy.deepcopy(self.M)

                if (epoch + 1) % 5 == 0:
                    log = '[Stage: {}][Epoch: {}/{}] loss: {:.3f} | acc_val: {:.3f}'.format(self.stage, epoch + 1, epochs, loss.item(), acc_val.item())
                    print(log)

        debiased_cls_pred_t = self.inference_debiasing(args, data_t, cls_pred_t_shared, cls_pred_t_self, cls_pred_t, y_pl_t, running_lb_mask)
        return cls_pred_t, debiased_cls_pred_t, Cv_t, Ci_t

    def inference_debiasing(self, args, data_t, cls_pred_t_shared, cls_pred_t_self, cls_pred_t, y_pl_t, running_lb_mask):
        if running_lb_mask is None:
            self.data_t_y_shared = torch.argmax(cls_pred_t_shared, 1)
        else:
            data_t_y = torch.argmax(y_pl_t, 1) * running_lb_mask + torch.argmax(cls_pred_t_shared, 1) * (~running_lb_mask)
            self.data_t_y_shared = data_t_y

        if self.stage >= args.self_t_start_stage:
            self.data_t_y_self = torch.argmax(y_pl_t, 1) * running_lb_mask + torch.argmax(cls_pred_t_self, 1) * (~running_lb_mask)

        self.confusion_matrix_shared = torch.zeros((args.nclass, args.nclass), device=args.device)
        self.confusion_matrix_shared.index_add_(0, self.data_t_y_shared, self.cls_shared_memory)
        self.confusion_matrix_shared = F.normalize(self.confusion_matrix_shared, p=1, dim=1)

        if self.stage >= args.self_t_start_stage:
            self.confusion_matrix_self = torch.zeros((args.nclass, args.nclass), device=args.device)
            self.confusion_matrix_self.index_add_(0, self.data_t_y_self, self.cls_self_memory)
            self.confusion_matrix_self = F.normalize(self.confusion_matrix_self, p=1, dim=1)

        with torch.no_grad():
            self.M.eval()
            prop_debias_shared = self.debias_propagation(args, data_t, cls_pred_t_shared, self.confusion_matrix_shared)[2]
            prop_debias_shared = self.M.shared_cls(prop_debias_shared)
            debiased_cls_pred_t_shared = args.beta_deb * prop_debias_shared + cls_pred_t_shared

            if self.stage >= args.self_t_start_stage:
                prop_debias_self = self.debias_propagation(args, data_t, cls_pred_t_self, self.confusion_matrix_self)[0]
                prop_debias_self = self.M.cls_t(prop_debias_self)
                debiased_cls_pred_t_self = args.beta_deb * prop_debias_self + cls_pred_t_self

            if self.stage < args.self_t_start_stage:
                debiased_cls_pred_t = debiased_cls_pred_t_shared
                self.match_mask = None
            else:
                debiased_cls_pred_t = torch.log(torch.maximum(F.softmax(debiased_cls_pred_t_shared, 1), F.softmax(debiased_cls_pred_t_self, 1)))
                self.match_mask = debiased_cls_pred_t_shared.max(1)[1] == debiased_cls_pred_t_self.max(1)[1]

            return debiased_cls_pred_t

    def debias_propagation(self, args, data_t, pred, cm):
        orig_ymax = torch.argmax(pred, 1)
        src_ymax = orig_ymax[data_t.edge_index[0, :]]
        tgt_ymax = orig_ymax[data_t.edge_index[1, :]]
        debias_cm = copy.deepcopy(cm)
        debias_cm.fill_diagonal_(0)
        edge_prop_weight = debias_cm[src_ymax, tgt_ymax]

        with torch.no_grad():
            self.M.eval()
            out = self.M.D(data_t.x, data_t.edge_index, debias=True, edge_debias_weight=edge_prop_weight)
            return out

    def edge_normalization(self, args, data):
        row, col = data.edge_index
        edge_weight = torch.ones(data.edge_index.shape[1], device=args.device)
        deg = scatter(edge_weight, col, 0, data.x.shape[0], reduce='sum')
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        self.edge_weight_norm = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
        return

    def pseudo_labeling(self, args, data_s, data_t, pred_t_prev, debias_pred_t_prev, Cv_t_prev, Ci_t_prev, optim_decay=0.2, optim_high=0.7, \
                        c_range=2, c_scale=2, pl_max_epochs=3000, tau_start=1, tau_low=0.2, tau_decay=0.999):
        print("Generating target pseudo-labels...")
        pred_t = F.softmax(debias_pred_t_prev, dim=1)
        try:
            self.running_lb_mask
        except:  # first-time pseudo-labeling
            self.running_lb_mask = torch.zeros(args.nnode_t, dtype=torch.bool, device=args.device)
        self.pl_constraint = ((pred_t.sum(0) * args.nnode_t / pred_t.shape[0]) * args.pl_rate).type(torch.int)

        pred_t_idx = torch.argmax(pred_t, dim=1)
        pred_t_one_hot = F.one_hot(pred_t_idx, num_classes=args.nclass)
        confidence = torch.max(pred_t, dim=1)[0]
        unlabeled_idx = torch.where(~self.running_lb_mask)[0]

        pred_t_idx_unlb = pred_t_idx[unlabeled_idx]
        confidence_unlb = confidence[unlabeled_idx]

        num_classes = args.nclass
        mask = torch.zeros((num_classes, len(pred_t_idx_unlb)), dtype=torch.bool, device=pred_t_idx_unlb.device)
        mask.scatter_(0, pred_t_idx_unlb.unsqueeze(0), True)
        masked_confidence = torch.where(mask, confidence_unlb.unsqueeze(0), torch.tensor(-float('inf'), device=confidence_unlb.device))

        num_unlb_per_class = (~masked_confidence.isinf()).sum(1)
        labeled_rate = self.running_lb_mask.sum() / len(self.running_lb_mask)
        k_rate = 1 + c_range * max(0, (optim_high - max(optim_decay, labeled_rate)) / (optim_high - optim_decay))
        k_per_row = torch.minimum((self.pl_constraint * k_rate).type(torch.int), num_unlb_per_class)
        topk_idx_per_class = [torch.topk(row, k).indices for row, k in zip(masked_confidence, k_per_row)]
        topk_idx_combined = torch.cat(topk_idx_per_class)
        topk_idx_combined_nomap = unlabeled_idx[topk_idx_combined]
        topk_idx_combined_nomap = topk_idx_combined_nomap[confidence[topk_idx_combined_nomap] > args.pl_init_conf]

        if k_rate > 1:
            if self.stage == 0:
                x1_feat = torch.pca_lowrank(Ci_t_prev, 8)[0]
            else:
                x1_feat = torch.pca_lowrank(torch.cat((Ci_t_prev, Cv_t_prev), 1), 8)[0]

            labeled_idx = torch.where(self.running_lb_mask)[0]
            subset_idx = torch.cat((labeled_idx, topk_idx_combined_nomap))
            x2_feat = x1_feat[subset_idx]

            label_all = pred_t.float()
            label_subset = pred_t_one_hot[subset_idx].float()

            feat_all = x1_feat.float()
            feat_subset = x2_feat.float()

            feat_mean = feat_all.mean(dim=0, keepdim=True)
            feat_std = feat_all.std(dim=0, keepdim=True).clamp_min(1e-6)

            feat_all_norm = (feat_all - feat_mean) / feat_std
            feat_subset_norm = (feat_subset - feat_mean) / feat_std

            label_mean = label_all.mean(dim=0, keepdim=True)
            label_std = label_all.std(dim=0, keepdim=True).clamp_min(1e-6)

            label_all_norm = (label_all - label_mean) / label_std
            label_subset_norm = (label_subset - label_mean) / label_std

            feat_dim = feat_all_norm.size(1)
            label_dim = label_all_norm.size(1)

            feat_all_norm = feat_all_norm / torch.sqrt(torch.tensor(feat_dim, device=args.device, dtype=torch.float))
            feat_subset_norm = feat_subset_norm / torch.sqrt(
                torch.tensor(feat_dim, device=args.device, dtype=torch.float))

            label_all_norm = label_all_norm / torch.sqrt(torch.tensor(label_dim, device=args.device, dtype=torch.float))
            label_subset_norm = label_subset_norm / torch.sqrt(
                torch.tensor(label_dim, device=args.device, dtype=torch.float))

            z1 = torch.cat([feat_all_norm, label_all_norm], dim=1).detach()
            z2 = torch.cat([feat_subset_norm, label_subset_norm], dim=1).detach()

            ##### start PL training #####
            pl_weight = torch.rand(topk_idx_combined_nomap.shape, requires_grad=True, device=args.device)
            pl_optimizer = optim.Adam([pl_weight], weight_decay=args.pl_lr)
            pl_epochs = int(pl_max_epochs * min(1, k_rate / 2))
            tau = tau_start
            eps = 1e-16

            for i in tqdm(range(pl_epochs), bar_format='{bar}'):
                pl_optimizer.zero_grad()

                pl_weight_soft = torch.sigmoid(pl_weight)
                pl_mask_sampled = RelaxedBernoulli(tau, probs=pl_weight_soft).rsample()
                pl_weight_norm = pl_mask_sampled / pl_mask_sampled.sum()

                z2_weight = torch.cat((torch.ones(labeled_idx.shape, device=pl_weight_norm.device),
                                       pl_weight_norm * pl_weight_norm.shape[0])) / \
                            (labeled_idx.shape[0] + pl_weight_norm.shape[0])

                joint_match_loss = self.swd(z1, z2, z2_weight)

                pl_num_constraint = (torch.abs(
                    self.pl_constraint.sum() - (torch.sigmoid((pl_mask_sampled - 0.5) / 0.05)).sum())
                                     / self.pl_constraint.sum()) ** 2

                if i == 0:
                    joint_match_loss_start = joint_match_loss.detach() + eps
                    pl_num_constraint_start = pl_num_constraint.detach() + eps

                total_pl_loss = (joint_match_loss / (joint_match_loss_start.detach() + eps)) + \
                                c_scale * pl_num_constraint / (pl_num_constraint_start.detach() + eps)

                total_pl_loss.backward()
                pl_optimizer.step()
                tau = max(tau_low, tau * tau_decay)

            new_pl_idx = (topk_idx_combined_nomap[pl_mask_sampled.detach() > 0.5]).tolist()

        else: # when most are labeled, optimization loss decreases very slighly and can be removed to enhance efficiency
            p_bar = tqdm(range(10), bar_format='{bar}')
            p_bar.update(10)
            sleep(1)
            new_pl_idx = topk_idx_combined_nomap.tolist()

        new_pl_indicator = torch.zeros(self.running_lb_mask.shape, dtype=torch.bool, device=args.device)
        new_pl_indicator[torch.tensor(new_pl_idx).long()] = True
        if self.match_mask is not None:
            new_pl_indicator[torch.where(~self.match_mask)] = False

        hard_label = torch.zeros(pred_t.shape).to(args.device)
        hard_label[torch.arange(len(pred_t_idx)), pred_t_idx] = 1.0
        try:
            self.y_pl_t
        except:  # first-time pseudo-labeling
            self.y_pl_t = torch.zeros_like(data_t.y).type(torch.FloatTensor).to(args.device)
        self.y_pl_t[new_pl_indicator] = hard_label[new_pl_indicator]
        self.running_lb_mask[new_pl_indicator] = True

        return

    def train(self, args, data_s, data_t):
        if args.use_tgt_threshold:
            while True:
                self.stage_initialization(args)
                if self.stage == 0:
                    cls_pred_t, debias_cls_pred_t, Cv_t, Ci_t = self.stage_train(args, data_s, data_t, args.epochs)
                else:
                    cls_pred_t, debias_cls_pred_t, Cv_t, Ci_t = self.stage_train(args, data_s, data_t, args.epochs, self.y_pl_t, self.running_lb_mask)
                    if (self.running_lb_mask.sum() / data_t.x.shape[0]).item() > args.tgt_threshold:
                        break
                self.pseudo_labeling(args, data_s, data_t, cls_pred_t.detach(), debias_cls_pred_t.detach(), Cv_t.detach(), Ci_t.detach())
                self.stage += 1

        else:
            while self.stage < args.num_stages:
                self.stage_initialization(args)
                if self.stage == 0:
                    cls_pred_t, debias_cls_pred_t, Cv_t, Ci_t = self.stage_train(args, data_s, data_t, args.epochs)
                else:
                    cls_pred_t, debias_cls_pred_t, Cv_t, Ci_t = self.stage_train(args, data_s, data_t, args.epochs, self.y_pl_t, self.running_lb_mask)
                if self.stage != args.num_stages - 1:
                    self.pseudo_labeling(args, data_s, data_t, cls_pred_t.detach(), debias_cls_pred_t.detach(), Cv_t.detach(), Ci_t.detach())
                self.stage += 1

    def test(self, args, data_t):
        # test on best validated model
        M_best = copy.deepcopy(self.best_model)
        M_best.eval()
        Cv_t, _, Ci_t = M_best.D(data_t.x, data_t.edge_index)

        cls_pred_t_shared = M_best.shared_cls(Ci_t)
        cls_pred_t_self = M_best.cls_t(Cv_t)
        cls_pred_t = torch.log(torch.maximum(F.softmax(cls_pred_t_shared, 1), F.softmax(cls_pred_t_self, 1)))
        cls_pred_t = F.softmax(cls_pred_t, 1)

        if args.data_file != "acd917":
            acc_test_best = accuracy(cls_pred_t[self.test_idx, :], data_t.y.argmax(1)[self.test_idx])
            print('---------------------------------Accuracy on target graph: {:.4f}'.format(acc_test_best.item()))
        else:
            f1_test_best = f1_scores(cls_pred_t[self.test_idx, :], data_t.y[self.test_idx])
            print('---------------------------------F1 on target graph: -Micro {:.4f}, -Macro {:.4f}'.format(f1_test_best[0], f1_test_best[1]))

        if args.data_file != "acd917":
            return acc_test_best
        else:
            return f1_test_best