import copy
from CGDA_modules import *
from utils import irm_penalty

class CGDA_model(nn.Module):
    def __init__(self, args):
        super(CGDA_model, self).__init__()
        self.args = args

        self.D = disentangle(args)

        self.recon_s = nn.Linear(in_features=args.nemb * 2, out_features=32)
        self.recon_t = nn.Linear(in_features=args.nemb * 2, out_features=32)
        self.recon = reconstruct()

        self.indep_loss = DiffLoss()

        self.causal_st = causal_align(args)

        self.shared_cls = nn.Linear(in_features=args.nemb, out_features=args.nclass, bias=False)
        self.cls_s = nn.Linear(in_features=args.nemb, out_features=args.nclass, bias=False)
        self.cls_t = nn.Linear(in_features=args.nemb, out_features=args.nclass, bias=False)
        self.cls_loss_func = nn.CrossEntropyLoss()

        self.shared_cls.register_backward_hook(self.weight_normalization)
        self.cls_s.register_backward_hook(self.weight_normalization)
        self.cls_t.register_backward_hook(self.weight_normalization)

    def weight_normalization(self, module, grad_input, grad_output):
        W = module.weight.data
        W_norm = W / torch.norm(W, p=2, dim=1, keepdim=True)
        module.weight.data.copy_(W_norm)

    def forward(self, data_s, data_t, epoch, y_pl_t=None, running_lb_mask=None, loss_cls_t_shared=torch.zeros(1), loss_cls_t_self=torch.zeros(1), edge_idx_t_pruned=None):
        ##### disentangle #####
        _, Cv_s, Ci_s = self.D(data_s.x, data_s.edge_index)
        if edge_idx_t_pruned is None:
            Cv_t, _, Ci_t = self.D(data_t.x, data_t.edge_index)
        else:
            Cv_t, _, Ci_t = self.D(data_t.x, edge_idx_t_pruned)

        ##### reconstruction #####
        combined_s = torch.cat((Cv_s, Ci_s), dim=1)
        combined_t = torch.cat((Cv_t, Ci_t), dim=1)
        R_s = self.recon_s(combined_s)
        R_t = self.recon_t(combined_t)
        ratio_s = min(1e4 / data_s.edge_index.shape[1], 1)
        ratio_t = min(1e4 / data_t.edge_index.shape[1], 1)
        loss_recon = self.recon(R_s, data_s, ratio_s) + self.recon(R_t, data_t, ratio_t)

        ##### U-nuisance proxy generation #####
        out_pos_s = self.recon.decoder(R_s.detach(), data_s.edge_index)
        edge_residual_s = F.binary_cross_entropy(out_pos_s, torch.ones_like(out_pos_s), reduction='none')
        u_proxy_s = scatter(edge_residual_s, data_s.edge_index[0], dim=0, dim_size=data_s.x.shape[0], reduce='mean')

        out_pos_t = self.recon.decoder(R_t.detach(), data_t.edge_index)
        edge_residual_t = F.binary_cross_entropy(out_pos_t, torch.ones_like(out_pos_t), reduction='none')
        u_proxy_t = scatter(edge_residual_t, data_t.edge_index[0], dim=0, dim_size=data_t.x.shape[0], reduce='mean')

        ##### independence #####
        loss_indep = self.indep_loss(Cv_s, Ci_s) + self.indep_loss(Cv_t, Ci_t)

        ##### cross-domain variant randomization setup #####
        Cv_all = torch.cat([Cv_s, Cv_t], dim=0).detach()

        idx_s_cf = torch.randint(0, Cv_all.size(0), (Ci_s.size(0),), device=Ci_s.device)
        Cv_s_interv = Cv_all[idx_s_cf]
        Ci_s_cf = Ci_s + self.args.beta_int * Cv_s_interv

        idx_t_cf = torch.randint(0, Cv_all.size(0), (Ci_t.size(0),), device=Ci_t.device)
        Cv_t_interv = Cv_all[idx_t_cf]
        Ci_t_cf = Ci_t + self.args.beta_int * Cv_t_interv

        ##### causal alignment #####
        # sample nodes
        perm_s = torch.randperm(data_s.x.shape[0])
        perm_t = torch.randperm(data_t.x.shape[0])
        sample_idx_s = perm_s[:int(1e3)]
        sample_idx_t = perm_t[:int(1e3)]
        loss_causal_align = self.causal_st(data_s, Ci_s_cf, Ci_t_cf, Ci_t, sample_idx_s, sample_idx_t, epoch, y_pl_t)

        ##### source classification #####
        cls_pred_s_shared  = self.shared_cls(Ci_s_cf)
        cls_pred_s_self = self.cls_s(Cv_s)
        if self.args.data_file != 'acd917':
            y_s = data_s.y.type(torch.FloatTensor).to(self.args.device)
        else:
            try:
                self.multi_y_s
            except:
                self.multi_y_s = copy.deepcopy(data_s.y)
                self.multi_y_s[torch.where(self.multi_y_s.sum(1) > 1)] *= 0.5
            y_s = self.multi_y_s.type(torch.FloatTensor).to(self.args.device)

        loss_cls_s_shared = self.cls_loss_func(cls_pred_s_shared, y_s)
        loss_cls_s_self = self.cls_loss_func(cls_pred_s_self, y_s)
        loss_cls_s = loss_cls_s_shared + loss_cls_s_self

        median_u_s = torch.median(u_proxy_s)
        env1_mask_s = u_proxy_s >= median_u_s
        env2_mask_s = u_proxy_s < median_u_s

        if env1_mask_s.sum() > 0 and env2_mask_s.sum() > 0:
            penalty_e1_s_shared = irm_penalty(cls_pred_s_shared[env1_mask_s], y_s[env1_mask_s], self.cls_loss_func)
            penalty_e2_s_shared = irm_penalty(cls_pred_s_shared[env2_mask_s], y_s[env2_mask_s], self.cls_loss_func)

            penalty_e1_s_self = irm_penalty(cls_pred_s_self[env1_mask_s], y_s[env1_mask_s], self.cls_loss_func)
            penalty_e2_s_self = irm_penalty(cls_pred_s_self[env2_mask_s], y_s[env2_mask_s], self.cls_loss_func)

            loss_cls_s = loss_cls_s + self.args.w_irm * (penalty_e1_s_shared + penalty_e2_s_shared + penalty_e1_s_self + penalty_e2_s_self)

        ##### target classification #####
        if y_pl_t is not None:
            cls_pred_t_shared = self.shared_cls(Ci_t_cf)
            cls_pred_t_self = self.cls_t(Cv_t)

            y_pl_t_masked = y_pl_t[running_lb_mask]
            pred_t_shared_masked = cls_pred_t_shared[running_lb_mask]
            pred_t_self_masked = cls_pred_t_self[running_lb_mask]

            loss_cls_t_shared = self.cls_loss_func(pred_t_shared_masked, y_pl_t_masked)
            loss_cls_t_self = self.cls_loss_func(pred_t_self_masked, y_pl_t_masked)

            u_proxy_t_masked = u_proxy_t[running_lb_mask]
            if u_proxy_t_masked.shape[0] > 1:
                median_u_t = torch.median(u_proxy_t_masked)
                env1_mask_t = u_proxy_t_masked >= median_u_t
                env2_mask_t = u_proxy_t_masked < median_u_t

                if env1_mask_t.sum() > 0 and env2_mask_t.sum() > 0:
                    pen_e1_shared = irm_penalty(pred_t_shared_masked[env1_mask_t], y_pl_t_masked[env1_mask_t], self.cls_loss_func)
                    pen_e2_shared = irm_penalty(pred_t_shared_masked[env2_mask_t], y_pl_t_masked[env2_mask_t], self.cls_loss_func)
                    loss_cls_t_shared = loss_cls_t_shared + self.args.w_irm * (pen_e1_shared + pen_e2_shared)

                    pen_e1_self = irm_penalty(pred_t_self_masked[env1_mask_t], y_pl_t_masked[env1_mask_t], self.cls_loss_func)
                    pen_e2_self = irm_penalty(pred_t_self_masked[env2_mask_t], y_pl_t_masked[env2_mask_t], self.cls_loss_func)
                    loss_cls_t_self = loss_cls_t_self + self.args.w_irm * (pen_e1_self + pen_e2_self)

        return loss_recon, loss_indep, loss_causal_align, loss_cls_s, loss_cls_t_shared.to(self.args.device), loss_cls_t_self.to(self.args.device)