import argparse
from CGDA_self_trainer import *
from utils import *
from data_process import *

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cuda", type=int, default=0)

# data_file: acd917, ad98, twitch, ogbn_arxiv
parser.add_argument("--data_file", type=str, default='acd917')
# domain: acmv9, citationv1, dblpv7 | acm, dblp | DE, ENGB, PTBR
parser.add_argument("--src", type=str, default='acmv9')
parser.add_argument("--tgt", type=str, default='citationv1')
parser.add_argument("--src_end_year", type=int, default=2007) # for ogbn_arxiv
parser.add_argument("--tgt_start_year", type=int, default=1950)
parser.add_argument("--tgt_end_year", type=int, default=2016) # for ogbn_arxiv: 2016, 2018

parser.add_argument("--self_loops", type=bool, default=True)
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--epoch_self", type=int, default=1)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--pl_lr", type=float, default=1e-3)
parser.add_argument("--l2_reg", type=float, default=3e-3)
parser.add_argument("--dropout", type=float, default=0.2)
parser.add_argument("--nlayer", type=int, default=2)
parser.add_argument("--nhid", type=int, default=128)
parser.add_argument("--nemb", type=int, default=32)
parser.add_argument("--heads", type=int, default=2)
parser.add_argument("--use_bottleneck", type=int, default=1)
parser.add_argument("--use_bce_pl_t", type=int, default=1)
parser.add_argument("--use_tgt_threshold", type=int, default=1)
parser.add_argument("--tgt_threshold", type=float, default=0.8)
parser.add_argument("--num_stages", type=int, default=8)
parser.add_argument("--back_cluster_start_epoch", type=int, default=0)
parser.add_argument("--self_t_start_stage", type=int, default=3)

parser.add_argument("--beta_int", type=float, default=3)
parser.add_argument("--beta_deb", type=float, default=1.5)
parser.add_argument("--w_recon", type=float, default=1)
parser.add_argument("--w_irm", type=float, default=0.01)
parser.add_argument("--w_indep", type=float, default=0.5)
parser.add_argument("--w_align", type=float, default=1)
parser.add_argument("--w_cls", type=float, default=1)
parser.add_argument("--pl_init_conf", type=float, default=0)
parser.add_argument("--pl_rate", type=float, default=0.1)
parser.add_argument("--val_last", type=bool, default=True)

args, _ = parser.parse_known_args()
args.device = torch.device("cuda:{}".format(args.cuda) if torch.cuda.is_available() else "cpu")

##### set seed #####
set_random_seed(args.seed)

##### load data #####
print("Loading source and target graphs...")
if args.data_file == 'ogbn_arxiv':
    data_s = load_data(args, args.src, years=[1950, args.src_end_year])
    data_t = load_data(args, args.tgt, years=[args.tgt_start_year, args.tgt_end_year])
else:
    data_s = load_data(args, args.src)
    data_t = load_data(args, args.tgt)
args.nfeat = data_s.x.shape[1]
args.nclass = data_s.y.shape[1]
args.nnode_s = data_s.x.shape[0]
args.nnode_t = data_t.x.shape[0]

##### main #####
if args.data_file != "acd917":
    acc_list_best = []
else:
    F1MI_list_best = []
    F1MA_list_best = []

for i in range(10):
    CGDA = CGDA_self_trainer(args)
    CGDA.train(args, data_s, data_t)
    if args.data_file != "acd917":
        acc_test_best = CGDA.test(args, data_t)
        acc_list_best.append(acc_test_best.item())
    else:
        f1_test_best = CGDA.test(args, data_t)
        F1MI_list_best.append(f1_test_best[0])
        F1MA_list_best.append(f1_test_best[1])

if args.data_file != "acd917":
    print('Target Accuracy:')
    for i in acc_list_best:
        print(i)
else:
    print('Target F1MI:')
    for i in F1MI_list_best:
        print(i)
    print('------------------------------------------')
    print('Target F1MA:')
    for i in F1MA_list_best:
        print(i)