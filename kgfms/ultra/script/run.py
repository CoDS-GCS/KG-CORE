import os
import sys
import math
import pprint
import json
import argparse
from itertools import islice

# Keep the repository clean: no __pycache__ next to the bundled sources.
sys.dont_write_bytecode = True

import torch
import torch_geometric as pyg
from torch import optim
from torch import nn
from torch.nn import functional as F
from torch import distributed as dist
from torch.utils import data as torch_data
from torch_geometric.data import Data

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultra import tasks, util
from ultra.models import Ultra
from tqdm import tqdm
from time import  time

separator = ">" * 30
line = "-" * 30
import resource
from collections import defaultdict
import pandas as pd

import torch.distributed as dist
import torch.utils.data as torch_data

def train_and_validate(cfg, model, train_data, valid_data, device, logger, filtered_data=None, batch_per_epoch=None):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()

    train_triplets = torch.cat([train_data.target_edge_index, train_data.target_edge_type.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(train_triplets, world_size, rank)
    train_loader = torch_data.DataLoader(train_triplets, cfg.train.batch_size, sampler=sampler)

    batch_per_epoch = batch_per_epoch or len(train_loader)

    cls = cfg.optimizer.pop("class")
    optimizer = getattr(optim, cls)(model.parameters(), **cfg.optimizer)
    num_params = sum(p.numel() for p in model.parameters())
    logger.warning(line)
    logger.warning(f"Number of parameters: {num_params}")

    if world_size > 1:
        parallel_model = nn.parallel.DistributedDataParallel(model, device_ids=[device])
    else:
        parallel_model = model

    step = math.ceil(cfg.train.num_epoch / 10)
    best_result = float("-inf")
    best_epoch = -1

    batch_id = 0
    for i in range(0, cfg.train.num_epoch, step):
        parallel_model.train()
        for epoch in range(i, min(cfg.train.num_epoch, i + step)):
            if util.get_rank() == 0:
                logger.warning(separator)
                logger.warning("Epoch %d begin" % epoch)

            losses = []
            sampler.set_epoch(epoch)
            for batch in islice(train_loader, batch_per_epoch):
                batch = tasks.negative_sampling(train_data, batch, cfg.task.num_negative,
                                                strict=cfg.task.strict_negative)
                pred = parallel_model(train_data, batch)
                target = torch.zeros_like(pred)
                target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                neg_weight = torch.ones_like(pred)
                if cfg.task.adversarial_temperature > 0:
                    with torch.no_grad():
                        neg_weight[:, 1:] = F.softmax(pred[:, 1:] / cfg.task.adversarial_temperature, dim=-1)
                else:
                    neg_weight[:, 1:] = 1 / cfg.task.num_negative
                loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
                loss = loss.mean()

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if util.get_rank() == 0 and batch_id % cfg.train.log_interval == 0:
                    logger.warning(separator)
                    logger.warning("binary cross entropy: %g" % loss)
                losses.append(loss.item())
                batch_id += 1

            if util.get_rank() == 0:
                avg_loss = sum(losses) / len(losses)
                logger.warning(separator)
                logger.warning("Epoch %d end" % epoch)
                logger.warning(line)
                logger.warning("average binary cross entropy: %g" % avg_loss)

        epoch = min(cfg.train.num_epoch, i + step)
        if rank == 0:
            logger.warning("Save checkpoint to model_epoch_%d.pth" % epoch)
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict()
            }
            torch.save(state, "model_epoch_%d.pth" % epoch)
        util.synchronize()

        if rank == 0:
            logger.warning(separator)
            logger.warning("Evaluate on valid")
        result = test(cfg, model, valid_data, filtered_data=filtered_data, device=device, logger=logger)
        if result > best_result:
            best_result = result
            best_epoch = epoch

    if rank == 0:
        logger.warning("Load checkpoint from model_epoch_%d.pth" % best_epoch)
    state = torch.load("model_epoch_%d.pth" % best_epoch, map_location=device)
    model.load_state_dict(state["model"])
    util.synchronize()


@torch.no_grad()
def tail_inference(cfg, model, test_data, device, logger, filtered_data=None, return_metrics=False):
    def get_sorted_etypes(edge_index,edge_type):
        perm = torch.argsort(edge_type)
        edge_type = edge_type[perm]
        edge_index = edge_index[:,]
        return edge_index,edge_type

    def get_index_batches (edge_index, edge_type, target_rels = None):
        slices = {}
        relations = torch.unique(edge_type) if target_rels is None else target_rels
        for r in relations:
            mask = (edge_type==r)
            slices[r] = (edge_index[:,mask] , edge_type[mask])
        return slices

    time_start = time()
    world_size = util.get_world_size()
    rank = util.get_rank()

    ##### sort and slice edges ###
    # test_data.edge_index,test_data.edge_type = get_sorted_etypes(test_data.edge_index,test_data.edge_type )
    # test_data.target_edge_index, test_data.target_edge_type = get_sorted_etypes(test_data.target_edge_index, test_data.target_edge_type)
    # slices_target  =  get_index_batches(test_data.target_edge_index, test_data.target_edge_type)
    # slices = get_index_batches(test_data.target_edge_index, test_data.target_edge_type,target_rels=torch.unique(test_data.target_edge_type))
    #############################
    test_triplets = torch.cat([test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank,seed=0,shuffle=False)
    test_loader = torch_data.DataLoader(test_triplets, cfg.train.batch_size, sampler=sampler)
    model.eval()


    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = [], []  # for explicit tail-only evaluation needed for 5 datasets
    results = []
    for batch in tqdm(test_loader, desc="Inference batches", leave=True):
        t_batch, h_batch = tasks.all_negative(test_data, batch)
        t_pred = model(test_data, t_batch)
        # h_pred = model(test_data, h_batch)

        if filtered_data is None:
            t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
        else:
            t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        try:
            t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
        except:
            print('debug')
        # h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        num_t_negative = t_mask.sum(dim=-1)
        # num_h_negative = h_mask.sum(dim=-1)

        # rankings += [t_ranking, h_ranking]
        # num_negatives += [num_t_negative, num_h_negative]
        rankings += [t_ranking]
        num_negatives += [num_t_negative,]

        tail_rankings += [t_ranking]
        num_tail_negs += [num_t_negative]
        # # Get the top k (2) values for each row
        k = 10
        topk_values, topk_indices = torch.topk(t_pred, k, dim=1)
        index_value_pairs = torch.stack((topk_indices, topk_values), dim=-1)
        # # results.append(topk_indices)
        results.append(index_value_pairs) # (store in <index>,<value> pairs)

    results = torch.cat(results, dim=0)# [] 
    ranking = torch.cat(rankings)
    num_negative = torch.cat(num_negatives)
    all_size = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size[rank] = len(ranking)

    # ugly repetitive code for tail-only ranks processing
    tail_ranking = torch.cat(tail_rankings)
    num_tail_neg = torch.cat(num_tail_negs)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t[rank] = len(tail_ranking)
    if world_size > 1:
        dist.all_reduce(all_size, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)

    # obtaining all ranks
    cum_size = all_size.cumsum(0)
    all_ranking = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_ranking[cum_size[rank] - all_size[rank]: cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank]: cum_size[rank]] = num_negative

    # the same for tails-only ranks
    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = num_tail_neg
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_ranking_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative_t, op=dist.ReduceOp.SUM)

    metrics = {}
    num_bootstraps = 1000
    alpha = 0.05  # For a 95% confidence interval

    if rank == 0:
        for metric in cfg.task.metric:
            if "-tail" in metric:
                _metric_name, direction = metric.split("-")
                if direction != "tail":
                    raise ValueError("Only tail metric is supported in this mode")
                _ranking = all_ranking_t
                _num_neg = all_num_negative_t
            else:
                _ranking = all_ranking 
                _num_neg = all_num_negative 
                _metric_name = metric
            
            def compute_metric_score(r_sub, n_sub, m_name):
                if m_name == "mr":
                    return r_sub.float().mean()
                elif m_name == "mrr":
                    return (1 / r_sub.float()).mean()
                elif m_name.startswith("mrr@"):
                    k = int(m_name.split("@")[1])
                    # Reciprocal rank for items within top-k; 0 otherwise
                    mrr_k = torch.where(r_sub <= k, 1.0 / r_sub.float(), 0.0)
                    return mrr_k.mean()
                elif m_name == "acc":
                    return (r_sub == 1).float().mean()
                elif m_name.startswith("hits@"):
                    values = m_name[5:].split("_")
                    threshold = int(values[0])
                    if len(values) > 1:
                        num_sample = int(values[1])
                        # unbiased estimation
                        fp_rate = (r_sub - 1).float() / n_sub
                        score = 0
                        for i in range(threshold):
                            # choose i false positive from num_sample - 1 negatives
                            num_comb = math.factorial(num_sample - 1) / \
                                       math.factorial(i) / math.factorial(num_sample - i - 1)
                            score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                        return score.mean()
                    else:
                        return (r_sub <= threshold).float().mean()
                raise ValueError(f"Unsupported metric: {m_name}")

            # Point estimate
            point_score = compute_metric_score(_ranking, _num_neg, _metric_name)

            # Bootstrap CIs
            n_samples = len(_ranking)
            boot_scores = []
            for _ in range(num_bootstraps):
                indices = torch.randint(0, n_samples, (n_samples,), device=device)
                r_boot = _ranking[indices]
                n_boot = _num_neg[indices] if isinstance(_num_neg, torch.Tensor) else _num_neg
                boot_scores.append(compute_metric_score(r_boot, n_boot, _metric_name))

            boot_scores = torch.tensor(boot_scores, device=device)
            lower_ci = torch.quantile(boot_scores, alpha / 2)
            upper_ci = torch.quantile(boot_scores, 1 - alpha / 2)

            logger.warning("%s: %g (95%% CI: [%g, %g])" % (metric, point_score, lower_ci, upper_ci))
            metrics[metric] = {
                "score": point_score,
                "ci_lower": lower_ci,
                "ci_upper": upper_ci
            }
            
    mrr = (1 / all_ranking.float()).mean()

    time_end = time() - time_start
    print(f'Total inf time = {time_end:.2f}')
    return mrr if not return_metrics else metrics, results



 
 
@torch.no_grad()
def head_tail_inference(cfg, model, test_data, device, logger, filtered_data=None, return_metrics=False, head_only=False):
    """
    Same as tail_inference, but also predicts heads and reports every metric in
    cfg.task.metric three ways:
        <metric>        -> head + tail combined (same as the original behaviour)
        <metric>-head   -> head prediction only
        <metric>-tail   -> tail prediction only
    A metric listed in cfg.task.metric with a "-head"/"-tail" suffix is treated
    as its base metric, so e.g. ["mrr", "hits@10-tail"] yields mrr, mrr-head, mrr-tail,
    hits@10, hits@10-head, hits@10-tail.

    With head_only=True the tail forward pass is skipped entirely and only the
    "-head" variants are computed (the head rankings are identical either way,
    since inference is deterministic).  Used by the head-prediction baselines,
    whose tail counterparts are already available from earlier runs.
    """
    def compute_metric_score(r_sub, n_sub, m_name):
        """Compute one metric from rankings r_sub and per-query negative counts n_sub."""
        if m_name == "mr":
            return r_sub.float().mean()
        elif m_name == "mrr":
            return (1 / r_sub.float()).mean()
        elif m_name.startswith("mrr@"):
            k = int(m_name.split("@")[1])
            mrr_k = torch.where(r_sub <= k, 1.0 / r_sub.float(), torch.zeros_like(r_sub, dtype=torch.float))
            return mrr_k.mean()
        elif m_name == "acc":
            return (r_sub == 1).float().mean()
        elif m_name.startswith("hits@"):
            values = m_name[5:].split("_")
            threshold = int(values[0])
            if len(values) > 1:
                num_sample = int(values[1])
                # unbiased estimation
                fp_rate = (r_sub - 1).float() / n_sub
                score = 0
                for i in range(threshold):
                    # choose i false positives from num_sample - 1 negatives
                    num_comb = math.factorial(num_sample - 1) / \
                               math.factorial(i) / math.factorial(num_sample - i - 1)
                    score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                return score.mean()
            else:
                return (r_sub <= threshold).float().mean()
        raise ValueError(f"Unsupported metric: {m_name}")
    
    time_start = time()
    world_size = util.get_world_size()
    rank = util.get_rank()
 
    test_triplets = torch.cat([test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank, seed=0, shuffle=False)
    test_loader = torch_data.DataLoader(test_triplets, cfg.train.batch_size, sampler=sampler)
    model.eval()
 
    head_rankings, head_num_negs = [], []
    tail_rankings, tail_num_negs = [], []
    results = []  # top-k tail predictions as <index>,<value> pairs (unchanged from original)
 
    mask_data = test_data if filtered_data is None else filtered_data
 
    for batch in tqdm(test_loader, desc="Inference batches", leave=True):
        t_batch, h_batch = tasks.all_negative(test_data, batch)
        if not head_only:
            t_pred = model(test_data, t_batch)
        h_pred = model(test_data, h_batch)

        t_mask, h_mask = tasks.strict_negative_mask(mask_data, batch)
        pos_h_index, pos_t_index, pos_r_index = batch.t()

        if not head_only:
            t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
            tail_rankings.append(t_ranking)
            tail_num_negs.append(t_mask.sum(dim=-1))

        h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        head_rankings.append(h_ranking)
        head_num_negs.append(h_mask.sum(dim=-1))

        k = 10
        topk_values, topk_indices = torch.topk(h_pred if head_only else t_pred, k, dim=1)
        results.append(torch.stack((topk_indices, topk_values), dim=-1))

    results = torch.cat(results, dim=0)
    head_ranking = torch.cat(head_rankings)
    head_num_neg = torch.cat(head_num_negs)

    if not head_only:
        tail_ranking = torch.cat(tail_rankings)
        tail_num_neg = torch.cat(tail_num_negs)
 
    def gather_across_ranks(local_vals):
        """Concatenate a 1-D long tensor from all ranks (same trick as the original code)."""
        size = torch.zeros(world_size, dtype=torch.long, device=device)
        size[rank] = len(local_vals)
        if world_size > 1:
            dist.all_reduce(size, op=dist.ReduceOp.SUM)
        cum = size.cumsum(0)
        out = torch.zeros(size.sum(), dtype=torch.long, device=device)
        out[cum[rank] - size[rank]: cum[rank]] = local_vals
        if world_size > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out
 
    if head_only:
        all_ranking_h = gather_across_ranks(head_ranking)
        all_num_neg_h = gather_across_ranks(head_num_neg)
        variants = {
            "-head": (all_ranking_h, all_num_neg_h),
        }
        mrr = (1 / all_ranking_h.float()).mean()
    else:
        all_ranking_t = gather_across_ranks(tail_ranking)
        all_num_neg_t = gather_across_ranks(tail_num_neg)
        all_ranking_h = gather_across_ranks(head_ranking)
        all_num_neg_h = gather_across_ranks(head_num_neg)

        # combined = head + tail (equivalent to the original `rankings += [t_ranking, h_ranking]`)
        all_ranking = torch.cat([all_ranking_t, all_ranking_h])
        all_num_neg = torch.cat([all_num_neg_t, all_num_neg_h])

        variants = {
            "":      (all_ranking,   all_num_neg),    # combined
            "-head": (all_ranking_h, all_num_neg_h),
            "-tail": (all_ranking_t, all_num_neg_t),
        }
        mrr = (1 / all_ranking.float()).mean()
 
    # base metric names, de-duplicated, with any -head/-tail suffix stripped
    base_metrics = []
    for m in cfg.task.metric:
        base = m.rsplit("-", 1)[0] if m.endswith(("-head", "-tail")) else m
        if base not in base_metrics:
            base_metrics.append(base)
 
    metrics = {}
    num_bootstraps = 1000
    alpha = 0.05  # 95% confidence interval
 
    if rank == 0:
        for base in base_metrics:
            for suffix, (_ranking, _num_neg) in variants.items():
                name = base + suffix
 
                point_score = compute_metric_score(_ranking, _num_neg, base)
 
                n_samples = len(_ranking)
                boot_scores = []
                for _ in range(num_bootstraps):
                    indices = torch.randint(0, n_samples, (n_samples,), device=device)
                    boot_scores.append(compute_metric_score(_ranking[indices], _num_neg[indices], base))
                boot_scores = torch.stack(boot_scores)
                lower_ci = torch.quantile(boot_scores, alpha / 2)
                upper_ci = torch.quantile(boot_scores, 1 - alpha / 2)
 
                logger.warning("%s: %g (95%% CI: [%g, %g])" % (name, point_score, lower_ci, upper_ci))
                metrics[name] = {
                    "score": point_score,
                    "ci_lower": lower_ci,
                    "ci_upper": upper_ci,
                }
 
    mrr = (1 / (all_ranking_h if head_only else all_ranking).float()).mean()

    time_end = time() - time_start
    print(f"Total inf time = {time_end:.2f}")
    return (mrr if not return_metrics else metrics), results


@torch.no_grad()
def tail_inference_rel(cfg, model, test_data, device, logger, filtered_data=None, return_metrics=False):
    def get_sorted_etypes(edge_index,edge_type):
        perm = torch.argsort(edge_type)
        edge_type = edge_type[perm]
        edge_index = edge_index[:,perm]
        return edge_index,edge_type

    def get_index_batches (edge_index, edge_type, target_rels = None):
        slices = {}
        relations = torch.unique(edge_type) if target_rels is None else target_rels
        for r in relations:
            mask = (edge_type==r)
            r = r.item() if isinstance(r,torch.Tensor) else r
            slices[r] = (edge_index[:,mask] , edge_type[mask])
        return slices

    def get_relation_labels (edge_index,edge_type,target_relation):
        mask = (edge_type==target_relation)
        return edge_index[:,mask][1].unique() # get the unique labels existing in the inference graph.

    def get_relation_labels_by_type():
        # Resolve against the bundled KGFM directory (script/run.py's parent:
        # kgfms/ultra/), so no path outside the KG-CORE repository is needed.
        _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path_node_encd = os.path.join(_repo_root, 'kg-datasets', 'grail', 'yago3', 'raw', 'ent.txt')
        path_rel_labels = os.path.join(_repo_root, 'kg-datasets', 'grail', 'yago3', 'raw', 'rel_labels', 'playsFor.csv')
        node_encd_df = pd.read_csv(path_node_encd,header=None,sep='\t',names=['id','s'])
        rel_label_df = pd.read_csv(path_rel_labels,header=None,sep='\t',names=['s'])
        matching_labels = pd.merge(node_encd_df,rel_label_df,on='s',how='inner')['id']
        print(f'matching_labels = \n{matching_labels}')
        return torch.tensor(matching_labels.to_numpy(), dtype=torch.long)


    def get_local_node_ids_per_relation(edge_index, edge_type):
        edge_groups = defaultdict(list)
        # Group edges by type
        for e, et in zip(edge_index.T.tolist(), edge_type.tolist()):
            edge_groups[et].append(e)
        local_edge_indices = {}
        mappings = {}  # store mappings for later
        for et, edges in edge_groups.items():
            # Unique global nodes for this relation
            unique_nodes = sorted(set(n for e in edges for n in e))
            # Global → Local
            global_to_local = {node: i for i, node in enumerate(unique_nodes)}
            # Local → Global (inverse)
            local_to_global = {i: node for node, i in global_to_local.items()}
            # Remap edges to local
            local_edges = []
            for e in edges:
                local_edges.append([global_to_local[n] for n in e])

            local_edge_indices[et] = torch.tensor(local_edges).T
            mappings[et] = {
                "global_to_local": global_to_local,
                "local_to_global": local_to_global
            }
        return local_edge_indices, mappings

    def remap_new_edges_to_local(new_edge_index, relation_type, mappings):
        # Get the global -> local mapping for the relation type 'R'
        global_to_local = mappings[relation_type]["global_to_local"]

        # Remap the edges
        local_edges = []
        for e in new_edge_index.T.tolist():
            local_edges.append([global_to_local.get(node, -1) for node in e])  # Use -1 for unknown nodes (if any)
        return torch.tensor(local_edges).T

    time_start = time()
    world_size = util.get_world_size()
    rank = util.get_rank()

    ##### sort and slice edges ###
    test_data.edge_index,test_data.edge_type = get_sorted_etypes(test_data.edge_index,test_data.edge_type )
    test_data.target_edge_index, test_data.target_edge_type = get_sorted_etypes(test_data.target_edge_index, test_data.target_edge_type)
    slices_target  =  get_index_batches(test_data.target_edge_index, test_data.target_edge_type)
    # slices = get_index_batches(test_data.edge_index, test_data.edge_type,target_rels=torch.unique(test_data.target_edge_type))
    # mapped_edges, mappings = get_local_node_ids_per_relation(test_data.edge_index, test_data.edge_type)

    #############################
    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = [], []  # for explicit tail-only evaluation needed for 5 datasets
    results = []

    ordered_test_triples = []
    for relation in slices_target.keys():
        # test_triplets = torch.cat([test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]).t()

        test_triplets = torch.cat([slices_target[relation][0], slices_target[relation][1].unsqueeze(0)]).t()
        # labels = get_relation_labels(test_data.edge_index,test_data.edge_type,relation)
        labels = get_relation_labels_by_type()
        ordered_test_triples.append(test_triplets[:, [0, 2, 1]].squeeze(1))
        # mapped_target_edges = remap_new_edges_to_local(slices_target[relation][0], relation, mappings)

        # test_triplets = torch.cat([mapped_target_edges, slices_target[relation][1].unsqueeze(0)]).t()
        # test_data.edge_index = slices[relation][0]
        # test_data.edge_index = mapped_edges[relation]
        # test_data.edge_type = slices[relation][1]
        # test_data.num_nodes = torch.max(test_data.edge_index) + 1

        sampler = torch_data.DistributedSampler(test_triplets, world_size, rank,seed=0, shuffle=False)
        test_loader = torch_data.DataLoader(test_triplets, cfg.train.batch_size, sampler=sampler)
        model.eval()
        for batch in tqdm(test_loader, desc="Inference batches", leave=True):
            t_batch = tasks.all_negative_tails(test_data, batch)
            filtered_batch = t_batch[torch.arange(t_batch.shape[0]).unsqueeze(1), labels]
            t_pred = model(test_data, filtered_batch)
            # h_pred = model(test_data, h_batch)

            if filtered_data is None:
                t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
            else:
                t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
            pos_h_index, pos_t_index, pos_r_index = batch.t()
            ##### reverse to global mappings ##########
            # pos_h_index = torch.tensor([mappings[relation]['local_to_global'].get(local_id.item(), -1) for local_id in pos_h_index])
            # pos_t_index = torch.tensor([mappings[relation]['local_to_global'].get(local_id.item(), -1) for local_id in pos_t_index])
            # pos_r_index = torch.tensor([mappings[relation]['local_to_global'].get(local_id.item(), -1) for local_id in pos_r_index])
            #################################
            assert torch.isin(pos_t_index,labels).all() # assert that ALL the pos_t_index (ground truth) exists in the set of possible labels
            # isin_result = torch.isin(labels, pos_t_index)
            # mapped_pos_t_indices = []# = torch.nonzero(isin_result).squeeze()  # Remove unnecessary dimension
            # for x in pos_t_index:
            #     mapped_pos_t_indices.append(torch.where(labels==x))
            # mapped_pos_t_indices = torch.tensor(mapped_pos_t_indices).squeeze(dim=1)
            mapped_pos_t_indices = torch.searchsorted(labels, pos_t_index)


            t_mask_mapped = t_mask[torch.arange(t_mask.shape[0]).unsqueeze(1),labels]
            try:
                t_ranking = tasks.compute_ranking(t_pred, mapped_pos_t_indices, t_mask_mapped)
            except:
                print('debug here')

            # t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
            # h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)

            num_t_negative = t_mask_mapped.sum(dim=-1)
            # num_t_negative = t_mask.sum(dim=-1)
            # num_h_negative = h_mask.sum(dim=-1)

            # rankings += [t_ranking, h_ranking]
            # num_negatives += [num_t_negative, num_h_negative]
            rankings += [t_ranking]
            num_negatives += [num_t_negative,]

            tail_rankings += [t_ranking]
            num_tail_negs += [num_t_negative]
            # Get the top k (2) values for each row
            # k = 10
            # topk_values, topk_indices = torch.topk(t_pred, k, dim=1)
            # ### mapping topk_values to global IDS ####
            # # for b in range(len(batch)):
            # #     topk_indices[b]= torch.tensor([mappings[relation]['local_to_global'].get(local_id.item(), -1) for local_id in topk_indices[b]])
            # index_value_pairs = torch.stack((topk_indices, topk_values), dim=-1)
            # results.append(topk_indices)
            # results.append(index_value_pairs) # (store in <index>,<value> pairs)


        # for batch in tqdm(test_loader, desc="Inference batches", leave=True):
        #     t_batch, h_batch = tasks.all_negative(test_data, batch)
        #     t_pred = model(test_data, t_batch)
        #     # h_pred = model(test_data, h_batch)
        #
        #     if filtered_data is None:
        #         t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
        #     else:
        #         t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
        #     pos_h_index, pos_t_index, pos_r_index = batch.t()
        #     t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
        #     # h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        #     num_t_negative = t_mask.sum(dim=-1)
        #     num_h_negative = h_mask.sum(dim=-1)
        #
        #     # rankings += [t_ranking, h_ranking]
        #     # num_negatives += [num_t_negative, num_h_negative]
        #     rankings += [t_ranking]
        #     num_negatives += [num_t_negative,]
        #
        #     tail_rankings += [t_ranking]
        #     num_tail_negs += [num_t_negative]
        #     # Get the top k (2) values for each row
            k = 10
            if k < t_pred.shape[1]:
                topk_values, topk_indices = torch.topk(t_pred, k, dim=1)
            else:
                topk_values, topk_indices = torch.topk(t_pred, t_pred.shape[1], dim=1)
                pads = torch.zeros((t_pred.shape[0], k - t_pred.shape[1]))
                topk_values = torch.cat([topk_values, pads], dim=1)
                topk_indices = torch.cat([topk_indices, pads], dim=1).long()
            index_value_pairs = torch.stack((labels[topk_indices], topk_values), dim=-1)
            # results.append(topk_indices)
            results.append(index_value_pairs) # (store in <index>,<value> pairs)

    results =  torch.cat(results, dim=0) #[]
    ordered_test_triples = torch.cat(ordered_test_triples,dim=0)
    ranking = torch.cat(rankings)
    num_negative = torch.cat(num_negatives)
    all_size = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size[rank] = len(ranking)

    # ugly repetitive code for tail-only ranks processing
    tail_ranking = torch.cat(tail_rankings)
    num_tail_neg = torch.cat(num_tail_negs)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t[rank] = len(tail_ranking)
    if world_size > 1:
        dist.all_reduce(all_size, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)

    # obtaining all ranks
    cum_size = all_size.cumsum(0)
    all_ranking = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_ranking[cum_size[rank] - all_size[rank]: cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank]: cum_size[rank]] = num_negative

    # the same for tails-only ranks
    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = num_tail_neg
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_ranking_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative_t, op=dist.ReduceOp.SUM)

    metrics = {}
    if rank == 0:
        for metric in cfg.task.metric:
            if "-tail" in metric:
                _metric_name, direction = metric.split("-")
                if direction != "tail":
                    raise ValueError("Only tail metric is supported in this mode")
                _ranking = all_ranking_t
                _num_neg = all_num_negative_t
            else:
                _ranking = all_ranking
                _num_neg = all_num_negative
                _metric_name = metric

            if _metric_name == "mr":
                score = _ranking.float().mean()
            elif _metric_name == "mrr":
                score = (1 / _ranking.float()).mean()
            elif _metric_name.startswith("hits@"):
                values = _metric_name[5:].split("_")
                threshold = int(values[0])
                if len(values) > 1:
                    num_sample = int(values[1])
                    # unbiased estimation
                    fp_rate = (_ranking - 1).float() / _num_neg
                    score = 0
                    for i in range(threshold):
                        # choose i false positive from num_sample - 1 negatives
                        num_comb = math.factorial(num_sample - 1) / \
                                   math.factorial(i) / math.factorial(num_sample - i - 1)
                        score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                    score = score.mean()
                else:
                    score = (_ranking <= threshold).float().mean()
            elif metric == "acc":
                metric = "Accuracy"
                score = metrics['hits@1'] * 100
            logger.warning("%s: %g" % (metric, score))
            metrics[metric] = score
    mrr = (1 / all_ranking.float()).mean()
    time_end = time() - time_start
    print(f'Total inf time = {time_end:.2f}')
    return mrr if not return_metrics else metrics,results



def gather_ranks(ranking, num_neg, world_size, rank, device):
    """Collect per-rank ranking / num_negative tensors into full tensors on every rank."""
    size = torch.zeros(world_size, dtype=torch.long, device=device)
    size[rank] = len(ranking)
    if world_size > 1:
        dist.all_reduce(size, op=dist.ReduceOp.SUM)

    cum_size = size.cumsum(0)
    total = int(size.sum())
    start, end = int(cum_size[rank] - size[rank]), int(cum_size[rank])

    all_ranking = torch.zeros(total, dtype=torch.long, device=device)
    all_num_negative = torch.zeros(total, dtype=torch.long, device=device)
    all_ranking[start:end] = ranking
    all_num_negative[start:end] = num_neg

    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
    return all_ranking, all_num_negative


def parse_metric(metric):
    """'mrr' -> ('mrr', 'both'); 'hits@10-head' -> ('hits@10', 'head'); 'mrr-tail' -> ('mrr', 'tail')."""
    if metric.endswith("-head"):
        return metric[:-len("-head")], "head"
    if metric.endswith("-tail"):
        return metric[:-len("-tail")], "tail"
    return metric, "both"


def compute_metric_score(metric_name, r_sub, n_sub):
    if metric_name == "mr":
        return r_sub.float().mean()
    elif metric_name == "mrr":
        return (1 / r_sub.float()).mean()
    elif metric_name.startswith("hits@"):
        values = metric_name[5:].split("_")
        threshold = int(values[0])
        if len(values) > 1:
            num_sample = int(values[1])
            # unbiased estimation
            fp_rate = (r_sub - 1).float() / n_sub
            score = 0
            for i in range(threshold):
                # choose i false positives from num_sample - 1 negatives
                num_comb = math.factorial(num_sample - 1) / \
                           math.factorial(i) / math.factorial(num_sample - i - 1)
                score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
            return score.mean()
        else:
            return (r_sub <= threshold).float().mean()
    raise ValueError("Unknown metric: %s" % metric_name)



def compute_metric_score(metric_name, r_sub, n_sub):
    if metric_name == "mr":
        return r_sub.float().mean()
    elif metric_name == "mrr":
        return (1 / r_sub.float()).mean()
    elif metric_name.startswith("hits@"):
        values = metric_name[5:].split("_")
        threshold = int(values[0])
        if len(values) > 1:
            num_sample = int(values[1])
            # unbiased estimation
            fp_rate = (r_sub - 1).float() / n_sub
            score = 0
            for i in range(threshold):
                # choose i false positives from num_sample - 1 negatives
                num_comb = math.factorial(num_sample - 1) / \
                           math.factorial(i) / math.factorial(num_sample - i - 1)
                score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
            return score.mean()
        else:
            return (r_sub <= threshold).float().mean()
    raise ValueError("Unknown metric: %s" % metric_name)

@torch.no_grad()
def test(cfg, model, test_data, device, logger, filtered_data=None, return_metrics=False):
    world_size = util.get_world_size()
    rank = util.get_rank()

    test_triplets = torch.cat([test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]).t()
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank)
    test_loader = torch_data.DataLoader(test_triplets, cfg.train.batch_size, sampler=sampler)

    model.eval()
    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = [], []  # for explicit tail-only evaluation needed for 5 datasets
    for batch in tqdm(test_loader, desc="Inference batches", leave=True):
        t_batch, h_batch = tasks.all_negative(test_data, batch) # generate relevant negative tail nodes.
        # t_batch_v2 = []
        # for i in range(t_batch.shape[0]):
        #     t_batch_v2.append(t_batch[i][:10])
        # t_batch_v2 = torch.stack(t_batch_v2)



        t_pred = model(test_data, t_batch)
        h_pred = model(test_data, h_batch)

        if filtered_data is None:
            t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
        else:
            t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask) # how many predicted nodes have higher probability scores than the true predictions
        h_ranking = tasks.compute_ranking(h_pred, pos_h_index, h_mask)
        num_t_negative = t_mask.sum(dim=-1)
        num_h_negative = h_mask.sum(dim=-1)

        rankings += [t_ranking, h_ranking]
        num_negatives += [num_t_negative, num_h_negative]

        tail_rankings += [t_ranking]
        num_tail_negs += [num_t_negative]

    ranking = torch.cat(rankings)
    num_negative = torch.cat(num_negatives)
    all_size = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size[rank] = len(ranking)

    # ugly repetitive code for tail-only ranks processing
    tail_ranking = torch.cat(tail_rankings)
    num_tail_neg = torch.cat(num_tail_negs)
    all_size_t = torch.zeros(world_size, dtype=torch.long, device=device)
    all_size_t[rank] = len(tail_ranking)
    if world_size > 1:
        dist.all_reduce(all_size, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_size_t, op=dist.ReduceOp.SUM)

    # obtaining all ranks 
    cum_size = all_size.cumsum(0)
    all_ranking = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_ranking[cum_size[rank] - all_size[rank]: cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank]: cum_size[rank]] = num_negative

    # the same for tails-only ranks
    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank]: cum_size_t[rank]] = num_tail_neg
    if world_size > 1:
        dist.all_reduce(all_ranking, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_ranking_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(all_num_negative_t, op=dist.ReduceOp.SUM)

    ### New code for bootstrap CI ###
    metrics = {}
    num_bootstraps = 1000
    alpha = 0.05  # For a 95% confidence interval

    if rank == 0:
        for metric in cfg.task.metric:
            if "-tail" in metric:
                _metric_name, direction = metric.split("-")
                if direction != "tail":
                    raise ValueError("Only tail metric is supported in this mode")
                _ranking = all_ranking_t
                _num_neg = all_num_negative_t
            else:
                _ranking = all_ranking 
                _num_neg = all_num_negative 
                _metric_name = metric
            
            def compute_metric_score(r_sub, n_sub):
                if _metric_name == "mr":
                    return r_sub.float().mean()
                elif _metric_name == "mrr":
                    return (1 / r_sub.float()).mean()
                elif _metric_name.startswith("hits@"):
                    values = _metric_name[5:].split("_")
                    threshold = int(values[0])
                    if len(values) > 1:
                        num_sample = int(values[1])
                        # unbiased estimation
                        fp_rate = (r_sub - 1).float() / n_sub
                        score = 0
                        for i in range(threshold):
                            # choose i false positive from num_sample - 1 negatives
                            num_comb = math.factorial(num_sample - 1) / \
                                       math.factorial(i) / math.factorial(num_sample - i - 1)
                            score += num_comb * (fp_rate ** i) * ((1 - fp_rate) ** (num_sample - i - 1))
                        return score.mean()
                    else:
                        return (r_sub <= threshold).float().mean()

    # Point estimate
    point_score = compute_metric_score(_ranking, _num_neg)

    # Bootstrap CIs
    n_samples = len(_ranking)
    boot_scores = []
    for _ in range(num_bootstraps):
        indices = torch.randint(0, n_samples, (n_samples,), device=_ranking.device)
        r_boot = _ranking[indices]
        n_boot = _num_neg[indices] if isinstance(_num_neg, torch.Tensor) else _num_neg
        boot_scores.append(compute_metric_score(r_boot, n_boot))

    boot_scores = torch.tensor(boot_scores, device=_ranking.device)
    lower_ci = torch.quantile(boot_scores, alpha / 2)
    upper_ci = torch.quantile(boot_scores, 1 - alpha / 2)

    logger.warning("%s: %g (95%% CI: [%g, %g])" % (metric, point_score, lower_ci, upper_ci))
    metrics[metric] = {
        "score": point_score,
        "ci_lower": lower_ci,
        "ci_upper": upper_ci
    }
            
    mrr = (1 / all_ranking.float()).mean()

    return mrr if not return_metrics else metrics


if __name__ == "__main__":
    # Capture the original working directory before util.create_working_directory()
    # changes cwd into output/Ultra/<dataset>/<timestamp>.  The aggregate results
    # JSON must live in a stable location (same convention as run_motif.py).
    original_cwd = os.getcwd()

    # allow_abbrev=False: otherwise "--dataset X" is mistaken for
    # "--dataset_prefix X" and the JSON name becomes <dataset>_<dataset>.
    extra_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra_parser.add_argument("--method", default="ultra",
                              help="Key used for this run in the results JSON")
    extra_parser.add_argument("--dataset_prefix", default=None,
                              help="Optional suffix for the JSON file name (e.g. the predicate)")
    extra_parser.add_argument("--json_dir", default=None,
                              help="Directory for the aggregate results JSON "
                                   "(default: <original_cwd>/output/jsons)")
    extra_parser.add_argument("--head_only", action="store_true",
                              help="Score head queries only; skips the tail forward "
                                   "pass (roughly halves inference time). Metrics are "
                                   "reported as mrr-head / hits@10-head.")
    extra_args, _ = extra_parser.parse_known_args()

    args, vars = util.parse_args()
    cfg = util.load_config(args.config, context=vars)
    working_dir = util.create_working_directory(cfg)

    method_name = extra_args.method
    json_dir = extra_args.json_dir or os.path.join(original_cwd, "output", "jsons")
    json_dataset_name = cfg.dataset["class"]
    if extra_args.dataset_prefix:
        json_dataset_name = "%s_%s" % (json_dataset_name, extra_args.dataset_prefix)

    torch.manual_seed(args.seed + util.get_rank())

    logger = util.get_root_logger()
    if util.get_rank() == 0:
        logger.warning("Random seed: %d" % args.seed)
        logger.warning("Config file: %s" % args.config)
        logger.warning(pprint.pformat(cfg))
    
    task_name = cfg.task["name"]
    dataset = util.build_dataset(cfg)
    device = util.get_device(cfg)
    
    train_data, valid_data, test_data = dataset[0], dataset[1], dataset[2]
    train_data = train_data.to(device)
    valid_data = valid_data.to(device)
    test_data = test_data.to(device)
    start = time()
    model = Ultra(
        rel_model_cfg=cfg.model.relation_model,
        entity_model_cfg=cfg.model.entity_model,
    )

    if "checkpoint" in cfg and cfg.checkpoint is not None:
        state = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])

    #model = pyg.compile(model, dynamic=True)
    model = model.to(device)
    
    if task_name == "InductiveInference":
        # filtering for inductive datasets
        # Grail, MTDEA, HM datasets have validation sets based off the training graph
        # ILPC, Ingram have validation sets from the inference graph
        # filtering dataset should contain all true edges (base graph + (valid) + test) 
        if "ILPC" in cfg.dataset['class'] or "Ingram" in cfg.dataset['class']:
            # add inference, valid, test as the validation and test filtering graphs
            full_inference_edges = torch.cat([valid_data.edge_index, valid_data.target_edge_index, test_data.target_edge_index], dim=1)
            full_inference_etypes = torch.cat([valid_data.edge_type, valid_data.target_edge_type, test_data.target_edge_type])
            test_filtered_data = Data(edge_index=full_inference_edges, edge_type=full_inference_etypes, num_nodes=test_data.num_nodes)
            val_filtered_data = test_filtered_data
        else:
            # test filtering graph: inference edges + test edges
            full_inference_edges = torch.cat([test_data.edge_index, test_data.target_edge_index], dim=1)
            full_inference_etypes = torch.cat([test_data.edge_type, test_data.target_edge_type])
            test_filtered_data = Data(edge_index=full_inference_edges, edge_type=full_inference_etypes, num_nodes=test_data.num_nodes)

            # validation filtering graph: train edges + validation edges
            # val_filtered_data = Data(
            #     edge_index=torch.cat([train_data.edge_index, valid_data.target_edge_index], dim=1),
            #     edge_type=torch.cat([train_data.edge_type, valid_data.target_edge_type])
            # )
            "target_edge_index contains the ground truth triples (Y)"
            val_filtered_data = Data(
                edge_index=torch.cat([train_data.edge_index,valid_data.target_edge_index], dim=1),
                edge_type=torch.cat([train_data.edge_type,valid_data.target_edge_type])
            )

    else:
        # for transductive setting, use the whole graph for filtered ranking
        filtered_data = Data(edge_index=dataset._data.target_edge_index, edge_type=dataset._data.target_edge_type, num_nodes=dataset[0].num_nodes)
        val_filtered_data = test_filtered_data = filtered_data
    
    val_filtered_data = val_filtered_data.to(device)
    test_filtered_data = test_filtered_data.to(device)
    
    train_and_validate(cfg, model, train_data, valid_data, filtered_data=val_filtered_data, device=device, batch_per_epoch=cfg.train.batch_per_epoch, logger=logger)
    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Evaluate on valid")
    NEG_FLTR = False
    metrics = {}
    if NEG_FLTR:
        _, results = tail_inference_rel(cfg, model, valid_data, filtered_data=None, device=device, logger=logger)
    else:
        # _, results = tail_inference(cfg, model, valid_data, filtered_data=None, device=device, logger=logger)
        # test_individual(cfg, model, valid_data, filtered_data=val_filtered_data, device=device, logger=logger)
        metrics, results = head_tail_inference(cfg, model, valid_data, filtered_data=val_filtered_data, device=device, logger=logger, return_metrics=True, head_only=extra_args.head_only) # filtered_data=val_filtered_data


    # test(cfg, model, valid_data, filtered_data=val_filtered_data, device=device, logger=logger) # orig
    # test(cfg, model, valid_data, filtered_data=None, device=device, logger=logger)
    end = time()
    total_time = end - start
    # print(f"Time taken: {total_time:.2f} seconds")
    logger.warning(f"Time taken: {total_time:.2f} seconds")
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 **2)
    logger.warning(f'Max Memory Usage: {usage:.2f} GB')

    # ------------------------------------------------------------------
    # Store results as JSON (same convention as script/run_motif.py)
    # ------------------------------------------------------------------
    if util.get_rank() == 0:
        def _json_number(value):
            if isinstance(value, dict):
                return {k: _json_number(v) for k, v in value.items()}
            try:
                return float(value)
            except (TypeError, ValueError):
                return value

        # ULTRA's standard reported scores are tail-prediction metrics (this is
        # what run_motif.py / tail_inference records).  head_tail_inference also
        # exposes combined "mrr"/"hits@10" and "-head" variants; use "-tail".
        # In head-only mode only the "-head" variants exist, so record those.
        if extra_args.head_only:
            mrr_entry = metrics.get("mrr-head", 0.0)
            hits10_entry = metrics.get("hits@10-head", 0.0)
        else:
            mrr_entry = metrics.get("mrr-tail", metrics.get("mrr", 0.0))
            hits10_entry = metrics.get("hits@10-tail", metrics.get("hits@10", 0.0))
        mrr_score = float(mrr_entry.get("score", 0.0)) if isinstance(mrr_entry, dict) else float(mrr_entry)
        hits10_score = float(hits10_entry.get("score", 0.0)) if isinstance(hits10_entry, dict) else float(hits10_entry)
        if isinstance(hits10_entry, dict):
            hits10_ci = {
                "lower": float(hits10_entry.get("ci_lower", 0.0)),
                "upper": float(hits10_entry.get("ci_upper", 0.0)),
            }
        else:
            hits10_ci = {"lower": 0.0, "upper": 0.0}

        record = {
            "mrr": mrr_score,
            "hits@10": hits10_score,
            "hits@10_ci": hits10_ci,
            "inference_time": float(total_time),
            "memory_usage": float(usage),
        }

        # Per-run copy in the timestamped working directory.
        with open(os.path.join(working_dir, "results.json"), "w") as fout:
            json.dump({
                "dataset": json_dataset_name,
                "method": method_name,
                "config": args.config,
                "working_dir": working_dir,
                "metrics": _json_number(metrics),
                "inference_time": float(total_time),
                "memory_usage": float(usage),
            }, fout, indent=2)

        # Aggregate file: <json_dir>/<dataset>[_<prefix>].json
        os.makedirs(json_dir, exist_ok=True)
        json_file = os.path.join(json_dir, "%s.json" % json_dataset_name)
        logger.warning("Saving results to: %s" % json_file)

        if os.path.exists(json_file):
            with open(json_file, "r") as fin:
                try:
                    all_results = json.load(fin)
                except json.JSONDecodeError:
                    all_results = {}
        else:
            all_results = {}

        method_results = all_results.setdefault(method_name, {})
        for key in ("mrr", "hits@10", "hits@10_ci", "inference_time", "memory_usage"):
            method_results.setdefault(key, [])
        method_results["mrr"].append(record["mrr"])
        method_results["hits@10"].append(record["hits@10"])
        method_results["hits@10_ci"].append(record["hits@10_ci"])
        method_results["inference_time"].append(record["inference_time"])
        method_results["memory_usage"].append(record["memory_usage"])

        tmp_file = json_file + ".tmp"
        with open(tmp_file, "w") as fout:
            json.dump(all_results, fout, indent=2)
        os.replace(tmp_file, json_file)

    logger.warning('writing encoded predictions..')
    assert len(valid_data.target_edge_index[0]) == results.shape[0]
    import pandas as pd
    try:
        path_encoding = os.path.join(working_dir.split('output')[0],'kg-datasets','grail',dataset.name,'raw','ent.txt')
        encodings = pd.read_csv(path_encoding,header=None,names=['idx','ent'],sep='\t')
        results_list = []
        for i,target_node in enumerate(valid_data.target_edge_index[0]):
            target_entity = encodings[encodings['idx']==target_node.item()]['ent'].values[0]
            target_preds = []
            # for prediction in batch:
            for prediction in results[i]:
                idx,prob = prediction
                entity = encodings[encodings['idx']==idx.item()]['ent'].values[0]
                results_list.append([target_entity, entity, prob.item()])

        df = pd.DataFrame(results_list, columns=['target_node', 'prediction', 'probability'])
        output_pred_file = 'predictions_NEG.csv' if NEG_FLTR else 'predictions.csv'
        # df.to_csv(os.path.join(working_dir,'predictions.csv'),index=None,sep='\t')
    except Exception as e:
        logger.warning(e)
    logger.warning(f'\n NEG_FLTR = {NEG_FLTR}')
    logger.warning('\n### Script finished! ###')
    # if util.get_rank() == 0:
    #     logger.warning(separator)
    #     logger.warning("Evaluate on test")
    # test(cfg, model, test_data, filtered_data=test_filtered_data, device=device, logger=logger)
