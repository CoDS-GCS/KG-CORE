import os
import sys
import tqdm
import math
import pprint
import torch
import json
import argparse
from torch import optim
from torch import nn
from torch.nn import functional as F
from torch import distributed as dist
from torch.utils import data as torch_data
from torch_geometric.data import Data

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from flock import tasks, util
from flock.models import Flock
from time import time
from tqdm import tqdm
import resource

separator = ">" * 30
line = "-" * 30


def train_and_validate(
    cfg,
    model,
    train_data,
    valid_data,
    device,
    logger,
    filtered_data=None,
    batch_per_epoch=None,
):
    if cfg.train.num_epoch == 0:
        return

    world_size = util.get_world_size()
    rank = util.get_rank()

    train_triplets = torch.cat(
        [train_data.target_edge_index, train_data.target_edge_type.unsqueeze(0)]
    ).t()
    sampler = torch_data.DistributedSampler(train_triplets, world_size, rank)
    train_loader = torch_data.DataLoader(
        train_triplets, cfg.train.batch_size, sampler=sampler
    )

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
    if batch_per_epoch == "null":
        batch_per_epoch = None
    batch_id = 0
    for i in range(0, cfg.train.num_epoch, step):
        parallel_model.train()
        for epoch in range(i, min(cfg.train.num_epoch, i + step)):
            if util.get_rank() == 0:
                logger.warning(separator)
                logger.warning("Epoch %d begin" % epoch)

            losses = []
            sampler.set_epoch(epoch)

            batch_id_in_epoch = 0

            for batch in train_loader:
                batch = tasks.negative_sampling(
                    train_data,
                    batch,
                    cfg.task.num_negative,
                    strict=cfg.task.strict_negative,
                )
                pred = parallel_model(train_data, batch)
                target = torch.zeros_like(pred)
                target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(
                    pred, target, reduction="none"
                )
                neg_weight = torch.ones_like(pred)
                if cfg.task.adversarial_temperature > 0:
                    with torch.no_grad():
                        neg_weight[:, 1:] = F.softmax(
                            pred[:, 1:] / cfg.task.adversarial_temperature, dim=-1
                        )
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

                # TODO: the following is a temporary fix for the largest datasets
                batch_id_in_epoch += 1
                if cfg.force_bpe:
                    if util.get_rank() == 0:
                        print(
                            f"force break at bpe {cfg.train.batch_per_epoch}; current {batch_id_in_epoch}"
                        )
                    if (
                        batch_per_epoch is not None
                        and batch_id_in_epoch >= batch_per_epoch
                    ):
                        break

            if util.get_rank() == 0:
                avg_loss = sum(losses) / len(losses)
                logger.warning(separator)
                logger.warning("Epoch %d end" % epoch)
                logger.warning(line)
                logger.warning("average binary cross entropy: %g" % avg_loss)

        epoch = min(cfg.train.num_epoch, i + step)
        if rank == 0:
            logger.warning("Save checkpoint to model_epoch_%d.pth" % epoch)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
            torch.save(state, "model_epoch_%d.pth" % epoch)
        util.synchronize()

        if rank == 0:
            logger.warning(separator)
            logger.warning("Evaluate on valid")
        result = test(
            cfg,
            model,
            valid_data,
            filtered_data=filtered_data,
            device=device,
            logger=logger,
        )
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
            # Bootstrap CIs
            num_bootstraps = 1000
            alpha = 0.05
            n_samples = len(_ranking)
            boot_scores = []

            def compute_metric_score(ranking, metric_name):
                ranking = ranking.float()

                if metric_name == "mr":
                    return ranking.mean()

                elif metric_name == "mrr":
                    return (1.0 / ranking).mean()

                elif metric_name.startswith("hits@"):
                    threshold = int(metric_name[5:])
                    return (ranking <= threshold).float().mean()

                raise ValueError(f"Unsupported metric: {metric_name}")

            # Point estimate
            point_score = compute_metric_score(_ranking, _metric_name)

            # Bootstrap
            boot_scores = []

            for _ in range(num_bootstraps):
                indices = torch.randint(
                    0, n_samples,
                    (n_samples,),
                    device=_ranking.device
                )

                r_boot = _ranking[indices]

                boot_scores.append(
                    compute_metric_score(r_boot, _metric_name)
                )

            boot_scores = torch.stack(boot_scores)

            lower_ci = torch.quantile(boot_scores, alpha / 2)
            upper_ci = torch.quantile(boot_scores, 1 - alpha / 2)

            metrics[metric] = {
                "score": float(point_score),
                "ci_lower": float(lower_ci),
                "ci_upper": float(upper_ci)
            }

            logger.warning(
                "%s: %g (95%% CI: [%g, %g])",
                metric,
                metrics[metric]["score"],
                metrics[metric]["ci_lower"],
                metrics[metric]["ci_upper"]
            )

    mrr = (1 / all_ranking.float()).mean()
    time_end = time() - time_start
    print(f'Total inf time = {time_end:.2f}')
    return mrr if not return_metrics else metrics,results

@torch.no_grad()
def test(
    cfg, model, test_data, device, logger, filtered_data=None, return_metrics=False
):
    world_size = util.get_world_size()
    rank = util.get_rank()

    test_triplets = torch.cat(
        [test_data.target_edge_index, test_data.target_edge_type.unsqueeze(0)]
    ).t()
    sampler = torch_data.DistributedSampler(test_triplets, world_size, rank)

    # use `test_batch_size` for testing if it is specified
    if "test_batch_size" in cfg.train:
        test_batch_size = cfg.train.test_batch_size
    else:
        test_batch_size = cfg.train.batch_size
    test_loader = torch_data.DataLoader(test_triplets, test_batch_size, sampler=sampler)

    model.eval()
    rankings = []
    num_negatives = []
    tail_rankings, num_tail_negs = (
        [],
        [],
    )  # for explicit tail-only evaluation needed for 5 datasets
    for batch in tqdm.tqdm(test_loader):
        t_batch, h_batch = tasks.all_negative(test_data, batch)
        t_pred = model(test_data, t_batch)
        h_pred = model(test_data, h_batch)

        if filtered_data is None:
            t_mask, h_mask = tasks.strict_negative_mask(test_data, batch)
        else:
            t_mask, h_mask = tasks.strict_negative_mask(filtered_data, batch)
        pos_h_index, pos_t_index, _ = batch.t()
        t_ranking = tasks.compute_ranking(t_pred, pos_t_index, t_mask)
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
    all_ranking[cum_size[rank] - all_size[rank] : cum_size[rank]] = ranking
    all_num_negative = torch.zeros(all_size.sum(), dtype=torch.long, device=device)
    all_num_negative[cum_size[rank] - all_size[rank] : cum_size[rank]] = num_negative

    # the same for tails-only ranks
    cum_size_t = all_size_t.cumsum(0)
    all_ranking_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_ranking_t[cum_size_t[rank] - all_size_t[rank] : cum_size_t[rank]] = tail_ranking
    all_num_negative_t = torch.zeros(all_size_t.sum(), dtype=torch.long, device=device)
    all_num_negative_t[cum_size_t[rank] - all_size_t[rank] : cum_size_t[rank]] = (
        num_tail_neg
    )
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
                logger.warning("%s: %g" % (metric, score))
                metrics[metric] = score
            elif _metric_name == "mrr":
                score = (1 / _ranking.float()).mean()
                logger.warning("%s: %g" % (metric, score))
                metrics[metric] = score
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
                        num_comb = (
                            math.factorial(num_sample - 1)
                            / math.factorial(i)
                            / math.factorial(num_sample - i - 1)
                        )
                        score += (
                            num_comb
                            * (fp_rate**i)
                            * ((1 - fp_rate) ** (num_sample - i - 1))
                        )
                    score = score.mean()
                else:
                    score = (_ranking <= threshold).float().mean()

                # Bootstrap CIs
                num_bootstraps = 1000
                alpha = 0.05
                n_samples = len(_ranking)
                boot_scores = []
                for _ in range(num_bootstraps):
                    indices = torch.randint(0, n_samples, (n_samples,), device=_ranking.device)
                    boot_scores.append((_ranking[indices] <= threshold).float().mean())

                boot_scores = torch.tensor(boot_scores, device=_ranking.device)
                lower_ci = torch.quantile(boot_scores, alpha / 2)
                upper_ci = torch.quantile(boot_scores, 1 - alpha / 2)

                logger.warning("%s: %g (95%% CI: [%g, %g])" % (metric, score, lower_ci, upper_ci))
                metrics[metric] = {
                    "score": score,
                    "ci_lower": lower_ci,
                    "ci_upper": upper_ci
                }
            elif metric == "acc":
                metric = "Accuracy"
                hits1 = metrics.get('hits@1')
                if isinstance(hits1, dict):
                    hits1 = hits1["score"]
                score = hits1 * 100
                logger.warning("%s: %g" % (metric, score))
                metrics[metric] = score
            else:
                logger.warning("%s: %g" % (metric, score))
                metrics[metric] = score
    mrr = (1 / all_ranking.float()).mean()

    return mrr if not return_metrics else metrics


if __name__ == "__main__":
    # Capture the original working directory before util.create_working_directory()
    # changes cwd to a timestamped output dir. The results JSON must live in a
    # stable location so subsequent runs append to the same file.
    original_cwd = os.getcwd()

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--bpe", default="null")
    parser.add_argument("--gpus", default="null")
    parser.add_argument("--method", required="True")
    parser.add_argument("--dataset_prefix", default=None,
                        help="Optional prefix appended to the dataset name for the output JSON file")

    # We still need to parse other args via util.parse_args() as before,
    # but we need to extract --method separately or handle it within util.parse_args().
    # Given the environment, let's parse known args, and let util.parse_args() handle the rest.
    args_parsed, unknown = parser.parse_known_args()

    # Re-run util.parse_args() to get the rest of the configuration
    args, vars = util.parse_args()

    # Store the method argument
    method_name = args_parsed.method
    dataset_name = args_parsed.dataset
    # Optional prefix: <dataset>_<prefix>.json (e.g. yago3_playsFor.json)
    if args_parsed.dataset_prefix:
        json_dataset_name = f"{dataset_name}_{args_parsed.dataset_prefix}"
    else:
        json_dataset_name = dataset_name

    cfg = util.load_config(args.config, context=vars)
    working_dir = util.create_working_directory(cfg)

    torch.manual_seed(args.seed + util.get_rank())

    logger = util.get_root_logger()
    if util.get_rank() == 0:
        logger.warning("Random seed: %d" % args.seed)
        logger.warning("Config file: %s" % args.config)
        logger.warning(pprint.pformat(cfg))

    task_name = cfg.task["name"]
    device = util.get_device(cfg)
    dataset = util.build_dataset(cfg, device=device)

    train_data, valid_data, test_data = dataset[0], dataset[1], dataset[1]
    train_data = train_data.to(device)
    valid_data = valid_data.to(device)
    test_data = test_data.to(device)
    start = time()
    if cfg.model["class"] == "Flock":
        model = Flock(model_cfg=cfg.model)
    else:
        raise NotImplementedError(
            f"Model class {cfg.model['class']} is not implemented"
        )

    if "checkpoint" in cfg and cfg.checkpoint is not None:
        state = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"],strict=False)

    # model = pyg.compile(model, dynamic=True)
    model = model.to(device)

    if task_name == "InductiveInference":
        # filtering for inductive datasets
        # Grail, MTDEA, HM datasets have validation sets based off the training graph
        # ILPC, Ingram have validation sets from the inference graph
        # filtering dataset should contain all true edges (base graph + (valid) + test)
        if "ILPC" in cfg.dataset["class"] or "Ingram" in cfg.dataset["class"]:
            # add inference, valid, test as the validation and test filtering graphs
            full_inference_edges = torch.cat(
                [
                    valid_data.edge_index,
                    valid_data.target_edge_index,
                    test_data.target_edge_index,
                ],
                dim=1,
            )
            full_inference_etypes = torch.cat(
                [
                    valid_data.edge_type,
                    valid_data.target_edge_type,
                    test_data.target_edge_type,
                ]
            )
            test_filtered_data = Data(
                edge_index=full_inference_edges,
                edge_type=full_inference_etypes,
                num_nodes=test_data.num_nodes,
            )
            val_filtered_data = test_filtered_data
        else:
            # test filtering graph: inference edges + test edges
            full_inference_edges = torch.cat(
                [test_data.edge_index, test_data.target_edge_index], dim=1
            )
            full_inference_etypes = torch.cat(
                [test_data.edge_type, test_data.target_edge_type]
            )
            test_filtered_data = Data(
                edge_index=full_inference_edges,
                edge_type=full_inference_etypes,
                num_nodes=test_data.num_nodes,
            )

            # validation filtering graph: train edges + validation edges
            # val_filtered_data = Data(
            #     edge_index=torch.cat(
            #         [train_data.edge_index, valid_data.target_edge_index], dim=1
            #     ),
            #     edge_type=torch.cat(
            #         [train_data.edge_type, valid_data.target_edge_type]
            #     ),
            # )
            "target_edge_index contains the ground truth triples (Y)"
            val_filtered_data = Data(
                edge_index=torch.cat([train_data.edge_index,], dim=1),
                edge_type=torch.cat([train_data.edge_type,])
            )
    else:
        # for transductive setting, use the whole graph for filtered ranking
        filtered_data = Data(
            edge_index=dataset._data.target_edge_index,
            edge_type=dataset._data.target_edge_type,
            num_nodes=dataset[0].num_nodes,
        )
        val_filtered_data = test_filtered_data = filtered_data

    val_filtered_data = val_filtered_data.to(device)
    test_filtered_data = test_filtered_data.to(device)

    train_and_validate(
        cfg,
        model,
        train_data,
        valid_data,
        filtered_data=val_filtered_data,
        device=device,
        batch_per_epoch=cfg.train.batch_per_epoch,
        logger=logger,
    )
    if util.get_rank() == 0:
        logger.warning(separator)
        logger.warning("Evaluate on test")
    # test(
    #     cfg,
    #     model,
    #     test_data,
    #     filtered_data=test_filtered_data,
    #     device=device,
    #     logger=logger,
    # )
    metrics, results = tail_inference(cfg, model, valid_data, filtered_data=None, device=device, logger=logger, return_metrics=True)
    end = time()
    total_time = end - start
    # print(f"Time taken: {total_time:.2f} seconds")
    logger.warning(f"Time taken: {total_time:.2f} seconds")
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 **2)
    logger.warning(f'Max Memory Usage: {usage:.2f} GB')

    # Save results to JSON (in the original working directory, NOT the timestamped dir)
    if util.get_rank() == 0:
        json_file = os.path.join(original_cwd, "output", "jsons", f"{json_dataset_name}.json")
        os.makedirs(os.path.dirname(json_file), exist_ok=True)
        logger.warning(f"Saving results to: {json_file}")

        # Extract scores (support both dict-with-CI and plain float metric formats)
        def extract_score(metric_entry):
            if isinstance(metric_entry, dict):
                return float(metric_entry.get("score", 0))
            try:
                return float(metric_entry)
            except (TypeError, ValueError):
                return 0.0

        mrr_score = extract_score(metrics.get("mrr", 0))
        hits10_score = extract_score(metrics.get("hits@10", 0))
        hits10_ci = metrics.get("hits@10", {})
        if isinstance(hits10_ci, dict):
            hits10_ci = (float(hits10_ci.get("ci_lower", 0)), float(hits10_ci.get("ci_upper", 0)))
        else:
            hits10_ci = (0.0, 0.0)

        # Prepare data
        data_to_save = {
            "mrr": [mrr_score],
            "hits@10": [hits10_score],
            "hits@10_ci": [{"lower": hits10_ci[0], "upper": hits10_ci[1]}],
            "inference_time": [float(total_time)],
            "memory_usage": [float(usage)]
        }

        # Read existing or create new
        if os.path.exists(json_file):
            with open(json_file, 'r') as f:
                try:
                    all_results = json.load(f)
                except json.JSONDecodeError:
                    all_results = {}
        else:
            all_results = {}

        # Update or add entry
        if method_name not in all_results:
            all_results[method_name] = {
                "mrr": [],
                "hits@10": [],
                "hits@10_ci": [],
                "inference_time": [],
                "memory_usage": []
            }

        all_results[method_name]["mrr"].append(data_to_save["mrr"][0])
        all_results[method_name]["hits@10"].append(data_to_save["hits@10"][0])
        all_results[method_name]["hits@10_ci"].append(data_to_save["hits@10_ci"][0])
        all_results[method_name]["inference_time"].append(data_to_save["inference_time"][0])
        all_results[method_name]["memory_usage"].append(data_to_save["memory_usage"][0])

        with open(json_file, 'w') as f:
            json.dump(all_results, f, indent=2)

    # logger.warning('writing encoded predictions..')
    logger.warning('\n### Script finished! ###')
