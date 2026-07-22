import numpy as np
import torch
from dataset import generation_dataset
from NetWork import feature_extractor, GraphMatchingNetwork, SubGcn, classifier
from utils import (
    set_seed,
    get_A_k,
    analy,
    get_graph_list,
    loss_contrast,
    generate_matrix,
)
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch import nn
import yaml
import os
import logger
import time
import scipy.io as sio
from tqdm import tqdm
from torch_scatter import scatter_mean, scatter_sum
import torch.nn.functional as F
from torch.utils.data import DataLoader


best_oa = 0


def pretrain():
    feature_HSI_list = torch.zeros(
        (len(test_data), opt["pretrain"]["channels"]), device=device
    )
    feature_LiDAR_list = torch.zeros(
        (len(test_data), opt["pretrain"]["channels"]), device=device
    )
    feature_HSI_super = torch.zeros(max_HSI, opt["pretrain"]["channels"]).to(device)
    feature_LiDAR_super = torch.zeros(max_LiDAR, opt["pretrain"]["channels"]).to(device)
    mask_HSI = generate_matrix(super=LiDAR_super, links=links)
    mask_LiDAR = generate_matrix(super=HSI_super, links=links)

    HSI_path = os.path.join(
        opt["path"]["model_save_path"],
        dataset_opt["name"],
        "model_HSI_{}_{}.pkl".format(
            opt["pretrain"]["epochs"], dataset_opt["super_num"]
        ),
    )
    LiDAR_path = os.path.join(
        opt["path"]["model_save_path"],
        dataset_opt["name"],
        "model_LiDAR_{}_{}.pkl".format(
            opt["pretrain"]["epochs"], dataset_opt["super_num"]
        ),
    )
    best_loss = 100
    flag = "stage1"
    for e in range(opt["pretrain"]["epochs"]):
        model_HSI.eval()
        model_LiDAR.eval()

        with torch.no_grad():
            for i, (HSI, LiDAR, _, index) in enumerate(pretrain_dataloader):
                feature_HSI, _ = model_HSI(HSI, flag)
                feature_LiDAR, _ = model_LiDAR(LiDAR, flag)
                feature_HSI_list[index] = feature_HSI
                feature_LiDAR_list[index] = feature_LiDAR

            # superpixel feature
            feature_HSI_super = scatter_mean(
                feature_HSI_list, HSI_super, dim=0, dim_size=max_HSI
            )
            feature_LiDAR_super = scatter_mean(
                feature_LiDAR_list, LiDAR_super, dim=0, dim_size=max_LiDAR
            )

        model_HSI.train()
        model_LiDAR.train()
        loss_list = []
        for i, (HSI, LiDAR, _, index) in tqdm(
            enumerate(pretrain_dataloader),
            desc="pretrain",
            total=len(pretrain_dataloader),
        ):
            feature_HSI, loss_HSI = model_HSI(HSI, flag)
            feature_LiDAR, loss_LiDAR = model_LiDAR(LiDAR, flag)
            loss_HSI_co = loss_contrast(
                feature_HSI, feature_LiDAR_super, mask_HSI, index
            )
            loss_LiDAR_co = loss_contrast(
                feature_LiDAR, feature_HSI_super, mask_LiDAR, index
            )

            loss = loss_HSI_co + loss_LiDAR_co + loss_HSI + loss_LiDAR
            loss_list.append(loss.item())
            optimizer_pretrain.zero_grad()
            loss.backward()

            optimizer_pretrain.step()
        if np.mean(loss_list) < best_loss:
            best_loss = np.mean(loss_list)
            torch.save(model_HSI.state_dict(), HSI_path)
            torch.save(model_LiDAR.state_dict(), LiDAR_path)
        logger.info("Epoch: {}, Loss: {:.4f}".format(e, np.mean(loss_list)))
    model_HSI.load_state_dict(torch.load(HSI_path))
    model_LiDAR.load_state_dict(torch.load(LiDAR_path))
    print("pretrain finished!")


def train():
    for epoch in range(opt["train"]["epochs"]):
        # feature aggregation
        feature_aggregation = model_GMN(data_HSI, data_LiDAR)
        for HSI_graph in HSI_graph_loader:
            feature_pixel = model_GraphSAGE(HSI_graph)

        #
        feature_pixel_label = feature_pixel[index_re_HSI][grad_mask_HSI]
        feature_aggregation_label = feature_aggregation[HSI_super.long()][grad_mask_HSI]

        # classification
        outputs = model_classifier(
            feature_pixel_label, feature_aggregation_label
        )

        loss = criterion(outputs, label_list_HSI)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc_HSI = (
            torch.where(label_list_HSI == outputs.argmax(dim=1))[0].shape[0]
            / label_list_HSI.shape[0]
            * 100
        )

        logger.info(
            "epoch:{} loss:{} acc_HSI:{:.2f}".format(
                epoch,
                loss,
                acc_HSI,
            )
        )
        test()


def test():
    global best_oa
    with torch.no_grad():
        for model in model_list:
            model.eval()

        for HSI_graph in HSI_graph_loader:
            feature_pixel = model_GraphSAGE(HSI_graph)

        feature_aggregation = model_GMN(data_HSI, data_LiDAR)
        feature_pixel = feature_pixel[index_re_HSI]
        feature_aggregation_HSI = feature_aggregation[HSI_super.long()]

        outputs = model_classifier(
            feature_pixel, feature_aggregation_HSI
        )

        oa, each_aa, aa, kappa = analy(label_list_test, outputs.argmax(1))
        logger.info("test oa:{} aa:{} kappa:{}".format(oa, aa, kappa))

        if oa > best_oa:
            best_oa = oa
            for i, (model) in enumerate(model_list):
                path = os.path.join(
                    opt["path"]["model_save_path"],
                    dataset_opt["name"],
                    model.__class__.__name__ + "{}.pth".format(i),
                )
                torch.save(model.state_dict(), path)
        logger.info("best_oa:{}".format(best_oa))


def test_save_mat():
    with torch.no_grad():
        for i, (model) in enumerate(model_list):
            path = os.path.join(
                opt["path"]["model_save_path"],
                dataset_opt["name"],
                model.__class__.__name__ + "{}.pth".format(i),
            )
            model.load_state_dict(torch.load(path))
        for model in model_list:
            model.eval()
        for HSI_graph in HSI_graph_loader:
            feature_pixel = model_GraphSAGE(HSI_graph)

        feature_pixel = feature_pixel[index_re_HSI]
        feature_aggregation = model_GMN(data_HSI, data_LiDAR)
        feature_aggregation_HSI = feature_aggregation[HSI_super.long()]

        outputs = model_classifier(
            feature_pixel, feature_aggregation_HSI
        )

    oa, each_aa, aa, kappa = analy(label_list_test, outputs.argmax(1))
    logger.info("HSI oa:{} aa:{} kappa:{}".format(oa, aa, kappa))
    logger.info("each aa:{}".format(each_aa))

    res_map = np.zeros_like(gt)
    res_map[gt != 0] = (outputs.argmax(dim=1) + 1).detach().cpu().numpy()
    sio.savemat(
        os.path.join(
            opt["path"]["result_save_path"], "{}.mat".format(dataset_opt["name"])
        ),
        {"pred": res_map},
    )
    return oa


if __name__ == "__main__":

    with open("muufl.yml", "r") as f:
        opt = yaml.safe_load(f)
    dataset_opt = opt["dataset"]
    for paths in opt["path"].keys():
        paths = os.path.join(opt["path"][paths], dataset_opt["name"])
        if not os.path.exists(paths):
            os.makedirs(paths, exist_ok=True)
    device = torch.device(
        "cuda:{}".format(opt["gpu_id"]) if torch.cuda.is_available() else "cpu"
    )
    dataset_opt["device"] = device
    log_file = os.path.join(
        opt["path"]["log_save_path"],
        dataset_opt["name"],
        "{}.log".format(time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())),
    )
    logger = logger.get_logger(log_file=log_file)

    set_seed(opt["seed"])
    (
        train_data_HSI,
        train_data_LiDAR,
        test_data,
        HSI_super,
        LiDAR_super,
        links,
        class_count,
        bands,
        gt,
    ) = generation_dataset(dataset_opt)
    pretrain_dataloader = DataLoader(
        test_data, batch_size=opt["pretrain"]["batch_size"], shuffle=False
    )
    train_dataloader_HSI = DataLoader(
        train_data_HSI, batch_size=opt["train"]["batch_size"], shuffle=True
    )
    train_dataloader_LiDAR = DataLoader(
        train_data_LiDAR, batch_size=opt["train"]["batch_size"], shuffle=True
    )
    test_dataloader = DataLoader(
        test_data, batch_size=opt["test"]["batch_size"], shuffle=False
    )
    OA = []
    for _ in range(1):
        model_HSI = feature_extractor(
            bands,
            opt["pretrain"]["channels"],
            opt["pretrain"]["layers_com"],
            opt["pretrain"]["layers_spe"],
        ).to(device)
        model_LiDAR = feature_extractor(
            1,
            opt["pretrain"]["channels"],
            opt["pretrain"]["layers_com"],
            opt["pretrain"]["layers_spe"],
        ).to(device)
        optimizer_pretrain = torch.optim.Adam(
            [{"params": model_HSI.parameters()}, {"params": model_LiDAR.parameters()}],
            lr=opt["pretrain"]["lr"],
        )
        logger.info("the {}th iteration".format(_))
        max_HSI = HSI_super.max().item() + 1
        max_LiDAR = LiDAR_super.max().item() + 1

        # # # pretrain
        pretrain()
        # end pretrain
        # finetune
        flag = "stage2"
        train_opt = opt["train"]

        model_GMN = GraphMatchingNetwork(
            train_opt["channels"], train_opt["out_layers"]
        ).to(device)
        model_GraphSAGE = SubGcn(train_opt["channels"], train_opt["in_layers"]).to(
            device
        )
        model_classifier = classifier(train_opt["channels"], class_count).to(device)

        model_list = [model_GMN, model_GraphSAGE, model_classifier]

        # loss_function, optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            [
                {"params": model_GMN.parameters(), "lr": train_opt["lr"]},
                {"params": model_GraphSAGE.parameters(), "lr": train_opt["lr"]},
                {"params": model_classifier.parameters(), "lr": train_opt["lr"]},
            ]
        )
        label_list_HSI = torch.zeros_like(HSI_super, dtype=torch.long) - 1
        for i, (HSI, label, index) in enumerate(train_dataloader_HSI):
            label_list_HSI[index] = label
        label_list_test = []
        for i, (HSI, LiDAR, label, index) in enumerate(test_dataloader):
            label_list_test.append(label)
        label_list_test = torch.cat(label_list_test, dim=0)
        # train
        feature_HSI_list = torch.zeros(
            (len(test_data), train_opt["channels"]), device=device
        )
        feature_LiDAR_list = torch.zeros(
            (len(test_data), train_opt["channels"]), device=device
        )
        grad_mask_HSI = label_list_HSI != -1
        label_list_HSI = label_list_HSI[grad_mask_HSI]
        feature_HSI_super = torch.zeros(max_HSI, train_opt["channels"]).to(device)
        feature_LiDAR_super = torch.zeros(max_LiDAR, train_opt["channels"]).to(device)

        model_HSI.eval()
        model_LiDAR.eval()
        with torch.no_grad():
            for i, (HSI, LiDAR, label, index) in enumerate(pretrain_dataloader):
                feature_HSI, _ = model_HSI(HSI, flag)
                feature_LiDAR, _ = model_LiDAR(LiDAR, flag)
                feature_HSI_list[index] = feature_HSI
                feature_LiDAR_list[index] = feature_LiDAR
        for model in model_list:
            model.train()
        # graph
        feature_HSI_super = scatter_mean(
            src=feature_HSI_list, index=HSI_super, dim=0, dim_size=max_HSI
        )
        feature_LiDAR_super = scatter_mean(
            src=feature_LiDAR_list, index=LiDAR_super, dim=0, dim_size=max_LiDAR
        )

        adjs_HSI = get_A_k(feature_HSI_super, opt["train"]["k"])
        adjs_LiDAR = get_A_k(feature_LiDAR_super, opt["train"]["k"])

        data_HSI = Data(x=feature_HSI_super, edge_index=adjs_HSI)
        data_LiDAR = Data(x=feature_LiDAR_super, edge_index=adjs_LiDAR)
        # subgraph
        graph_list_HSI, index_re_HSI = get_graph_list(
            feature_HSI_list, HSI_super, opt["train"]["in_k"]
        )
        HSI_graph_loader = NeighborLoader(
            graph_list_HSI,
            num_neighbors=[opt["train"]["sample_k"]] * opt["train"]["in_layers"],
            batch_size=100000,
            shuffle=False,
            num_workers=0,
        )
        train()
        # savemat
        oa = test_save_mat()
        OA.append(oa)
    logger.info(OA)
    logger.info("HSI mean oa:{} ± {}".format(np.mean(OA), np.std(OA)))
