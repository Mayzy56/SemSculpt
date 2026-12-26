import os
import sys

import numpy as np
import torch
from tqdm import tqdm

from data.dataset import getDataset, getDataset_test
from models.semsculpt import SemSculpt
from utils import Option, calculateMetric


class SemSculptTrainer():

    def __init__(self, hyperParams, details):

        self.hyperParams = hyperParams
        self.details = details

        self.model = SemSculpt(hyperParams, details)
        self.model = self.model.to(details.device)

        self.criterion = torch.nn.CrossEntropyLoss()
        optimizerParams, schedulerMaxLrs = self.buildOptimizerParams()
        self.optimizer = torch.optim.Adam(optimizerParams, weight_decay=hyperParams.weightDecay)
        self.last_loss_components = None

        steps_per_epoch = int(np.ceil(details.nOfTrains / details.batchSize))
        divFactor = hyperParams.maxLr / hyperParams.lr
        finalDivFactor = hyperParams.lr / hyperParams.minLr
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            schedulerMaxLrs,
            details.nOfEpochs * steps_per_epoch,
            div_factor=divFactor,
            final_div_factor=finalDivFactor,
            pct_start=0.3
        )

    def buildOptimizerParams(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        return [{"params": params, "lr": self.hyperParams.lr}], self.hyperParams.maxLr

    def step(self, x, y, train=True):
        inputs, y = self.prepareInput(x, y)

        if(train):
            self.model.train()
        else:
            self.model.eval()

        use_sss_loss = (
            self.hyperParams.use_sss_loss
            and self.hyperParams.use_sss
            and self.hyperParams.sss_lambda != 0
        )
        if train and use_sss_loss:
            yHat, aux = self.model(*inputs, return_aux=True)
            cls_loss = self.getLoss(yHat, y)
            sss_loss = aux["loss_sss"]
            weighted_sss_loss = self.hyperParams.sss_lambda * sss_loss
            loss = cls_loss + weighted_sss_loss
            self.last_loss_components = {
                "loss_cls": cls_loss.detach().to("cpu"),
                "loss_sss": sss_loss.detach().to("cpu"),
                "loss_sss_weighted": weighted_sss_loss.detach().to("cpu"),
            }
        else:
            yHat = self.model(*inputs)
            loss = self.getLoss(yHat, y)
            self.last_loss_components = {
                "loss_cls": loss.detach().to("cpu"),
                "loss_sss": None,
                "loss_sss_weighted": None,
            }

        probs = yHat.softmax(1)
        if(self.details.nOfClasses == 2):
            preds = (probs[:, 1] >= self.details.threshold).long()
        else:
            preds = yHat.argmax(1)

        if(train):
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            if(not isinstance(self.scheduler, type(None))):
                self.scheduler.step()

        loss = loss.detach().to("cpu")
        preds = preds.detach().to("cpu")
        probs = probs.detach().to("cpu")
        y = y.to("cpu")

        return loss, preds, probs, y

    def prepareInput(self, x, y):
        x = x.to(self.details.device)
        y = y.to(self.details.device)

        return (x,), y

    def getLoss(self, yHat, y):
        return self.criterion(yHat, y)

def _evaluate(model, dataLoader, fold, splitName):
    preds = []
    probs = []
    groundTruths = []
    losses = []

    with torch.no_grad():
        for data in tqdm(
            dataLoader,
            file=sys.stdout,
            ncols=60,
            desc="{} fold:{}".format(splitName, fold)
        ):
            x = data["timeseries"]
            y = data["label"]
            loss, batchPreds, batchProbs, y = model.step(x, y, train=False)

            preds.append(batchPreds)
            probs.append(batchProbs)
            groundTruths.append(y)
            losses.append(loss)

    preds = torch.cat(preds, dim=0).numpy()
    probs = torch.cat(probs, dim=0).numpy()
    groundTruths = torch.cat(groundTruths, dim=0).numpy()
    loss = torch.stack(losses).numpy().mean()
    metrics = calculateMetric({
        "predictions": preds,
        "probs": probs,
        "labels": groundTruths
    })

    return preds, probs, groundTruths, loss, metrics


def _train_epoch(model, dataLoader, fold, epoch, phase):
    preds = []
    probs = []
    groundTruths = []
    losses = []
    cls_losses = []
    sss_losses = []
    weighted_sss_losses = []

    for data in tqdm(
        dataLoader,
        file=sys.stdout,
        ncols=60,
        desc="{} fold:{} epoch:{}".format(phase, fold, epoch + 1)
    ):
        xTrain = data["timeseries"]
        yTrain = data["label"]

        train_loss, train_preds, train_probs, yTrain = model.step(
            xTrain,
            yTrain,
            train=True
        )

        preds.append(train_preds)
        probs.append(train_probs)
        groundTruths.append(yTrain)
        losses.append(train_loss)

        lossComponents = getattr(model, "last_loss_components", None)
        if lossComponents is not None:
            cls_losses.append(lossComponents["loss_cls"])
            if lossComponents["loss_sss"] is not None:
                sss_losses.append(lossComponents["loss_sss"])
                weighted_sss_losses.append(lossComponents["loss_sss_weighted"])

    print("lr:", model.optimizer.param_groups[0]["lr"])
    preds = torch.cat(preds, dim=0).numpy()
    probs = torch.cat(probs, dim=0).numpy()
    groundTruths = torch.cat(groundTruths, dim=0).numpy()
    losses = torch.stack(losses).numpy()

    print("Epoch {} loss : {}".format(epoch + 1, losses.mean()))
    clsLoss = None
    if len(cls_losses) > 0:
        clsLoss = torch.stack(cls_losses).numpy().mean()
        print("Epoch {} cls loss : {}".format(epoch + 1, clsLoss))
    if len(sss_losses) > 0:
        sssLoss = torch.stack(sss_losses).numpy().mean()
        weightedSssLoss = torch.stack(weighted_sss_losses).numpy().mean()
        ratio = weightedSssLoss / clsLoss if clsLoss not in (None, 0) else float("inf")
        print("Epoch {} SSS loss : {}".format(epoch + 1, sssLoss))
        print("Epoch {} weighted SSS loss : {}".format(epoch + 1, weightedSssLoss))
        print("Epoch {} weighted SSS / cls loss : {}".format(epoch + 1, ratio))

    trainMetrics = calculateMetric({
        "predictions": preds,
        "probs": probs,
        "labels": groundTruths
    })
    print("Train metrics : {}".format(trainMetrics))

    return preds, probs, groundTruths, losses


def _snapshot(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.model.state_dict().items()
    }


def train(model, dataset, dataset_test, fold, nOfEpochs, checkpointPath=None, checkpointMeta=None):
    dataLoader = dataset.getFold(fold, split="train")
    dataLoader_val = dataset_test.getFold(fold, split="val")

    selection_train = np.asarray(dataset.trainIdx).copy()
    selection_val = np.asarray(dataset.valIdx).copy()
    heldout_test = np.asarray(dataset.testIdx).copy()

    if dataset.subjectIds != dataset_test.subjectIds:
        raise RuntimeError("Training and evaluation subject ordering differs.")
    for key in ("trainIdx", "valIdx", "testIdx"):
        if not np.array_equal(getattr(dataset, key), getattr(dataset_test, key)):
            raise RuntimeError("Training and evaluation partitions differ: " + key)
    if (np.intersect1d(selection_train, selection_val).size
            or np.intersect1d(selection_train, heldout_test).size
            or np.intersect1d(selection_val, heldout_test).size):
        raise RuntimeError("Overlapping subject indices in selection partitions.")

    initialState = _snapshot(model)
    bestValAccuracy = -float("inf")
    bestValLoss = float("inf")
    bestValMetrics = None
    bestEpoch = None

    print("Selection fold:{} train:{} val:{} test:{}".format(
        fold, len(selection_train), len(selection_val), len(heldout_test)))

    for epoch in range(nOfEpochs):
        _train_epoch(model, dataLoader, fold, epoch, "Selection")
        _, _, _, val_loss, valMetrics = _evaluate(
            model, dataLoader_val, fold, "Validation"
        )
        print("Validation loss : {}".format(val_loss))
        print("Validation metrics : {}".format(valMetrics))

        valAccuracy = valMetrics["ACC"]
        accuracyImproved = valAccuracy > bestValAccuracy
        accuracyTied = np.isclose(valAccuracy, bestValAccuracy)
        if accuracyImproved or (accuracyTied and val_loss < bestValLoss):
            bestValAccuracy = valAccuracy
            bestValLoss = val_loss
            bestValMetrics = valMetrics
            bestEpoch = epoch
            print("Best validation metrics : {}\n".format(bestValMetrics))

    if bestEpoch is None:
        raise RuntimeError("No validation epoch selected.")
    selectedEpochs = bestEpoch + 1
    print("Selected training epochs : {}".format(selectedEpochs))
    print("Best validation metrics : {}".format(bestValMetrics))

    dataLoader_refit = dataset.getFold(fold, split="trainval")
    refit_train = np.asarray(dataset.activeIdx).copy()
    expected = np.sort(np.concatenate((selection_train, selection_val)))
    if not np.array_equal(np.sort(refit_train), expected):
        raise RuntimeError("Refit subjects do not equal training + validation.")
    if np.intersect1d(refit_train, heldout_test).size:
        raise RuntimeError("Held-out test subject in refit data.")

    refit_details = copy_option_dict(model.details)
    refit_details["nOfTrains"] = len(refit_train)
    refit_details["nOfEpochs"] = selectedEpochs
    refit_model = SemSculptTrainer(model.hyperParams, Option(refit_details))
    refit_model.model.load_state_dict(initialState)
    del initialState
    del model

    print("Refit fold:{} train+val:{} epochs:{}".format(
        fold, len(refit_train), selectedEpochs))
    for epoch in range(selectedEpochs):
        train_result = _train_epoch(refit_model, dataLoader_refit, fold, epoch, "Refit")

    dataLoader_test = dataset_test.getFold(fold, split="test")
    if not np.array_equal(np.asarray(dataset_test.testIdx), heldout_test):
        raise RuntimeError("Test partition changed after refit.")
    test_preds, test_probs, test_groundTruths, test_loss, testMetrics = _evaluate(
        refit_model, dataLoader_test, fold, "Final test"
    )
    print("Final test loss : {}".format(test_loss))
    print("Final test metrics : {}".format(testMetrics))

    if checkpointPath is not None:
        os.makedirs(os.path.dirname(checkpointPath), exist_ok=True)
        checkpoint = {
            "fold": fold,
            "best_epoch": bestEpoch,
            "selected_epochs": selectedEpochs,
            "model_state_dict": _snapshot(refit_model),
            "best_val_metrics": bestValMetrics,
            "best_val_loss": bestValLoss,
            "final_test_metrics": testMetrics,
            "final_test_loss": test_loss,
            "hyper_params": copy_option_dict(refit_model.hyperParams),
            "details": copy_option_dict(refit_model.details),
            "train_indices": [int(i) for i in refit_train],
            "selection_train_indices": [int(i) for i in selection_train],
            "val_indices": [int(i) for i in selection_val],
            "test_indices": [int(i) for i in heldout_test],
            "refit_initialization": "original_untrained_state",
            "meta": checkpointMeta or {},
        }
        torch.save(checkpoint, checkpointPath)
        print("Saved final refit checkpoint : {}".format(checkpointPath))

    train_preds, train_probs, train_groundTruths, train_loss = train_result
    return (
        train_preds,
        train_probs,
        train_groundTruths,
        train_loss,
        test_preds,
        test_probs,
        test_groundTruths,
        test_loss
    )


def copy_option_dict(option):
    if hasattr(option, "dict"):
        return dict(option.dict)
    return dict(vars(option))


def build_checkpoint_path(datasetDetails, fold):
    checkpointDir = getattr(datasetDetails, "checkpointDir", None)
    if checkpointDir is None:
        return None

    checkpointName = getattr(datasetDetails, "checkpointName", "run")
    return os.path.join(checkpointDir, checkpointName, "fold_{}_refit.pt".format(fold))


def build_checkpoint_meta(datasetDetails, hyperParams, modelName):
    return {
        "model": modelName,
        "dataset": getattr(datasetDetails, "datasetKey", None),
        "dataset_details": copy_option_dict(datasetDetails),
        "hyper_params": copy_option_dict(hyperParams),
    }

def run_SemSculpt(hyperParams, datasetDetails, device):
    foldCount = datasetDetails.foldCount
    nOfEpochs = datasetDetails.nOfEpochs
    dynamicLength = datasetDetails.dynamicLength

    dataset = getDataset(datasetDetails)
    dataset_test = getDataset_test(datasetDetails)

    results = []

    for fold in range(foldCount):
        details = Option({
            "device": device,
            "nOfTrains": dataset.get_nOfTrains_perFold(fold),
            "nOfClasses": datasetDetails.nOfClasses,
            "batchSize": datasetDetails.batchSize,
            "nOfEpochs": nOfEpochs,
            "dynamicLength": dynamicLength,
            "threshold": getattr(datasetDetails, "threshold", 0.5),
        })
        model = SemSculptTrainer(hyperParams, details)

        checkpointPath = build_checkpoint_path(datasetDetails, fold)
        checkpointMeta = build_checkpoint_meta(datasetDetails, hyperParams, "SemSculpt")
        train_preds, train_probs, train_groundTruths, train_loss, test_preds, test_probs, test_groundTruths, test_loss = train(
            model,
            dataset,
            dataset_test,
            fold,
            nOfEpochs,
            checkpointPath=checkpointPath,
            checkpointMeta=checkpointMeta
        )

        result = {
            "train": {
                "labels": train_groundTruths,
                "predictions": train_preds,
                "probs": train_probs,
                "loss": train_loss
            },
            "test": {
                "labels": test_groundTruths,
                "predictions": test_preds,
                "probs": test_probs,
                "loss": test_loss
            }
        }
        results.append(result)

    return results
